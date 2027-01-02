"""Save the HTML report as a PDF, with an Edge, Chrome or Chromium that is already installed.

The browser runs without a window, without a network and with a profile of its own, which is deleted afterwards.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from .fixer import _when_free

TIMEOUT = 60  # seconds

# A PDF comment, put just before the last `startxref`. Nothing moves that the file's index points to, and the file
# still ends as the format asks. A PDF that was changed later, such as one with notes added, no longer ends like this.
_MARK = b"%Made by Airworthy\n"
_END = re.compile(rb"startxref\s+\d+\s+%%EOF\s*\Z")
_TAIL = 1024

_WINDOWS = (
    r"Microsoft\Edge\Application\msedge.exe",
    r"Google\Chrome\Application\chrome.exe",
    r"Chromium\Application\chrome.exe",
)
_MAC = (
    "Google Chrome.app/Contents/MacOS/Google Chrome",
    "Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "Chromium.app/Contents/MacOS/Chromium",
)
_LINUX = ("/opt/google/chrome/chrome", "/opt/microsoft/msedge/msedge", "/snap/bin/chromium")
_COMMANDS = (
    "google-chrome", "google-chrome-stable", "microsoft-edge", "microsoft-edge-stable", "chromium", "chromium-browser",
)

_FLAGS = (
    "--headless=new",
    "--no-pdf-header-footer",  # they would show the date and the path of the temporary file
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-default-apps",
    "--disable-domain-reliability",
    "--disable-extensions",
    "--disable-sync",
    "--disable-breakpad",
    "--metrics-recording-only",
    "--no-pings",
    # Whatever the flags above leave on cannot find a server.
    "--no-proxy-server",
    "--host-resolver-rules=MAP * ~NOTFOUND",
    # Keep away from the user's keychain.
    "--password-store=basic",
    "--use-mock-keychain",
)


class PdfError(Exception):
    """The PDF was not made. The message is for the user."""


def write(html: str, output: Path, timeout: float = TIMEOUT) -> None:
    """Raises PdfError, or OSError if the output cannot be written, and then leaves `output` as it was.

    FileExistsError means that the file there is not ours.
    """
    target = output.resolve()
    _check_replaceable(target)
    browser = find_browser()
    if browser is None:
        raise PdfError("no Microsoft Edge, Chrome or Chromium was found")
    data = _mark(_print(browser, html, timeout))
    temporary = target.with_name(f".airworthy-{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as out:
            out.write(data)
        _check_replaceable(target)  # again, because printing takes a while
        _when_free(lambda: os.replace(temporary, target))
    finally:
        _when_free(lambda: temporary.unlink(missing_ok=True))


def is_ours(path: Path) -> bool:
    with path.open("rb") as file:
        start = file.read(5)
        file.seek(max(0, path.stat().st_size - _TAIL))
        tail = file.read()
    end = _END.search(tail)
    return start == b"%PDF-" and end is not None and tail[: end.start()].endswith(_MARK)


def _check_replaceable(target: Path) -> None:
    if target.exists():
        if not is_ours(target):
            raise FileExistsError(f"{target} is not an unchanged Airworthy PDF")
        if not os.access(target, os.W_OK):
            raise PermissionError(f"{target} is read-only")
    elif not target.parent.is_dir():
        raise FileNotFoundError(f"{target.parent} is not a folder")


def _mark(pdf: bytes) -> bytes:
    end = _END.search(pdf, max(0, len(pdf) - _TAIL))
    if not pdf.startswith(b"%PDF-") or end is None:
        raise PdfError("the browser did not make a valid PDF")
    before = pdf[: end.start()]
    return before + (b"" if before.endswith(b"\n") else b"\n") + _MARK + pdf[end.start():]


# -- the browser ----------------------------------------------------------------


def find_browser() -> Path | None:
    return next((path for path in _candidates() if path.is_file() and os.access(path, os.X_OK)), None)


def _candidates() -> list[Path]:
    if sys.platform == "win32":
        bases = [os.environ.get(name) for name in ("ProgramFiles(x86)", "ProgramFiles", "ProgramW6432", "LocalAppData")]
        return [Path(base, app) for app in _WINDOWS for base in bases if base] + _on_path("msedge.exe", "chrome.exe")
    if sys.platform == "darwin":
        bases = [Path("/Applications"), Path(os.path.expanduser("~/Applications"))]
        return [base / app for app in _MAC for base in bases] + _on_path(*_COMMANDS)
    return _on_path(*_COMMANDS) + [Path(path) for path in _LINUX]


def _on_path(*names: str) -> list[Path]:
    """Not `shutil.which`: on Windows it also looks in the current folder, which may be the project being scanned."""
    folders = [Path(part) for part in os.environ.get("PATH", "").split(os.pathsep)]
    return [folder / name for name in names for folder in folders if folder.is_absolute()]


def _print(browser: Path, html: str, timeout: float) -> bytes:
    work = Path(tempfile.mkdtemp(prefix="airworthy-")).resolve()
    try:
        page, pdf = work / "report.html", work / "report.pdf"
        page.write_text(html, encoding="utf-8")
        command = [
            str(browser), *_FLAGS, f"--user-data-dir={work / 'profile'}", f"--print-to-pdf={pdf}", page.as_uri(),
        ]
        _run(command, work, timeout)
        if not pdf.is_file():
            raise PdfError("the browser did not make a PDF")
        return pdf.read_bytes()
    finally:
        _remove(work)


def _run(command: list[str], folder: Path, timeout: float) -> None:
    try:
        # Output goes nowhere: a pipe could be held open by a process that outlives the browser.
        process = subprocess.Popen(
            command, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,  # a process group of its own, for _stop. Windows ignores it
        )
    except OSError as exc:
        raise PdfError(f"the browser could not be started ({type(exc).__name__})") from exc
    try:
        code = process.wait(timeout)
    except subprocess.TimeoutExpired:
        raise PdfError(f"the browser did not finish within {timeout:g} seconds") from None
    finally:
        if process.poll() is None:
            _stop(process)
    if code:
        raise PdfError(f"the browser failed with exit code {code}")


def _stop(process: subprocess.Popen) -> None:
    """End the browser and the processes it started, and no others."""
    if sys.platform == "win32":
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                [str(taskkill), "/PID", str(process.pid), "/T", "/F"], timeout=10,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
    else:
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        process.kill()  # does nothing if it has ended
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(10)


def _remove(folder: Path) -> None:
    """Windows can keep files locked for a moment after the browser ends."""
    for _ in range(50):
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            return
        time.sleep(0.1)
    print(f"airworthy: a temporary folder could not be deleted, so delete it by hand: {folder}", file=sys.stderr)
