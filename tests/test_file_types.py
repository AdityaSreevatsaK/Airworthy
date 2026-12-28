"""Python files that do not end in plain `.py`: `.pyw`, for Windows apps without a console, and `.PY`."""

import io
import os
import subprocess
import sys

import pytest

from airworthy.cli import main
from airworthy.scanner import scan

BOT = "from openai import OpenAI\nclient = OpenAI(timeout=5)\ndef ask(): return client.responses.create(model='m', input='x')\n"
SCRIPT = BOT + "if __name__ == '__main__': pass\n"
WINDOWS_ONLY = pytest.mark.skipif(os.name != "nt", reason="only Windows imports these files")
LOGGED = "logged_call(client.responses.create"


@pytest.fixture
def project(tmp_path):
    def write(**files):
        root = tmp_path / "proj"
        for name, code in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code, encoding="utf-8")
        return root

    return write


@pytest.fixture
def fix(project, monkeypatch):
    def run(**files):
        root = project(**files)
        monkeypatch.setattr("sys.stdin", io.StringIO("y\n" * 20))
        main(["fix", str(root), "--only", "logging"])
        return root

    return run


def test_every_python_file_in_a_folder_is_scanned(project):
    result = scan(project(**{"one.pyw": BOT, "two.PY": BOT, "three.py": BOT, "notes.txt": BOT, "old.pyc": BOT}))
    assert result.ai_calls == 3
    assert {f.file for f in result.findings if f.rule_id != 10} == {"one.pyw", "two.PY", "three.py"}


@pytest.mark.parametrize("user", ["main.py", "main.pyw"])
def test_a_client_from_a_pyw_file_is_followed_into_another_file(project, user):
    result = scan(project(**{
        "shop/clients.pyw": "from openai import OpenAI\nclient = OpenAI()\n",
        user: "from shop.clients import client\ndef ask(): return client.responses.create(model='m', input='x')\n",
    }))
    assert result.ai_calls == 1 and result.unchecked == []
    assert {(1, "shop/clients.pyw"), (2, user)} <= {(f.rule_id, f.file) for f in result.findings}


@pytest.mark.parametrize("name, code", [("app.pyw", 0), ("app.PY", 0), ("app.txt", 2)])
def test_a_file_named_directly(project, tmp_path, name, code):
    path = project(**{name: BOT}) / name
    assert main(["scan", str(path), "-o", str(tmp_path / "report.html")]) == code


@pytest.mark.parametrize("files, target, command", [
    pytest.param({"bot.pyw": SCRIPT}, "bot.pyw", ["bot.pyw"], id="pyw-script"),
    pytest.param({"bot.PY": SCRIPT}, "bot.PY", ["bot.PY"], id="capitals-script"),
    pytest.param({"tools/bot.PY": SCRIPT, "main.py": "import tools.bot\n"}, "tools/bot.PY", ["tools/bot.PY"], id="capitals-in-a-folder"),
    pytest.param(
        {"tools/bot.PY": SCRIPT, "main.py": "import tools.bot\n"}, "tools/bot.PY", ["main.py"], id="capitals-imported",
        marks=WINDOWS_ONLY,
    ),
    pytest.param(
        {"shop/bot.pyw": BOT, "main.py": "import shop.bot\n"}, "shop/bot.pyw", ["main.py"], id="pyw-imported",
        marks=WINDOWS_ONLY,
    ),
])
def test_a_fixed_app_still_starts(fix, tmp_path, files, target, command):
    root = fix(**files)
    assert LOGGED in (root / target).read_text()
    library = tmp_path / "library"
    library.mkdir()
    (library / "openai.py").write_text("class OpenAI:\n    def __init__(self, **options): pass\n")
    done = subprocess.run(
        [sys.executable, "-B", *command], cwd=root, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(library)},
    )
    assert done.returncode == 0, done.stderr


def test_logging_is_left_to_the_user_if_only_windows_could_import_the_file(fix, capsys):
    root = fix(**{"tools/bot.PY": BOT, "main.py": "import tools.bot\n"})
    assert LOGGED not in (root / "tools/bot.PY").read_text()
    assert "it is not clear which folder" in capsys.readouterr().out
