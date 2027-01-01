"""`airworthy scan --pdf`. The browser is faked with Python, except in the last test."""

import subprocess
import sys
import tempfile

import pytest

from airworthy import report_pdf
from airworthy.cli import main

PDF = b"%PDF-1.4\n1 0 obj<</Type/Catalog>>endobj\ntrailer<</Root 1 0 R>>\nstartxref\n9\n%%EOF\n"
WRITE = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_bytes({!r})"


@pytest.fixture
def app(tmp_path):
    path = tmp_path / "app.py"
    path.write_text("from openai import OpenAI\nclient = OpenAI(timeout=5)\n", encoding="utf-8")
    return path


@pytest.fixture
def temp(tmp_path, monkeypatch):
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


@pytest.fixture
def browser(monkeypatch):
    """Runs the given Python code in a real process instead of a browser."""
    real = subprocess.Popen

    def fake(code):
        def popen(command, **options):
            target = [arg.partition("=")[2] for arg in command if arg.startswith("--print-to-pdf=")]
            return real([sys.executable, "-c", code, *target] if target else command, **options)

        monkeypatch.setattr(report_pdf, "find_browser", lambda: sys.executable)
        monkeypatch.setattr(subprocess, "Popen", popen)

    return fake


def test_no_browser(app, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report_pdf, "find_browser", lambda: None)
    assert main(["scan", str(app), "--pdf", str(tmp_path / "r.pdf")]) == 2
    error = capsys.readouterr().err
    assert "was found" in error and "--output" in error
    assert list(tmp_path.iterdir()) == [app]


@pytest.mark.parametrize("code, reason", [
    (WRITE.format(PDF) + "; sys.exit(3)", "exit code 3"),
    (WRITE.format(PDF) + "; import time; time.sleep(60)", "did not finish"),
    (WRITE.format(PDF[:-20]), "valid PDF"),
    ("", "did not make a PDF"),
])
def test_a_browser_that_fails_leaves_nothing_behind(app, tmp_path, temp, browser, monkeypatch, capsys, code, reason):
    browser(code)
    if "sleep" in code:
        monkeypatch.setattr(report_pdf.write, "__defaults__", (2,))
    assert main(["scan", str(app), "--pdf", str(tmp_path / "r.pdf")]) == 2
    assert reason in capsys.readouterr().err
    assert sorted(tmp_path.iterdir()) == [app, temp] and not list(temp.iterdir())


def test_only_an_unchanged_airworthy_pdf_is_replaced(app, tmp_path, browser, capsys):
    browser(WRITE.format(PDF))
    output = tmp_path / "r.pdf"
    output.write_bytes(PDF)
    assert main(["scan", str(app), "--pdf", str(output)]) == 2
    assert "not replaced" in capsys.readouterr().err and output.read_bytes() == PDF

    output.unlink()
    for _ in range(2):
        assert main(["scan", str(app), "--pdf", str(output)]) == 0
    with_notes = output.read_bytes() + b"2 0 obj<<>>endobj\nstartxref\n9\n%%EOF\n"
    output.write_bytes(with_notes)
    assert main(["scan", str(app), "--pdf", str(output)]) == 2
    assert output.read_bytes() == with_notes


@pytest.mark.skipif(report_pdf.find_browser() is None, reason="needs Edge, Chrome or Chromium")
def test_a_real_browser_makes_both_reports(app, tmp_path, temp):
    html, pdf = tmp_path / "bericht für 東京.html", tmp_path / "bericht für 東京.pdf"
    assert main(["scan", str(app), "-o", str(html), "--pdf", str(pdf)]) == 0
    assert html.exists() and report_pdf.is_ours(pdf) and b"/Type /Page" in pdf.read_bytes()
    assert not list(temp.iterdir())
