"""An accepted fix must not break the app, damage a file or put answer text in the log."""

import io
import json
import logging
import os
import runpy
import stat
import subprocess
import sys
import threading
import time

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from airworthy.cli import main
from airworthy.fixer import FixError, helper_text, write_change
from airworthy.scanner import scan

BOT = "from openai import OpenAI\nclient = OpenAI(timeout=5)\ndef ask(): return client.responses.create(model='m', input='x')\n"
PATH_HACK = "import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))\n"
PROMPTS = "from shop.prompts import P\n"


@pytest.fixture
def fix(tmp_path, monkeypatch):
    """Write a project, accept every fix, and return the project folder."""
    def run(files, *args):
        folder = tmp_path / "proj"
        for name, content in files.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content if isinstance(content, bytes) else content.encode())
        monkeypatch.setattr("sys.stdin", io.StringIO("y\n" * 20))
        main(["fix", str(folder), *args])
        return folder

    return run


@pytest.mark.parametrize("files, target, commands", [
    pytest.param({"bot.py": "import logging\n" + BOT, "core/logging.py": ""}, "bot.py", ["-c 'import bot'"], id="standard-library-name"),
    pytest.param({"bot.py": BOT, "providers/openai.py": ""}, "bot.py", ["-c 'import bot'"], id="provider-name"),
    pytest.param({"bot.py": BOT}, "bot.py", ["bot.py", "../ -c 'import proj.bot'"], id="script-or-namespace-package"),
    pytest.param({"bot.py": "from .names import N\n" + BOT, "names.py": "N = 1\n"}, "bot.py", ["../ -c 'import proj.bot'"], id="namespace-package"),
    pytest.param({"jobs/run.py": PATH_HACK + PROMPTS + BOT, "shop/prompts.py": "P = 1\n"}, "jobs/run.py", ["jobs/run.py"], id="import-path-changed-first"),
    pytest.param(
        {"__init__.py": "", "shop/__init__.py": "", "shop/prompts.py": "P = 1\n", "shop/bot.py": PROMPTS + BOT},
        "shop/bot.py", ["-c 'import shop.bot'"], id="stray-init",
    ),
    pytest.param(
        {"shop/__init__.py": "", "shop/bot.py": BOT + "if __name__ == '__main__': pass\n", "main.py": "import shop.bot\n"},
        "shop/bot.py", ["main.py", "shop/bot.py", "-m shop.bot"], id="script-inside-a-package",
    ),
])
def test_the_added_import_resolves_however_the_app_is_started(fix, tmp_path, files, target, commands):
    folder = fix(files, "--only", "logging")
    assert "logged_call(client.responses.create" in (folder / target).read_text()
    library = tmp_path / "library"
    library.mkdir()
    (library / "openai.py").write_text("class OpenAI:\n    def __init__(self, **options): pass\n")
    for command in commands:
        cwd = tmp_path if command.startswith("../ ") else folder
        words = command.removeprefix("../ ").replace("'", "").split(" ", 1)
        done = subprocess.run(
            [sys.executable, "-B", *words], cwd=cwd, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(library)},
        )
        assert done.returncode == 0, f"{command}: {done.stderr}"


@pytest.mark.parametrize("files", [
    {"jobs/run.py": BOT + PATH_HACK + PROMPTS, "shop/prompts.py": ""},  # the call comes before the path is ready
    {"jobs/run.py": PATH_HACK + "import tool\n" + PROMPTS + BOT, "jobs/tool.py": "", "shop/prompts.py": ""},  # two roots
])
def test_an_unclear_import_layout_is_left_for_the_user(fix, capsys, files):
    folder = fix(files, "--only", "logging")
    assert (folder / "jobs/run.py").read_bytes() == files["jobs/run.py"].encode()
    assert not list(folder.rglob("airworthy_log.py"))
    assert "AI call not logged" in capsys.readouterr().out.partition("Left for you to change by hand:")[2]


def test_a_helper_from_another_version_is_kept_and_explained(fix, capsys):
    older = helper_text().replace("import re\n", "").encode()
    folder = fix({"bot.py": BOT, "airworthy_log.py": older}, "--only", "logging")
    assert (folder / "airworthy_log.py").read_bytes() == older
    assert (folder / "bot.py").read_bytes() == BOT.encode()
    by_hand = capsys.readouterr().out.partition("Left for you to change by hand:")[2]
    assert "made by another version of Airworthy" in by_hand and "To update it, copy " in by_hand


def test_a_file_that_cannot_be_changed_safely_does_not_stop_the_others(fix, capsys):
    deep = (BOT + "P = " + " + ".join(["'a'"] * 700) + "\n").encode()
    # Both characters decode to ones that cp932 writes with different bytes.
    legacy = b"# coding: cp932\n# \xfa\x54 \x87\x90\n" + BOT.encode()
    folder = fix({"a.py": deep, "b.py": legacy, "c.py": BOT})
    assert (folder / "a.py").read_bytes() == deep and (folder / "b.py").read_bytes() == legacy
    assert "logged_call(" in (folder / "c.py").read_text()
    by_hand = capsys.readouterr().out.partition("Left for you to change by hand:")[2]
    assert "too many nested or joined parts" in by_hand and "its encoding, cp932" in by_hand


def test_a_failed_write_leaves_no_copy_of_the_source(tmp_path, monkeypatch):
    path = tmp_path / "app.py"
    path.write_text("x = 1\n", newline="")
    source = scan(tmp_path).sources[0]
    path.chmod(stat.S_IREAD)
    try:
        with pytest.raises(FixError):
            write_change(source, source.raw, "x = 2\n")
        monkeypatch.setattr(os, "access", lambda *_: True)  # it became read-only after the check

        def refuse(*_):
            raise PermissionError

        monkeypatch.setattr(os, "replace", refuse)
        with pytest.raises(PermissionError):
            write_change(source, source.raw, "x = 2\n")
        assert [p.name for p in tmp_path.iterdir()] == ["app.py"] and path.read_text() == "x = 1\n"
    finally:
        path.chmod(stat.S_IREAD | stat.S_IWRITE)


@pytest.mark.parametrize("edited", [False, True])
def test_a_brief_hold_is_waited_out_without_losing_a_later_edit(tmp_path, monkeypatch, edited):
    path = tmp_path / "app.py"
    path.write_bytes(b"x = 1\n")
    source = scan(tmp_path).sources[0]
    real, attempts = os.replace, []

    def busy(new, target):
        attempts.append(new)
        if len(attempts) < 3:
            raise PermissionError
        if not edited:
            return real(new, target)
        path.write_bytes(b"x = 'mine'\n")  # saved in an editor during the wait
        threading.Timer(0.1, open(new, "rb").close).start()  # the temporary file is held too
        raise PermissionError

    monkeypatch.setattr(os, "replace", busy)
    if edited:
        with pytest.raises(FixError, match="changed since it was scanned"):
            write_change(source, source.raw, "x = 2\n")
    else:
        write_change(source, source.raw, "x = 2\n")
    assert len(attempts) == 3 and [p.name for p in tmp_path.iterdir()] == ["app.py"]
    assert path.read_bytes() == (b"x = 'mine'\n" if edited else b"x = 2\n")


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to replace an open file")
def test_a_file_that_stays_open_elsewhere_is_refused_soon(tmp_path):
    path = tmp_path / "app.py"
    path.write_bytes(b"x = 1\n")
    source = scan(tmp_path).sources[0]
    start = time.monotonic()
    with path.open("rb"), pytest.raises(PermissionError):
        write_change(source, source.raw, "x = 2\n")
    assert time.monotonic() - start < 2
    assert [p.name for p in tmp_path.iterdir()] == ["app.py"] and path.read_bytes() == b"x = 1\n"


class _Car:
    """Structured output whose fields share names with the ones an SDK response has."""

    def __init__(self, text):
        self.model, self.usage = text, {"prompt_tokens": 1234, "completion_tokens": 5678}


def test_answers_are_never_recorded_as_the_model_or_the_token_counts(tmp_path, monkeypatch):
    path = tmp_path / "airworthy_log.py"
    path.write_text(helper_text(), encoding="utf-8")
    logged_call = runpy.run_path(str(path))["logged_call"]
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    monkeypatch.setattr(logging.getLogger("airworthy.calls"), "handlers", [handler])

    def structured(**extra):
        model = GenericFakeChatModel(messages=iter([AIMessage("SECRET", **extra)]))
        return model | RunnableLambda(lambda message: _Car(message.content))

    assert logged_call(structured().invoke, "q").model == "SECRET"  # the provider reported no usage
    logged_call(lambda **_: _Car("SECRET"), model="asked-for")
    counts = {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
    logged_call(structured(usage_metadata=counts, response_metadata={"model_name": "real"}).invoke, "q")
    logged_call(structured(usage_metadata=counts, response_metadata={"model_name": "SECRET answer"}).invoke, "q")
    assert not any("SECRET" in line for line in lines)
    records = [json.loads(line) for line in lines]
    assert [r["model"] for r in records] == [None, "asked-for", "real", None]
    assert (records[0]["input_tokens"], records[0]["output_tokens"]) == (None, None)
    assert records[2]["input_tokens"] == 1


def test_a_failing_log_handler_does_not_print_the_error_text(tmp_path, monkeypatch, capsys):
    path = tmp_path / "airworthy_log.py"
    path.write_text(helper_text(), encoding="utf-8")
    logged_call = runpy.run_path(str(path))["logged_call"]
    broken = logging.StreamHandler(io.StringIO())
    broken.stream.close()
    monkeypatch.setattr(logging.getLogger("airworthy.calls"), "handlers", [broken])

    def fail(**_):
        try:
            raise KeyError("first")
        except KeyError:
            raise ValueError("SECRET PROMPT")

    with pytest.raises(ValueError, match="SECRET PROMPT") as caught:
        logged_call(fail, model="m")
    assert isinstance(caught.value.__context__, KeyError)  # the app still sees the whole error
    printed = capsys.readouterr().err
    assert "Logging error" in printed and "Traceback" in printed
    assert "SECRET" not in printed


def test_no_keyword_is_added_where_a_dictionary_may_already_hold_it(fix):
    calls = (
        "from openai import OpenAI\nimport openai\n"
        "def ask(q):\n    options = {'model': 'm', 'messages': q}\n"
        "    if q: options['max_completion_tokens'] = 9\n    return openai.chat.completions.create(**options)\n"
        "def tell(q):\n    options = {'model': 'm', 'messages': q}\n"
        "    if q: options['timeout'] = 9\n    return openai.chat.completions.create(**options)\n"
        "def say(q):\n    options = {'model': 'm', 'messages': q}\n    return openai.chat.completions.create(**options)\n"
    )
    text = (fix({"bot.py": calls}, "--only", "timeout", "--only", "tokens") / "bot.py").read_text()
    ask, tell, say = text.split("def ")[1:]
    assert "max_completion_tokens=" not in ask and "timeout=60" in ask
    assert "timeout=60" not in tell and "max_completion_tokens=4096" in tell
    assert "timeout=60" in say and "max_completion_tokens=4096" in say
