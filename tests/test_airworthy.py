"""Focused tests: what the rules catch, what they leave alone, and what fixes may touch."""

import asyncio
import io
import json
import logging
import runpy
import shutil
from pathlib import Path

import pytest

from airworthy.cli import main
from airworthy.fixer import FixError, helper_text, write_change
from airworthy.report_html import render as render_html
from airworthy.report_text import render as render_text
from airworthy.scanner import scan

EXAMPLES = Path(__file__).parents[1] / "examples"
FAKE_KEY = "sk-FAKE-NOT-REAL-000000000000000000000000"
FAKE_TOKEN = "FAKE0a1b2c3d4e5f6a7b8c9dNOTREAL"


@pytest.fixture
def messy(tmp_path):
    return Path(shutil.copytree(EXAMPLES / "messy_app", tmp_path / "app", ignore=shutil.ignore_patterns("__pycache__")))


@pytest.fixture
def project(tmp_path):
    def write(code, name="app.py"):
        path = tmp_path / "project" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8", newline="")
        return tmp_path / "project"

    return write


def answer(monkeypatch, text):
    monkeypatch.setattr("sys.stdin", io.StringIO(text))


def snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def rules(result, *, certain_only=False):
    return {f.rule_id for f in result.findings if not (certain_only and f.possible)}


def test_messy_app_triggers_every_rule_and_tidy_app_none(messy):
    before = scan(messy)
    assert rules(before) == set(range(1, 11))
    assert before.grade.letter == "F"
    tidy = scan(EXAMPLES / "tidy_app")
    assert tidy.findings == [] and tidy.ai_calls == 3 and tidy.grade.letter == "A"


def test_timeouts_and_limits_are_honoured_at_every_level(project):
    result = scan(project('''
from openai import OpenAI as Client
from langchain_openai import ChatOpenAI
client = Client()
def a(): return client.with_options(timeout=5).chat.completions.create(model="m", messages=[], max_tokens=5)
def b(): return client.responses.create(model="m", input="x", max_output_tokens=5, timeout=4)
llm = ChatOpenAI(model="m").bind(timeout=4, max_tokens=4)
def c(): return llm.invoke("x")
opaque = Client(**options)
def d(): return opaque.chat.completions.create(**arguments)
'''))
    assert result.ai_calls == 4
    assert not rules(result) & {1, 3}


def test_explicit_none_is_flagged_and_unrelated_code_is_not(project):
    result = scan(project('''
from openai import OpenAI
client = OpenAI(timeout=None)
def a(): return client.chat.completions.create(model="m", messages=[], max_tokens=None)
'''))
    assert {(f.rule_id, f.severity) for f in result.findings if f.rule_id in (1, 3)} == {(1, "high"), (3, "medium")}
    other = scan(project('repo.create(name="x")\ntool.invoke("x")\nstripe.responses.create(a=1)\n', "other/x.py") / "other")
    assert other.ai_calls == 0 and other.findings == []


def test_no_misleading_grade_without_ai_calls_or_with_unreadable_files(project):
    folder = project("print('hello')\n")
    assert scan(folder).grade.score is None
    project((EXAMPLES / "tidy_app" / "assistant.py").read_text("utf-8"), "assistant.py")
    project("def broken(:\n", "broken.py")
    grade = scan(folder).grade
    assert grade.letter not in "AB" and "could not be read" in " ".join(grade.notes)


def test_output_hides_secrets_and_escapes_scanned_code(project, capsys, monkeypatch, tmp_path):
    folder = project(f'''
from openai import OpenAI
client = OpenAI(api_key="{FAKE_KEY}", default_headers={{"Authorization": "Bearer {FAKE_TOKEN}"}})
HEADERS = {{"Authorization": "Bearer {FAKE_TOKEN}"}}
SAFE = ["Bearer your-token-here-12345678", f"Bearer {{client}}", "Bearer " + str(client), "Bearer %s"]
def a(): return client.chat.completions.create(model="<script>x</script>", messages=[])
''')
    project('MODEL = "<script>x</script>"\n', "R&D.py")
    assert scan(folder).grade.score <= 64
    assert [f.line for f in scan(folder).findings if f.rule_id == 5] == [3, 4]
    html = render_html(scan(folder))
    report = tmp_path / "report.html"
    assert main(["scan", str(folder), "-o", str(report)]) == 0
    answer(monkeypatch, "n\n" * 10)
    main(["fix", str(folder)])  # the diffs include the line that holds the key
    for text in (html, report.read_text("utf-8"), capsys.readouterr().out):
        assert FAKE_KEY not in text and FAKE_TOKEN not in text
    assert "<script>" not in html and "R&amp;D" in html and "R&D" not in html


@pytest.mark.parametrize("reply", ["", "n\n" * 30, "\n" * 30])
def test_nothing_changes_without_a_yes(messy, monkeypatch, reply):
    before = snapshot(messy)
    answer(monkeypatch, reply)
    main(["fix", str(messy)])
    assert snapshot(messy) == before


def test_fixes_keep_comments_and_line_endings_and_run_once(project, monkeypatch):
    code = (
        '"""Caf\u00e9"""\nfrom openai import OpenAI\n\nclient = OpenAI()  # shared\n\n\n'
        "def a():\n    # why we ask\n    return client.chat.completions.create(\n"
        '        model="gpt-4o",  # cheap\n        messages=[]  # none yet\n    )\n'
    ).replace("\n", "\r\n")
    folder = project(code)
    path = folder / "app.py"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    answer(monkeypatch, "y\n" * 10)
    assert main(["fix", str(folder)]) == 0
    fixed = path.read_bytes()
    assert fixed.startswith(b"\xef\xbb\xbf") and fixed.count(b"\n") == fixed.count(b"\r\n")
    text = fixed.decode("utf-8-sig")
    for comment in ("# shared", "# why we ask", "# cheap", "# none yet"):
        assert text.count(comment) == 1
    assert "OpenAI(timeout=60)" in text and "logged_call(\r\n        client.chat.completions.create," in text
    after = scan(folder)
    assert not rules(after) & {1, 3, 4}
    answer(monkeypatch, "y\n" * 10)
    main(["fix", str(folder)])
    assert path.read_bytes() == fixed


def test_streams_and_foreign_helper_files_are_left_alone(project, monkeypatch, capsys):
    folder = project('''
from openai import OpenAI
client = OpenAI(timeout=5)
OPTIONS = {"stream": True}
def a(): return client.chat.completions.create(model="m", messages=[], stream=True)
def b(): return client.chat.completions.stream(model="m", messages=[])
def c(): return client.chat.completions.create(model="m", messages=[], **OPTIONS)
''')
    before = snapshot(folder)
    answer(monkeypatch, "y\n" * 10)
    main(["fix", str(folder)])
    assert snapshot(folder) == before
    by_hand = capsys.readouterr().out.partition("Left for you to change by hand:")[2]
    assert by_hand.count("No limit on answer length") == 2 and by_hand.count("AI call not logged") == 3
    project("from openai import OpenAI\nOpenAI(timeout=5).responses.create(model='m', input='x', max_output_tokens=9)\n")
    project("# somebody else's file\n", "airworthy_log.py")
    before = snapshot(folder)
    answer(monkeypatch, "y\n" * 10)
    main(["fix", str(folder)])
    assert snapshot(folder) == before


@pytest.mark.parametrize("header", [
    '"""d"""; from __future__ import annotations; from openai import OpenAI\n',
    '"""d"""\nfrom __future__ import annotations; from openai import OpenAI  # why\n',
    '"""d"""; from __future__ import annotations\nfrom __future__ import division\nfrom openai import OpenAI\n',
    '"""d"""; from openai import OpenAI\n',  # an import above this line would compile, but lose the docstring
])
def test_import_is_added_after_a_docstring_or_future_import_that_shares_its_line(project, monkeypatch, header):
    folder = project(header + "def a(): return OpenAI().responses.create(model='m', input='x')\n")
    answer(monkeypatch, "y\n" * 10)
    assert main(["fix", str(folder)]) == 0
    text = (folder / "app.py").read_text("utf-8")
    code = compile(text, "app.py", "exec", dont_inherit=True)  # ast.parse accepts a misplaced __future__ import
    assert code.co_consts[0] == "d" and "logged_call(" in text


def test_a_change_that_would_not_compile_is_never_written(project, monkeypatch, capsys):
    folder = project("from openai import OpenAI\nOpenAI().responses.create(model='m', input='x')\nreturn 1\n")
    path = folder / "app.py"
    before = path.read_bytes()
    answer(monkeypatch, "y\n" * 10)
    assert main(["fix", str(folder)]) == 1
    assert path.read_bytes() == before and "would not be valid Python" in capsys.readouterr().out


def test_settings_out_of_sight_prevent_a_clean_grade_but_a_sibling_client_does_not(project, tmp_path):
    tidy = shutil.copytree(EXAMPLES / "tidy_app", tmp_path / "project", ignore=shutil.ignore_patterns("__pycache__"))
    call = "\ndef f():\n  try:\n    r = c.responses.create(model=MODEL, input='x', max_output_tokens=5)\n  except Exception:\n    log.error('x')\n    raise\n  log.info('ok')\n  return r\n"
    names = "import logging\nfrom settings import MODEL\nlog = logging.getLogger('x')\n"
    project("from openai import OpenAI\nc = OpenAI(timeout=20)\n", "shared.py")
    project(names + "from shared import c\n" + call, "known.py")
    known = scan(tidy)
    assert known.unchecked == [] and known.grade.letter == "A"
    project(names + "from openai import OpenAI\nc = OpenAI(**options)\n" + call, "hidden.py")
    hidden = scan(tidy)
    assert hidden.findings == known.findings  # uncertainty is not reported as a gap
    assert [(u.rule_id, u.file, u.line) for u in hidden.unchecked] == [(1, "hidden.py", 5)]
    assert hidden.grade.letter == "B" and "not a clean result" in hidden.grade.verdict
    assert "hidden.py:5" in render_text(hidden) and "hidden.py:5" in render_html(hidden)


def test_errors_while_reading_a_stream_need_handling_too(project):
    start = "from openai import OpenAI\nc = OpenAI(timeout=5)\ndef f():\n  try:\n    s = c.responses.create(model='m', input='x', stream=True)\n"
    read = "    for e in s: print(e)\n"

    def stream_findings(code):
        return [f.possible for f in scan(project(code)).findings if f.rule_id == 2]

    assert stream_findings(start + read + "  except Exception:\n    return 1\n") == []
    assert stream_findings(start + "  except Exception:\n    return 1\n" + read[2:]) == [False]
    assert stream_findings(start + "    return s\n  except Exception:\n    return 1\n") == [True]


def test_step_limits_follow_how_the_agent_is_run(project):
    head = (
        "from langchain.agents import create_agent\nfrom langchain.agents.middleware import ToolCallLimitMiddleware\n"
        "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='m')\n"
    )

    def severities(code):
        return [f.severity for f in scan(project(head + code)).findings if f.rule_id == 8]

    limited = "a = create_agent(llm).with_config(recursion_limit=5)\n"
    assert severities("create_agent(llm).invoke(x)") == ["high"]
    assert severities("create_agent(llm).batch([x])") == []  # langchain-core's 25 applies
    assert severities(limited + "a.invoke(x)") == []
    assert severities(limited + "a.batch([x])") == ["low"] == severities(limited + "(prepare | a).invoke(x)")
    assert severities(limited + "a.astream_log(x)") == ["low"] and severities(limited + "a.stream_events(x)") == []
    middleware = "create_agent(llm, middleware=[ToolCallLimitMiddleware(run_limit=3{})]).invoke(x)"
    assert severities(middleware.format("")) == ["high"]
    assert severities(middleware.format(", exit_behavior='end'")) == []


def test_helper_goes_inside_a_package(project, monkeypatch):
    project("", "shop/__init__.py")
    folder = project("from openai import OpenAI\nfrom .names import X\nc = OpenAI()\ndef a(): return c.responses.create(model=X, input='x')\n", "shop/ai/bot.py")
    project("", "shop/ai/__init__.py")
    project("X = 'm'\n", "shop/ai/names.py")
    answer(monkeypatch, "y\n" * 10)
    main(["fix", str(folder)])
    assert (folder / "shop" / "airworthy_log.py").exists()
    assert "from shop.airworthy_log import logged_call" in (folder / "shop/ai/bot.py").read_text("utf-8")


def test_a_file_changed_after_the_scan_is_not_overwritten(project):
    folder = project("x = 1\n")
    source = scan(folder).sources[0]
    source.path.write_text("x = 2\n")
    with pytest.raises(FixError):
        write_change(source, source.raw, "x = 3\n")
    assert source.path.read_text() == "x = 2\n"


class _Refused(Exception):
    status_code = 429


def test_logger_never_records_text_and_never_breaks_the_app(tmp_path, monkeypatch):
    path = tmp_path / "airworthy_log.py"
    path.write_text(helper_text(), encoding="utf-8")
    helper = runpy.run_path(str(path))
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record)
    logger = logging.getLogger("airworthy.calls")
    monkeypatch.setattr(logger, "handlers", [handler])

    class Answer:
        model, usage, content = "m", {"prompt_tokens": 3, "completion_tokens": 4}, "SECRET ANSWER"

    def fail(**kwargs):
        raise _Refused(f"bad request: {kwargs['messages']}")

    async def afail(**kwargs):
        fail(**kwargs)

    assert helper["logged_call"](lambda **k: Answer, model="m", messages="SECRET PROMPT") is Answer
    with pytest.raises(_Refused):
        helper["logged_call"](fail, model="m", messages="SECRET PROMPT")
    with pytest.raises(_Refused):
        asyncio.run(helper["logged_acall"](afail, model="m", messages="SECRET PROMPT"))
    entries = [json.loads(r.getMessage()) for r in records]
    assert [e["ok"] for e in entries] == [True, False, False]
    assert (entries[0]["input_tokens"], entries[0]["output_tokens"]) == (3, 4)
    assert (entries[1]["error_type"], entries[1]["status_code"]) == ("_Refused", 429)
    assert all("SECRET" not in str(vars(r)) for r in records)

    def broken(record):
        raise RuntimeError("logging is down")

    handler.emit = broken
    assert helper["logged_call"](lambda **k: Answer, model="m") is Answer
