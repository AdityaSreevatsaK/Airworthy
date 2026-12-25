"""Secrets must stay out of everything shown, however they are written. All values are invented."""

import io

import pytest

from airworthy.cli import main
from airworthy.report_html import render as render_html
from airworthy.report_text import render
from airworthy.scanner import scan

KEY = "sk-FAKE1a2B3c4D5e6F7g8H9i0JkLmNOTREAL"
START, END = KEY[:14], KEY[14:]
PASSWORD = "Zq7-Fake"
HEX = "".join(f"\\x{ord(c):02x}" for c in KEY)
UNICODE = "".join(f"\\u{ord(c):04x}" for c in KEY)
SPELLINGS = {
    "one escape": f"thing = '\\x73{KEY[1:]}'",
    "all escaped": f"thing = '{UNICODE}'",
    "implicit join": f"thing = ('{START}'\n    '{END}')",
    "continued string": f"thing = '{START}\\\n{END}'",
    "continued line": f"thing = '{START}' \\\n    '{END}'",
    "triple quotes": f"thing = '''\n{START}\\\n{END}\n'''",
    "plus": f"thing = ('{START}' +\n    '{END}')",
    "f-string": f"part = '{END}'\nthing = f'{START}{{part}}'",
    "bytes": f"thing = b'{HEX}'",
    "comment": f"# thing = '{START}'\n#    '{END}' or '{HEX}'",
    "short password": f"password = '{PASSWORD}'",
    "split password": f"password = ('{PASSWORD[:4]}'\n    '{PASSWORD[4:]}')",
    "after labels": f"thing = ('OPENAI_API_KEY=', 'GROQ_API_KEY=', '{PASSWORD}')",
    "address": f"thing = f'postgres://{{user}}:{PASSWORD}@db/x'",
}


def rule_5(folder):
    return [(f.line, f.possible) for f in scan(folder).findings if f.rule_id == 5]


@pytest.fixture
def app(tmp_path):
    def write(code):
        path = tmp_path / "app" / "app.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(code, encoding="utf-8", newline="")
        return path

    return write


@pytest.mark.parametrize("spelling", SPELLINGS.values(), ids=SPELLINGS)
def test_fix_never_shows_a_secret_and_never_changes_it(app, spelling, monkeypatch, capsys):
    path = app(
        f"from openai import OpenAI\n{spelling}\nclient = OpenAI()\n"
        "client.chat.completions.create(model='gpt-4o', messages=[])\n"
    )
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n" * 9))
    assert main(["fix", str(path.parent)]) == 0
    shown = capsys.readouterr().out
    assert shown.count("(proposed)") == 4 and "+client = OpenAI(timeout=60)" in shown
    for text in (KEY, HEX, UNICODE, PASSWORD):
        assert not [text[i:i + 8] for i in range(len(text) - 7) if text[i:i + 8] in shown]
    changed = path.read_text("utf-8")
    assert spelling in changed and "timeout=60" in changed and "logged_call(" in changed


def test_a_change_inside_hidden_text_is_refused(app, monkeypatch, capsys):
    code = (
        "from openai import OpenAI\nclient = OpenAI(timeout=5)\n"
        f"print(f'{KEY} {{client.chat.completions.create(model=m, messages=[])}}')\n"
    )
    path = app(code)
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n" * 9))
    assert main(["fix", str(path.parent), "--only", "tokens"]) == 1
    assert "inside hidden text" in capsys.readouterr().out and path.read_text("utf-8") == code


def test_words_labels_and_skipped_folders_in_the_report(app):
    path = app("from openai import OpenAI\nclient = OpenAI(api_key='openai')\nclient.responses.create(model='m')\n")
    (path.parent / "build").mkdir()
    report = render(scan(path.parent))
    assert "(openai.APIError" in report and "Folders skipped: build." in report
    app("class Grant:\n    PASSWORD = 'password'\n    ACCESS_TOKEN = 'access_token'\nAPI_KEY = 'X-API-Key'\n")
    assert rule_5(path.parent) == []


@pytest.mark.parametrize("code, expected", [
    ("# sk-your-openai-api-key-goes-here-123", []),
    ("load(github_pat_from_environment_variable_2)", []),
    ("max_tokens = cache_key = primary_key = 'abcd1234efgh5678'", []),
    ("DB = f'postgres://{user}:{password}@{host}'", []),
    ("# sk-your-FAKE-key-000000000000", [(1, False)]),
    (f"K = '{START}' + '{END}'", [(1, False)]),
    (f"K = ['OPENAI_API_KEY=', '{KEY}']", [(1, False)]),
    (f"K = 'OPENAI_API_KEY={KEY}'", [(1, False)]),
    ("DB = 'postgres://admin:hunter2pw@db.example.org/x'", [(1, True)]),
    ("OPENAI_KEY = 'abcd1234efgh5678'", [(1, True)]),
    ("openai_token = 'abcd1234efgh5678'", [(1, True)]),
])
def test_which_values_are_reported(app, code, expected):
    assert rule_5(app(code + "\n").parent) == expected


SHORT_KEY = "Zx81qLm42pRt"


@pytest.mark.parametrize("name, shown", [
    *((name, True) for name in (
        "gpt-4o-mini", "llama-3.3-70b-versatile", "openai/gpt-oss-120b", "meta-llama/Llama-3.1-8B-Instruct",
        "ft:gpt-4o-mini:org::abc123", "gpt-4o-2024-08-06", "gpt4o-prod-2024", "chat-prod-eastus2",
    )),
    *((name, False) for name in (
        SHORT_KEY, f"password:{SHORT_KEY}", f"password: {SHORT_KEY}", f"custom/{SHORT_KEY}", "sk-abc123DEF456",
        "ada@example.orgsk-abc123DEF456",
    )),
])
def test_a_repeated_model_name_is_shown_only_if_it_reads_like_one(app, name, shown):
    code = f"import os\nfrom openai import OpenAI\nOpenAI().responses.create(model=os.getenv('MODEL', '{name}'))\n"
    path = app(code)
    (path.parent / "other.py").write_text(code, encoding="utf-8")
    result = scan(path.parent)
    assert [f.line for f in result.findings if f.rule_id == 7] == [3]
    for report in (render(result), render_html(result)):
        assert (name in report) == shown and ("abc123DEF456" in report or SHORT_KEY in report) is False


def test_phone_numbers_and_passwords_in_file_names_are_hidden(app):
    path = app("password = 'Zx81 qLm42pRt'\n")
    folder = path.parent / "call +44 20 7946 0958"
    folder.mkdir()
    (folder / "Zx81 qLm42pRt.py").write_text("print 'x'\n", encoding="utf-8")
    result = scan(path.parent)
    for report in (render(result), render_html(result)):
        assert "line 1" in report and "7946" not in report and "qLm42pRt" not in report
