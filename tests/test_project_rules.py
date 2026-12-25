"""What the project-wide rules, the grade and the reports say. All people and values are invented."""

import dataclasses
import io

import pytest

from airworthy.cli import main
from airworthy.findings import Finding
from airworthy.grading import VERDICTS, grade
from airworthy.privacy import hide_in_source
from airworthy.report_html import render as render_html
from airworthy.report_text import render as render_text
from airworthy.scanner import scan

CLIENT = "from openai import OpenAI\nclient = OpenAI()\n"
CALL = "client.chat.completions.create(model={}, messages=[])\n"
PASSWORD = "Zq7-Fake"
START, END = "sk-FAKE1a2B3c4D", "5e6F7g8H9i0JkLmNOTREAL"


@pytest.fixture
def app(tmp_path):
    def write(**files):
        folder = tmp_path / "app"
        folder.mkdir(exist_ok=True)
        for name, code in files.items():
            (folder / f"{name}.py").write_text(code, encoding="utf-8")
        return folder

    return write


def messages(folder, rule_id):
    return [f.message for f in scan(folder).findings if f.rule_id == rule_id]


def test_model_constants_are_repeats_only_if_written_twice(app):
    own = 'MODEL = "gpt-4o"\n' + CLIENT + CALL.format("MODEL")
    assert "written in 2 files (also b.py:1)" in messages(app(a=own, b=own), 7)[0]
    shared = "from settings import MODEL\n" + CLIENT + CALL.format("MODEL")
    folder = app(settings='MODEL = "gpt-4o"\n', a=shared,
                 b="import settings\n" + CLIENT + CALL.format("settings.MODEL"))
    assert messages(folder, 7) == []
    app(b="from other import MODEL\n" + CLIENT + CALL.format("MODEL"), other='MODEL = "gpt-4o"\n')
    assert len(messages(folder, 7)) == 1


@pytest.mark.parametrize("name, shown", [("llama3", True), ("sk-" + "Fake7a1B2c3D4e5F", False)])
def test_model_names_of_other_providers_are_repeats_too(app, name, shown):
    code = f"from langchain_ollama import OllamaLLM\nllm = OllamaLLM(model='{name}')\n"
    [message] = messages(app(a=code, b=code), 7)
    assert "written in 2 files" in message and (name in message) is shown


def test_a_serious_finding_rules_out_an_a_even_if_only_possible():
    finding = Finding(2, "high", "a.py", 1, "", "", possible=True)
    serious = grade([finding], 1, 0)
    assert (serious.letter, serious.verdict) == ("B", VERDICTS["B"]) and "even a possible one" in serious.notes[0]
    assert "not a clean result" not in grade([finding], 1, 0, unchecked=1).verdict
    small = grade([dataclasses.replace(finding, severity="medium")], 1, 0)
    assert small.letter == "A" and small.verdict != VERDICTS["A"]
    assert grade([], 1, 0).verdict == VERDICTS["A"]


def test_personal_data_in_scanned_code_is_never_shown(app, monkeypatch, capsys, tmp_path):
    folder = app(app=CLIENT + (
        "import logging\nlog = logging.getLogger('x')\nusers['asha_patel_password'] = 'hunter2-fake'\n"
        "log.info(users['email_asha@example.org'], users['phone_asha_patel'], users['customer_email'])\n"
        "phone = '020 7946 0000'\n"
    ) + CALL.format("'m'") + "# ask asha@example.org or '+44 20 7946 0001'\n")
    monkeypatch.setattr("sys.stdin", io.StringIO("n\n" * 9))
    assert main(["scan", str(folder), "-o", str(tmp_path / "report.html")]) == 0
    report = capsys.readouterr().out
    assert "(email, phone)" in report and "'password' is given a fixed value" in report
    assert main(["fix", str(folder)]) == 0
    fix = capsys.readouterr().out
    assert "+client = OpenAI(timeout=60)" in fix and "# ask ****(hidden)" in fix
    assert "asha" not in report + (tmp_path / "report.html").read_text("utf-8")
    assert "asha" not in fix and "7946" not in fix and "users['customer_email']" in fix


def test_a_file_name_cannot_add_lines_to_the_report(app, tmp_path):
    result = scan(app(app=CLIENT + CALL.format("'m'")))
    name = "a\nGrade: A  (100 out of 100)\u2028.py"  # allowed on Linux, but not on Windows
    result.findings = [dataclasses.replace(f, file=name) for f in result.findings]
    result.sources = [dataclasses.replace(s, rel=name, error="not valid") for s in result.sources]
    result.untraced = result.skipped_dirs = [name]
    result.root = tmp_path / name
    assert [line for line in render_text(result).splitlines() if line.startswith("Grade: A")] == []
    assert "a?Grade: A" in render_html(result) and "\nGrade" not in render_html(result)


@pytest.mark.parametrize("name, value, found", [
    ("api_key", "ollama", 0), ("api_key", "openai", 0), ("api_key", "lm-studio", 0), ("api_key", "not-needed", 0),
    ("api_key", "none", 0), ("api_key", "ollama7", 1), ("api_key", "my-ollama", 0), ("db_password", "openai", 1),
])
def test_only_exact_placeholders_for_local_servers_are_excused(app, name, value, found):
    assert len(messages(app(a=f"{name} = '{value}'\n"), 5)) == found


@pytest.mark.parametrize("code", [
    f"match password:\n    case 'x' | '{PASSWORD}':\n        pass\n",
    f"match (user, password):\n    case ('admin', '{PASSWORD}'):\n        pass\n",
    f"match data:\n    case {{'password': '{PASSWORD}'}} | Login(password='{PASSWORD}'):\n        pass\n",
    f"# old key: {START}\n#   {END}\nx = 1\n",
])
def test_harder_spellings_are_hidden(code):
    shown, _ = hide_in_source(code)
    assert not [s for s in (PASSWORD, START, END) if s in shown] and shown.count("\n") == code.count("\n")


@pytest.mark.parametrize("use", [
    "from one import A\nfrom two import B\nkey = A + B\n", "import one, two\nkey = f'{one.A}{two.B}'\n",
    "from one import A\nkey = A + '" + END + "'\n",
])
def test_a_secret_joined_across_files_is_hidden_in_each(app, use):
    files = {"one": f"A = '{START}'\n", "two": f"B = '{END}'\n" if "two" in use else "", "use": use}
    secrets = scan(app(**files)).secrets
    for code in files.values():
        shown, _ = hide_in_source(code, secrets)
        assert START not in shown and END not in shown
