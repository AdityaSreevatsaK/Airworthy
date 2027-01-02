"""Which files are scanned, what is said about the others, and rules 6, 7, 9 and 10. All values are invented."""

import os

import pytest

from airworthy.report_html import render as render_html
from airworthy.report_text import render as render_text
from airworthy.scanner import scan

APP = '''import logging
import openai
from openai import OpenAI

logger = logging.getLogger(__name__)
client = OpenAI(timeout=20)


def answer(question, emails=None):
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini", max_tokens=300, messages=[{"role": "user", "content": question}],
        )
    except openai.APIError as error:
        logger.error("failed: %s", type(error).__name__)
        return "Sorry"
    logger.info("tokens=%s", response.usage.total_tokens)
    return response.choices[0].message.content
'''
GAPS = APP.replace("timeout=20", "")
TEST = "from app import answer\n\n\ndef test_hours():\n    assert '9' in answer('When do you open?')\n"
KEY = 'K = "sk-FAKEa1b2C3d4E5f6G7h8I9j0"\n'
LOG = '    logger.info("tokens=%s", response.usage.total_tokens)\n'


@pytest.fixture
def scanned(tmp_path):
    def run(files, target=".", base=True):
        root = tmp_path / "shop"
        for name, code in ({"app.py": APP, "tests/test_answers.py": TEST} | files if base else files).items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code, encoding="utf-8")
        return scan(root / target)

    return run


def found(result, rule_id):
    return [f for f in result.findings if f.rule_id == rule_id]


def flat(text):
    return " ".join(text.split())


@pytest.mark.parametrize("name", [
    "app/evaluation/grader.py", "app/evals/judge.py", "candidate_eval.py", "test_drive_booking.py", "lab_test.py",
])
def test_app_code_named_like_a_test_is_checked(scanned, name):
    assert [f.file for f in found(scanned({name: GAPS}), 1)] == [name]


def test_tests_are_counted_and_named_if_they_make_ai_calls(scanned):
    result = scanned({"evals/judge.py": GAPS + "assert answer('q')\n", "tests/helpers.py": "x = 1\n"})
    assert result.ai_calls == 1 and found(result, 1) == []
    text = flat(render_text(result))
    assert "4 Python files (3 treated as tests and checked only for secrets)" in text
    assert "the AI calls in them were not checked: evals/judge.py." in text


def test_a_file_given_by_name_is_never_a_test(scanned):
    result = scanned({"latency_test.py": GAPS + "assert True\n"}, target="latency_test.py")
    assert result.ai_calls == 1 and found(result, 1)
    assert found(result, 10)[0].possible


def test_a_folder_that_cannot_be_opened_limits_the_grade(scanned, monkeypatch):
    list_folder = os.scandir

    def denied(path="."):
        if str(path).endswith("vault"):
            raise PermissionError(13, "Access is denied", str(path))
        return list_folder(path)

    monkeypatch.setattr(os, "scandir", denied)
    result = scanned({"vault/keys.py": KEY})
    assert result.grade.letter == "C" and "Not a full result" in result.grade.verdict
    assert "Not read: vault: folder could not be opened (PermissionError)" in render_text(result)
    assert "2 Python files" in render_text(result) and 'class="chip pass"' not in render_html(result).split('<ul class="card checks">')[1]


@pytest.mark.parametrize("coding", ["Encoding: base64", "coding: rot13", "output encoding=hex", "coding: undefined"])
def test_an_odd_encoding_comment_does_not_end_the_scan(scanned, coding):
    assert [s.rel for s in scanned({"odd.py": f"# {coding}\nx = 1\n"}).unread] == ["odd.py"]


def test_links_are_listed_and_not_followed(scanned, monkeypatch, tmp_path):
    # Simulated, because links need special rights on Windows. A junction looks like an ordinary
    # folder there, and only the path it leads to gives it away.
    real_path, is_link = os.path.realpath, os.path.islink
    monkeypatch.setattr(os.path, "realpath", lambda p, **k: str(tmp_path) if str(p).endswith("outside") else real_path(p, **k))
    monkeypatch.setattr(os.path, "islink", lambda p: str(p).endswith("linked.py") or is_link(p))
    result = scanned({"outside/private.py": KEY, "linked.py": KEY})
    assert result.links == ["outside", "linked.py"] and result.grade.letter == "A"
    assert "Links to other files or folders are not followed: outside, linked.py." in flat(render_text(result))


def test_files_that_could_not_be_followed_rule_out_an_a(scanned):
    code = "from langchain_openai import ChatOpenAI\nimport registry\nllm = registry.build(ChatOpenAI)\n"
    result = scanned({"b.py": code + "def go(q):\n    return llm.invoke(q)\n"})
    assert result.grade.letter == "B" and "not a clean result" in result.grade.verdict
    assert "b.py" in render_text(result)


def test_an_unreadable_app_is_not_said_to_have_no_ai_calls(scanned):
    result = scanned({"app.py": "print 'x'\n"}, base=False)
    text = flat(render_text(result))
    assert "The code could not be read" in text and "No supported AI calls" not in text and "higher than C" not in text


RUN, GET = APP.replace("def answer(", "def run("), APP.replace("def answer(", "def get(")
ANSWER_TEST = "from app import answer\ndef test_a():\n    assert {}\n"


@pytest.mark.parametrize("outcome, files", [
    ("tested", {"evaluate.py": "from ragas import evaluate\nfrom app import answer\nevaluate([answer('hi')])\n"}),
    ("tested", {"scripts/evaluate_rag.py": "from deepeval import assert_test\nfrom app import answer\n"}),
    ("tested", {"check.py": "from langsmith import Client\nClient().evaluate(answer, data='faq')\n"}),
    ("tested", {"tests/test_q.py": ANSWER_TEST.format("'fake' in answer('Is this fake news?')")}),
    ("tested", {"tests/test_q.py": "from shop.app import answer\ndef test_a():\n    r = answer('q')\n    assert '9' in r\n"}),
    ("tested", {"tests/test_q.py": "def test_a(bot):\n    assert '9' in bot.answer('q')\n"}),
    ("possible", {"tests/test_q.py": ANSWER_TEST.format("isinstance(answer('q'), str)")}),
    ("possible", {"tests/test_q.py": ANSWER_TEST.format("answer('q') is not None and answer('q') != ''")}),
    ("possible", {"tests/test_q.py": ANSWER_TEST.format("'9' in answer('q')"),
                  "tests/conftest.py": "import app\ndef fix(monkeypatch):\n    monkeypatch.setattr(app, 'client', None)\n"}),
    ("possible", {"tests/test_q.py": "import responses\n" + ANSWER_TEST.format("'9' in answer('q')")}),
    ("possible", {"app.py": RUN, "tests/test_q.py": "import subprocess\ndef test_a():\n    assert subprocess.run(['x']).returncode == 3\n"}),
    ("possible", {"app.py": GET, "tests/test_q.py": "def test_a(client):\n    assert client.get('/health').status_code == 200\n"}),
    ("possible", {"evals/run.py": "from app import answer\nprint('9' in answer('open?'))\n"}),
    ("possible", {"tests/test_q.py": "print 'x'\n"}),
    ("confirmed", {"notes.py": "x = 1\n"}),
])
def test_answer_tests(scanned, outcome, files):
    result = found(scanned({"app.py": APP} | files, base=False), 10)
    assert ["confirmed", "possible"][result[0].possible] == outcome if result else outcome == "tested"


def test_missing_tests_are_only_possible_in_part_of_a_project(scanned):
    files = {"src/shop/app.py": APP, "tests/test_x.py": "def test_x():\n    assert 1\n"}
    assert [f.possible for f in found(scanned(files, "src/shop", base=False), 10)] == [True]


@pytest.mark.parametrize("line, expected", [
    ("logger.info('reply: %s', response.choices[0].message.content)", "Prompt or answer text"),
    ("logger.debug(response)", "Prompt or answer text"),
    ("logger.info(f'question={question}')", "Prompt or answer text"),
    ("text = response.choices[0].message.content.strip()\n    logger.info(text[:80])", "Prompt or answer text"),
    ("logger.info('sending %s', emails)", "Personal data"),
    ("logger.info('%s', conversation['id'])", None),
    ("logger.info('%s %s', prompt_length(prompt), response.id)", None),
    ("logger.info('%s', 'long' if len(question) > 99 else 'short')", None),
    ("kind = classify(question)\n    logger.info(kind)", None),
])
def test_what_logs_reveal(scanned, line, expected):
    messages = [f.message for f in found(scanned({"app.py": APP.replace(LOG, f"{LOG}    {line}\n")}), 9)]
    assert (messages[0].startswith(expected) if expected else not messages), messages


def test_plural_names_of_personal_data_are_seen(scanned):
    code = APP.replace('"content": question', '"content": f"Summarise {emails}"')
    assert "(email)" in found(scanned({"app.py": code}), 9)[0].message


TEXT = "You are a careful assistant for a bookshop. Answer briefly."


@pytest.mark.parametrize("line, count", [
    (f'PROMPT: str = "{TEXT}"', 2), (f'PROMPTS = {{"help": "{TEXT}"}}', 2),
    ('SYSTEM_PROMPT_PATH = "config/prompts/customer_support_system.yaml"', 0),
])
def test_prompts_are_told_from_paths(scanned, line, count):
    result = scanned({f"prompt_shop/{name}.py": f"{APP}{line}\n" for name in "ab"})
    assert len(found(result, 6)) == count


def test_a_model_name_is_not_a_plain_word_and_never_shows_a_key(scanned):
    code = APP.replace("gpt-4o-mini", "default")
    assert found(scanned({"app.py": code, "ui.py": 'THEME = "default"\n'}), 7) == []
    code = APP.replace("gpt-4o-mini", "https://ai.example/v1?api_key=Zx81qLm42pRtV7sK93nB")
    result = scanned({"app.py": code, "b.py": code})
    assert "written in 2 files" in found(result, 7)[0].message
    assert "Zx81" not in render_text(result) + render_html(result)
