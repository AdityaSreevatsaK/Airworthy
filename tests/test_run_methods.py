"""The less common ways of running a LangChain model are judged like `stream` and `batch`."""

import pytest

from airworthy.scanner import scan

IMPORTS = "import logging\nfrom langchain_openai import ChatOpenAI\nlog = logging.getLogger()\n"
METHODS = [
    ("batch_as_completed", ""), ("abatch_as_completed", "async "), ("stream_events", ""), ("astream_log", "async "),
]


@pytest.fixture
def check(tmp_path):
    def run(code):
        (tmp_path / "app.py").write_text(IMPORTS + code, encoding="utf-8")
        return scan(tmp_path)

    return run


@pytest.mark.parametrize("method, prefix", METHODS)
def test_an_unguarded_call_is_checked(check, method, prefix):
    result = check(
        f"llm = ChatOpenAI()\n{prefix}def ask(q):\n    {prefix}for part in llm.{method}(q):\n        print(part)\n"
    )
    assert result.ai_calls == 1 and result.unchecked == []
    assert {1, 2, 3, 4} <= {f.rule_id for f in result.findings}


@pytest.mark.parametrize("method, prefix", METHODS)
def test_a_guarded_call_gives_no_false_finding(check, method, prefix):
    result = check(f'''
llm = ChatOpenAI(timeout=5, max_tokens=5)
{prefix}def ask(q):
    try:
        {prefix}for part in llm.{method}(q):
            print(part)
        log.info("answered")
    except Exception:
        log.exception("failed")
''')
    assert result.ai_calls == 1 and result.unchecked == []
    assert not {1, 2, 3, 4} & {f.rule_id for f in result.findings}


@pytest.mark.parametrize("method", [name for name, _ in METHODS])
def test_the_same_method_of_an_unrelated_object_is_not_listed(check, method):
    result = check(f"class Bus:\n    def {method}(self, q): return []\nbus = Bus()\nbus.{method}(1)\n")
    assert result.ai_calls == 0 and result.unchecked == []
