"""Agents given a model by name: their timeout and answer length limit are checked, or listed as not checked."""

import pytest

from airworthy.scanner import scan

AGENT = "from langchain.agents import create_agent\n"


@pytest.fixture
def check(tmp_path):
    def run(code):
        (tmp_path / "app.py").write_text(AGENT + code, encoding="utf-8")
        (tmp_path / "config.py").write_text("CLAUDE = 'claude-sonnet-4-5'\nGPT = 'gpt-4o'\n", encoding="utf-8")
        result = scan(tmp_path)
        return [(u.rule_id, u.line, u.reason) for u in result.unchecked], {f.rule_id for f in result.findings}

    return run


@pytest.mark.parametrize("code", [
    "create_agent('claude-sonnet-4-5', tools=[]).invoke(q)",
    "create_agent(model='gemini-2.5-pro').invoke(q)",
    "create_agent('anthropic:claude-sonnet-4-5').invoke(q)",
    "create_agent('our-own-model').invoke(q)",
    "MODEL = 'anthropic:claude-sonnet-4-5'; create_agent(MODEL).invoke(q)",
    "from config import CLAUDE; create_agent(CLAUDE).invoke(q)",
])
def test_an_agent_with_another_providers_model_is_listed_once_for_each_rule(check, code):
    unchecked, found = check(code)
    assert [(rule, line) for rule, line, _ in sorted(unchecked)] == [(1, 2), (3, 2)]
    assert all("could not be matched to OpenAI or Groq" in reason for *_, reason in unchecked)
    assert not found & {1, 3}


@pytest.mark.parametrize("name", ["gpt-4o", "openai:gpt-4o", "groq:llama-3.3-70b-versatile"])
def test_an_agent_with_a_supported_model_is_checked_and_not_listed(check, name):
    unchecked, found = check(f"create_agent('{name}').invoke(q)")
    assert unchecked == [] and {1, 3} <= found


def test_a_supported_name_in_a_constant_is_not_called_another_providers(check):
    unchecked, _ = check("from config import GPT; create_agent(GPT).invoke(q)")
    assert [rule for rule, *_ in sorted(unchecked)] == [1, 3]
    assert all("could not be traced" in reason for *_, reason in unchecked)
