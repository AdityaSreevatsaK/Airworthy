"""Clients and models passed as parameters: judged where they are made, but only if every caller can be seen."""

import pytest

from airworthy.scanner import scan

CALL = "client.chat.completions.create(model='m', messages=[], max_tokens=5)\n"
ASK = "def ask(client):\n    return " + CALL
SDK = "from openai import OpenAI\nplain = OpenAI()\nlimited = OpenAI(timeout=5)\n"
SERVICE = SDK + f"class S:\n    def __init__(self, client): self.client = client\n    def ask(self): return self.{CALL}"
SESSION = "import streamlit as st\n" + SDK + ASK
DEFAULTS = SESSION + "D = {'c': limited}\n"
FILL = "for k, v in D.items(): st.session_state[k] = v\nask(st.session_state.c)\n"
AGENT = (
    "from langchain.agents import create_agent\nfrom langchain_openai import ChatOpenAI\nplain = ChatOpenAI()\n"
    "limited = ChatOpenAI(timeout=5, max_tokens=5)\ndef make(model): return create_agent(model, tools=[])\n"
)


@pytest.fixture
def timeouts(tmp_path):
    """What rule 1 says: a finding is "certain" or "possible", and what is out of sight is "unchecked"."""
    def run(code):
        (tmp_path / "app.py").write_text(code, encoding="utf-8")
        result = scan(tmp_path)
        found = ["possible" if f.possible else "certain" for f in result.findings if f.rule_id == 1]
        return found + ["unchecked" for u in result.unchecked if u.rule_id == 1]

    return run


@pytest.mark.parametrize("code, expected", [
    (SDK + ASK + "ask(plain)\n", ["certain"]),
    (SDK + ASK + "ask(plain)\nask(limited)\n", ["possible"]),
    (SDK + ASK + "ask(client=plain.with_options(timeout=5))\n", []),
    (SDK + ASK + "def outer(c): return ask(c)\nouter(plain)\n", ["certain"]),
    (SERVICE + "S(plain).ask()\n", ["certain"]),
    (SDK + "class S:\n    def ask(self, client, other): return " + CALL + "S.ask(S(), plain, limited)\n", ["certain"]),
    (SESSION + "st.session_state.c = plain\nask(st.session_state['c'])\n", ["possible"]),
    (DEFAULTS + "D['c'] = plain\n" + FILL, ["possible"]),
    (AGENT + "make(plain).invoke(q)\n", ["certain"]),
])
def test_a_client_passed_in_is_judged_where_it_is_made(timeouts, code, expected):
    assert timeouts(code) == expected


@pytest.mark.parametrize("code", [
    SDK + ASK + "ask(limited)\nask(make())\n",
    SDK + ASK + "ask(limited)\nThread(target=ask, args=(other,)).start()\n",
    SDK + ASK + "def outer(c):\n    if x: c = limited\n    ask(c)\nouter(plain)\n",
    SDK + ASK.replace("    ", "    client.timeout = 5\n    ") + "ask(plain)\n",
    SDK + ASK.replace("    ", "    setattr(client, 'timeout', 5)\n    ") + "ask(plain)\n",
    SDK + "client = plain\ndef ask(client=client):\n    return " + CALL + "ask()\n",
    SERVICE + "class T(S): pass\nS(limited).ask()\n",
    SERVICE + "s = S(limited)\ns.client = make()\ns.ask()\n",
    SESSION + "st.session_state.c = limited\nst.session_state[key] = make()\nask(st.session_state.c)\n",
    SESSION + "st.session_state.c = limited\nfill(st.session_state)\nask(st.session_state.c)\n",
    DEFAULTS + "fill(D)\n" + FILL,
    AGENT + "make(limited)\nmake(other())\n",
])
def test_a_client_that_may_be_out_of_sight_stays_unchecked(timeouts, code):
    assert "unchecked" in timeouts(code)


def test_a_model_passed_to_an_agent_is_not_covered_by_limits_on_other_calls(tmp_path):
    (tmp_path / "app.py").write_text(AGENT + "plain.invoke(q, max_tokens=5)\nmake(plain)\n", encoding="utf-8")
    assert [f.line for f in scan(tmp_path).findings if f.rule_id == 3] == [3]
