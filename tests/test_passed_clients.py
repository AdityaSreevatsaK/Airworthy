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


SET, UNSET = ("def configure(client):\n    client.timeout = %s\n" % value for value in (45, None))
MADE, MADE_LIMITED = "client = OpenAI()\n", "client = OpenAI(timeout=5)\n"
EACH = "def configure(clients):\n    for c in clients: c.timeout = 45\n"
ANY_KEY = "def configure(**options): options['c'].timeout = 45\n"
HOLDER = "class S:\n    def go(self): self.client.timeout = 45\n"
LAMBDA = "configure = lambda c: setattr(c, 'timeout', 45)\n"
CLAUDE = "from langchain_anthropic import ChatAnthropic\n"
UNSET_CLAUDE = "def configure(m):\n    m.default_request_timeout = None\nllm = ChatAnthropic(model='c', timeout=5)\n"


@pytest.mark.parametrize("code, line, possible, editable", [
    (SET + MADE + "configure(client)\n" + CALL, 4, True, False),
    (SET + MADE + CALL + "configure(client=client)\n", 4, True, False),
    ("@log\n" + SET + MADE + "configure(client)\n" + CALL, 5, True, False),
    (SET + MADE + "Thread(target=configure, args=(client,)).start()\n" + CALL, 4, True, False),
    (SET.replace("    ", "    client = client or OpenAI(timeout=3)\n    ") + MADE + "configure(client)\n" + CALL, 5, True, False),
    (SET + MADE + "client.timeout = None\nconfigure(client)\n" + CALL, 5, True, False),
    # The limit is taken away.
    (UNSET + MADE_LIMITED + "configure(client)\n" + CALL, 3, True, False),
    (UNSET + MADE + "client.timeout = 5\nconfigure(client)\n" + CALL, 3, True, False),
    (CLAUDE + UNSET_CLAUDE + "configure(llm)\nllm.invoke('x')\n", 4, True, False),
    # It reaches the function in a collection, in an attribute set from outside its class, or through a lambda.
    (EACH + MADE + "configure([client])\n" + CALL, 4, True, False),
    (ANY_KEY + MADE + "def run(*a, **k): configure(*a, **k)\nrun(c=client)\n" + CALL, 3, True, False),
    (EACH + MADE + "clients = []\nclients.append(client)\nThread(target=configure, args=(clients,)).start()\n" + CALL, 4, True, False),
    (EACH + MADE + "def add(a, c): a.append(c)\nclients = []\nadd(clients, client)\nconfigure(clients)\n" + CALL, 4, True, False),
    (HOLDER + MADE + "s = S()\ns.client = client\ns.go()\n" + CALL, 4, True, False),
    (LAMBDA + MADE + "configure(client)\n" + CALL, 3, True, False),
    (LAMBDA + MADE + "HOOKS = {'a': configure}\nfor hook in HOOKS.values(): hook(client)\n" + CALL, 3, True, False),
    (EACH.replace("45", "None") + MADE_LIMITED + "configure([client])\n" + CALL, 3, True, False),
    ("def a(c): b([c])\ndef b(cs):\n    for c in cs: a(c); c.timeout = 45\n" + MADE + "a(client)\n" + CALL, 5, True, False),
    # Another item, object or argument is changed.
    (ANY_KEY + MADE + "configure(a=client, c=other)\n" + CALL, 3, False, True),
    (HOLDER + "class T: pass\n" + MADE + "s = S()\ns.client = other\ns.go()\nt = T()\nt.client = client\n" + CALL, 5, False, True),
    ("configure = lambda a, c: setattr(c, 'timeout', 45)\n" + MADE + "configure(client, other)\n" + CALL, 3, False, True),
    # The client itself is not changed.
    (SET.replace("client.timeout", "print(client); other.timeout") + MADE + "configure(client)\n" + CALL, 4, False, True),
    (SET + MADE + "configure(client.with_options(max_retries=1))\n" + CALL, 4, False, True),
    (UNSET + MADE_LIMITED + "configure(client)\n" + CALL.replace("max_tokens", "timeout=5, max_tokens"), None, None, None),
])
def test_a_function_that_changes_the_timeout_of_a_client_leaves_doubt(tmp_path, code, line, possible, editable):
    (tmp_path / "app.py").write_text("from openai import OpenAI\n" + code, encoding="utf-8")
    found = [(f.line, f.possible, f.edit is not None) for f in scan(tmp_path).findings if f.rule_id == 1]
    assert found == ([(line, possible, editable)] if line else [])


@pytest.mark.parametrize("other, certain", [("client.timeout = 45", False), ("print(client)", True)])
def test_a_function_is_told_from_another_with_the_same_name(tmp_path, other, certain):
    (tmp_path / "setup.py").write_text(f"def configure(client):\n    {other}\n", encoding="utf-8")
    (tmp_path / "unused.py").write_text(SET, encoding="utf-8")
    app = "from openai import OpenAI\nfrom setup import configure\n" + MADE + "configure(client)\n" + CALL
    (tmp_path / "app.py").write_text(app, encoding="utf-8")
    found = [f for f in scan(tmp_path).findings if f.rule_id == 1]
    assert [(f.possible, f.edit is not None) for f in found] == [(not certain, certain)]


def test_code_too_tangled_to_follow_leaves_doubt(tmp_path, monkeypatch):
    monkeypatch.setattr("airworthy.reach._MAX_STATES", 1)
    (tmp_path / "app.py").write_text(SDK + EACH + MADE + "configure([other])\n" + CALL, encoding="utf-8")
    assert {(f.possible, f.edit) for f in scan(tmp_path).findings if f.rule_id == 1} == {(True, None)}


@pytest.mark.parametrize("before, value, line", [("", 45, 4), ("openai.timeout = 5\n", None, 3)])
def test_a_function_that_is_given_the_openai_module_leaves_doubt(tmp_path, before, value, line):
    code = f"import openai\ndef configure(api):\n    api.timeout = {value}\n{before}configure(openai); openai." + CALL.partition(".")[2]
    (tmp_path / "app.py").write_text(code, encoding="utf-8")
    found = [(f.line, f.possible, f.edit) for f in scan(tmp_path).findings if f.rule_id == 1]
    assert found == [(line, True, None)]


@pytest.mark.parametrize("code, expected", [
    ("client = limited\ntry: go()\nfinally: client.timeout = None\n" + CALL, "certain"),
    ("client = limited\nif x:\n    try: go()\n    finally: client.timeout = None\n" + CALL, "unchecked"),
    ("client = plain\nif x:\n    with y: client.timeout = 5\n" + CALL, "unchecked"),
    ("client = plain\nif x: client.timeout = 5\nelse: " + CALL, "unchecked"),
])
def test_a_change_counts_only_if_it_is_sure_to_run_before_the_call(timeouts, code, expected):
    assert timeouts(SDK.replace("plain = OpenAI()\n", "" if "limited\n" in code else "plain = OpenAI()\n") + code) == [expected]
