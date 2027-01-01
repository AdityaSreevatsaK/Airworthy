"""The Anthropic SDK and ChatAnthropic: what is found, what is only listed, and that fixed apps still run."""

import io
import json
import os
import runpy
import subprocess
import sys
from types import SimpleNamespace

import anthropic
import pytest
from langchain_anthropic import ChatAnthropic

from airworthy.cli import main
from airworthy.fixer import helper_text
from airworthy.scanner import scan

CLIENT = "import anthropic\nclient = anthropic.Anthropic()\n"
CHAT = "from langchain_anthropic import ChatAnthropic\nllm = ChatAnthropic(model='claude-x')\n"
ASK = "client.messages.create(model='claude-x', max_tokens=9, messages=[{'role': 'user', 'content': q}])"
CHAT_CALL = "client.responses.create(model='gpt-4o', input=q)\n"
GUARDED = '''
import logging
def ask(q):
    try:
        answer = CALL
        logging.info("done")
        return answer
    except anthropic.APIError:
        logging.exception("failed")
        return None
'''
ANSWER_TEST = "from app import ask\ndef test_answer(): assert 'Paris' in ask('capital of France?')\n"


@pytest.fixture
def check(tmp_path):
    def run(code, **others):
        for name, text in {"app": code, **others}.items():
            (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
        return scan(tmp_path)

    return run


def found(result):
    return {(f.rule_id, f.severity, f.possible) for f in result.findings if f.rule_id != 10}


@pytest.mark.parametrize("make, call, severity", [
    (CLIENT, ASK, "medium"),
    (CLIENT, ASK.replace("client.", "client.beta."), "medium"),
    ("import anthropic\n" + CHAT, "llm.invoke(q)", "high"),
    ("import anthropic\nfrom langchain.chat_models import init_chat_model\nllm = init_chat_model('claude-x')\n",
     "llm.invoke(q)", "high"),
])
def test_an_unguarded_app_has_the_gaps_and_a_guarded_one_gets_an_a(check, make, call, severity):
    bare = check(f"{make}q = 'x'\nprint({call})\n")
    assert bare.unchecked == [] and found(bare) == {(1, severity, False), (2, "high", False), (4, "medium", False)}
    make = make.replace("Anthropic()", "Anthropic(timeout=20)").replace("'claude-x')", "'claude-x', timeout=20)")
    good = check(make + GUARDED.replace("CALL", call), test_app=ANSWER_TEST)
    assert good.findings == [] and good.unchecked == [] and good.grade.letter == "A"


def test_the_defaults_that_the_severities_rest_on(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not used")
    for client in (anthropic.Anthropic(), anthropic.AsyncAnthropic()):
        assert (client.timeout.read, client.max_retries) == (600, 2)
    model = ChatAnthropic(model="claude-x")
    for client in (model._client, model._async_client):
        assert (client.timeout, client.max_retries) == (None, 2)
    model.default_request_timeout = 45
    assert model._client.timeout is None  # too late: the client is made once
    model = ChatAnthropic(model="claude-x")
    model.default_request_timeout = 45
    assert (model._client.timeout, model._async_client.timeout) == (45, 45)
    assert model.max_tokens > 0 and ChatAnthropic(model="claude-x", max_tokens=None).max_tokens > 0


@pytest.mark.parametrize("options, rules, unchecked", [
    ("default_request_timeout=20", set(), set()),
    ("default_request_timeout=None", {1}, set()),
    ("timeout=20, client=anthropic.Anthropic()", {1}, {1}),  # the client's own timeout applies, not this one
    ("http_client=anthropic.DefaultHttpxClient(timeout=20)", set(), set()),
])
def test_chat_anthropic_takes_its_timeout_from_more_than_one_place(check, options, rules, unchecked):
    make = "import anthropic\n" + CHAT.replace("'claude-x'", "'claude-x', " + options)
    result = check(make + GUARDED.replace("CALL", "llm.invoke(q)"), test_app=ANSWER_TEST)
    assert ({f.rule_id for f in result.findings}, {u.rule_id for u in result.unchecked}) == (rules, unchecked)


LATER = "llm.default_request_timeout = {}\n"
INVOKE = "llm.invoke('x')\n"
LIMITED = CHAT.replace("'claude-x'", "'claude-x', timeout=45")
ASK_LATER = "def ask(q): return llm.invoke(q)\n"


@pytest.mark.parametrize("code, line, listed", [
    (CHAT + LATER.format(45) + INVOKE, None, 0),
    (LIMITED + LATER.format(None) + INVOKE, 3, 0),
    (LIMITED + "setattr(llm, 'default_request_timeout', None)\n" + INVOKE, 3, 0),
    (LIMITED + LATER.format(None) + "from langchain.agents import create_agent\ncreate_agent(llm, []).invoke(q)\n", 3, 0),
    (LIMITED + LATER.format(None) + "def ask(m: ChatAnthropic): return m.invoke('x')\nask(llm)\n", 3, 0),
    (CHAT + INVOKE + LATER.format(45) + INVOKE, 2, 0),
    # The model keeps the timeout it had when it was first used.
    (LIMITED + INVOKE + LATER.format(None) + INVOKE, None, 0),
    (CHAT + INVOKE + LATER.format(None) + INVOKE, 2, 0),
    (LIMITED + "if q: " + INVOKE + LATER.format(None) + INVOKE, None, 1),
    (LIMITED + ASK_LATER + "ask(1)\n" + LATER.format(None) + "ask(2)\n", None, 1),
])
def test_chat_anthropic_reads_a_later_timeout_when_it_is_first_used(check, code, line, listed):
    result = check(code)
    found = [f for f in result.findings if f.rule_id == 1]
    assert ([f.line for f in found], sum(u.rule_id == 1 for u in result.unchecked)) == ([line] if line else [], listed)
    assert all((f.edit is None) == (line == 3) and not f.possible for f in found)  # no edit that is undone later


@pytest.mark.parametrize("later", [
    "def change(m): m.default_request_timeout = 45\nchange(llm)\n" + INVOKE,  # through a parameter
    # An agent that is not seen to run.
    LATER.format(None) + "from langchain.agents import create_agent\n"
    "def make(m: ChatAnthropic): return create_agent(m, [])\nmake(llm)\n" + INVOKE,
])
def test_no_edit_is_offered_where_a_change_to_chat_anthropic_may_replace_it(check, later):
    made = [f for f in check(CHAT + later).findings if f.rule_id == 1 and f.line == 2]
    assert [(f.edit, f.possible) for f in made] == [(None, True)]


def test_a_limit_taken_away_is_listed_even_if_no_call_is_in_sight(check):
    result = check(LIMITED + LATER.format(None) + "run(llm)\n")
    assert [(f.line, f.possible, f.edit) for f in result.findings if f.rule_id == 1] == [(3, True, None)]


def test_a_file_imported_before_a_change_may_use_the_model_first(check):
    result = check(CHAT + "import other\n" + LATER.format(45) + INVOKE, other="from app import llm\n" + INVOKE)
    assert any(u.rule_id == 1 for u in result.unchecked)


def test_a_later_timeout_has_no_effect_on_chat_openai(check):
    make = "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(max_tokens=5)\nllm.request_timeout = 45\n"
    assert [f.line for f in check(make + LATER.format(45) + INVOKE).findings if f.rule_id == 1] == [2]


@pytest.mark.parametrize("code, reason", [
    (CLIENT + "client.completions.create(**options)", "not covered"),
    (CLIENT + "client.beta.messages.thread(**options)", "not covered"),
    (CLIENT + "client.beta.sessions.events.send('s', events=e)", "not covered"),
    (CLIENT + "client.beta.deployments.run('d')", "not covered"),
    ("import anthropic\nanthropic.AnthropicBedrock().messages.create(**options)", "AnthropicBedrock is not a supported"),
    ("import anthropic\ndef f(c): return c.messages.create(**options)", "could not be traced"),
    ("import anthropic\nfrom shop import ask\nask(anthropic)", "no AI call in it could be followed"),
    ("from anthropic import APIError\nfrom anthropic import Anthropic", "no AI call in it could be followed"),
])
def test_what_cannot_be_followed_is_listed(check, code, reason):
    assert any(reason in u.reason for u in check(code).unchecked)


HINTED = "from anthropic import Anthropic\nfrom vendor_ai import run\nfrom helper import keep, forward, ask\n"
HELPER = """
import vendor_ai
def keep(client): return client
def forward(c): return vendor_ai.run(c)
def ask(client, q):
    return client.messages.create(model='claude-x', max_tokens=9, messages=[{'role': 'user', 'content': q}])
"""


@pytest.mark.parametrize("code, listed", [
    ("def go(client: Anthropic, q): return run(client, q)", True),
    ("def go(client: 'Anthropic | None'): run(target=client)", True),
    ("def go(client: Anthropic): other = client.with_options(timeout=3); run(other)", True),
    ("def go(client: Anthropic): run(client.messages)", True),
    ("def go(client: Anthropic): client.post('/v1/messages', body={})", True),
    ("def go(client: Anthropic): forward(client)", True),
    ("def go(client: Anthropic): run(keep(client))", True),
    ("class A:\n    def __init__(self, c: Anthropic): self.c = c\n    def go(self): run(self.c)", True),
    ("class A:\n    client: Anthropic\n    def go(self): run(self.client)", True),
    ("class A:\n    def start(self, c): pass\ndef go(client: Anthropic, x): x.start(client)", True),
    ("class A:\n    def start(self, c): pass\ndef go(client: Anthropic): A().start(client)", False),
    ("def go(client: Anthropic, q): return ask(client, q)", False),
    ("def go(client: Anthropic): return keep(client)", False),
    ("class A:\n    def __init__(self, c: Anthropic): self.c = c", False),
    ("def go(client: Anthropic, cache):\n    cache['a'] = client", False),
    ("def go(client: Anthropic) -> Anthropic:\n    assert client is not None\n    client.close()\n    return client", False),
])
def test_a_client_named_as_a_type_is_listed_only_if_it_goes_out_of_sight(check, code, listed):
    result = check(HINTED + code, helper=HELPER)
    assert any(u.file == "app.py" for u in result.unchecked) == listed


@pytest.mark.parametrize("code", [
    "import anthropic, openai\nfrom twilio.rest import Client\nsms = Client()\nsms.messages.create(**options)\nanthropic.APIError",
    "import openai\ndef f(client, options): return client.messages.create(**options)",
    "import anthropic\ndef f(client): return client.messages.create(body='x', to='y', from_='z')\nanthropic.APIError",
    "import openai\nopenai.OpenAI(timeout=5).beta.threads.messages.create('t', **options)",
    CLIENT + "client.messages.count_tokens(model='claude-x', messages=[])\nclient.models.list()",
    "from anthropic.types import Message\ndef f(m: Message): return m.id",
])
def test_text_messages_and_calls_that_generate_nothing_are_not_ai_calls(check, code):
    result = check(code)
    assert result.ai_calls == 0 and result.unchecked == []


def test_one_name_for_either_client_is_judged_by_the_style_of_each_call(check):
    result = check(
        "import anthropic, openai\nclient = openai.OpenAI(timeout=5) if a else anthropic.Anthropic()\n"
        f"def f(q): return client.responses.create(model='gpt-4o', input=q)\ndef g(q): return {ASK}\n"
    )
    assert result.ai_calls == 2 and result.unchecked == []
    assert [f.message.split("'s default")[0] for f in result.findings if f.rule_id == 1] == [
        "No explicit timeout. The Anthropic library"
    ]
    assert [f.line for f in result.findings if f.rule_id == 3] == [3]
    later = "client = openai.OpenAI() if a else anthropic.Anthropic()\nclient.timeout = 20\n"
    assert 1 not in {f.rule_id for f in check(f"import anthropic, openai\n{later}{ASK}\n{CHAT_CALL}").findings}


RUNNER = "client.beta.messages.tool_runner(model='m', max_tokens=9, messages=[], tools=t{})"


@pytest.mark.parametrize("code, possible", [
    (RUNNER.format("") + ".until_done()", {False}),
    (f"for m in {RUNNER.format('')}: print(m)", {False}),
    (f"for i, m in enumerate({RUNNER.format('')}):\n    if i > 5: break", {True}),
    (RUNNER.format(", max_iterations=5") + ".until_done()", set()),
    (f"while True:\n    r = {ASK}\n    if r.stop_reason != 'tool_use': break\n    q = run(r)", {False}),
    (f"while r.stop_reason == 'tool_use':\n    r = {ASK}", {True}),
    (f"for step in range(5):\n    r = {ASK}\n    if r.stop_reason != 'tool_use': break", set()),
])
def test_tool_runners_and_hand_written_loops_need_a_step_limit(check, code, possible):
    steps = [f for f in check(CLIENT + code).findings if f.rule_id == 8]
    assert {f.possible for f in steps} == possible and all(f.severity == "high" for f in steps)


def test_a_tool_runner_fails_where_it_is_read(check):
    make = f"def f():\n    try: r = {RUNNER.format(', max_iterations=5')}\n    except anthropic.APIError: return None\n"
    assert 2 in {f.rule_id for f in check(CLIENT + make + "    return r.until_done()\nf()").findings}


APP = '''
import asyncio
from anthropic import Anthropic, AsyncAnthropic
from langchain_anthropic import ChatAnthropic
client = Anthropic()
aclient = AsyncAnthropic()
llm = ChatAnthropic(model="claude-x")
ASK = dict(model="claude-x", max_tokens=9, messages=[{"role": "user", "content": "SECRET"}])
def plain(): return client.messages.create(model="claude-x", max_tokens=9, messages=ASK["messages"]).content[0].text
def events(): return [e.type for e in client.messages.create(model="claude-x", max_tokens=9, messages=ASK["messages"], stream=True)]
def helper():
    with client.messages.stream(model="claude-x", max_tokens=9, messages=ASK["messages"]) as s: return s.get_final_text()
async def aplain(): return (await aclient.messages.create(model="claude-x", max_tokens=9, messages=ASK["messages"])).content[0].text
async def ahelper():
    async with aclient.messages.stream(model="claude-x", max_tokens=9, messages=ASK["messages"]) as s: return await s.get_final_text()
def chain(): return llm.invoke("SECRET").content
async def achain(): return (await llm.ainvoke("SECRET")).content
def streamed(): return "".join(c.content if isinstance(c.content, str) else c.text for c in llm.stream("SECRET"))
async def astreamed(): return "".join([c.text for c in [c async for c in llm.astream("SECRET")]])
print([plain(), events(), helper(), chain(), streamed()])
for work in (aplain, ahelper, achain, astreamed): print(asyncio.run(work()))
'''
# Answers every request inside the process, and prints the read timeout that each one was sent with.
FAKE = '''
import json, runpy, sys, httpx2
USAGE = {"input_tokens": 3, "output_tokens": 2, "cache_creation_input_tokens": 4, "cache_read_input_tokens": 10}
MESSAGE = {"id": "m", "type": "message", "role": "assistant", "model": "claude-x", "stop_reason": "end_turn",
           "stop_sequence": None, "content": [{"type": "text", "text": "hello"}], "usage": USAGE}
EVENTS = [
    {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 2}},
    {"type": "message_stop"},
]
def answer(request, body):
    print("read timeout", request.extensions["timeout"]["read"], file=sys.stderr)
    if json.loads(body).get("stream"):
        text = "".join(f"event: {e['type']}\\ndata: {json.dumps(e)}\\n\\n" for e in EVENTS)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=text.encode())
    return httpx2.Response(200, json=MESSAGE)
def send(self, request): return answer(request, request.read())
async def asend(self, request): return answer(request, await request.aread())
httpx2.HTTPTransport.handle_request, httpx2.AsyncHTTPTransport.handle_async_request = send, asend
runpy.run_path("app.py", run_name="__main__")
'''


def test_fixed_sync_async_and_streaming_calls_still_work(tmp_path, monkeypatch):
    folder = tmp_path / "proj"
    folder.mkdir()
    (folder / "app.py").write_text(APP, encoding="utf-8")

    def run():
        environment = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC", "LANG"))}
        done = subprocess.run(
            [sys.executable, "-B", "-c", FAKE], cwd=folder, capture_output=True, text=True,
            env={**environment, "ANTHROPIC_API_KEY": "not used", "PYTHONPATH": str(folder)},
        )
        assert done.returncode == 0, done.stderr
        return done.stdout, [line for line in done.stderr.splitlines() if line.startswith("read timeout")], done.stderr

    before, limits, _ = run()
    assert sorted(set(limits)) == ["read timeout 600", "read timeout None"] and len(limits) == 9
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n" * 40))
    main(["fix", str(folder)])
    after, limits, log = run()
    assert after == before and set(limits) == {"read timeout 60"} | {"read timeout 60.0"} & set(limits)
    fixed = (folder / "app.py").read_text(encoding="utf-8")
    assert fixed.count("logged_call(") + fixed.count("logged_acall(") == 4 and "max_tokens=2048" not in fixed
    records = [json.loads(line) for line in log.splitlines() if '"ai_call"' in line]
    assert len(records) == 4 and "SECRET" not in log and "hello" not in log
    assert {(r["model"], r["input_tokens"], r["output_tokens"]) for r in records} == {("claude-x", 17, 2)}


def test_cached_tokens_are_added_only_where_the_library_leaves_them_out(tmp_path):
    (tmp_path / "airworthy_log.py").write_text(helper_text(), encoding="utf-8")
    tokens = runpy.run_path(str(tmp_path / "airworthy_log.py"))["_tokens"]
    cached = {"cache_creation_input_tokens": None, "cache_read_input_tokens": 10}
    claude = {"input_tokens": 3, "output_tokens": 2, **cached}
    proxy = {"prompt_tokens": 13, "completion_tokens": 2, **cached}  # which includes them already
    assert tokens(print, SimpleNamespace(usage=SimpleNamespace(**claude))) == (13, 2)
    assert tokens(print, SimpleNamespace(usage=SimpleNamespace(**proxy))) == (13, 2)
