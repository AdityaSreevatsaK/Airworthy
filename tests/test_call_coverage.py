"""Ways of calling AI that must be followed or listed. Passing over one in silence gives an undeserved A."""

import inspect
import io

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from anthropic import Anthropic
from openai import OpenAI

from airworthy.analysis import (
    ANTHROPIC_APIS, EMBED_METHODS, OLD_RUN_METHODS, RUN_METHODS, SDK_APIS, SDK_TOKEN_OPTIONS,
)
from airworthy.cli import main
from airworthy.later import ASYNC_LAZY_STREAMS, ASYNC_METHODS, LAZY_STREAMS
from airworthy.report_html import render as render_html
from airworthy.report_text import render as render_text
from airworthy.scanner import scan

SDK = "from openai import OpenAI\nclient = OpenAI(timeout=20)\n"
MODEL = "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(timeout=5, max_tokens=5)\n"
PROMPT = "from langchain_core.prompts import ChatPromptTemplate\nprompt = ChatPromptTemplate.from_template('x {q}')\n"
CLASSIC = "from langchain.chains import LLMChain, RetrievalQA, create_retrieval_chain\n"
RUNNABLES = (
    "from langchain_core.runnables import RunnableLambda, RunnableParallel\n"
    "from langchain_core.runnables.history import RunnableWithMessageHistory\n"
)


ASK = "    def ask(self, q): return self.client.responses.create(model='m', input=q, max_output_tokens=5)\n"


@pytest.fixture
def check(tmp_path):
    def run(code, **others):
        for name, text in {"app": code, **others}.items():
            (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
        return scan(tmp_path)

    return run


@pytest.mark.parametrize("code", [
    MODEL + CLASSIC + "RetrievalQA.from_chain_type(llm=llm, retriever=r).invoke(q)",
    MODEL + CLASSIC + "chain = LLMChain(llm=llm, prompt=p)\nchain({'q': q})",
    MODEL + CLASSIC + "create_retrieval_chain(r, llm).invoke(q)",
    MODEL + PROMPT + RUNNABLES + "RunnableWithMessageHistory(prompt | llm, get_history).invoke(q)",
    MODEL + RUNNABLES + "RunnableParallel(a=llm, b=llm).invoke(q)",
    MODEL + PROMPT + "({'a': llm, 'context': retriever} | prompt).invoke(q)",
    SDK + "client.beta.threads.runs.create_and_poll(thread_id=t, assistant_id=a, max_completion_tokens=5)",
    SDK + "client.completions.create(model='m', prompt=q, max_tokens=5)",
    SDK + "client.images.generate(prompt=q)",
    SDK + "client.embeddings.create(model='m', input=q)",
    SDK + "create = client.chat.completions.create\ncreate(model='m', messages=[], max_tokens=5)",
    SDK + "client.with_raw_response.responses.create(model='m', input=q, max_output_tokens=5)",
    MODEL + "list(llm.batch_as_completed(qs))",
    MODEL + "async def f(q): return [e async for e in llm.astream_log(q)]",
    SDK + "class A:\n    def __init__(self, c: OpenAI | None = None): self.client = c or client\n" + ASK + "A().ask(1)",
    SDK + "class A:\n    def __init__(self): self.client = client\nclass B(A): pass\nclass C(B):\n" + ASK,
])
def test_calls_that_are_followed_are_judged_by_the_rules_that_suit_them(check, code):
    result = check(code)
    assert result.ai_calls == 1 and result.unchecked == []
    assert {f.rule_id for f in result.findings} == {2, 4, 10}  # nothing about timeouts or answer length


@pytest.mark.parametrize("code, rules", [
    (PROMPT + "def f(llm, q): return (prompt | llm).invoke(q)", {1, 2, 3, 4}),
    ("from langchain_core.language_models import BaseChatModel\ndef f(m: BaseChatModel, q): return m.invoke(q)", {1, 3}),
    (CLASSIC + "def f(m, q): return RetrievalQA.from_chain_type(llm=m).invoke(q)", {1, 3}),
    (MODEL + RUNNABLES + "def f(other_llm, q): return RunnableParallel(a=llm, b=other_llm).invoke(q)", {1, 3}),
    ("from langchain.agents import AgentExecutor\ndef f(agent, q): return AgentExecutor(agent=agent).invoke(q)", {1, 3}),
    (SDK + "pool.submit(client.chat.completions.create, model='m', messages=[])", {2, 3, 4}),
    (SDK + "client.batches.create(input_file_id=f)", {1, 2, 3, 4}),
    ("import openai\nopenai.ChatCompletion.create(model='m', messages=[])", {1, 2, 3, 4}),
    ("def f(c: Known | None, q): return (c or Known(timeout=5)).moderations.create(input=q)", {1}),
    ("from langchain.agents import create_agent\ncreate_agent('gemini-2.5-pro')", {1, 3}),
    (PROMPT + "for m in models: m.invoke(q)", {1, 2, 3, 4}),
])
def test_calls_that_cannot_be_followed_are_listed_beside_ones_that_can(check, code, rules):
    followed = "from openai import OpenAI as Known\nKnown(timeout=5).responses.create(model='m', input='x', max_output_tokens=5)\n"
    alone, result = check(followed), check(followed + code)
    assert alone.unchecked == []
    assert {u.rule_id for u in result.unchecked} == rules
    assert "but the grade cannot be higher than B" in " ".join(result.grade.notes)
    for report in (render_text(result), render_html(result)):
        assert f"app.py:{result.unchecked[0].line}" in report


def test_fix_names_listed_calls_without_changing_them(check, monkeypatch, tmp_path, capsys):
    code = PROMPT + "def f(llm, q): return (prompt | llm).invoke(q)\n"
    check(code)
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n" * 10))
    assert main(["fix", str(tmp_path)]) == 0
    assert (tmp_path / "app.py").read_text("utf-8") == code
    assert "app.py:3  timeout, answer length limit and logging:" in capsys.readouterr().out


def test_types_prompts_tools_and_the_projects_own_classes_are_not_listed(check):
    result = check(PROMPT + RUNNABLES + '''
import openai
from openai.types.chat import ChatCompletion
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool

class Agent:
    def invoke(self, q): return q

@tool
def add(a): return a

def show(answer: ChatCompletion, retriever, agent: Agent):
    try:
        (prompt | StrOutputParser() | add).invoke(retriever.invoke(answer))
    except openai.APIError:
        {"add": add}["add"].invoke(RunnableLambda(show).invoke(1))
    return agent.invoke(Agent().invoke(1))
''')
    assert result.ai_calls == 0 and result.unchecked == [] and result.untraced == []


def test_every_sdk_call_exists_and_accepts_the_limit_that_a_fix_would_add():
    client = OpenAI(api_key="not used")
    for path, methods in SDK_APIS.items():
        if path in ANTHROPIC_APIS:
            continue
        owner = client.beta if path[0] == "threads" else client
        for name in path:
            owner = getattr(owner, name)
        for method, kind in methods.items():
            accepted = inspect.signature(getattr(owner, method)).parameters
            assert set(SDK_TOKEN_OPTIONS.get(kind, ())) <= set(accepted), (path, method)
            if kind not in SDK_TOKEN_OPTIONS:
                assert not any("tokens" in p for p in accepted), (path, method)


def test_every_anthropic_call_exists_and_cannot_be_made_without_an_answer_length_limit():
    client = Anthropic(api_key="not used")
    for path, methods in ANTHROPIC_APIS.items():
        for method, kind in methods.items():
            for owner in [client.beta] if kind == "tool runner" else [client, client.beta]:
                for name in path:
                    owner = getattr(owner, name)
                accepted = inspect.signature(getattr(owner, method)).parameters
                assert "timeout" in accepted and kind not in SDK_TOKEN_OPTIONS, (path, method)
                if path == ("messages",):  # a batch has the limit inside each of its requests
                    assert accepted["max_tokens"].default is inspect.Parameter.empty, (path, method)


def test_every_langchain_method_is_known_to_be_sync_async_or_read_later():
    checked = 0
    for method in RUN_METHODS | OLD_RUN_METHODS | EMBED_METHODS:
        function = next((getattr(c, method) for c in (Runnable, BaseChatModel, Embeddings) if hasattr(c, method)), None)
        if function is None:
            continue  # only in older versions, such as predict
        checked += 1
        assert inspect.iscoroutinefunction(function) == (method in ASYNC_METHODS), method
        assert not inspect.isgeneratorfunction(function) or method in LAZY_STREAMS, method
        assert not inspect.isasyncgenfunction(function) or method in ASYNC_LAZY_STREAMS, method
    assert checked >= 18


def test_fixed_calls_are_still_recognised(check, monkeypatch, tmp_path):
    code = SDK + MODEL + CLASSIC + (
        "create = client.chat.completions.create\ncreate(model='gpt-4o', messages=[])\n"
        "client.images.generate(prompt='x')\nchain = LLMChain(llm=llm, prompt='x')\nchain({'q': 1})\n"
    )
    assert check(code).ai_calls == 3
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n" * 10))
    assert main(["fix", str(tmp_path)]) == 0
    text = (tmp_path / "app.py").read_text("utf-8")
    assert "logged_call(create, model='gpt-4o', messages=[], max_completion_tokens=2048)" in text
    assert "logged_call(client.images.generate, prompt='x')" in text and "logged_call(chain, {'q': 1})" in text
    after = scan(tmp_path)
    assert after.ai_calls == 3 and after.unchecked == [] and {f.rule_id for f in after.findings} == {2, 10}


def test_a_client_from_a_base_class_in_another_file_is_followed(check):
    base = "from langchain_openai import ChatOpenAI\nclass Base:\n    def __init__(self): self.writer = {}\n"
    app = "from base import Base\nclass Svc(Base):\n    def ask(self, q): return self.writer.invoke(q)\n"
    good = check(app, base=base.format("ChatOpenAI(timeout=5, max_tokens=5)"))
    assert good.ai_calls == 1 and good.unchecked == [] and {f.rule_id for f in good.findings} == {2, 4, 10}
    assert {1, 3} <= {f.rule_id for f in check(app, base=base.format("ChatOpenAI()")).findings}


@pytest.mark.parametrize("app, wrapper", [
    ("class Svc(Base):\n", "logged_call"),
    ("class Mixin: pass\nclass Svc(Mixin, Base):\n", "logged_call"),
    ("class Other:\n    def __init__(self): self.client = AsyncOpenAI()\nclass Svc(Base, Other):\n", None),
    ("from elsewhere import Thing\nclass Svc(Thing, Base):\n", None),
    ("class Sub(Base):\n    def __init__(self): self.client = AsyncOpenAI()\nclass Svc(Base):\n", None),
    ("if x:\n    class Base:\n        client = AsyncOpenAI()\nclass Svc(Base):\n", None),
])
def test_an_inherited_client_is_only_wrapped_if_it_is_certainly_sync(check, app, wrapper):
    base = SDK + "from openai import AsyncOpenAI\nclass Base:\n    def __init__(self): self.client = client\n"
    [found] = [f for f in check(base + app + ASK).findings if f.rule_id == 4]
    assert (found.edit.wrapper if found.edit else None) == wrapper


ASYNC = (
    "from typing import Generic, TypeVar\nfrom openai import OpenAI, AsyncOpenAI\nfrom elsewhere import Thing\n"
    "T = TypeVar('T')\n"
)
CREATE = "create(model='gpt-4o', messages=[])"
SERVICE = ASYNC + (
    f"class Svc:\n    client = AsyncOpenAI()\n    def ask(self): return self.client.chat.completions.{CREATE}\n"
)
SHORTCUT = ASYNC + (
    "class Base:\n    chat = AsyncOpenAI().chat\nclass Svc(Base):\n"
    f"    def ask(self): return self.chat.completions.{CREATE}\n"
)


@pytest.mark.parametrize("code", [
    SERVICE + "class Sub(Svc):\n    def __init__(self): self.client, self.n = OpenAI(), 1\n",
    SERVICE + "Name = Svc\nclass Sub(Name):\n    client = OpenAI()\n",
    SERVICE + "class Mixin:\n    client = OpenAI()\nclass Sub(Mixin, Svc): pass\n",
    SERVICE + "class Sub(Thing, Svc): pass\n",
    SERVICE + "Svc.client = OpenAI()\n",
    SERVICE + "def set_up(service, client): service.client = client\n",
    SERVICE + "def mix(base):\n    class Sub(base):\n        client = OpenAI()\n    return Sub\n",
    SERVICE.replace(
        "class Svc:", "class Base(Generic[T]):\n    def reset(self): self.client = OpenAI()\nclass Svc(Base[str]):"
    ),
    SHORTCUT + "class Sub(Svc):\n    chat = OpenAI().chat\n",
    SHORTCUT + "setattr(Svc(), 'chat', OpenAI().chat)\n",
    SHORTCUT.replace("Svc(Base)", "Svc(Thing, Base)"),
    ASYNC + f"a = AsyncOpenAI()\ndef f(n): return next((a for x in n), OpenAI()).chat.completions.{CREATE}\n",
])
def test_a_client_that_may_be_replaced_is_not_wrapped(check, code):
    """The wrapper for async calls returns a coroutine, which breaks an app that turns out to use a sync client."""
    [found] = [f for f in check(code).findings if f.rule_id == 4]
    assert found.edit is None and found.manual_reason


@pytest.mark.parametrize("change", [
    "class Offline(Svc):\n    client = Fake()\n",
    "class Offline(Thing, Svc): pass\n",
    "class Local(Svc):\n    client = OpenAI(base_url='http://localhost/v1')\n",
])
def test_a_token_limit_is_only_added_if_every_possible_client_takes_it(check, change):
    code = SERVICE + "class Fake: pass\n"
    assert [f.edit.kind for f in check(code).findings if f.rule_id == 3] == ["tokens"]
    [found] = [f for f in check(code + change).findings if f.rule_id == 3]
    assert found.edit is None and found.manual_reason


def test_a_method_comes_before_a_shortcut_that_the_class_inherits(check):
    result = check(
        SDK + "class Base:\n    create = client.chat.completions.create\nclass Svc(Base):\n"
        f"    def create(self, q): return super().{CREATE}\n    def ask(self, q): return self.create(q)\n"
    )
    assert {(f.rule_id, f.line, f.edit) for f in result.findings if f.rule_id in (3, 4)} == {(3, 6, None), (4, 6, None)}


@pytest.mark.parametrize("use", [
    "    @classmethod\n    def using(cls, c): return cls(c)\n", "make = functools.partial(Svc, other)\n",
    "KINDS = {'a': Svc}\n", "class Sub(Svc):\n    def __init__(self): super().__init__(other)\n",
])
def test_a_client_may_be_passed_in_wherever_the_class_is_used(check, use):
    code = SDK + "class Svc:\n    def __init__(self, c: OpenAI | None = None): self.client = c or client\n" + ASK
    assert check(code + "Svc()\n").unchecked == []
    assert {u.rule_id for u in check(code + use + "Svc()\n").unchecked} == {1}


@pytest.mark.parametrize("use, calls, wrapper", [
    ("parts['scaler'].transform(x)", 0, None),
    ("parts.get('scaler').run(x)", 0, None),
    ("parts['llm'].invoke(x)", 1, "logged_call"),
    ("parts[name].invoke(x)", 1, None),
    ("parts.get(name)(x)", 1, None),
])
def test_an_entry_of_a_dictionary_is_judged_by_itself(check, use, calls, wrapper):
    code = "class Scaler:\n    def transform(self, x): return x\nparts = {'llm': llm, 'scaler': Scaler()}\n"
    result = check(MODEL + code + f"def f(name, x): return {use}\n")
    assert result.ai_calls == calls
    assert [f.edit and f.edit.wrapper for f in result.findings if f.rule_id == 4] == [wrapper] * calls


def test_classes_based_on_each_other_do_not_stop_the_scan(check):
    result = check("from openai import OpenAI\nclass A(B):\n" + ASK + "class B(A): pass\nclass C(C):\n" + ASK)
    assert result.ai_calls == 2 and {u.rule_id for u in result.unchecked} == {1}


def test_calls_on_unknown_objects_count_only_with_the_arguments_of_an_ai_call(check):
    rows = (
        "def f(survey, doc, t, form):\n    data = {'text': t}\n    survey.responses.create(user=1, text=t)\n"
        "    survey.responses.create(**data)\n    doc.embeddings.create(model='ada', vector=t)\n"
    )
    assert check(SDK + rows, views=rows).ai_calls == 0 and check(SDK + rows, views=rows).unchecked == []
    calls = (
        "class A:\n    def f(self, q, **kw):\n        params = {'model': 'm', 'input': q}\n"
        "        self.client.responses.create(**params)\n        self.client.embeddings.create(input=q, **kw)\n"
    )
    assert check(SDK + calls, views="").ai_calls == 2
    listed = check(SDK, views=calls)
    assert listed.ai_calls == 0 and {(u.file, u.line) for u in listed.unchecked} == {("views.py", 4), ("views.py", 5)}


@pytest.mark.parametrize("graph", [
    "StateGraph(dict).add_node('a', f).add_edge('a', 'a')",
    "build()",
    "build().add_node('b', f)",
])
def test_a_graph_made_in_one_expression_or_by_a_function_needs_a_step_limit(check, graph):
    code = (
        "from langgraph.graph import StateGraph\ndef build():\n    b = StateGraph(dict)\n    b = b.add_node('a', f)\n"
        f"    return b\ngraph = {graph}.compile()\ngraph.invoke(q)\n"
    )
    [found] = [f for f in check(code).findings if f.rule_id == 8]
    assert "recursion_limit" in found.fix and "Middleware" not in found.fix  # which only create_agent takes
    limited = code.replace("invoke(q)", "invoke(q, config={'recursion_limit': 9})")
    assert 8 not in {f.rule_id for f in check(limited).findings}


@pytest.mark.parametrize("make, reason", [
    ("from langchain_ollama.llms import OllamaLLM\nllm = OllamaLLM(model='m')", "OllamaLLM is not a supported"),
    ("from langchain_community.llms import Ollama as Local\nllm = Local(model='m')", "Ollama is not a supported"),
    ("from langchain_anthropic import AnthropicLLM\ndef make(): return AnthropicLLM(model='m')\nllm = make()",
     "AnthropicLLM is not a supported"),
    ("from shop.models import ChatOllama\nllm = ChatOllama(model='m')", "could not be traced"),
    ("from langchain_ollama import ChatOllama\nllm = ChatOllama(model='m') if local else load()", "could not be traced"),
])
def test_a_model_of_another_provider_is_named_if_it_is_certain_to_be_one(check, make, reason):
    result = check(f"{CLASSIC}{make}\ncreate_retrieval_chain(r, LLMChain(llm=llm, prompt=p)).invoke(q)\n")
    assert result.ai_calls == 1 and {u.rule_id for u in result.unchecked} == {1, 3}
    assert all(reason in u.reason for u in result.unchecked)
    assert not [f for f in result.findings if f.rule_id in (1, 3)]


@pytest.mark.parametrize("use", ["(prompt | llm).invoke(q)", "create_agent(llm, tools=[]).invoke(q)"])
def test_a_model_of_another_provider_is_named_beside_a_supported_one(check, use):
    options = "ChatOllama(model='m') if local else ChatOpenAI(timeout=5, max_tokens=5)"
    imports = "from langchain.agents import create_agent\nfrom langchain_ollama import ChatOllama\n"
    result = check(f"{imports}from langchain_openai import ChatOpenAI\nllm = {options}\n{use}\n")
    assert [u.rule_id for u in result.unchecked] == [1, 3]
    assert all("ChatOllama is not a supported" in u.reason for u in result.unchecked)


def test_tools_are_not_listed_as_ai_calls(check):
    result = check(MODEL + '''
from langchain_tavily import TavilySearch
from langchain_community.tools import DuckDuckGoSearchRun
search = DuckDuckGoSearchRun()

async def run(q, calls, tools, tool_map):
    TavilySearch(max_results=3).invoke(q), search.invoke(q)
    for t in tools: await t.ainvoke(q)
    for t, c in zip(tools, calls): t.invoke(c)
    for name, t in tool_map.items(): t.invoke(q)
    tool_map.get(q).invoke(q)
    next(t for t in tools if t.name == q).invoke(q)
''')
    assert result.ai_calls == 0 and result.unchecked == []


def test_a_chain_called_directly_is_not_taken_for_async_because_of_its_name(check):
    base = MODEL + CLASSIC + "class Base:\n    def __init__(self): self.answer_chain = LLMChain(llm=llm, prompt=p)\n"
    result = check(base + "class Svc(Base):\n    def ask(self, q): return self.answer_chain({'q': q})\n")
    assert [f.edit.wrapper for f in result.findings if f.rule_id == 4] == ["logged_call"]


@pytest.mark.parametrize("code", [
    "def f(c, q): return c.responses.create(prompt={'id': 'p'}, input=q)",
    "def f(c, q):\n    with c.responses.stream(response_id=q) as s: return s.get_final_response()",
    "def f(c, args): return c.responses.create(*args)",
    "def f(self, q): return self.completions.create(**{'model': 'm', 'messages': q})",
    "def f(c, q):\n    params = {'temperature': 0}\n    add_model(params)\n    return c.responses.create(**params)",
    "PARAMS = {}\ndef setup():\n    global PARAMS\n    PARAMS = load()\ndef f(c): return c.responses.create(**PARAMS)",
])
def test_an_untraced_call_is_kept_if_any_argument_fits_or_is_out_of_sight(check, code):
    result = check("from openai import OpenAIError\n" + code)
    assert result.ai_calls == 1 and 1 in {u.rule_id for u in result.unchecked}


@pytest.mark.parametrize("code, listed", [
    ("OPTIONS = {'a': llm}\ndef f(q): return [m.invoke(q) for m in OPTIONS.values()]", True),
    ("tools = [('a', llm)]\ndef f(q):\n    for name, t in tools: t.invoke(q)", True),
    ("tools = [llm]\ndef f(q): return tools[0].invoke(q)", True),
    ("def f(model_options, k, q): return model_options.get(k).invoke(q)", True),
    ("def f(options, q): return next(o for o in options if o.ok).invoke(q)", True),
    ("RUNNERS = {}\ndef add(k, r): RUNNERS[k] = r\ndef f(k, q): return RUNNERS.get(k).invoke(q)", True),
    ("def f(a, runners, tools, q):\n    for (x, r), t in zip(zip(a, runners), tools): r.invoke(q)", True),
    ("def f(models, q):\n    for m in models: m.run(q), m.stream(q), m.batch(q)", False),
    ("def f(state, q):\n    for t in state['tools']: t.invoke(q)", False),
])
def test_only_a_collection_of_tools_rules_out_a_model(check, code, listed):
    result = check(MODEL + code)
    assert result.ai_calls == 0 and {u.rule_id for u in result.unchecked} == ({1, 2, 3, 4} if listed else set())


@pytest.mark.parametrize("base, use", [
    ("llm = None", "self.llm"),
    ("def get_llm(self) -> BaseChatModel: ...", "self.get_llm()"),
    ("@property\n    def chain(self):\n        why = 'set it'\n        raise NotImplementedError(why)", "self.chain"),
])
def test_a_base_class_that_only_declares_a_model_does_not_hide_the_call(check, base, use):
    code = (
        "from langchain_core.language_models import BaseChatModel\n"
        f"class Base:\n    {base}\nclass Mid(Base):\n    def ask(self, q): return {use}.invoke(q)\n"
    )
    assert {u.rule_id for u in check(code).unchecked} == {1, 2, 3, 4}


@pytest.mark.parametrize("code, listed", [
    ("def f(survey, form): survey.responses.create(**form.cleaned_data)", False),
    ("def f(db, p): db.videos.create(prompt=p), db.moderations.create(input=p)", False),
    ("def f(agents, host): return agents.get(host).stream('logs')", False),
    ("def f(models, x):\n    for m in models: m.batch(x)", False),
    ("def f(request, **o): return request.app.state.openai.responses.create(**o)", True),
    ("def f(q, **o): return get_client().with_options(timeout=5).embeddings.create(input=q, **o)", True),
    ("def f(holder, q): return holder.api.responses.create(**{'model': 'm', 'input': q})", True),
])
def test_a_file_without_an_ai_import_needs_a_client_like_name_or_clear_arguments(check, code, listed):
    result = check(SDK + MODEL, views=code)
    assert result.ai_calls == 0 and {u.rule_id for u in result.unchecked} == ({1, 2, 3, 4} if listed else set())
    described = check(SDK, views="def f(thing, q): return thing.responses.create(model='m', input=q)")
    assert described.ai_calls == 1
