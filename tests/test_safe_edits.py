"""Edits that would break an app, or that the AI provider would reject, must be left for a person to make."""

import pytest

from airworthy.scanner import scan

SDK = "from openai import AsyncOpenAI, OpenAI\n"
CHAIN = "from langchain_openai import ChatOpenAI, OpenAI\n"
CALL = "client.chat.completions.create(model='gpt-4o', messages=[])\n"
LIMITED = CALL.replace("[]", "[], max_tokens=5")
FACTORY = SDK + "def get_client():\n    return AsyncOpenAI(timeout=5)\n"
USES_FACTORY = "import openai\ndef ask():\n    return get_client()." + CALL.partition(".")[2]


@pytest.fixture
def check(tmp_path):
    def run(files):
        for name, code in files.items():
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).write_text(code, encoding="utf-8")
        return scan(tmp_path)

    return run


def judged(result, *rules):
    """The rule and the new value of each edit, or None for a manual change, and what is listed as unchecked."""
    found = [(f.rule_id, f.edit and (f.edit.wrapper or f.edit.value)) for f in result.findings if f.rule_id in rules]
    return sorted(found) + sorted((u.rule_id, "unchecked") for u in result.unchecked if u.rule_id in rules)


@pytest.mark.parametrize("wrapper, files", [
    (None, {"a.py": "from companylib import get_client\n" + USES_FACTORY, "b.py": FACTORY}),
    (None, {"a.py": "try:\n    from companylib import get_client\nexcept ImportError:\n    from b import get_client\n"
                    + USES_FACTORY, "b.py": FACTORY}),
    (None, {"a.py": USES_FACTORY.replace("ask()", "ask(get_client)"), "b.py": FACTORY}),
    (None, {"a.py": "from clients import get_client\n" + USES_FACTORY, "shop/__init__.py": "", "shop/clients.py": FACTORY}),
    (None, {"a.py": "from companylib import client\n" + CALL, "b.py": SDK + "client = OpenAI(timeout=5)\n"}),
    ("logged_acall", {"a.py": "from b import get_client\n" + USES_FACTORY, "b.py": FACTORY}),
    ("logged_acall", {"a.py": "from pkg import get_client\n" + USES_FACTORY,
                      "pkg/__init__.py": "from .b import *\n", "pkg/b.py": FACTORY}),
])
def test_an_outside_name_is_not_taken_for_a_project_function(check, wrapper, files):
    assert judged(check(files), 4) == [(4, wrapper)]


def test_calls_of_an_outside_function_say_nothing_about_a_project_one(check):
    ask = SDK + "client = OpenAI(timeout=5)\ndef ask(q):\n    return " + LIMITED
    outside = "from companylib import ask\ntry:\n    ask(1)\nexcept Exception as error:\n    print(error)\n"
    result = check({"a.py": outside, "b.py": ask})
    assert [f.possible for f in result.findings if f.rule_id == 2] == [True]  # no caller is known


@pytest.mark.parametrize("code, expected", [
    ("client = OpenAI()\nclient.timeout = 20\n", []),
    ("client = OpenAI()\nif slow: client.timeout = 20\n", [(1, "unchecked")]),
    ("client = OpenAI(timeout=5)\nclient.timeout = None\n", [(1, None)]),
    ("client = OpenAI()\ncopy = client.with_options(max_retries=1)\ncopy.timeout = 20\n", [(1, "60")]),
])
def test_a_timeout_set_after_the_client_is_made_counts(check, code, expected):
    assert judged(check({"app.py": SDK + code + LIMITED}), 1) == expected


@pytest.mark.parametrize("code, expected", [
    ("client = OpenAI()\nclient.timeout = 5\nclient.timeout = None\n", [(1, None)]),
    ("client = OpenAI()\nclient.timeout = None\nclient.timeout = 5\n", []),
    ("client = OpenAI()\nclient.timeout = 5\nif slow: client.timeout = None\n", [(1, "unchecked")]),
    ("client = OpenAI(timeout=5)\nif slow: client.timeout = None\n", [(1, "unchecked")]),
])
def test_the_last_timeout_set_wins(check, code, expected):
    assert judged(check({"app.py": SDK + code + LIMITED}), 1) == expected


def test_the_last_module_timeout_set_wins(check):
    code = "import openai\nopenai.timeout = 5\nopenai.timeout = None\n" + LIMITED.replace("client.", "openai.")
    assert judged(check({"app.py": code}), 1) == [(1, None)]


@pytest.mark.parametrize("code, expected", [
    ("llm.max_tokens = 5\nllm.max_tokens = None\n", [(3, None)]),
    ("llm.max_tokens = None\nllm.max_tokens = 5\n", []),
])
def test_the_last_answer_length_limit_set_wins(check, code, expected):
    model = "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(timeout=5)\n"
    assert judged(check({"app.py": model + code + "llm.invoke('x')\n"}), 3) == expected


@pytest.mark.parametrize("code, expected", [
    ("client = OpenAI()\nsetattr(client, 'timeout', 20)\n", []),
    ("client = OpenAI(timeout=5)\nobject.__setattr__(client, 'timeout', None)\n", [(1, None)]),
    ("client = OpenAI(timeout=5)\nsetattr(client, name, value)\n", [(1, "unchecked")]),
    ("client = OpenAI()\nsetattr(client, 'user', 20)\n", [(1, "60")]),
    ("def setattr(*args): pass\nclient = OpenAI()\nsetattr(client, 'timeout', 20)\n", [(1, "60")]),
])
def test_setattr_counts_as_setting_a_timeout(check, code, expected):
    assert judged(check({"app.py": SDK + code + LIMITED}), 1) == expected


@pytest.mark.parametrize("code, expected", [
    ("ChatOpenAI(timeout=5, base_url=url).invoke('x')", [(3, None)]),
    ("ChatOpenAI(timeout=5, openai_api_base=url).invoke('x')", [(3, None)]),
    ("ChatOpenAI(timeout=5, base_url=None).invoke('x')", [(3, "4096")]),
    ("OpenAI(timeout=5, max_tokens=-1).invoke('x')", [(3, None)]),
    ("OpenAI(timeout=5).invoke('x')", []),
])
def test_langchain_answer_limits(check, code, expected):
    assert judged(check({"app.py": CHAIN + code}), 3) == expected


@pytest.mark.parametrize("client, expected", [
    ("OpenAI(timeout=5) if local else OpenAI(timeout=5, base_url=url)", None),
    ("OpenAI(timeout=5, **{'max_retries': 1})", "2048"),
    ("OpenAI(timeout=5, **options)", None),
])
def test_an_answer_limit_is_not_added_if_the_server_may_differ(check, client, expected):
    assert judged(check({"app.py": f"{SDK}client = {client}\n{CALL}"}), 3) == [(3, expected)]


@pytest.mark.parametrize("arguments, expected", [
    ("model='o3', max_tokens=None", [(3, None)]),  # o-series models reject max_tokens
    ("model='o3', max_tokens=None, max_completion_tokens=9", []),
])
def test_an_answer_limit_is_not_given_a_name_the_model_rejects(check, arguments, expected):
    code = f"client = OpenAI(timeout=5)\nclient.chat.completions.create({arguments}, messages=[])\n"
    assert judged(check({"app.py": SDK + code}), 3) == expected


@pytest.mark.parametrize("use, expected", [
    ("", [(1, "unchecked")]),
    ("ask()\nask(make())\n", [(1, "unchecked")]),
    ("ask()\n", []),  # nothing passes one in
])
def test_a_client_that_can_be_passed_in_is_listed(check, use, expected):
    code = f"{SDK}def ask(client=None):\n    client = client or OpenAI(timeout=5)\n    return {LIMITED}"
    assert judged(check({"app.py": code + use}), 1) == expected


@pytest.mark.parametrize("name, call, wrapper", [
    ("agent_executor", "self.agent_executor('q')", "logged_call"),
    ("answer_chain", "self.answer_chain('q')", "logged_call"),
    ("chain", "await self.chain.ainvoke('q')", "logged_acall"),
])
def test_a_chain_called_directly_is_a_sync_call(check, name, call, wrapper):
    code = f"""from langchain_openai import ChatOpenAI
class Bot:
    def __init__(self): self.{name} = ChatOpenAI(timeout=5, max_tokens=5)
    async def ask(self): return {call}
"""
    assert judged(check({"app.py": code}), 4) == [(4, wrapper)]


def test_a_token_limit_is_certain_wherever_the_client_is_made(check):
    result = check({"shared.py": SDK + "client = OpenAI(timeout=5)\n", "app.py": "from shared import client\n" + CALL})
    assert [(f.possible, f.edit is not None) for f in result.findings if f.rule_id == 3] == [(False, True)]


@pytest.mark.parametrize("name", ["streaming_chain", "batch_chain"])
def test_the_name_of_a_chain_does_not_say_how_it_runs(check, name):
    code = f"class Bot:\n    def __init__(self): self.{name} = ChatOpenAI(timeout=5, max_tokens=5)\n"
    assert judged(check({"app.py": CHAIN + code + f"    def ask(self): return self.{name}('q')\n"}), 4) == [(4, "logged_call")]


def test_a_client_named_chat_is_not_taken_for_the_chat_api(check):
    code = "chat_client = OpenAI(timeout=5)\nchat_client.completions.create(model='gpt-3.5-turbo-instruct', prompt='x')\n"
    assert judged(check({"app.py": SDK + code}), 3) == [(3, "unchecked")]
