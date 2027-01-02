"""AI calls through unsupported libraries must be named, and unrelated code must not be."""

import pytest

from airworthy.report_html import render as render_html
from airworthy.report_text import render as render_text
from airworthy.scanner import scan

OPENAI = (
    "import logging\nfrom openai import OpenAI, OpenAIError\nclient = OpenAI(timeout=20)\n"
    "def ask(q):\n    try:\n        r = client.responses.create(model='m', input=q, max_output_tokens=5)\n"
    "        logging.info('done %s', r.usage)\n        return r\n"
    "    except OpenAIError:\n        logging.exception('failed')\n        return None\n"
)
MISTRAL = "import mistralai\nmistral = mistralai.Mistral()\ndef ask2(q): return mistral.chat.complete(model='m')\n"


@pytest.fixture
def check(tmp_path):
    def run(**files):
        for name, text in files.items():
            (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
        return scan(tmp_path)

    return run


def places(result):
    return {(u.file, u.line, u.reason.split(" is not a supported library")[0]) for u in result.unchecked}


def test_a_call_through_another_library_limits_a_good_app_to_b(check):
    assert check(app=OPENAI).unchecked == []
    result = check(app=OPENAI, other=MISTRAL)
    assert places(result) == {("other.py", 3, "mistralai")}
    assert result.ai_calls == 1 and result.grade.letter == "B"


@pytest.mark.parametrize("code, line", [(MISTRAL, 3), ("import mistralai\nfrom shop import ask\nask(mistralai)\n", 1)])
def test_an_app_with_only_another_library_is_not_graded_but_the_library_is_named(check, code, line):
    result = check(app=code)
    assert places(result) == {("app.py", line, "mistralai")}
    assert result.grade.letter == "Not graded" and "no call could be checked" in result.grade.verdict
    assert "mistralai is not a supported library" in " ".join(render_text(result).split())
    assert "mistralai is not a supported library" in render_html(result)


@pytest.mark.parametrize("library, code", [
    ("cohere", "from cohere import AsyncClient as A\nclass B:\n    def __init__(self): self.c = A()\n"
               "    async def f(self): return await self.c.chat(model='m')"),
    ("mistralai", "from mistralai import Mistral\n_c = None\ndef get():\n    global _c\n    _c = _c or Mistral()\n"
                  "    return _c\ndef f():\n    with get().chat.stream() as s: return s"),
    ("ollama", "from ollama import chat as go\ndef f(): return go(model='m')"),
    ("ollama", "try:\n    import ollama\nexcept ImportError:\n    ollama = None\n"
               "def f(): return ollama.chat(model='m')"),
    ("google-genai", "from google import genai\ndef f():\n    with genai.Client() as c:\n"
                     "        return c.models.generate_content(model='m')"),
    ("google.generativeai", "import google.generativeai as genai\nchat = genai.GenerativeModel('m').start_chat()\n"
                            "chat.send_message('x')"),
    ("mistralai", "from mistralai import Mistral\nMistral().chat.complete(model='m')"),
    ("cohere", "import cohere\ndef f(co: cohere.ClientV2 | None):\n    return co.chat(model='m')"),
    ("ollama", "import asyncio, ollama\n\nasyncio.to_thread(ollama.chat, model='m')"),
    ("boto3 (Amazon Bedrock)", "import boto3\nNAME = 'bedrock-runtime'\nc = boto3.Session().client(service_name=NAME)\n"
                               "c.converse(modelId='m')"),
])
def test_calls_are_traced_from_the_import(check, library, code):
    assert places(check(app=code)) == {("app.py", len(code.splitlines()), library)}


@pytest.mark.parametrize("code", [
    "from shop import x\nx.messages.create(body='hello')",
    "import boto3\ns3 = boto3.client('s3')\ns3.converse(1)\ns3.get_object(Bucket='b')",
    "from .ollama import chat\nchat('x')",
    "from langchain_anthropic import ChatAnthropic",
])
def test_unrelated_code_is_not_listed(check, code):
    assert check(app=code).unchecked == []


def test_names_that_hide_an_import_are_not_mistaken_for_it(check):
    code = "import ollama\nollama.generate('x')\ndef f(ollama): return ollama.chat('x')\n"
    assert places(check(app=code)) == {("app.py", 2, "ollama")}
    assert check(app="import ollama\nollama.chat('x')", ollama="def chat(x): return x").unchecked == []


def test_a_file_that_imports_only_error_types_is_not_listed(check):
    errors = "from cohere import NotFoundError\nfrom litellm.exceptions import RateLimitError\n"
    assert check(app=errors).unchecked == []
    assert places(check(app=errors + "from cohere import Client\n")) == {("app.py", 3, "cohere")}


def test_the_projects_own_pyw_module_is_not_taken_for_the_library(check, tmp_path):
    (tmp_path / "cohere.pyw").write_text("def chat(x): return x", encoding="utf-8")
    assert check(app="import cohere\ncohere.chat('x')").unchecked == []


# Library, and code whose last line makes the call.
NAMED = [
    ("boto3 (Amazon Bedrock)", "import boto3\nc = boto3.client('bedrock-agent-runtime')\nc.invoke_agent(agentId='a')"),
    ("aioboto3 (Amazon Bedrock)", "import aioboto3\nclass C:\n    def __init__(self): self.s = aioboto3.Session()\n"
                                  "    async def f(self):\n"
                                  "        async with self.s.client('bedrock-runtime') as c:\n"
                                  "            return await c.converse(modelId='m')"),
    ("vertexai", "from vertexai.generative_models import GenerativeModel\nchat = GenerativeModel('m').start_chat()\n"
                 "chat.send_message('x')"),
    ("azure-ai-inference", "from azure.ai.inference.aio import ChatCompletionsClient as C\nasync def f():\n"
                           "    async with C(endpoint='e') as c:\n        await c.complete(messages=[])"),
    ("huggingface_hub", "from huggingface_hub import InferenceClient\nc = InferenceClient()\n"
                        "c.chat_completion([])"),
    ("transformers", "from transformers import pipeline\npipe = pipeline('text-generation')\npipe('x')"),
    ("transformers", "from transformers import AutoModelForCausalLM\n"
                     "m = AutoModelForCausalLM.from_pretrained('m').to('cuda')\nm.generate(1)"),
    ("OpenAI Agents SDK", "import asyncio\nfrom agents import Agent, Runner\na = Agent(name='x')\n"
                          "asyncio.run(Runner.run(a, 'x'))"),
    ("CrewAI", "from crewai import Crew\nclass T:\n    def __init__(self): self.crew = Crew(agents=[], tasks=[])\n"
               "    def go(self): return self.crew.kickoff()"),
    ("AutoGen", "from autogen_agentchat.teams import RoundRobinGroupChat\n"
                "from autogen_ext.models.openai import OpenAIChatCompletionClient\n"
                "team = RoundRobinGroupChat([OpenAIChatCompletionClient(model='m')])\nteam.run_stream(task='x')"),
    ("AutoGen", "import autogen\nu = autogen.UserProxyAgent('u')\nu.initiate_chat(None, message='x')"),
    ("LlamaIndex", "from llama_index.core import load_index_from_storage\nindex = load_index_from_storage(None)\n"
                   "index.as_query_engine().query('x')"),
    ("Pydantic AI", "from pydantic_ai import Agent\na = Agent[int, str]('m')\na.run_sync('x')"),
    ("DSPy", "import dspy\nclass R(dspy.Module):\n    def __init__(self): self.r = dspy.ChainOfThought('q -> a')\n"
             "    def forward(self, q): return self.r(q=q)"),
    ("Google ADK", "from google.adk.runners import InMemoryRunner\nr = InMemoryRunner(agent=None)\nr.run_async()"),
    ("Claude Agent SDK", "from claude_agent_sdk import query\nasync def f():\n    async for m in query(): pass"),
    ("Semantic Kernel", "from semantic_kernel import Kernel\nk = Kernel()\nk.invoke_prompt('x')"),
    ("Haystack", "from haystack.components.generators.chat import OpenAIChatGenerator\nOpenAIChatGenerator().run([])"),
]


@pytest.mark.parametrize("library, code", NAMED)
def test_model_calls_of_other_ai_libraries_are_named(check, library, code):
    assert places(check(app=code)) == {("app.py", len(code.splitlines()), library)}


@pytest.mark.parametrize("library, code", [
    ("aioboto3 (Amazon Bedrock)", "import aioboto3\nasync def f(session):\n"
                                  "    async with session.client('bedrock-runtime') as c: await c.converse()"),
    ("CrewAI", "from crewai.project import CrewBase\n@CrewBase\nclass C:\n    def crew(self): return 1"),
    ("DSPy", "import dspy\nclass R(dspy.Module):\n    def __init__(self, step): self.step = step"),
    ("Google ADK", "from google.adk.agents import Agent\nroot_agent = Agent(name='x', model='m')"),
    ("transformers", "from transformers import AutoModelForCausalLM\n"
                     "def load(): return AutoModelForCausalLM.from_pretrained('m'), 1\nm, n = load()\nm.generate(1)"),
    ("huggingface_hub", "from huggingface_hub import InferenceClient\nclient = InferenceClient('m')"),
])
def test_an_import_that_leads_to_a_model_is_named_if_its_calls_cannot_be_followed(check, library, code):
    result = check(app=code)
    assert places(result) == {("app.py", 1, library)}
    assert all(u.reason.endswith("its calls could not be followed") for u in result.unchecked)


@pytest.mark.parametrize("code", [
    "import aioboto3\nasync def f():\n    async with aioboto3.Session().client('s3') as c: await c.converse()",
    "from huggingface_hub import HfApi, snapshot_download\nsnapshot_download('m')\nHfApi().list_models()",
    "from huggingface_hub import InferenceClient\ndef f(c: InferenceClient | None) -> list[InferenceClient]: return [c]",
    "from transformers import AutoConfig, AutoTokenizer\nAutoTokenizer.from_pretrained('m').encode('x')",
    "from transformers import AutoModelForCausalLM, Trainer\n"
    "Trainer(model=AutoModelForCausalLM.from_pretrained('m')).train()",
    "from agents import Agent, function_tool\n@function_tool\ndef t(): return 1\na = Agent(name='x', tools=[t])",
    "from autogen_core.models import UserMessage\nUserMessage(content='x', source='y')",
    "from pydantic_ai import ModelRetry, RunContext\ndef f(c: RunContext): raise ModelRetry('x')",
    "from llama_index.core.llms import ChatMessage\nChatMessage(role='user')",
    "from haystack import Pipeline\np = Pipeline()\np.run({})",
])
def test_uses_of_ai_libraries_that_run_no_model_are_not_listed(check, code):
    assert check(app=code).unchecked == []


OWN_RUNNER = "class Runner:\n    @staticmethod\n    def run(q): return q\n"


@pytest.mark.parametrize("files", [
    {"agents.py": OWN_RUNNER, "app.py": "from agents import Runner\nRunner.run('x')"},
    {"back/agents.py": OWN_RUNNER, "back/app.py": "from agents import Runner\nRunner.run('x')"},
    {"back/agents.py": OWN_RUNNER, "back/app.py": "import agents\nagents.Runner.run('x')"},
    {"back/agents/__init__.py": "from .base import *", "back/agents/base.py": OWN_RUNNER,
     "back/app.py": "from agents import Runner\nRunner.run('x')"},
    {"back/ollama.py": "def ask(q): return q", "back/app.py": "import ollama\nollama.ask('x')"},
])
def test_the_projects_own_module_is_not_taken_for_a_library_in_any_folder(tmp_path, files):
    write(tmp_path, files)
    assert scan(tmp_path).unchecked == []


def test_a_folder_named_like_a_library_does_not_hide_the_library(tmp_path):
    write(tmp_path, {"agents/__init__.py": "", "agents/go.py": "from agents import Runner\nRunner.run_sync(1, 'x')"})
    assert places(scan(tmp_path)) == {("agents/go.py", 2, "OpenAI Agents SDK")}


def write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
