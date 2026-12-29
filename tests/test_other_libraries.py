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
    ("litellm", "from litellm import acompletion as go\nasync def f(): return await go(model='m')"),
    ("litellm", "try:\n    import litellm\nexcept ImportError:\n    litellm = None\n"
                "def f(): return litellm.completion(model='m')"),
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
