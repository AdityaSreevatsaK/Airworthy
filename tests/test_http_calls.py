"""Requests sent straight to an AI service must be named, and other web requests must not be."""

import pytest

from airworthy.scanner import scan


def listed(tmp_path, code):
    (tmp_path / "app.py").write_text(code, encoding="utf-8")
    result = scan(tmp_path)
    assert all("goes straight to an AI service" in u.reason for u in result.unchecked)
    return {u.line for u in result.unchecked}


@pytest.mark.parametrize("code", [
    "import requests\nURL = 'https://api.openai.com/v1/chat/completions'\ndef f(q): return requests.post(URL, json=q)",
    "import httpx\nasync def f(name):\n    async with httpx.AsyncClient() as c:\n"
    "        await c.post(f'https://{name}.openai.azure.com/openai/deployments/d/chat/completions?api-version=1')",
    "import requests\ndef f(region, m):\n"
    "    requests.post(f'https://bedrock-runtime.{region}.amazonaws.com/model/{m}/invoke')",
    "import os, requests\nclass L:\n    def __init__(self, base=None):\n"
    "        self.base = base or os.getenv('OLLAMA_URL', 'http://localhost:11434')\n"
    "    def f(self): return requests.post(f'{self.base}/api/chat')",
    "import requests\ns = requests.Session()\ns.request('POST', url='https://api.groq.com/openai/v1/chat/completions')",
    "import httpx\nc = httpx.Client(base_url='https://api.anthropic.com')\nc.post('/v1/messages')",
    "import httpx\nwith httpx.stream('POST', 'https://api.openai.com/v1/responses') as r: print(r)",
    "import asyncio, requests\nasyncio.to_thread(requests.post, 'https://api.mistral.ai/v1/chat/completions')",
    "import httpx\nasync def f(client): await client.post('https://openrouter.ai/api/v1/chat/completions')",
])
def test_a_request_that_runs_a_model_is_listed(tmp_path, code):
    assert listed(tmp_path, code) == {len(code.splitlines())}


def test_other_requests_are_not_listed(tmp_path):
    assert listed(tmp_path, """import requests, httpx
requests.post('https://hooks.slack.com/x', json={})
requests.post('http://localhost:8000/chat')
requests.post('https://example.com/?next=https://api.openai.com/v1/responses')
requests.post('https://api.openai.com.example.com/v1/responses')
requests.get('https://api.openai.com/v1/models')
requests.post('https://api.openai.com/v1/files')
requests.post('https://api.anthropic.com/v1/messages/count_tokens')
requests.post('http://localhost:11434/api/pull')
requests.post('https://x.cognitiveservices.azure.com/vision/v3/analyze')
httpx.Client(base_url='https://api.openai.com/v1').get('/models')
def f(url): return requests.post(url)
""") == set()


def test_an_address_that_depends_on_itself_is_followed_once(tmp_path):
    joined = "url = url + url\n" * 30
    code = f"import requests\nurl = 'https://api.openai.com/v1/responses'\n{joined}requests.post(url)"
    assert listed(tmp_path, code) == {33}
