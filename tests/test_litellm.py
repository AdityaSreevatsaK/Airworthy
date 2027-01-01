"""litellm: only completion and acompletion are checked, and nothing it does may be credited or missed on a guess."""

import pytest

from airworthy.scanner import scan

CALL = "litellm.completion(model='gpt-4o', messages=q, timeout=5, max_tokens=9)"


@pytest.fixture
def check(tmp_path):
    def run(code, **others):
        for name, text in {"app": code, **others}.items():
            (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
        return scan(tmp_path)

    return run


def found(result, *rules):
    """The findings of some rules: how sure each is, and whether a fix is offered."""
    return [(f.rule_id, "possible" if f.possible else "sure", bool(f.edit)) for f in result.findings if f.rule_id in rules]


@pytest.mark.parametrize("code, calls, listed", [
    ("from litellm import acompletion as go\nasync def f(): return await go(model='m')", 1, set()),
    ("try:\n    import litellm\nexcept ImportError:\n    litellm = None\n"
     "def f(): return litellm.completion(model='m')", 1, set()),
    ("from litellm import completion\ndef f(completion): return completion(model='m')", 0, {1}),
    ("import litellm\nlitellm.completion = traced(litellm.completion)\nlitellm.completion(model='m')", 0, {2, 3}),
    ("import litellm\nclass A:\n    def __init__(self): self.llm = litellm\n"
     "    def f(self): return self.llm.completion(model='m')", 0, {4}),
    ("import litellm\nlitellm.completion(model='m')\nlitellm.Router(model_list=[]).completion(model='m')", 1, {3}),
    ("import litellm\nlitellm.completion(model='m')\nlitellm.completion_with_retries(model='m')", 1, {3}),
    ("import litellm\nlitellm.LiteLLM().chat.completions.create(model='m', messages=[])", 0, {2}),
    ("import litellm\nlitellm.embedding(model='m', input='x')", 0, {2}),
    ("import litellm\nlitellm.completion(model='m')\nrun(litellm)", 1, {3}),
    ("import litellm.exceptions\nfrom helper import run\nrun(litellm)", 0, {3}),
    ("import litellm.exceptions\ntry: pass\nexcept litellm.exceptions.APIError: pass", 0, set()),
])
def test_a_call_is_checked_or_listed_but_never_missed(check, code, calls, listed):
    result = check(code)
    lines = {u.line for u in result.unchecked if "only litellm's" in u.reason or "litellm is" in u.reason}
    assert (result.ai_calls, lines) == (calls, listed)


@pytest.mark.parametrize("setup, options, expected, unchecked", [
    ("", "", [(1, "sure", True)], False),
    ("", ", timeout=None", [(1, "sure", True)], False),
    ("", ", timeout=None, request_timeout=30", [], False),
    ("", ", timeout=httpx.Timeout(None)", [(1, "possible", False)], False),
    ("", ", stream=True", [(1, "sure", False)], False),
    ("", ", stream=True, stream_timeout=5", [], True),
    ("litellm.request_timeout = 30", "", [], True),
    ("os.environ['REQUEST_TIMEOUT'] = '30'", "", [], True),
])
def test_a_time_limit_counts_only_if_every_version_follows_it(check, setup, options, expected, unchecked):
    code = f"import httpx, litellm, os\n{setup}\ndef ask(q): return litellm.completion(model='gpt-4o', messages=q{options})\n"
    result = check(code)
    assert found(result, 1) == expected
    assert any(u.rule_id == 1 for u in result.unchecked) == unchecked


@pytest.mark.parametrize("model, expected", [
    ("'gpt-4o'", [(3, "sure", True)]),
    ("'azure/mine'", [(3, "sure", False)]),
    ("'anthropic/claude-x'", []),
    ("'bedrock/anthropic.claude-x'", [(3, "possible", False)]),
    ("pick()", [(3, "possible", False)]),
])
def test_the_answer_limit_depends_on_the_provider(check, model, expected):
    assert found(check(f"import litellm\nlitellm.completion(model={model}, messages=[])\n"), 3) == expected


@pytest.mark.parametrize("error, caught", [
    ("openai.APIError", True), ("openai.OpenAIError", True), ("litellm.APIError", False),
    ("litellm.exceptions.APIError", False), ("anthropic.APIError", False),
])
def test_litellms_own_base_error_is_not_a_full_catch(check, error, caught):
    code = f"import anthropic, litellm, openai\ndef ask(q):\n    try: return {CALL}\n    except {error}: return None\n"
    assert found(check(code), 2) == ([] if caught else [(2, "possible", False)])


@pytest.mark.parametrize("setup, expected", [
    ("litellm.success_callback = ['langfuse']", []),
    ("litellm.callbacks = []\nlitellm.callbacks.append(log)", []),
    ("litellm.set_verbose = True", ["sure"]),
    ("if DEBUG: litellm.callbacks = [log]", ["possible"]),
    ("litellm.failure_callback = ['sentry']", ["possible"]),
    ("litellm.callbacks = [log]\ndef off(): litellm.callbacks = []", ["possible"]),
])
def test_callbacks_count_as_logging_only_where_plainly_set(check, setup, expected):
    result = check(f"import litellm\nfrom mine import log\n{setup}\ndef ask(q): return {CALL}\n")
    assert [sure for _, sure, _ in found(result, 4)] == expected


@pytest.mark.parametrize("answer, expected", [
    ("return pool.submit(ask, q).result(timeout=5)", []),
    ("with ThreadPoolExecutor() as own: return own.submit(ask, q).result(timeout=5)", ["sure"]),
])
def test_a_limit_on_the_wait_for_a_future_counts(check, answer, expected):
    result = check(
        "from concurrent.futures import ThreadPoolExecutor\nimport litellm\npool = ThreadPoolExecutor()\n"
        f"def ask(q): return litellm.completion(model='gpt-4o', messages=q)\ndef answer(q):\n    {answer}\n"
    )
    assert [sure for _, sure, _ in found(result, 1)] == expected


def test_tracing_of_the_openai_package_may_record_litellm(check):
    result = check(
        "import litellm\nfrom openinference.instrumentation.openai import OpenAIInstrumentor\n"
        f"from phoenix.otel import register as on\non()\nOpenAIInstrumentor().instrument()\ndef ask(q): return {CALL}\nask(1)\n"
    )
    assert [sure for _, sure, _ in found(result, 4)] == ["possible"]
