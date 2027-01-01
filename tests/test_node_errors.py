"""Errors handled inside the nodes of a LangGraph graph, which rule 2 credits to `graph.invoke` only if all can be seen."""

import pytest

from airworthy.scanner import scan

PROVIDERS = """import json
from urllib import request
class ProviderError(RuntimeError): pass
class Offline:
    def generate(self, prompt): return 'sample: ' + prompt
class Local:
    def generate(self, prompt):
        try:
            with request.urlopen('http://localhost', timeout=9) as answer:
                return json.loads(answer.read())['text']
        except (OSError, ValueError) as error:
            raise ProviderError('no answer') from error
class Cloud:
    def __init__(self, model): self.model = model
    def generate(self, prompt):
        try:
            return self.model.invoke(prompt).content
        except Exception as error:
            raise ProviderError('no answer') from error
def get_provider(name):
    if name == 'offline': return Offline()
    if name == 'local': return Local()
    from langchain_openai import ChatOpenAI
    return Cloud(ChatOpenAI(timeout=9, max_tokens=9))
"""
FLOW = """from langgraph.graph import END, START, StateGraph
from providers import get_provider
def plan(state): return {'topic': state['question'].strip()}
def choose(state): return 'respond' if state.get('topic') else END
def respond(state):
    provider = get_provider('cloud')
    return {'answer': provider.generate(state['topic'])}
def build():
    builder = StateGraph(dict)
    builder.add_node('plan', plan)
    builder.add_node('respond', respond)
    builder.add_edge(START, 'plan')
    builder.add_conditional_edges('plan', choose, {'respond': 'respond', END: END})
    return builder.compile()
graph = build()
"""
MAIN = """from flow import graph
from providers import ProviderError
def ask(question):
    try:
        return graph.invoke({'question': question})
    except ProviderError:
        return 'Sorry, try again later.'
"""
SDK = "from openai import APIError, OpenAI, RateLimitError\nclient = OpenAI(timeout=9)\n"
CREATE = "client.chat.completions.create(model='m', messages=[], max_tokens=9)"
CATCH = "    except ProviderError:\n        return 'Sorry, try again later.'\n"


def reported(folder, *changes):
    """Whether rule 2 reports `graph.invoke`, after changes to the app: which file, and what to replace in it."""
    files = {"providers.py": PROVIDERS, "flow.py": FLOW, "main.py": MAIN}
    for name, old, new in changes:
        assert old in files[name]
        files[name] = files[name].replace(old, new)
    for name, code in files.items():
        compile(code, name, "exec")
        (folder / name).write_text(code, encoding="utf-8")
    result = scan(folder)
    assert result.ai_calls and not result.unread
    return any(f.rule_id == 2 and f.file == "main.py" for f in result.findings)


def plan(body, before=""):
    """Gives the first node another body."""
    return "flow.py", "def plan(state): return {'topic': state['question'].strip()}\n", f"{before}def plan(state):\n{body}"


@pytest.mark.parametrize("changes", [
    [],
    [plan(f"    try: return {{'topic': {CREATE}}}\n    except APIError: return {{'topic': ''}}\n", SDK)],
    # Nothing can go wrong outside the nodes, so the caller needs no handling.
    [("main.py", CATCH, "    finally:\n        print('done')\n"),
     ("providers.py", "            raise ProviderError('no answer') from error", "            return 'Sorry.'")],
    [("main.py", "def ask", "async def ask"), ("main.py", "graph.invoke", "await graph.ainvoke"),
     ("flow.py", "def respond", "async def respond")],
], ids=["converted", "sdk", "fallback", "async"])
def test_credits_errors_that_are_handled_in_the_nodes_or_by_the_caller(tmp_path, changes):
    assert not reported(tmp_path, *changes)


@pytest.mark.parametrize("changes", [
    [plan(f"    return {{'topic': {CREATE}}}\n", SDK)],
    [plan(f"    try: return {{'topic': {CREATE}}}\n    except RateLimitError: return {{}}\n", SDK)],
    [plan(f"    try: return {{'topic': {CREATE}}}\n    except APIError: raise\n", SDK)],
    [plan(f"    try: return {{'topic': {CREATE}}}\n    except APIError: pass\n", SDK)],
    [plan(f"    try: return {{'topic': {CREATE}}}\n    finally: return {{}}\n", SDK)],
    [("flow.py", "def choose(state): return", SDK + f"def choose(state): return {CREATE} and")],
    [("main.py", "except ProviderError", "except ValueError")],
    [("main.py", CATCH, "    except ProviderError:\n        raise\n")],
    [("main.py", CATCH, "    except ProviderError:\n        pass\n")],
    [("providers.py", "except Exception as error", "except ValueError as error")],
    [("providers.py", "except (OSError, ValueError)", "except ValueError")],
    # Another way out of the provider than the error that the caller catches.
    [("providers.py", "        except Exception as error:\n", "        except TimeoutError:\n            raise\n"
      "        except Exception as error:\n")],
    [("providers.py", "return Offline()", "return registry.make()"), ("providers.py", "import json", "import json, registry")],
    [("providers.py", "def get_provider(name):", "@cached\ndef get_provider(name):"),
     ("providers.py", "import json", "import json\nfrom tools import cached")],
    [plan("    return {'topic': rewrite(state['question'])}\n", "from tools import rewrite\n")],
    [plan("    return {'topic': state['store'].search('topic')}\n")],
    [plan("    return {'topic': list(map(rewrite, state['question']))}\n", SDK + f"def rewrite(q): return {CREATE}\n")],
    [("flow.py", "builder.add_node('plan', plan)", "builder.add_node('plan', make_node())"),
     ("flow.py", "def choose", "def make_node(): return plan\ndef choose")],
    [("main.py", "graph.invoke", "graph.stream")],
    [("flow.py", "graph = build()\n", "graph = build()\nif remote: graph = remote.load()\n"),
     ("flow.py", "def plan", "import remote\ndef plan")],
], ids=[
    "unhandled", "some errors", "raised again", "ignored", "dropped", "router", "unrelated", "caller raises again",
    "caller ignores", "provider catches another error", "network", "second way out", "unknown provider",
    "unknown decorator", "unknown function", "unknown object", "handed on", "unknown node", "stream", "other graph",
])
def test_still_reports_a_graph_with_errors_that_are_not_handled_or_cannot_be_followed(tmp_path, changes):
    assert reported(tmp_path, *changes)
