"""Odd but valid code must not stop a scan, and unclear clients must not be wrapped for logging."""

import ast
import itertools
import subprocess
import sys

import pytest

from airworthy.analysis import Project
from airworthy.scanner import scan
from airworthy.source import SourceFile

IMPORTS = "from openai import OpenAI, AsyncOpenAI\nfrom langchain_openai import ChatOpenAI\n"
HEAD = IMPORTS + "client = OpenAI(timeout=20)\n"
CALL = "client.chat.completions.create(model='gpt-4o', messages=messages, max_tokens=5)\n"


def _callers(layers, times):
    code = HEAD + "def f0(messages):\n    return " + CALL
    for layer in range(1, layers + 1):
        code += f"def f{layer}(q):\n" + f"    f{layer - 1}(q)\n" * times
    return code


# Each took from several seconds to longer than anyone would wait, or ended the scan with an error.
REPEATED = {
    "messages": HEAD + "messages = []\n" + ("messages = messages + [{'role': 'user', 'content': q}]\n" + CALL) * 200,
    "chain": HEAD + "chain = ChatOpenAI()\n" + "chain = chain | step\n" * 90 + "chain.invoke('x')\n",
    "callers": _callers(layers=6, times=60),
    "strings": HEAD + "messages = " + " + ".join(["'some words'"] * 1500) + "\n" + CALL,
}


@pytest.mark.parametrize("name", REPEATED)
def test_repeated_code_is_scanned_in_reasonable_time(tmp_path, name):
    (tmp_path / "app.py").write_text(REPEATED[name], encoding="utf-8")
    code = "import sys; from pathlib import Path; from airworthy.scanner import scan; print(scan(Path(sys.argv[1])).ai_calls)"
    # A separate process, so that a hang fails this test instead of stopping the whole run.
    # Each takes well under a second. The limit is generous, for slow or busy computers.
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr[-500:]
    assert int(done.stdout) == (200 if name == "messages" else 1)


def test_a_file_too_deep_to_read_is_listed_and_the_others_are_still_checked(tmp_path):
    (tmp_path / "deep.py").write_text(HEAD + "x = " + " + ".join(["'a'"] * 50_000) + "\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(HEAD + CALL, encoding="utf-8")
    result = scan(tmp_path)
    assert [s.rel for s in result.unread] == ["deep.py"] and result.ai_calls == 1
    assert result.grade.letter not in "AB"


ASK = "def ask():\n    return client.chat.completions.create(model='m', messages=[])\n"
AWAIT = "async def ask():\n    return await client.chat.completions.create(model='m', messages=[])\n"
EITHER = "if x:\n    client = AsyncOpenAI()\nelse:\n    client = OpenAI()\n"
SELF_ASK = "    def ask(self):\n        return self.client.chat.completions.create(model='m', messages=[])\n"
INIT = "    def __init__(self):\n        self.client = "
FACTORY = "def get(x):\n    if x:\n        return AsyncOpenAI()\n    return OpenAI()\n"


@pytest.mark.parametrize("wrapper, code", [
    (None, IMPORTS + EITHER + ASK),
    (None, IMPORTS + FACTORY + "client = get(0).with_options(timeout=5)\n" + ASK),
    (None, HEAD + "def go():\n    global client\n    client = AsyncOpenAI()\n" + ASK),
    (None, HEAD + "def ask(client=None):\n    client = client or OpenAI()\n    return " + CALL),
    (None, "from shared import client\n" + ASK),
    (None, IMPORTS + "class A:\n" + INIT + "OpenAI()\n" + SELF_ASK + "class B(A):\n" + INIT + "AsyncOpenAI()\n"),
    (None, HEAD + AWAIT),  # the client that was found is not an async one
    ("logged_call", HEAD + ASK),
    ("logged_call", IMPORTS + "client = None\nclient = OpenAI()\nclient = client.with_options(timeout=5)\n" + ASK),
    ("logged_acall", IMPORTS + "client = AsyncOpenAI() if x else AsyncOpenAI(timeout=5)\n" + AWAIT),
    ("logged_call", IMPORTS + "class A:\n" + INIT + "AsyncOpenAI()\nclass B(A):\n" + INIT + "OpenAI()\n" + SELF_ASK),
])
def test_logging_is_offered_only_when_sync_or_async_is_clear(tmp_path, wrapper, code):
    (tmp_path / "app.py").write_text(code, encoding="utf-8")
    (tmp_path / "shared.py").write_text(IMPORTS + EITHER, encoding="utf-8")
    [finding] = [f for f in scan(tmp_path).findings if f.rule_id == 4]
    assert (finding.edit.wrapper if finding.edit else None) == wrapper
    assert finding.edit or finding.manual_reason


def test_what_a_name_refers_to_does_not_depend_on_what_was_asked_first():
    code = HEAD + (
        "def f(): return g() if x else a\ndef g(): return f().with_options(timeout=1) or AsyncOpenAI()\n"
        "a = b\nb = f() or a\nb = a.with_options(max_retries=1)\n"
    )
    names = ["a", "b", "f()", "g()"]
    seen = set()
    for order in itertools.permutations(names):
        project = Project([SourceFile(None, "app.py", text=code, tree=ast.parse(code))])
        module = project.modules[0]
        asked = {n: ast.parse(n, mode="eval").body for n in order}
        for expr in asked.values():  # as if written at the end of the file
            for node in ast.walk(expr):
                module.parents[node] = module.scopes[node] = module.tree
        found = {n: project.resolve(module, e) for n, e in asked.items()}
        seen.add(tuple((t.is_async, t.certain, t.origin.lineno, tuple(c.lineno for c in t.layers))
                       for t in (found[n] for n in names)))
    assert len(seen) == 1
