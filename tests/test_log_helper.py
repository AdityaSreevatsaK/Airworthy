"""The logging helper copied into apps: one line per AI call, whatever state the app is in.

Most of it depends on what a process has done so far, so these tests start new ones.
"""

import ast
import json
import subprocess
import sys

import pytest

from airworthy.fixer import helper_text

THREADS = '''
import sys, threading
def together(count, work):
    sys.setswitchinterval(1e-6)
    gate = threading.Barrier(count)
    def run():
        gate.wait()
        work()
    threads = [threading.Thread(target=run) for _ in range(count)]
    [t.start() for t in threads]
    [t.join() for t in threads]
'''
CHAIN = '''
import asyncio
from airworthy_log import logged_call, logged_acall
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
def chain():
    usage = {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
    answer = AIMessage("SECRET", usage_metadata=usage, response_metadata={"model_name": "real"})
    return GenericFakeChatModel(messages=iter([answer])) | RunnableLambda(lambda m: m.content)
'''


@pytest.fixture
def run(tmp_path):
    (tmp_path / "airworthy_log.py").write_text(helper_text(), encoding="utf-8")

    def start(code):
        (tmp_path / "app.py").write_text(code, encoding="utf-8")
        done = subprocess.run([sys.executable, "-B", "app.py"], cwd=tmp_path, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done

    return start


def records(text):
    parse = json.JSONDecoder().raw_decode  # allows for text after the record
    return [parse(line[line.index("{"):])[0] for line in text.splitlines() if '"ai_call"' in line]


def test_the_helper_imports_only_the_standard_library():
    imported = set()
    for node in ast.walk(ast.parse(helper_text())):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert imported <= sys.stdlib_module_names - {"importlib"}


@pytest.mark.parametrize("first_calls, count", [
    ("logged_call(chain().invoke, 'q')", 1),
    ("asyncio.run(logged_acall(chain().ainvoke, 'q'))", 1),
    ("together(8, lambda: logged_call(chain().invoke, 'q'))\n"
     "import airworthy_log\nfrom langchain_core.tracers import context\n"
     "assert sum(hook[0] is airworthy_log._langchain_usage for hook in context._configure_hooks) == 1", 8),
])
def test_tokens_inside_a_chain_are_counted_from_the_first_call(run, first_calls, count):
    printed = run(THREADS + CHAIN + first_calls).stderr
    found = [(r["model"], r["input_tokens"], r["output_tokens"]) for r in records(printed)]
    assert found == [("real", 3, 4)] * count
    assert "SECRET" not in printed


def test_each_call_is_written_once_when_logging_is_set_up_late(run):
    printed = run(THREADS + '''
import logging
from airworthy_log import logged_call
together(16, lambda: logged_call(lambda **_: None, model="before"))
logging.basicConfig(format="app: %(message)s")
logged_call(lambda **_: None, model="after")
''').stderr
    assert [r["model"] for r in records(printed)] == ["before"] * 16 + ["after"]
    assert printed.splitlines()[-1].startswith("app: ")


def test_awkward_errors_are_recorded_and_stay_private(run):
    printed = run('''
import logging
from airworthy_log import logged_call
class Awkward(Exception):
    @property
    def status_code(self): raise RuntimeError("SECRET")
def fail(**_): raise Awkward("SECRET")
def attempt():
    try: logged_call(fail, model="m")
    except Awkward as error: return error
attempt()
class Full(logging.Handler):
    def emit(self, record):
        try: raise OSError("disk full")
        except OSError: self.handleError(record)
logging.getLogger("airworthy.calls").addHandler(Full())
earlier = ValueError("SECRET")
try: raise earlier
except ValueError:
    assert attempt().__context__ is earlier  # the app still sees the whole chain
''').stderr
    first = records(printed)[0]
    assert (first["error_type"], first["status_code"]) == ("Awkward", None)
    assert "disk full" in printed and "SECRET" not in printed.replace('Error("SECRET")', "")
