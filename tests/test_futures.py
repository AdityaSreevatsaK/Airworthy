"""`future.result(timeout=...)` counts as a time limit only if it frees whoever waits for the AI call."""

import pytest

from airworthy.scanner import scan

HEAD = """from concurrent.futures import ThreadPoolExecutor, TimeoutError
from openai import OpenAI
client = OpenAI()
pool = ThreadPoolExecutor()
def ask(q): return client.chat.completions.create(model='m', messages=q, max_tokens=5)
def answer(q):
"""


@pytest.mark.parametrize("expected, body", [
    ("ok", "return pool.submit(ask, q).result(timeout=20)"),
    ("certain", "return pool.submit(ask, q).result()"),
    ("certain", "return pool.submit(ask, q).result(timeout=20)\nask(1)"),
    # Leaving the block waits for the thread.
    ("certain", "with ThreadPoolExecutor() as pool: return pool.submit(ask, q).result(timeout=20)"),
    ("possible", "with ThreadPoolExecutor() as pool:\n        try: return pool.submit(ask, q).result(timeout=20)\n"
                 "        except TimeoutError: print('slow')"),
    ("certain", "pool = ThreadPoolExecutor()\n    try: return pool.submit(ask, q).result(timeout=20)\n"
                "    finally: pool.shutdown()"),
    ("ok", "pool = ThreadPoolExecutor()\n    try: return pool.submit(ask, q).result(timeout=20)\n"
           "    finally: pool.shutdown(wait=False)"),
    # Other code may shut the executor down, and wait.
    ("possible", "own = ThreadPoolExecutor()\n    try: return own.submit(ask, q).result(timeout=20)\n"
                 "    finally: stop(own)\ndef stop(executor): executor.shutdown()"),
    ("possible", "try: return pool.submit(ask, q).result(timeout=20)\n    finally: close()\n"
                 "def close(): pool.shutdown()"),
    # Asking again and again is no limit.
    ("possible", "f = pool.submit(ask, q)\n    while True:\n        try: return f.result(timeout=1)\n"
                 "        except TimeoutError: print('waiting')"),
])
def test_a_limit_on_the_wait_for_a_future(tmp_path, expected, body):
    (tmp_path / "app.py").write_text(HEAD + "    " + body + "\n", encoding="utf-8")
    found = [f for f in scan(tmp_path).findings if f.rule_id == 1]
    assert ("ok" if not found else "possible" if found[0].possible else "certain") == expected
