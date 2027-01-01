"""Tracing switched on once for the whole app, which rule 4 credits only if it plainly records the call."""

import pytest

from airworthy.scanner import scan

ON = """from openinference.instrumentation.openai import OpenAIInstrumentor
from phoenix.otel import register
register()
OpenAIInstrumentor().instrument()
"""
OTEL = """from opentelemetry import trace
from opentelemetry.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
provider = TracerProvider()
"""
BOT = """from openai import OpenAI
client = OpenAI(timeout=20)
def ask(q): return client.chat.completions.create(model='m', messages=q, max_tokens=5)
"""
RUN = "ask('hi')\n"
IN_A_FUNCTION = ON.replace("register()\nOpen", "def setup():\n    register()\n    Open")


def judge(folder, files):
    for name, code in files.items():
        (folder / name).write_text(code, encoding="utf-8")
    result = scan(folder)
    assert result.ai_calls and not result.unread
    found = [f for f in result.findings if f.rule_id == 4]
    return "ok" if not found else "possible" if all(f.possible for f in found) else "certain"


@pytest.mark.parametrize("expected, files", [
    ("ok", {"app.py": ON + BOT + RUN}),
    ("ok", {"app.py": IN_A_FUNCTION + "setup()\n" + BOT + RUN}),
    ("ok", {"app.py": OTEL + "provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))\n"
            "OpenAIInstrumentor().instrument(tracer_provider=provider)\n" + BOT + RUN}),
    # Nothing exports the records.
    ("possible", {"app.py": OTEL + "OpenAIInstrumentor().instrument(tracer_provider=provider)\n" + BOT + RUN}),
    ("possible", {"app.py": ON.replace("register()\n", "") + BOT + RUN}),
    # The new processor takes the place of the one that exports.
    ("possible", {"app.py": "from quiet import Quiet\n" + BOT
                  + ON.replace("register()\n", "register().add_span_processor(Quiet())\n") + RUN}),
    # It may not be on when the call is made.
    ("possible", {"app.py": IN_A_FUNCTION + BOT + RUN}),
    ("possible", {"app.py": "import os\n" + ON.replace("\nOpen", "\nif os.getenv('T'): Open") + BOT + RUN}),
    ("possible", {"app.py": BOT + RUN + ON + RUN}),
    ("possible", {"app.py": ON + BOT + RUN + "OpenAIInstrumentor().uninstrument()\n" + RUN}),
    # One instrumentor does not record another library.
    ("possible", {"app.py": ON + BOT.replace("openai", "groq").replace("OpenAI", "Groq") + RUN}),
    # Each way to start the app counts.
    ("ok", {"main.py": ON + "from bot import ask\n" + RUN, "bot.py": BOT}),
    ("possible", {"main.py": ON + "from bot import ask\n" + RUN, "bot.py": BOT,
                  "nightly.py": "from bot import ask\n" + RUN}),
    ("possible", {"app.py": BOT + "from flask import Flask\napp = Flask('a')\nif __name__ == '__main__':\n    "
                  + ON.strip().replace("\n", "\n    ") + "\n    app.run()\n"}),
])
def test_only_tracing_that_is_plainly_on_is_credited(tmp_path, expected, files):
    assert judge(tmp_path, files) == expected


def test_fix_adds_no_logging_to_a_call_that_tracing_records(tmp_path):
    (tmp_path / "app.py").write_text(ON + BOT + RUN, encoding="utf-8")
    assert not [f for f in scan(tmp_path).findings if f.edit and f.edit.kind == "logging"]
