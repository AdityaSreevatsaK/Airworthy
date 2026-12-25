"""One place for model names, limits and keys."""

import os

CHAT_MODEL = "gpt-4o-mini"
FAST_MODEL = "llama-3.3-70b-versatile"
TIMEOUT_SECONDS = 20
MAX_ANSWER_TOKENS = 600
AGENT_STEPS = 12


def key(name):
    return os.environ[name]
