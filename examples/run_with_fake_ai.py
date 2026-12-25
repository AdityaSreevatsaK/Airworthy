"""Runs an example app with a fake AI: no network, no key, no cost.

    python examples/run_with_fake_ai.py demo/messy_app [--fail]

The app uses the real OpenAI, Groq and LangChain libraries, so their argument
checks still apply. Only the last step, sending the request, is replaced here.
With --fail, every request gets a server error that repeats the prompt, to show
that the logs still leave it out.
"""

import importlib
import json
import os
import runpy
import socket
import sys
from pathlib import Path


def fake_body(request):
    sent = json.loads(request.content)
    last = sent["messages"][-1]["content"]
    return {
        "id": "fake-1",
        "object": "chat.completion",
        "created": 0,
        "model": sent["model"],
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": f"[fake answer to {len(last)} characters]"},
        }],
        "usage": {"prompt_tokens": len(last) // 4, "completion_tokens": 7, "total_tokens": len(last) // 4 + 7},
    }


def install(fail=False):
    def respond(module, request):
        if fail:
            detail = {"error": {"message": f"could not process: {request.content.decode()}"}}
            return module.Response(400, json=detail, request=request)
        return module.Response(200, json=fake_body(request), request=request)

    for name in ("httpx", "httpx2"):  # the SDKs use one or the other, depending on version
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue

        def send(self, request, _module=module, **kwargs):
            return respond(_module, request)

        async def asend(self, request, _module=module, **kwargs):
            return respond(_module, request)

        module.Client.send = send
        module.AsyncClient.send = asend


def block_network():
    def refuse(*args, **kwargs):
        raise RuntimeError("the demo tried to use the network")

    socket.create_connection = refuse
    socket.getaddrinfo = refuse


def main():
    app = Path(sys.argv[1]).resolve()
    os.environ["LANGSMITH_TRACING"] = "false"
    install(fail="--fail" in sys.argv[2:])
    block_network()
    sys.path.insert(0, str(app))
    sys.argv = [str(app / "main.py")]
    runpy.run_path(str(app / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
