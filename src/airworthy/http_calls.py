"""Finds requests sent straight to an AI service with `requests` or `httpx`, so that the report can name them.

A request counts only if the code shows that it is a POST to the address of a well-known AI service. An address may
be put together from constants, f-strings and defaults; the parts that cannot be seen are left open.
"""

from __future__ import annotations

import ast
import itertools
import re

from .analysis import SAFEGUARDS, Module, Project, attr_name, keyword
from .findings import Unchecked
from .other_libraries import Tracer
from .values import Values

_PACKAGES = ("requests", "httpx")
_REASON = "this request goes straight to an AI service, not through a supported library, so it was not checked"
_GAP = "\0"  # a part of an address that cannot be seen
_MAX_ADDRESSES = 20
_MAX_DEPTH = 40  # names and texts followed one inside another

_REQUEST = re.compile(
    r"(requests|httpx)\.(\w+\.)*((sessions?\(\)|Session\(\)|(Async)?Client\((?P<bases>[^()]*)\))\.)?"
    r"(?P<method>post|request|stream)"
)
_CLIENT = re.compile(r"httpx\.(Async)?Client")
_ADDRESS = re.compile(r"https?://(?P<host>[^/?#]*)(?P<path>[^?#]*)", re.IGNORECASE)
_HOSTS = re.compile(
    r"((\w+\.)?api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com|"
    r"([\w\0-]+-)?aiplatform\.googleapis\.com|bedrock-(agent-)?runtime(-fips)?\.[\w\0-]+\.amazonaws\.com|"
    r"[\w\0.-]+\.(openai|cognitiveservices|services\.ai|models\.ai|inference\.ai)\.azure\.com|models\.github\.ai|"
    r"(api|codestral)\.mistral\.ai|api\.cohere\.(ai|com)|api\.groq\.com|api\.together\.(ai|xyz)|"
    r"api\.fireworks\.ai|api\.deepseek\.com|api\.perplexity\.ai|openrouter\.ai|api\.x\.ai|api\.replicate\.com|"
    r"api\.cerebras\.ai|integrate\.api\.nvidia\.com|(api-inference|router)\.huggingface\.co|"
    r"[\w\0.-]+\.endpoints\.huggingface\.cloud|ollama\.com)(:\d+)?|"
    r"[^:]+:11434",  # Ollama's own port, wherever it runs
    re.IGNORECASE,
)
# Hosts that also offer services without a language model, and what the path of an AI call has there.
_SHARED_HOSTS = re.compile(r"cognitiveservices|aiplatform", re.IGNORECASE)
_AI_PATH = re.compile(
    r"/openai/|/chat/completions|:(generate|streamGenerate|embed)Content|:(r|streamR)awPredict|:predict"
)
# Requests to an AI service that run no model, such as uploading a file or counting tokens.
_NO_MODEL = re.compile(
    r"[/:](files|uploads?|fine[-_]?tun\w*|vector_stores|containers|evals|assistants|organizations?|keys|auth|credits|"
    r"datasets|connectors|libraries|webhooks|trainings|realtime|cachedContents|tunedModels|(de)?tokenize|"
    r"count_?tokens|input_tokens|compute_?tokens|cancel|check-api-key|pull|push|create|copy|delete|show|blobs)(/|$)|"
    r"/(models|conversations|agents)/?$|/threads(/[^/]+(/messages)?)?/?$",
    re.IGNORECASE,
)


def find_http_calls(project: Project) -> list[Unchecked]:
    values = Values(project)
    found = []
    for module in project.app_modules:
        if any(origin.split(".")[0] in _PACKAGES for options in module.import_options.values() for origin in options):
            lines = _HttpTracer(project, module, values).requests()
            found += [Unchecked(rule, module.rel, line, _REASON) for line in sorted(lines) for rule in SAFEGUARDS]
    return found


class _HttpTracer(Tracer):
    """Follows `requests` and `httpx` in one file. The path of an httpx client keeps its AI base addresses."""

    def __init__(self, project: Project, module: Module, values: Values) -> None:
        super().__init__(project, module, _PACKAGES)
        self.values = values
        self._known: dict[ast.AST, list[str]] = {}
        self._deep = 0

    def requests(self) -> set[int]:
        """The lines of the requests that run a model."""
        return {
            node.lineno for node in self.module.nodes if isinstance(node, ast.Call)
            and (self._sends(node, node.func, node.args) or any(
                # as in `asyncio.to_thread(requests.post, URL)`
                isinstance(given, (ast.Name, ast.Attribute)) and self._sends(node, given, node.args[place + 1:])
                for place, given in enumerate(node.args)
            ))
        }

    def _sends(self, call: ast.Call, func: ast.expr, args: list[ast.expr]) -> bool:
        paths = self.paths(func)
        if not paths and func is call.func and attr_name(call) == "post":
            # A client out of sight, as in `session.post("https://api.openai.com/...")`: the address says enough.
            return self._is_ai(keyword(call, "url") or next(iter(args), None), [""])
        for path in paths:
            request = _REQUEST.fullmatch(path)
            if request is None or self._is_own(path):
                continue
            places = args
            if request["method"] != "post":
                method = keyword(call, "method") or next(iter(args), None)
                if method is None or "POST" not in {text.upper() for text in self._texts(method)}:
                    continue
                places = args if keyword(call, "method") else args[1:]
            if self._is_ai(keyword(call, "url") or next(iter(places), None), ["", *(request["bases"] or "").split()]):
                return True
        return False

    def _is_ai(self, address: ast.expr | None, bases: list[str]) -> bool:
        if address is None:
            return False
        for text in self._texts(address):
            if "://" in text:
                options = [text]
            else:
                options = [_join(base, text) for base in bases if base]
            if any(_runs_a_model(option) for option in options):
                return True
        return False

    def _detail(self, path: str, call: ast.Call) -> str:
        base = keyword(call, "base_url") if _CLIENT.fullmatch(path) else None
        texts = self._texts(base) if base is not None else []
        return " ".join(t for t in texts if _host_of(t) is not None and not re.search(r"[\s()]", t))

    def _texts(self, expr: ast.AST, module: Module | None = None) -> list[str]:
        """The texts an expression may give, with a gap for what cannot be seen or depends on itself."""
        if expr not in self._known:
            if self._deep >= _MAX_DEPTH:
                return [_GAP]
            self._known[expr] = [_GAP]
            self._deep += 1
            self._known[expr] = self._read(expr, module or self.module)
            self._deep -= 1
        return self._known[expr]

    def _joined(self, parts: list[ast.AST], module: Module) -> list[str]:
        options = itertools.product(*(self._texts(part, module) for part in parts))
        return ["".join(texts) for texts in itertools.islice(options, _MAX_ADDRESSES)]

    def _read(self, expr: ast.AST, module: Module) -> list[str]:
        if isinstance(expr, ast.Constant):
            return [str(expr.value)]
        if isinstance(expr, ast.JoinedStr):
            return self._joined(expr.values, module)
        if isinstance(expr, ast.FormattedValue):
            return self._texts(expr.value, module)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            parts = []
            while isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
                parts.insert(0, expr.right)
                expr = expr.left
            return self._joined([expr, *parts], module)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mod):
            return [re.sub(r"%\w", _GAP, text) for text in self._texts(expr.left, module)]
        if isinstance(expr, ast.Call):
            return self._from_call(expr, module)
        found: list[str] = []
        for place in self.values.written(module, expr):
            followed = place is not None and place[1] is not expr
            found += self._texts(place[1], place[0]) if followed else [_GAP]
        return sorted(dict.fromkeys(found), key=lambda text: _host_of(text) is None)[:_MAX_ADDRESSES]

    def _from_call(self, call: ast.Call, module: Module) -> list[str]:
        name = attr_name(call)
        default = keyword(call, "default") or (call.args[1] if len(call.args) > 1 else None)
        if name in ("getenv", "get") and default is not None:
            return self._texts(default, module)  # os.getenv("OLLAMA_URL", "http://localhost:11434")
        if name in ("str", "URL") and len(call.args) == 1:
            return self._texts(call.args[0], module)
        if name == "urljoin" and len(call.args) == 2:
            bases, ends = (self._texts(arg, module) for arg in call.args)
            return [end if "://" in end else _join(base, end) for base in bases for end in ends][:_MAX_ADDRESSES]
        if isinstance(call.func, ast.Attribute) and name in ("strip", "rstrip", "lstrip", "removesuffix"):
            return self._texts(call.func.value, module)
        if isinstance(call.func, ast.Attribute) and name == "format":
            return [re.sub(r"\{[^{}]*\}", _GAP, text) for text in self._texts(call.func.value, module)]
        return [_GAP]


def _join(base: str, text: str) -> str:
    return f"{base.rstrip('/')}/{text.lstrip('/')}"


def _host_of(address: str) -> re.Match[str] | None:
    found = _ADDRESS.match(address)
    return found if found is not None and _HOSTS.fullmatch(found["host"]) else None


def _runs_a_model(address: str) -> bool:
    found = _host_of(address)
    if found is None or _NO_MODEL.search(found["path"]):
        return False
    return not _SHARED_HOSTS.search(found["host"]) or bool(_AI_PATH.search(found["path"]))
