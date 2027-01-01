"""Finds AI calls made through libraries that are not supported, so that the report can name them.

The same goes for the parts of litellm that are not checked, which is all but `completion` and `acompletion`.

A call counts only if it can be traced to an import of the library in the same file. What a name stands for
is written as a path, such as `mistralai.Mistral().chat.complete`, and compared with the calls that run
a model.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Set

from .analysis import SAFEGUARDS, Binding, Module, build_module, literal_text
from .findings import Unchecked
from .source import SourceFile, is_python_name

_BEDROCK = "bedrock-runtime"
# Imported package -> (name in the report, the rest of the path of a call that runs a model).
_LIBRARIES = {
    package: (name, re.compile(calls))
    for package, name, calls in (
        (
            "litellm", "litellm",
            r"(\w+\.)*((Router\(\)\.)?(a?(completion|text_completion|responses|embedding|image_generation|"
            r"transcription|speech|moderation|rerank)(_with_retries)?|a?batch_completion\w*)|"
            r"(LiteLLM|Router)\(\)\.chat\.completions\.a?create)",
        ),
        (
            "google.genai", "google-genai",
            r"(client\.)?Client\(\)\.(aio\.)?(models\.(generate_(content|content_stream|images|videos)|"
            r"embed_content|edit_image|upscale_image)|chats\.create\(\)\.send_message(_stream)?|"
            r"interactions\.create|live\.connect)",
        ),
        (
            "google.generativeai", "google.generativeai",
            r"((\w+\.)*GenerativeModel(\.from_cached_content)?\(\)\.(generate_content|start_chat\(\)\.send_message)|"
            r"embed_content)(_async)?",
        ),
        (
            "mistralai", "mistralai",
            r"(\w+\.)*Mistral(Client|AsyncClient)?\(\)\.(chat(_stream)?|embeddings|"
            r"((chat|agents|fim)\.(complete|stream|parse|parse_stream)|embeddings\.create|ocr\.process|"
            r"conversations\.(start|append)(_stream)?)(_async)?)",
        ),
        (
            "cohere", "cohere",
            r"(\w+\.)*(Async)?\w*Client(V2)?\(\)\.(v2\.)?"
            r"(chat|chat_stream|generate|generate_stream|embed|rerank|classify|summarize)",
        ),
        ("ollama", "ollama", r"((Async)?Client\(\)\.)?(chat|generate|embed|embeddings)"),
        (
            "boto3", "boto3 (Amazon Bedrock)",
            rf"((session\.)?Session\(\)\.)?client\({_BEDROCK}\)\."
            r"(converse|converse_stream|invoke_model|invoke_model_with_response_stream)",
        ),
    )
}
# Steps that change the settings of a client or the form of the answer, but not which call is made.
_SAME_CALL = re.compile(r"\.(with_options\(\)|copy\(\)|with_raw_response|with_streaming_response|beta)(?=\.)")
# Imports that only serve to catch errors, such as `ollama.ResponseError` and `litellm.exceptions.Timeout`.
_ERROR_TYPES = re.compile(r"(Error|Exception|Timeout)$|\.(exceptions|errors)(\.|$)")
# What a use of litellm may lead to, besides the calls above: the library itself, or an object that runs models.
_LITELLM_OBJECT = re.compile(r"litellm((\.\w+)*\.(Router|LiteLLM)(\(\))?)?")
_MAX_DEPTH = 40  # names followed one after another; generated code can have far more
_NOTHING: frozenset[str] = frozenset()


def find_other_libraries(sources: list[SourceFile], checked: Set[ast.AST] = frozenset()) -> list[Unchecked]:
    """AI calls made through unsupported libraries, or the import where no call can be followed.

    `checked` holds the litellm calls that the rules look at.
    """
    own = {_top_module(source) for source in sources}
    found = []
    for source in sources:
        if source.tree is None or source.is_test:
            continue
        # An ollama.py that imports ollama means the library, not itself.
        imported = _imported_libraries(source.tree, own - {source.path.stem})
        if not imported:
            continue
        tracer = _Tracer(build_module(source), imported.keys(), checked)
        calls = tracer.calls()
        for package, line in imported.items():
            name = _LIBRARIES[package][0]
            if package == "litellm":
                found += [Unchecked(r, source.rel, *place) for place in _litellm_places(tracer, calls[package], line)
                          for r in SAFEGUARDS]
                continue
            places = [(at, f"{name} is not a supported library, so this call was not checked")
                      for at in sorted(calls[package])]
            if not places and line is not None:
                places = [(line, f"{name} is not a supported library. It is imported here, but its calls "
                                 "could not be followed")]
            found += [Unchecked(rule, source.rel, at, reason) for at, reason in places for rule in SAFEGUARDS]
    return found


def _litellm_places(tracer: _Tracer, calls: set[int], imported: int | None) -> list[tuple[int, str]]:
    if calls:
        reason = "only litellm's completion and acompletion are checked, if called by those names, so this was not checked"
        return [(line, reason) for line in sorted(calls)]
    if tracer.only_sets_litellm():
        return []
    if imported is not None and not tracer.any_checked:
        return [(imported, "litellm is imported here, but its calls could not be followed")]
    used = tracer.litellm_handed_on()
    return [(used, "litellm is used here in a way that could not be followed")] if used is not None else []


def _top_module(source: SourceFile) -> str:
    """The first part of the name a file is imported by: `shop` for shop/app.py, src/shop/app.py and shop.pyw."""
    first = source.rel.removeprefix("src/").split("/")[0]
    return first.rpartition(".")[0] if is_python_name(first) else first


def _package(dotted: str) -> str | None:
    return next((package for package in _LIBRARIES if f"{dotted}.".startswith(f"{package}.")), None)


def _imported_libraries(tree: ast.Module, own: set[str]) -> dict[str, int | None]:
    """The unsupported libraries a file imports, with the line, or None if it imports only their error types.

    `own` are the project's modules, which come first.
    """
    lines: dict[str, int | None] = {}
    names_bedrock = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            names_bedrock = names_bedrock or node.value == _BEDROCK
        for _, _, dotted in _imports(node):
            package = _package(dotted)
            if package is None or package in own:
                continue
            if _ERROR_TYPES.search(dotted):
                lines.setdefault(package, None)
            else:
                lines[package] = min(node.lineno, lines.get(package) or node.lineno)
    if not names_bedrock:
        lines.pop("boto3", None)
    return lines


def _imports(node: ast.AST) -> list[tuple[str, str, str]]:
    """What an import does: (the name it gives, what that name stands for, all that is imported)."""
    if isinstance(node, ast.Import):
        return [
            (alias.asname, alias.name, alias.name) if alias.asname
            else (alias.name.split(".")[0], alias.name.split(".")[0], alias.name)
            for alias in node.names
        ]
    if isinstance(node, ast.ImportFrom) and not node.level:
        return [(alias.asname or alias.name, *[f"{node.module}.{alias.name}"] * 2) for alias in node.names]
    return []


_ONLY_TESTS = (ast.Compare, ast.UnaryOp, ast.If, ast.While, ast.Assert, ast.Expr)
_ONLY_LOOKS = {"setattr", "hasattr", "isinstance", "print"}


def _runs_litellm(path: str) -> bool:
    return path.startswith("litellm.") and bool(_LIBRARIES["litellm"][1].fullmatch(path[len("litellm."):]))


class _Tracer:
    """Works out what the names in one file stand for."""

    def __init__(self, module: Module, packages, checked: Set[ast.AST] = frozenset()) -> None:
        self.module = module
        self.packages = set(packages)
        self.checked = checked
        self.any_checked = any(node in checked for node in module.nodes)
        self.imported: dict[str, set[str]] = defaultdict(set)
        for node in module.nodes:
            for name, origin, _ in _imports(node):
                self.imported[name].add(origin)
        self._paths: dict[ast.AST | Binding, frozenset[str]] = {}
        self._depth = 0

    def calls(self) -> dict[str, set[int]]:
        """The lines of the calls that run a model, by package. Handing the method to other code counts too."""
        found: dict[str, set[int]] = defaultdict(set)
        for node in self.module.nodes:
            if not isinstance(node, ast.Call) or node in self.checked:
                continue
            handed_on = [v for v in (*node.args, *(k.value for k in node.keywords))
                         if isinstance(v, (ast.Name, ast.Attribute))]
            for path in frozenset().union(*map(self.paths, (node.func, *handed_on))):
                path = _SAME_CALL.sub("", path)
                package = _package(path)
                if package in self.packages and _LIBRARIES[package][1].fullmatch(path[len(package) + 1:]):
                    found[package].add(node.lineno)
        return found

    def only_sets_litellm(self) -> bool:
        """Whether the file only changes settings, as in `litellm.success_callback = [log]`, and so makes no call."""
        names = [n for n in self.module.nodes if isinstance(n, ast.Name) and "litellm" in self.paths(n)]
        origins = {origin for found in self.imported.values() for origin in found if origin.startswith("litellm")}
        parents = [self.module.parents[name] for name in names]
        return bool(names) and origins == {"litellm"} and all(
            isinstance(parent, ast.Attribute) and isinstance(parent.ctx, ast.Store) for parent in parents
        )

    def litellm_handed_on(self) -> int | None:
        """The first line that gives litellm, its Router or one of its calls to code that is not followed."""
        known = {call.func for call in self.checked} | {arg for call in self.checked for arg in call.args}
        for node in self.module.nodes:
            if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load) or node in known:
                continue
            parent = self.module.parents[node]
            while isinstance(parent, ast.BoolOp):
                parent = self.module.parents[parent]
            is_test = isinstance(parent, _ONLY_TESTS) or isinstance(parent, ast.IfExp) and node is parent.test
            if is_test or isinstance(parent, ast.Attribute):
                continue
            if isinstance(parent, ast.Call) and getattr(parent.func, "id", "") in _ONLY_LOOKS:
                continue
            if any(_LITELLM_OBJECT.fullmatch(p) or _runs_litellm(p) for p in self.paths(node)):
                return node.lineno
        return None

    def paths(self, expr: ast.AST | Binding) -> frozenset[str]:
        """Every path an expression may stand for. One that depends on itself adds nothing."""
        if expr not in self._paths:
            if self._depth >= _MAX_DEPTH:
                return _NOTHING
            self._paths[expr] = _NOTHING
            self._depth += 1
            self._paths[expr] = self._work_out(expr)
            self._depth -= 1
        return self._paths[expr]

    def _any(self, parts) -> frozenset[str]:
        return _NOTHING.union(*(self.paths(part) for part in parts if part is not None))

    def _work_out(self, expr: ast.AST | Binding) -> frozenset[str]:
        if isinstance(expr, Binding):
            shared = self.module.sharers.get((expr.scope, expr.name), ())  # functions that set it as a global
            others = [self.module.binding_in(user, expr.name) for user in shared]
            return self._any(others).union(*map(self._value, expr.values))
        if isinstance(expr, ast.Await):
            return self.paths(expr.value)
        if isinstance(expr, ast.NamedExpr):
            return self.paths(expr.value)
        if isinstance(expr, ast.BoolOp):
            return self._any(expr.values)
        if isinstance(expr, ast.IfExp):
            return self._any((expr.body, expr.orelse))
        if isinstance(expr, ast.Call):
            return self._result(expr)
        if isinstance(expr, ast.Attribute) and self.module.owner(expr) is None:
            return frozenset(f"{path}.{expr.attr}" for path in self.paths(expr.value))
        if isinstance(expr, (ast.Name, ast.Attribute)):
            return self._name(expr)
        return _NOTHING

    def _name(self, expr: ast.Name | ast.Attribute) -> frozenset[str]:
        if self.module.partly_hidden(expr):
            return _NOTHING
        binding = self.module.binding(expr)
        if binding is not None:
            return self.paths(binding)
        if isinstance(expr, ast.Attribute) or self.module.definitions(expr) or self.module.definitions(expr, True):
            return _NOTHING
        return frozenset(self.imported.get(expr.id, ()))

    def _value(self, value: ast.AST) -> frozenset[str]:
        """What a name is given. A type annotation, such as `Anthropic | None`, stands for an object of that type."""
        if value not in self.module.annotations:
            return self.paths(value)
        options = [value.left, value.right] if isinstance(value, ast.BinOp) else [value]
        return frozenset(f"{path}()" for path in self._any(options))

    def _result(self, call: ast.Call) -> frozenset[str]:
        func = call.func
        made_by = self.module.definitions(func) if isinstance(func, ast.Name) else [self.module.method(func)]
        returned = [value for function in made_by for value in self.module.returned.get(function, ())]
        service = self._service(call) if isinstance(func, (ast.Name, ast.Attribute)) else ""
        return self._any(returned) | {
            f"{path}({service if path.startswith('boto3.') and path.endswith('.client') else ''})"
            for path in self.paths(func)
        }

    def _service(self, call: ast.Call) -> str:
        """The AWS service that `boto3.client("bedrock-runtime")` is for, if the code says."""
        named = [k.value for k in call.keywords if k.arg == "service_name"]
        value = next(iter([*call.args[:1], *named]), None)
        options = [value, *self.module.lookup(value)] if value is not None else []
        return _BEDROCK if any(literal_text(v) == _BEDROCK for v in options if isinstance(v, ast.Constant)) else ""
