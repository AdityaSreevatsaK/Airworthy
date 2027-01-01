"""Follows what happens to failed AI calls inside the nodes of a LangGraph graph, for rule 2.

`graph.invoke` is credited only if every AI call that its nodes can reach is handled in the nodes, or ends in an
error that the code around `graph.invoke` catches. Anything that cannot be followed keeps the finding, because a
pass must not be a guess either.
"""

from __future__ import annotations

import ast
import builtins
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .analysis import (
    FUNCTIONS, LAYER_METHODS, RUN_METHODS, SDK_METHODS, AICall, Also, Module, Project, _other_model, attr_name, is_none,
)
from .graphs import Graphs, _returned, decorator_name
from .later import When, start
from .values import Written

_BASE_ERRORS = {
    "openai": {"APIError", "OpenAIError"}, "groq": {"APIError", "GroqError"}, "anthropic": {"APIError", "AnthropicError"},
}
# Imports that run no AI model and contact no server: a module, or one name in it.
_HARMLESS = {
    "base64", "bisect", "calendar", "collections", "copy", "csv", "dataclasses", "datetime", "decimal", "difflib",
    "enum", "hashlib", "heapq", "html", "itertools", "json", "logging", "math", "operator", "os.environ", "os.getenv",
    "os.path", "pathlib", "random", "re", "secrets", "statistics", "string", "textwrap", "time", "typing",
    "unicodedata", "urllib.parse", "urllib.request.Request", "uuid", "zoneinfo",
    "langchain.prompts", "langchain.schema", "langchain_core.messages", "langchain_core.output_parsers",
    "langchain_core.prompts",
}
_BLOCKED_BUILTINS = {
    "__import__", "breakpoint", "compile", "delattr", "eval", "exec", "getattr", "globals", "locals", "setattr", "vars",
}
# Methods of plain values. Objects that run a model have some of these names too, so there the object matters.
_PLAIN_METHODS = {
    name for kind in (str, bytes, dict, list, set, float, re.Pattern, re.Match, Path, datetime) for name in dir(kind)
    if not name.startswith("_")
} | LAYER_METHODS
_SHARED_NAMES = {"add", "count", "encode", "find", "get", "index", "insert", "match", "search", "translate", "update"}
_MAKES_DATA = {"bytes", "dict", "float", "frozenset", "int", "list", "repr", "set", "sorted", "str", "tuple"}
_RUNS_AT_ONCE = {"invoke": False, "batch": False, "ainvoke": True, "abatch": True}  # and whether it is awaited
_PLAIN_BASES = {
    "ABC", "BaseModel", "BaseSettings", "Enum", "Generic", "IntEnum", "NamedTuple", "Protocol", "StrEnum", "TypedDict",
}
_BASE_PACKAGES = {"abc", "enum", "pydantic", "pydantic_settings", "typing", "typing_extensions"}
_PLAIN_DECORATORS = ("functools.cache", "functools.lru_cache", "functools.lru_cache()")
_METHOD_DECORATORS = {"staticmethod", "classmethod"}
_MAX_DEPTH = 40


class Unclear(Exception):
    """Something cannot be followed, so nothing is credited."""


@dataclass(frozen=True)
class Error:
    """An error that may be raised: one of this class or of a class based on it."""

    kind: type | ast.ClassDef
    library: str = ""  # the AI library that raises it, if its base error is known to cover it


_ANY, _NETWORK = Error(Exception), Error(OSError)
_Errors = frozenset[Error]
_NONE: _Errors = frozenset()


@dataclass(frozen=True)
class Effects:
    """What can leave some code: errors that follow from a failed AI call, and those it raises for other reasons."""

    failures: _Errors = _NONE
    raised: _Errors = _NONE


class NodeErrors:
    def __init__(self, project: Project, graphs: Graphs, is_log_call: Callable[[Module, ast.AST], bool]):
        self.project, self.graphs, self.is_log_call = project, graphs, is_log_call
        self._calls = {call.node: call for call in project.calls}
        self._homes = {function: module for places in project.functions.values() for module, function in places}
        self._methods = {
            name for name, places in project.functions.items()
            if any(isinstance(module.scope(function), ast.ClassDef) for module, function in places)
        }
        self._known: dict[ast.AST, Effects | None] = {}  # None if it cannot be followed
        self._depth = 0

    def handled(self, call: AICall) -> bool:
        """Whether no failure of an AI call in the graph's nodes can get past the code around `graph.invoke`."""
        target = call.target
        if target.origin is None or target.module is None or call.method not in ("invoke", "ainvoke"):
            return False
        if not self._is_made_by(call.module, call.func.value, target.origin):
            return False
        graph = self.graphs.graph(target.module, target.origin)
        if graph is None:
            return False
        try:
            failures: _Errors = _NONE
            for code in [*graph.nodes, *graph.routers]:
                found = self.graphs.plain(target.module, code, _PLAIN_DECORATORS)
                if found is None or self._is_replaced(target.module, code):
                    return False
                failures |= self._effects(*found).failures
            for schema in graph.schemas:
                self._check_schema(target.module, schema)
            if not failures:
                return True
            module, node = call.module, self._raised_at(call)
            for parent in module.ancestors(node):
                if isinstance(parent, FUNCTIONS):
                    break
                for item in parent.items if isinstance(parent, (ast.With, ast.AsyncWith)) else ():
                    self._call(module, item.context_expr)  # it may stop errors without a trace
            return not self._leaving(module, node, failures)
        except Unclear:
            return False

    def _is_made_by(self, module: Module, expr: ast.expr, origin: ast.Call) -> bool:
        """Whether an expression can only stand for the graph that one call of `compile` makes."""
        pending: list[Written] = [(module, expr)]
        seen: set[ast.AST] = set()
        while pending:
            near, value = pending.pop()
            if value is origin or value in seen:
                continue
            seen.add(value)
            if isinstance(value, ast.Call):
                configured = attr_name(value) == "with_config" and isinstance(value.func, ast.Attribute)
                behind = [(near, value.func.value)] if configured else self._results(near, value.func)
            else:
                behind = self._values(near, value)
            if not behind:
                return False
            pending += behind
        return True

    def _values(self, module: Module, expr: ast.AST) -> list[Written]:
        """Every value that a name can have, or nothing if one of them may be out of sight."""
        imported = [self.project._imported_binding(module, origin) for origin in module.origins(expr)]
        bindings = [b for b in (module.binding(expr), *imported) if b is not None]
        if None in imported or module.partly_hidden(expr) or any(map(self.project._may_be_replaced, bindings)):
            return []
        return [(b.module, value) for b in bindings for value in b.values if not is_none(value)]

    # -- errors on their way out -------------------------------------------------

    def _leaving(
        self, module: Module, node: ast.AST, errors: _Errors, code: ast.AST | None = None, failed: bool = True,
    ) -> _Errors:
        """Which errors raised at a place get out of its function. New ones raised by handlers are not included."""
        child = node
        for parent in module.ancestors(node):
            if not errors or parent is code or isinstance(parent, FUNCTIONS):
                break
            if failed and isinstance(parent, (ast.Lambda, ast.GeneratorExp)):
                raise Unclear  # it may run later, outside any handling here
            if isinstance(parent, ast.Try):
                if child in parent.body:
                    errors = frozenset().union(*(self._passed(module, parent, error, failed) for error in errors))
                if any(isinstance(n, (ast.Return, ast.Break, ast.Continue)) for s in parent.finalbody for n in ast.walk(s)):
                    raise Unclear  # this drops the error
            elif isinstance(parent, getattr(ast, "TryStar", ())):
                raise Unclear
            child = parent
        return errors

    def _passed(self, module: Module, block: ast.Try, error: Error, failed: bool) -> _Errors:
        """What is left of an error after the except clauses of one `try`, taken in order."""
        left: set[Error] = set()
        for handler in block.handlers:
            parts, whole = self._caught(module, handler, error)
            if not parts:
                continue
            if failed and all(
                isinstance(s, ast.Pass) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                for s in handler.body
            ):
                raise Unclear  # ignoring a failure is not handling it
            if _raises_again(module, handler):
                left |= parts
            if whole:
                return frozenset(left)
        return frozenset(left | {error})

    def _caught(self, module: Module, handler: ast.ExceptHandler, error: Error) -> tuple[_Errors, bool]:
        """The part of an error that an except clause may catch, and whether that is certainly all of it."""
        if handler.type is None:
            return frozenset({error}), True
        parts = set()
        for written in handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]:
            kind = self._error_class(module, written)
            if kind is None:
                root, _, name = (module.qualname(written) or "").partition(".")
                if error.library and root == error.library and name.rpartition(".")[2] in _BASE_ERRORS[root]:
                    return frozenset({error}), True
                parts.add(error)  # it may catch some of them
            elif kind in self._above(error.kind):
                return frozenset({error}), True
            elif object not in self._above(error.kind):
                parts.add(error)
            elif error.kind in self._above(kind) or object not in self._above(kind):
                parts.add(Error(kind))
        return frozenset(parts), False

    def _error_class(self, module: Module, written: ast.expr) -> type | ast.ClassDef | None:
        place = self.project._find(module, written, classes=True)
        if place is not None:
            return None if self.project._is_renamed(*place) else place[1]
        if isinstance(written, ast.Name) and self._is_builtin(module, written):
            kind = getattr(builtins, written.id)
            return kind if isinstance(kind, type) and issubclass(kind, BaseException) else None
        return None

    def _above(self, kind: type | ast.ClassDef) -> set[type | ast.ClassDef]:
        """An error class and those it is based on. `object` is among them only if all of them were found."""
        found: set[type | ast.ClassDef] = set()
        pending, complete = [kind], True
        while pending:
            each = pending.pop()
            if isinstance(each, type):
                found.update(each.__mro__)
            elif each not in found:
                found.add(each)
                bases = [self._error_class(self.project.classes[each], base) for base in each.bases]
                complete = complete and bool(bases) and None not in bases
                pending += [base for base in bases if base is not None]
        return found if complete else found - {object}

    # -- what code does ----------------------------------------------------------

    def _effects(self, module: Module, code: ast.AST) -> Effects:
        """What can leave a function or lambda."""
        if code not in self._known:
            self._known[code] = None  # also the answer for a function that calls itself
            if self._depth >= _MAX_DEPTH:
                raise Unclear
            self._depth += 1
            try:
                self._known[code] = self._body(module, code)
            finally:
                self._depth -= 1
        effects = self._known[code]
        if effects is None:
            raise Unclear
        return effects

    def _body(self, module: Module, code: ast.AST) -> Effects:
        if None in _returned(module, code) or self.graphs.is_dynamic(module):
            raise Unclear  # a generator runs later, where it is read
        nodes = list(_running(code))
        called = {n.func for n in nodes if isinstance(n, ast.Call)}
        for node in nodes:  # the way to an AI method, such as `client.chat.completions`, is not a value of its own
            step = self._calls[node].func if node in self._calls else None
            while isinstance(step, ast.Attribute):
                called.add(step)
                step = step.value
        failures: _Errors = _NONE
        raised: _Errors = _NONE
        failed = False
        for node in nodes:
            if isinstance(node, (ast.Name, ast.Attribute)):
                if isinstance(node.ctx, ast.Load) and node not in called and self._may_be_code(module, node):
                    raise Unclear
                continue
            at, effects = self._step(module, node)
            failed = failed or bool(effects.failures)
            failures |= self._leaving(module, at, effects.failures, code)
            raised |= self._leaving(module, at, effects.raised, code, failed=False)
        # What a function raises itself may be how it reports the failure, so it counts where there is one.
        return Effects(failures | raised if failed else _NONE, raised)

    def _step(self, module: Module, node: ast.AST) -> tuple[ast.AST, Effects]:
        """The errors that one part of a function adds, and where they are raised."""
        if isinstance(node, ast.Call):
            return self._call(module, node)
        if isinstance(node, ast.Raise) and not _is_caught_error(module, node):
            made = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            kind = self._error_class(module, made) if made is not None else None
            return node, Effects(raised=frozenset({Error(kind) if kind is not None else _ANY}))
        later = (ast.AsyncFor, ast.AsyncWith, ast.ClassDef, *FUNCTIONS)
        unread = isinstance(node, ast.With) and not all(isinstance(i.context_expr, ast.Call) for i in node.items)
        if isinstance(node, later) or unread or isinstance(node, ast.comprehension) and node.is_async:
            raise Unclear
        if isinstance(node, ast.Await):
            call = node.value
            if not isinstance(call, ast.Call):
                raise Unclear
            found = self.project.find_function(module, call.func)
            if found is not None and not isinstance(found[1], ast.AsyncFunctionDef):
                raise Unclear  # it is awaited here, but what it returns was made elsewhere
        return node, Effects()

    def _call(self, module: Module, call: ast.expr) -> tuple[ast.AST, Effects]:
        if not isinstance(call, ast.Call):
            raise Unclear
        if call in self._calls:
            known = self._calls[call]
            return self._raised_at(known), Effects(frozenset({Error(Exception, _library(known))}))
        func = call.func
        if self._is_replaced(module, func):
            raise Unclear
        place = self.project._find(module, func, classes=True)
        if place is not None:
            return call, self._made(*place)
        if self.project.find_function(module, func) is not None:
            found = self.graphs.plain(module, func, _PLAIN_DECORATORS)
            if found is None:
                raise Unclear
            return self._run(module, call, [found[1]])
        if isinstance(func, ast.Attribute) and func.attr in _RUNS_AT_ONCE and func.attr not in self._methods:
            return self._awaited(module, call, _RUNS_AT_ONCE[func.attr]), Effects(frozenset({_ANY}))
        origins = module.origins(func)
        if origins and not any(map(self.project._starts_here, origins)):
            return call, self._foreign(module, func, origins)
        if isinstance(func, ast.Name):
            if not self._is_builtin(module, func) or func.id in _BLOCKED_BUILTINS:
                raise Unclear
            return call, Effects()
        if not isinstance(func, ast.Attribute):
            raise Unclear
        if self.is_log_call(module, call):
            return call, Effects()
        return self._method(module, call, func)

    def _method(self, module: Module, call: ast.Call, func: ast.Attribute) -> tuple[ast.AST, Effects]:
        if func.attr in self._methods:
            runs = self.project._methods_of_call(module, func, self._results)
            if all(isinstance(run, FUNCTIONS) for run in runs):
                return self._run(module, call, list(runs))
            if not self._is_data(module, func.value):
                raise Unclear
        if func.attr == "read":  # of a file or of an answer from a server
            return call, Effects(frozenset({_NETWORK}))
        key = call.args[0] if func.attr == "get" and call.args else None
        names_key = isinstance(key, ast.Constant) and isinstance(key.value, str) and "/" not in key.value
        if func.attr == "close" or func.attr in _PLAIN_METHODS and (
            func.attr not in _SHARED_NAMES or names_key or self._is_data(module, func.value)
        ):
            return call, Effects()
        raise Unclear

    def _run(self, module: Module, call: ast.Call, functions: list[ast.AST]) -> tuple[ast.AST, Effects]:
        """The effects of a call that runs one of some project functions."""
        failures: _Errors = _NONE
        raised: _Errors = _NONE
        for function in functions:
            home = self._homes.get(function)
            if home is None or not all(
                decorator_name(home, d) in _PLAIN_DECORATORS or getattr(d, "id", "") in _METHOD_DECORATORS
                for d in function.decorator_list
            ):
                raise Unclear
            self._awaited(module, call, isinstance(function, ast.AsyncFunctionDef))
            effects = self._effects(home, function)
            failures |= effects.failures
            raised |= effects.raised
        return call, Effects(failures, raised)

    def _foreign(self, module: Module, func: ast.expr, origins: list[str]) -> Effects:
        """What a function or class of another package can raise because an AI call failed."""
        root = _root(func)
        if module.binding(root) is not None or module.partly_hidden(root):
            raise Unclear  # the import may have been replaced
        if all(origin == "urllib.request.urlopen" for origin in origins):
            return Effects(frozenset({_NETWORK}))
        makes_model = self.project._known_class(module, func) is not None
        if not all(_is_harmless(origin) or makes_model or _other_model(origin) for origin in origins):
            raise Unclear  # making a model does not run it, but this is something else
        return Effects()

    def _results(self, module: Module, func: ast.expr) -> list[Written] | None:
        """What a project function returns, if that can be seen."""
        found = self.graphs.plain(module, func, _PLAIN_DECORATORS)
        if found is None or isinstance(found[1], ast.AsyncFunctionDef) or self._is_replaced(module, func):
            return None
        return [(found[0], value) for value in _returned(*found) if not is_none(value)] or None

    def _raised_at(self, call: AICall) -> ast.AST:
        """Where an AI call fails, if that is where it is written."""
        if call.wrapper == "thread" or call.streaming:
            raise Unclear
        node, when = start(call)
        if when is When.READ or node is not call.node:
            raise Unclear
        awaited = isinstance(call.module.parents[node], ast.Await)
        return self._awaited(call.module, node, when is When.AWAITED or when is When.PERHAPS_AWAITED and awaited,
                             sure=when is not When.PERHAPS_AWAITED)

    def _awaited(self, module: Module, call: ast.AST, is_async: bool, sure: bool = True) -> ast.AST:
        """Where a call raises its errors. One that is async has to be awaited on the spot."""
        parent = module.parents[call]
        if isinstance(parent, ast.Await) != is_async or not is_async and not sure:
            raise Unclear
        return parent if is_async else call

    # -- classes of the project --------------------------------------------------

    def _made(self, module: Module, owner: ast.ClassDef) -> Effects:
        """What can go wrong when an object of a project class is made."""
        if self.project._is_renamed(module, owner) or self.project._may_make_another(owner):
            raise Unclear
        if owner not in self._known:
            self._known[owner] = None
            self._known[owner] = self._class(module, owner)
        effects = self._known[owner]
        if effects is None:
            raise Unclear
        return effects

    def _class(self, module: Module, owner: ast.ClassDef) -> Effects:
        failures: _Errors = _NONE
        raised: _Errors = _NONE
        for base in owner.bases:
            base = base.value if isinstance(base, ast.Subscript) else base
            place = self.project._find(module, base, classes=True)
            if place is not None:
                above = self._made(*place)
                failures, raised = failures | above.failures, raised | above.raised
            elif not self._is_plain_base(module, base):
                raise Unclear
        decorators = {module.qualname(getattr(d, "func", d)) for d in owner.decorator_list}
        if not decorators <= {"dataclasses.dataclass", "typing.final"}:
            raise Unclear
        for part in owner.body:
            if not isinstance(part, FUNCTIONS):
                self._check_declared(module, part)
                continue
            names = {decorator_name(module, d) or getattr(d, "id", "") for d in part.decorator_list}
            if part.name.startswith("__") and part.name.endswith("__"):
                if names - _METHOD_DECORATORS:
                    raise Unclear
                effects = self._effects(module, part)
                if part.name in ("__init__", "__post_init__"):
                    failures, raised = failures | effects.failures, raised | effects.raised
                elif effects.failures:
                    raise Unclear  # Python runs it in places that are not calls
            elif names and not names <= {*_METHOD_DECORATORS, *_PLAIN_DECORATORS, "property", "abc.abstractmethod"}:
                if not all(name.startswith("pydantic.") or name in _METHOD_DECORATORS for name in names):
                    raise Unclear
                if self._effects(module, part).failures:  # a validator, which runs when the object is made
                    raise Unclear
                raised |= {Error(ValueError)}
        return Effects(failures, raised)

    def _is_plain_base(self, module: Module, base: ast.expr) -> bool:
        if isinstance(base, ast.Name) and self._is_builtin(module, base):
            return True
        origins = [origin.split(".") for origin in module.origins(base)]
        return bool(origins) and all(o[0] in _BASE_PACKAGES and o[-1] in _PLAIN_BASES for o in origins)

    def _check_declared(self, module: Module, statement: ast.stmt) -> None:
        """Functions that a class names outside its methods, such as a default factory, may run at any time."""
        for node in ast.walk(statement):
            found = None
            if isinstance(node, ast.Lambda):
                found = module, node
            elif isinstance(node, (ast.Name, ast.Attribute)) and self._may_be_code(module, node):
                found = self.graphs.plain(module, node, _PLAIN_DECORATORS)
                if found is None:
                    raise Unclear
            if found is not None and self._effects(*found).failures:
                raise Unclear

    def _check_schema(self, module: Module, schema: ast.expr) -> None:
        """The type of a graph's state, which can name functions that the graph runs to combine values."""
        place = self.project._find(module, schema, classes=True)
        if place is not None:
            if self._made(*place).failures:
                raise Unclear
            return
        origins = module.origins(schema)
        ready_made = bool(origins) and all(origin.startswith("langgraph.") for origin in origins)
        if not ready_made and not (isinstance(schema, ast.Name) and self._is_builtin(module, schema)):
            raise Unclear

    # -- names and values --------------------------------------------------------

    def _may_be_code(self, module: Module, node: ast.Name | ast.Attribute) -> bool:
        """Whether a name that is read, not called, may stand for code that other code then runs."""
        if isinstance(node, ast.Attribute) and node.attr in self._methods | RUN_METHODS | SDK_METHODS:
            return True  # a method that is handed on, or a property
        if isinstance(node, ast.Name) and module.definitions(node):
            return True
        origins = module.origins(node)
        foreign = [o for o in origins if not self.project._starts_here(o) and not _is_harmless(o)]
        given = isinstance(module.parents[node], (ast.Call, ast.keyword))
        if given and any(origin.rpartition(".")[2][:1].islower() for origin in foreign):
            return True
        bindings = [module.binding(node), *(self.project._imported_binding(module, o) for o in origins)]
        if any(isinstance(value, ast.Lambda) for b in bindings if b is not None for value in b.values):
            return True
        return self.project.find_function(module, node) is not None

    def _is_replaced(self, module: Module, expr: ast.expr) -> bool:
        """Whether another file gives a name of this file a new value, as in `flow.get_provider = other`."""
        root = _root(expr)
        return isinstance(root, ast.Name) and (module.tree, root.id) in self.project.set_from_outside

    def _is_builtin(self, module: Module, name: ast.Name) -> bool:
        return hasattr(builtins, name.id) and not (
            module.origins(name) or module.binding(name) or module.partly_hidden(name) or name.id in module.captured
            or module.definitions(name) or module.definitions(name, classes=True)
        )

    def _is_data(self, module: Module, expr: ast.AST, depth: int = 5) -> bool:
        """Whether an expression is certainly a plain value, such as text, a dictionary or a compiled pattern."""
        if isinstance(expr, (ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp,
                             ast.SetComp, ast.DictComp)):
            return True
        if depth == 0:
            return False
        if isinstance(expr, ast.Call):
            func = expr.func
            if isinstance(func, ast.Name) and self._is_builtin(module, func):
                return func.id in _MAKES_DATA
            origins = module.origins(func)
            if origins and module.binding(func) is None:
                return all(o.partition(".")[0] in ("collections", "json", "os", "re") for o in origins)
            return isinstance(func, ast.Attribute) and func.attr in _PLAIN_METHODS and (
                self._is_data(module, func.value, depth - 1)
            )
        if module.origins(expr) == ["os.environ"]:
            return True
        values = self._values(module, expr)
        return bool(values) and all(
            self._is_data_type(near, value) if value in near.annotations else self._is_data(near, value, depth - 1)
            for near, value in values
        )

    def _is_data_type(self, module: Module, annotation: ast.AST) -> bool:
        kind = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        return isinstance(kind, ast.Name) and self._is_builtin(module, kind) and kind.id in _MAKES_DATA


def _library(call: AICall) -> str:
    """The library whose base error covers every failure of a call, or "" if that is not certain."""
    target = call.target
    library = {"azure": "openai"}.get(target.library, target.library)
    plain = target.api == "sdk" and call.kind != "litellm" or target.api == "langchain" and not target.layers
    sure = target.certain and target.also <= {Also.OTHER_SERVER} and target.piped_after is None
    return library if plain and sure and library in _BASE_ERRORS else ""


def _root(expr: ast.expr) -> ast.expr:
    while isinstance(expr, ast.Attribute):
        expr = expr.value
    return expr


def _is_harmless(origin: str) -> bool:
    parts = origin.split(".")
    return any(".".join(parts[:n]) in _HARMLESS for n in range(1, len(parts) + 1))


def _running(code: ast.AST) -> Iterator[ast.AST]:
    """The parts of a function that run when it is called, without its annotations, defaults and decorators."""
    pending = [code.body] if isinstance(code, ast.Lambda) else list(code.body)
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            continue
        for name, value in ast.iter_fields(node):
            if name != "annotation":
                pending += [v for v in (value if isinstance(value, list) else [value]) if isinstance(v, ast.AST)]


def _raises_again(module: Module, handler: ast.ExceptHandler) -> bool:
    """Whether a handler may pass on the error it caught, with `raise` or `raise e`."""
    return any(
        isinstance(node, ast.Raise) and (
            _handler_around(module, node) is handler if node.exc is None
            else isinstance(node.exc, ast.Name) and node.exc.id == handler.name
        )
        for node in ast.walk(handler)
    )


def _handler_around(module: Module, node: ast.AST) -> ast.AST | None:
    return next((a for a in module.ancestors(node) if isinstance(a, (ast.ExceptHandler, *FUNCTIONS))), None)


def _is_caught_error(module: Module, node: ast.Raise) -> bool:
    """Whether `raise` or `raise e` raises what an except clause around it caught, which is followed from there."""
    if node.exc is None:
        return isinstance(_handler_around(module, node), ast.ExceptHandler)
    return isinstance(node.exc, ast.Name) and any(
        isinstance(parent, ast.ExceptHandler) and parent.name == node.exc.id for parent in module.ancestors(node)
    )
