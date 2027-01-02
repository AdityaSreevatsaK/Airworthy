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

from .analysis import SAFEGUARDS, Binding, Module, Project, attr_name, literal_text
from .findings import Unchecked
from .library_calls import BEDROCK_SERVICES, LIBRARIES, NEEDS_GENERATE

_AWS_PACKAGES = {"boto3", "aioboto3", "aiobotocore"}
_AWS_CLIENT = re.compile(r"(aioboto3|boto3|aiobotocore)\..*\b(create_)?client")
_BRACKETS = re.compile(r"\([^()]*\)")
# Steps that change the settings of a client or the form of the answer, but not which call is made.
_SAME_CALL = re.compile(r"\.(with_options\(\)|copy\(\)|with_raw_response|with_streaming_response|beta)(?=\.)")
# Imports that only serve to catch errors, such as `ollama.ResponseError` and `litellm.exceptions.Timeout`.
_ERROR_TYPES = re.compile(r"(Error|Exception|Timeout)$|\.(exceptions|errors)(\.|$)")
# What a use of litellm may lead to, besides the calls above: the library itself, or an object that runs models.
_LITELLM_OBJECT = re.compile(r"litellm((\.\w+)*\.(Router|LiteLLM)(\(\))?)?")
_MAX_DEPTH = 40  # names followed one after another; generated code can have far more
_NOTHING: frozenset[str] = frozenset()


def find_other_libraries(project: Project, checked: Set[ast.AST] = frozenset()) -> list[Unchecked]:
    """AI calls made through unsupported libraries, or the import where no call can be followed.

    `checked` holds the litellm calls that the rules look at.
    """
    found = []
    for module in project.app_modules:
        imported = _imported_libraries(project, module)
        if not imported:
            continue
        tracer = Tracer(project, module, imported.keys(), checked)
        calls = tracer.calls()
        if "litellm" in imported:
            places = _litellm_places(tracer, calls["litellm"], imported.pop("litellm"))
            found += [Unchecked(rule, module.rel, *place) for place in places for rule in SAFEGUARDS]
        by_name: dict[str, list[str]] = defaultdict(list)
        for package in imported:
            by_name[LIBRARIES[package].name].append(package)
        for name, packages in by_name.items():
            places = [(at, f"{name} is not a supported library, so this call was not checked")
                      for at in sorted(set().union(*(calls[package] for package in packages)))]
            if not places and tracer.judged.isdisjoint(packages):
                lines = [tracer.unseen_use(package, imported[package]) for package in packages]
                reason = (f"{name} is not a supported library. It is imported here, but its calls "
                          "could not be followed")
                places = [(line, reason) for line in sorted(filter(None, lines))[:1]]
            found += [Unchecked(rule, module.rel, at, reason) for at, reason in places for rule in SAFEGUARDS]
    return found


def _litellm_places(tracer: Tracer, calls: set[int], imported: int | None) -> list[tuple[int, str]]:
    if calls:
        reason = "only litellm's completion and acompletion are checked, if called by those names, so this was not checked"
        return [(line, reason) for line in sorted(calls)]
    if tracer.only_sets_litellm():
        return []
    if imported is not None and not tracer.any_checked:
        return [(imported, "litellm is imported here, but its calls could not be followed")]
    used = tracer.litellm_handed_on()
    return [(used, "litellm is used here in a way that could not be followed")] if used is not None else []


def _package(dotted: str) -> str | None:
    return next((package for package in LIBRARIES if f"{dotted}.".startswith(f"{package}.")), None)


def _imported_libraries(project: Project, module: Module) -> dict[str, int | None]:
    """The unsupported libraries a file imports, with the line, or None if it imports only their error types.

    The project's modules come first.
    """
    lines: dict[str, int | None] = {}
    names_bedrock = False
    for node in module.nodes:
        if isinstance(node, ast.Constant):
            names_bedrock = names_bedrock or node.value in BEDROCK_SERVICES
        for _, _, dotted in _imports(node):
            package = _package(dotted)
            if package is None or project.has_own(dotted, module):
                continue
            if _ERROR_TYPES.search(dotted):
                lines.setdefault(package, None)
            else:
                lines[package] = min(node.lineno, lines.get(package) or node.lineno)
    return {package: line for package, line in lines.items() if names_bedrock or package not in _AWS_PACKAGES}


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
_ONLY_TYPES = {"isinstance", "issubclass", "cast", "TypeVar"}


def _runs_litellm(path: str) -> bool:
    return path.startswith("litellm.") and bool(LIBRARIES["litellm"].calls.fullmatch(path[len("litellm."):]))


class Tracer:
    """Works out what the names in one file stand for."""

    def __init__(self, project: Project, module: Module, packages, checked: Set[ast.AST] = frozenset()) -> None:
        self.project = project
        self.module = module
        self.packages = set(packages)
        self.checked = checked
        self.judged: set[str] = set()  # packages with a call in OpenAI's style, which the rules already look at
        self.any_checked = any(node in checked for node in module.nodes)
        self.imported: dict[str, set[str]] = defaultdict(set)
        for node in module.nodes:
            for name, origin, _ in _imports(node):
                self.imported[name].add(origin)
        self._judged_calls = {call.node for call in project.calls}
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
            # An object that is handed on, and not its method, may also just be set up or kept.
            methods = {path for path in self._any(handed_on) if not path.endswith(")")}
            for path in self.paths(node.func) | methods:
                path = _SAME_CALL.sub("", path)
                package = _package(path)
                if package in self.packages and LIBRARIES[package].calls.fullmatch(path[len(package) + 1:]):
                    if node in self._judged_calls:
                        self.judged.add(package)
                    elif not self._is_own(path):
                        found[package].add(node.lineno)
        return found

    def _is_own(self, path: str) -> bool:
        return self.project.has_own(_BRACKETS.sub("", path), self.module)

    def unseen_use(self, package: str, imported: int | None) -> int | None:
        """The import that seems to run a model with this library, although no call can be followed."""
        if imported is None:
            return None
        models = LIBRARIES[package].models
        names = [
            node for node in self.module.nodes
            if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load)
        ]
        used = [(name, path) for name in names for path in self.paths(name) if _package(path) == package]
        if models is None:
            return None if any(self._is_own(path) for _, path in used) else imported
        generates = any(isinstance(n, ast.Attribute) and n.attr == "generate" for n in names)
        lines = [
            self._import_line(path) for name, path in used
            if models.fullmatch(path[len(package) + 1:])
            and (generates or not NEEDS_GENERATE.fullmatch(path))
            and not self._is_own(path) and not self._only_named(name)
        ]
        return min(lines, default=None)

    def _import_line(self, path: str) -> int:
        return min(
            node.lineno for node in self.module.nodes for _, origin, _ in _imports(node)
            if f"{path}.".startswith(f"{origin}.")
        )

    def _only_named(self, node: ast.AST) -> bool:
        """Whether a class is only named as a type, as in an annotation, `list[Agent]` or `isinstance`."""
        for parent in self.module.ancestors(node):
            if node in self.module.annotations or node is getattr(parent, "returns", None):
                return True
            if isinstance(parent, (ast.ExceptHandler, ast.Compare)):
                return True
            if isinstance(parent, ast.Subscript) and node is parent.slice:
                return True
            if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.BitOr):
                return True
            if isinstance(parent, ast.Call) and attr_name(parent) in _ONLY_TYPES:
                return True
            if isinstance(parent, ast.stmt) or isinstance(parent, ast.Call) and node is parent.func:
                return False
            node = parent
        return False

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
        if isinstance(expr, ast.Subscript):  # a class with its types, as in `Agent[Deps, str]`
            return frozenset(p for p in self.paths(expr.value) if p.rpartition(".")[2][:1].isupper() and p[-1] != ")")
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
        return self._any(returned) | {f"{path}({self._detail(path, call)})" for path in self.paths(func)}

    def _detail(self, path: str, call: ast.Call) -> str:
        """What a path keeps about the arguments of a call."""
        return self._service(call) if _AWS_CLIENT.fullmatch(path) else ""

    def _service(self, call: ast.Call) -> str:
        """The AWS service that `boto3.client("bedrock-runtime")` is for, if the code says and it runs models."""
        named = [k.value for k in call.keywords if k.arg == "service_name"]
        value = next(iter([*call.args[:1], *named]), None)
        options = [value, *self.module.lookup(value)] if value is not None else []
        texts = [literal_text(v) for v in options if isinstance(v, ast.Constant)]
        return next((text for text in texts if text in BEDROCK_SERVICES), "")
