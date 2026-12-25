"""Finds tracing that is switched on once for a library, as in `LangChainInstrumentor().instrument()`.

It counts as a record of a call only if it certainly runs in every program that uses the call. Under a
condition, or in a function that nothing is seen to call, it may never run.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

from .analysis import AICall, Also, Module
from .values import Values

_PACKAGES = ("openinference.instrumentation.", "opentelemetry.instrumentation.")
_CLASSES = {"LangChainInstrumentor", "LangchainInstrumentor", "OpenAIInstrumentor", "GroqInstrumentor"}
_TEXT_CALLS = frozenset({"chat", "completions", "responses", "embeddings"})
# Package -> the libraries it covers and, for an SDK, the kinds of call that it records.
_COVERS = {
    "openai": ({"openai", "azure"}, _TEXT_CALLS),
    "openai_v2": ({"openai", "azure"}, frozenset({"chat", "embeddings"})),
    "groq": ({"groq"}, frozenset({"chat"})),
}
# What a statement can be part of and still run whenever the code around it does.
_ALWAYS_RUN = (ast.Expr, ast.Assign, ast.Call, ast.Attribute, ast.keyword, ast.With, ast.withitem, ast.Module)


@dataclass(frozen=True)
class _Switch:
    module: Module
    node: ast.Call
    package: str  # such as langchain
    loaded_with: frozenset[Module]  # the files that switch it on as soon as they are loaded


class Tracing:
    def __init__(self, values: Values):
        self.values = values
        self.project = values.project
        self._files: dict[Module, set[Module]] | None = None  # to the files that each one loads at once
        self._importers: dict[Module, set[Module]] = {}  # to those that import it anywhere
        self._programs: dict[Module, list[set[Module]]] = {}
        self._switches = self._find_switches()

    def records(self, call: AICall) -> bool:
        """Whether every program that uses a call has switched on tracing for the library that makes it."""
        for switch in self._switches:
            if not self._covers(switch.package, call):
                continue
            if switch.module is call.module and switch.node.lineno > call.node.lineno and (
                call.module.function(call.node) is None
            ):
                continue  # the call has been made by then
            if all(loaded & switch.loaded_with for loaded in self._programs_with(call.module)):
                return True
        return False

    def _covers(self, package: str, call: AICall) -> bool:
        target = call.target
        if Also.ANOTHER in target.also:
            return False
        if target.api != "sdk":
            return package == "langchain" and target.kind != "embeddings"  # which have no callbacks
        libraries, kinds = _COVERS.get(package, (set(), frozenset()))
        others = any(c.api == "sdk" and c.library not in libraries for c in self.project.constructors)
        return target.library in libraries and call.kind in kinds and (target.certain or not others)

    def _find_switches(self) -> list[_Switch]:
        found = []
        for module in self.project.app_modules:
            if not any(o.startswith(_PACKAGES) for origins in module.import_options.values() for o in origins):
                continue
            for node in module.nodes:
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                package = _instrumentor(module, node.func.value)
                if package and node.func.attr == "uninstrument":
                    return []  # switched off again at some point
                if package and node.func.attr == "instrument":
                    found.append(_Switch(module, node, package, frozenset(self._runs_with(module, node, set()))))
        return [switch for switch in found if switch.loaded_with]

    def _runs_with(self, module: Module, node: ast.AST, seen: set[ast.AST]) -> set[Module]:
        """The files that certainly run some code when they are loaded, themselves or through a function."""
        for parent in module.ancestors(node):
            if isinstance(parent, ast.FunctionDef):
                break
            if not isinstance(parent, _ALWAYS_RUN):
                return set()  # under a condition, or at some other time
        else:
            return {module}
        if parent in seen or any(
            isinstance(n, (ast.Return, ast.Raise, ast.Yield, ast.YieldFrom)) and n.lineno < node.lineno
            for n in ast.walk(parent)
        ):
            return set()
        seen.add(parent)
        calls = self.values.calls_of(parent)
        return {m for home, call in (calls.known if calls is not None else ()) for m in self._runs_with(home, call, seen)}

    def _programs_with(self, module: Module) -> list[set[Module]]:
        """What is loaded in each program that uses a file, going by the files that nothing imports."""
        if module not in self._programs:
            self._note_imports()
            assert self._files is not None
            users = _reached(module, self._importers)
            first = [m for m in users if not self._importers.get(m)] or list(users)
            self._programs[module] = [_reached(m, self._files) for m in first]
        return self._programs[module]

    def _note_imports(self) -> None:
        if self._files is not None:
            return
        self._files = {}
        for module in self.project.app_modules:
            at_once = self._files.setdefault(module, set())
            for node in module.nodes:
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                files = self._imported_files(module, node)
                if isinstance(module.parents[node], ast.Module):
                    at_once |= files
                for file in files:
                    self._importers.setdefault(file, set()).add(module)

    def _imported_files(self, module: Module, node: ast.Import | ast.ImportFrom) -> set[Module]:
        names: set[str] = set()
        for alias in node.names:
            if isinstance(node, ast.Import):
                names.add(alias.name)
            else:
                names |= module.import_options[alias.asname or alias.name]
        parts = [name.lstrip(".").split(".") for name in names]
        # Loading `shop.agents.chat` also loads the packages `shop` and `shop.agents`.
        files = {self.project.find_module(".".join(p[:end]), module) for p in parts for end in range(1, len(p) + 1)}
        return {file for file in files if file is not None and file is not module}


def _reached(start: Module, links: dict[Module, set[Module]]) -> set[Module]:
    found, pending = {start}, [start]
    while pending:
        new = links.get(pending.pop(), set()) - found
        found |= new
        pending += new
    return found


def _instrumentor(module: Module, expr: ast.expr) -> str:
    """The library that an instrumentor is for, as its package names it, or "" for any other object."""
    for value in [expr, *module.lookup(expr)]:
        origins = module.origins(value.func) if isinstance(value, ast.Call) else []
        if len(origins) == 1 and origins[0].startswith(_PACKAGES) and origins[0].rpartition(".")[2] in _CLASSES:
            return origins[0].split(".")[2]
    return ""
