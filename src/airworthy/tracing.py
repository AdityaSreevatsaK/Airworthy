"""Finds AI calls that are recorded by tracing switched on once for the whole app.

`OpenAIInstrumentor().instrument()` records the calls made through the openai package from then on, if
a tracer provider with an exporter is set up. What each instrumentor records, and why an exporter is
needed, was read from the packages: see docs/library-defaults.md.

A call counts as recorded only if that is plain for every way to start the app that can reach it. For
each one, the code that is sure to run is put in order, up to the point where tracing is ready. Code
before that point may not run the call.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from functools import cached_property

from .analysis import (
    AICall, Also, EMBED_METHODS, FUNCTIONS, Module, Project, _imported_names, attr_name, is_none, keyword,
)
from .values import Values, Written


class Recorded(Enum):
    YES = "the code plainly shows that tracing is on for this call"
    PERHAPS = "the app uses an instrumentor that may record it"
    NO = "no instrumentor for this library is used"


@dataclass(frozen=True)
class _Instrumentor:
    library: str
    records: frozenset[tuple[str, str]] | None = None  # the kinds of call and their methods. None: all of them


def _each(kind: str, *methods: str) -> frozenset[tuple[str, str]]:
    return frozenset((kind, method) for method in methods)


_INSTRUMENTORS = {
    "openinference.instrumentation.openai.OpenAIInstrumentor": _Instrumentor("openai"),
    "openinference.instrumentation.groq.GroqInstrumentor": _Instrumentor("groq", _each("chat", "create")),
    "openinference.instrumentation.anthropic.AnthropicInstrumentor": _Instrumentor(
        "anthropic", _each("messages", "create", "parse", "stream")),
    "openinference.instrumentation.langchain.LangChainInstrumentor": _Instrumentor("langchain"),
    "opentelemetry.instrumentation.openai.OpenAIInstrumentor": _Instrumentor(
        "openai", _each("chat", "create", "parse") | _each("responses", "create", "parse")
        | _each("completions", "create") | _each("embeddings", "create")),
    "opentelemetry.instrumentation.openai_v2.OpenAIInstrumentor": _Instrumentor(
        "openai", _each("chat", "create") | _each("embeddings", "create")),
    "opentelemetry.instrumentation.groq.GroqInstrumentor": _Instrumentor("groq", _each("chat", "create")),
    "opentelemetry.instrumentation.anthropic.AnthropicInstrumentor": _Instrumentor(
        "anthropic", _each("messages", "create", "stream")),
    "opentelemetry.instrumentation.langchain.LangchainInstrumentor": _Instrumentor("langchain"),
}
# Arguments that do not stop anything from being recorded. Others, such as a sampler, may.
_INSTRUMENT_OPTIONS = {
    "tracer_provider", "meter_provider", "logger_provider", "config", "skip_dep_check",
    "raise_exception_on_conflict", "separate_trace_from_runtime_context", "completion_hook",
}
_PROVIDER = "opentelemetry.sdk.trace.TracerProvider"
_REGISTER = "phoenix.otel.register"  # makes a provider with an exporter
_PROVIDER_OPTIONS = {
    _PROVIDER: {"resource", "id_generator", "span_limits", "meter_provider"},
    _REGISTER: {
        "endpoint", "project_name", "batch", "set_global_tracer_provider", "headers", "protocol", "verbose",
        "auto_instrument", "api_key", "resource",
    },
}
_SET_GLOBAL, _GET_GLOBAL = "opentelemetry.trace.set_tracer_provider", "opentelemetry.trace.get_tracer_provider"
_PROCESSORS = {
    "opentelemetry.sdk.trace.export.SimpleSpanProcessor", "opentelemetry.sdk.trace.export.BatchSpanProcessor",
}
_CONSOLE, _EXPORTERS = "opentelemetry.sdk.trace.export.ConsoleSpanExporter", "opentelemetry.exporter."

# Names and settings that switch tracing off, or leave calls out of it.
_SWITCHES_OFF = {
    "suppress_tracing", "suppress_instrumentation", "suppress_language_model_instrumentation",
    "_SUPPRESS_INSTRUMENTATION_KEY", "SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY",
    "OTEL_SDK_DISABLED", "OTEL_TRACES_SAMPLER", "OTEL_PYTHON_TRACER_PROVIDER",
}
_TRACING_NAME = re.compile(r"provider|processor|exporter|trac", re.IGNORECASE)

# Signs that a file is started by something other than the files that import it.
_SERVED = {
    "FastAPI", "Flask", "Starlette", "Quart", "Sanic", "Litestar", "Celery", "Typer", "Bottle", "Dash",
    "Application", "FastMCP", "App", "Robyn", "get_wsgi_application", "get_asgi_application",
}
_STARTED = {"create_app", "make_app", "get_app", "lambda_handler", "handler"}
_NAMES_A_FILE = re.compile(r"(?<![\w./])([\w./\\-]+\.py|\w+(?:\.\w+)*:\w+|\w+(?:\.\w+)+)(?!\w)")
_LOADS_BY_NAME = {"import_module", "__import__", "run_module", "run_path", "spec_from_file_location", "load_module"}
_PROCESSES = {"multiprocessing", "billiard", "joblib"}  # new processes may skip `if __name__ == "__main__"`
# Calls that run an app until it stops, with functions that were only registered by a decorator.
_RUNNERS = {
    "run", "serve", "serve_forever", "start", "launch", "run_forever", "run_until_complete", "mainloop", "run_polling",
    "start_polling", "infinity_polling", "cmdloop",
}
_LONGEST_COMMAND = 300  # characters. Longer text, such as a prompt, is not searched for file names
_MAX_DEPTH = 40


@dataclass(frozen=True)
class _Step:
    """A statement or expression that runs, in order. If not `sure`, it may also be skipped."""

    module: Module
    node: ast.AST
    sure: bool


@dataclass(frozen=True)
class _Provider:
    """A tracer provider. Without the call that makes it, it is the one set for the whole app."""

    made: ast.Call | None = None
    exports: bool = False


_GLOBAL = _Provider()


@dataclass(frozen=True)
class _Ready:
    """An instrumentor that records calls, and the code that may run before it does."""

    instrumentor: _Instrumentor
    before: dict[ast.AST, Module]


class Tracing:
    def __init__(self, values: Values):
        self.values = values
        self.project: Project = values.project
        self._ready: dict[tuple[Module, bool], list[_Ready]] = {}
        self._imported: dict[Module, set[Module]] = {}
        self._reached: dict[Module, set[Module]] = {}

    def of(self, call: AICall) -> Recorded:
        if not self._used:
            return Recorded.NO
        starts = [entry for entry in self._entries if call.module in self._reach(entry[0])]
        if starts and self._stays_on and all(
            any(_records(r.instrumentor, call) and call.node not in r.before for r in self._ready_in(*entry))
            for entry in starts
        ):
            return Recorded.YES
        return Recorded.PERHAPS if any(_is_related(each, call) for each in self._used) else Recorded.NO

    @cached_property
    def _used(self) -> list[_Instrumentor]:
        """The instrumentors that the app imports."""
        origins = {origin for m in self.project.app_modules for some in m.import_options.values() for origin in some}
        return [
            each for dotted, each in _INSTRUMENTORS.items()
            if any(names_instrumentor(origin, dotted) for origin in origins)
        ]

    @cached_property
    def _stays_on(self) -> bool:
        """Whether nothing in the app may switch tracing off."""
        for module in self.project.app_modules:
            for node in module.nodes:
                given = {node.arg} if isinstance(node, ast.keyword) else {_text(node)}
                if (_names(module, node) | given) & _SWITCHES_OFF or "uninstrument" in given:
                    return False
                if isinstance(node, ast.Call) and self._replaces_exporter(module, node):
                    return False
                if not isinstance(node, ast.Attribute):
                    continue
                if node.attr == "shutdown" and self._is_tracing(module, node.value):
                    return False
                if node.attr == "uninstrument" and not self._is_other_instrumentor(module, node.value):
                    return False
        return True

    def _replaces_exporter(self, module: Module, call: ast.Call) -> bool:
        """Whether a processor that may export nothing takes the place of the one from Phoenix's `register()`."""
        return attr_name(call) == "add_span_processor" and self._has_phoenix and not self._exports(module, call)

    @cached_property
    def _has_phoenix(self) -> bool:
        return any(
            origin.partition(".")[0] == "phoenix"
            for m in self.project.app_modules for some in m.import_options.values() for origin in some
        )

    def _is_tracing(self, module: Module, expr: ast.expr) -> bool:
        name = expr.attr if isinstance(expr, ast.Attribute) else getattr(expr, "id", "")
        if isinstance(expr, ast.Call):
            name = attr_name(expr)
        return bool(_TRACING_NAME.search(name)) or self._provider(module, expr) is not None

    def _is_other_instrumentor(self, module: Module, expr: ast.expr) -> bool:
        """Whether this is plainly an instrumentor of another library, such as requests."""
        made = self._made(module, expr)
        dotted = made[0].qualname(made[1].func) if made is not None else None
        return dotted is not None and dotted not in _INSTRUMENTORS and "nstrument" in dotted

    # -- ways to start the app ---------------------------------------------------

    @cached_property
    def _entries(self) -> list[tuple[Module, bool]]:
        """The files that can be started, each with whether its `if __name__ == "__main__"` runs."""
        modules = self.project.app_modules
        imported = {found for m in modules for found in self._imports(m) if found is not m}
        scripts, loaded = self._named_in_text()
        processes = any(
            origin.partition(".")[0] in _PROCESSES or origin.endswith("ProcessPoolExecutor")
            for m in modules for origin in m.imports.values()
        ) or any("ProcessPoolExecutor" in _names(m, n) for m in modules for n in m.nodes)
        entries = []
        for module in modules:
            guarded = any(_is_guard(n) for n in module.tree.body)
            elsewhere = module in loaded or _is_served(module)
            if guarded or module not in imported or module in scripts or module.dotted.endswith("__main__"):
                entries.append((module, True))
            if elsewhere or guarded and processes:
                entries.append((module, False))
        return entries

    def _named_in_text(self) -> tuple[set[Module], set[Module]]:
        """Files named in text: scripts such as "jobs/nightly.py", and those loaded as "shop.api:app"."""
        scripts: set[Module] = set()
        loaded: set[Module] = set()
        for module in self.project.app_modules:
            for node in module.nodes:
                text = "" if isinstance(module.parents.get(node), ast.Expr) else _text(node)  # not a docstring
                for name in _NAMES_A_FILE.findall(text) if len(text) <= _LONGEST_COMMAND else ():
                    is_path = name.endswith(".py")
                    dotted = re.sub(r"[/\\]+", ".", name[:-3]).strip(".") if is_path else name.partition(":")[0]
                    (scripts if is_path else loaded).update(self.project._candidates(dotted, None))
        return scripts, loaded

    def _imports(self, module: Module) -> set[Module]:
        """Every project file that a file may import, anywhere in it."""
        if module in self._imported:
            return self._imported[module]
        found = {
            each for n in module.nodes if isinstance(n, (ast.Import, ast.ImportFrom))
            for dotted in _dotted(module, n) for each in self.project._candidates(dotted, module)
        }
        if any(_names(module, n) & _LOADS_BY_NAME for n in module.nodes):
            found.update(self.project.app_modules)
        self._imported[module] = found
        return found

    def _reach(self, module: Module) -> set[Module]:
        if module not in self._reached:
            found, pending = {module}, [module]
            while pending:
                new = self._imports(pending.pop()) - found
                found |= new
                pending += new
            self._reached[module] = found
        return self._reached[module]

    # -- what runs, in order -------------------------------------------------------

    def _run(
        self, module: Module, body: list[ast.stmt], script: bool, line: list[_Step], done: set[ast.AST], depth: int,
        sure: bool = True,
    ) -> None:
        """Adds what a block runs. A function that is plainly called is replaced by its statements."""
        for statement in body:
            if sure and isinstance(statement, (ast.Import, ast.ImportFrom)):
                self._import(module, statement, line, done, depth)
                continue
            if _is_guard(statement) and module.parents[statement] is module.tree:
                self._run(module, statement.body if script else statement.orelse, script, line, done, depth, sure)
                continue
            value = getattr(statement, "value", None) if isinstance(statement, _PLAIN) else None
            called = self._plainly_called(module, value) if sure and depth < _MAX_DEPTH else None
            if called is not None and called[1] not in done:
                owner, function, call = called
                done.add(function)
                line += [_Step(module, a, True) for a in [*call.args, *(k.value for k in call.keywords)]]
                self._run(owner, function.body, False, line, done, depth + 1)
            else:
                line.append(_Step(module, statement, sure))
            sure = sure and not _may_return(module, statement)

    def _import(
        self, module: Module, statement: ast.stmt, line: list[_Step], done: set[ast.AST], depth: int
    ) -> None:
        for dotted in _dotted(module, statement):
            root = dotted.partition(".")[0]
            found = self.project.find_module(dotted, module) if root not in sys.stdlib_module_names else None
            if found is None or found.source.is_test or depth >= _MAX_DEPTH:
                if self.project._candidates(dotted, module):
                    line.append(_Step(module, statement, False))
            elif found.tree not in done:
                done.add(found.tree)
                self._run(found, found.tree.body, False, line, done, depth + 1)

    def _plainly_called(self, module: Module, value: ast.AST | None) -> tuple[Module, ast.AST, ast.Call] | None:
        """The project function that `f()`, `asyncio.run(f())` or `sys.exit(f())` runs, if there is no doubt."""
        waited = isinstance(value, ast.Await)
        if isinstance(value, ast.Await):
            value = value.value
        while isinstance(value, ast.Call) and value.args and module.qualname(value.func) in ("asyncio.run", "sys.exit"):
            waited = waited or module.qualname(value.func) == "asyncio.run"
            value = value.args[0]
        found = self.project.find_function(module, value.func) if isinstance(value, ast.Call) else None
        if found is None or found[1].decorator_list or None in found[0].returned.get(found[1], ()):
            return None
        return (*found, value) if waited or isinstance(found[1], ast.FunctionDef) else None

    def _may_run(self, steps: list[_Step]) -> dict[ast.AST, Module]:
        """Every node of the code that some steps may run, going by names alone, so this may be too much."""
        seen: dict[ast.AST, Module] = {}
        pending: list[tuple[Module, ast.AST]] = [(s.module, s.node) for s in steps]
        while pending:
            module, node = pending.pop()
            if node in seen:
                continue
            if _is_guard(node):
                pending += [(module, statement) for statement in node.orelse]
                continue
            seen[node] = module
            if isinstance(node, FUNCTIONS):  # only defined here. Its body is added where its name is used
                spec = node.args
                pending += [(module, n) for n in [*node.decorator_list, *spec.defaults, *spec.kw_defaults] if n]
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                pending += [
                    (found, found.tree) for dotted in _dotted(module, node)
                    for found in self.project._candidates(dotted, module)
                ]
            for name in self._own_names(module, node):
                for owner, function in self.project.functions.get(name, ()):
                    pending += [(owner, statement) for statement in function.body]
                for made in self.project.classes_named.get(name, ()):
                    special = [f for f in made.body if isinstance(f, FUNCTIONS) and f.name.startswith("__")]
                    pending += [(self.project.classes[made], s) for f in special for s in f.body]
            pending += [(module, child) for child in ast.iter_child_nodes(node)]
        return seen

    def _own_names(self, module: Module, node: ast.AST) -> set[str]:
        """The names in a node that may be those of the project's own functions and classes."""
        origins = module.origins(node)
        if origins and not any(self.project._starts_here(origin) for origin in origins):
            return set()  # such as os.getenv
        return _names(module, node) | {_text(node)}

    # -- when tracing is ready -------------------------------------------------------

    def _ready_in(self, module: Module, script: bool) -> list[_Ready]:
        """The instrumentors that are sure to record calls after one way to start the app."""
        key = module, script
        if key not in self._ready:
            line: list[_Step] = []
            self._run(module, module.tree.body, script, line, {module.tree}, 0)
            self._ready[key] = self._find_ready(line)
        return self._ready[key]

    def _find_ready(self, line: list[_Step]) -> list[_Ready]:
        switched_on: dict[str, tuple[int, Module, ast.Call]] = {}  # the first time counts, later ones do nothing
        exported: list[tuple[int, _Provider]] = []
        shared: tuple[int, _Provider | None] | None = None  # the first provider set for the whole app, which stays
        known: set[ast.AST] = set()
        for index, step in enumerate(line):
            for call in _evaluated(step.node) if step.sure else ():
                dotted, module = step.module.qualname(call.func), step.module
                known.add(call)
                if dotted == _SET_GLOBAL and call.args:
                    shared = shared or (index, self._provider(module, call.args[0]))
                elif dotted == _REGISTER and not _is_false(keyword(call, "set_global_tracer_provider")):
                    shared = shared or (index, self._provider(module, call))
                elif not isinstance(call.func, ast.Attribute):
                    continue
                elif call.func.attr == "instrument":
                    which = self._class_of(module, call.func.value)
                    if which in _INSTRUMENTORS:
                        switched_on.setdefault(which, (index, module, call))
                elif call.func.attr == "add_span_processor":
                    provider = self._provider(module, call.func.value)
                    if provider is not None and self._exports(module, call):
                        exported.append((index, provider))
        ready = []
        for which, (index, module, call) in switched_on.items():
            since = self._recorded_from(index, module, call, shared, exported)
            if since is None:
                continue
            before = self._may_run(line[:since])
            if not any(self._upsets(m, n, which, n in known) for n, m in before.items()):
                ready.append(_Ready(_INSTRUMENTORS[which], before))
        return ready

    def _recorded_from(
        self, index: int, module: Module, call: ast.Call, shared: tuple[int, _Provider | None] | None,
        exported: list[tuple[int, _Provider]],
    ) -> int | None:
        """The step from which an instrumentor's records are exported, or None if that is not plain."""
        if call.args or any(k.arg not in _INSTRUMENT_OPTIONS for k in call.keywords):
            return None
        given = keyword(call, "tracer_provider")
        provider = self._provider(module, given) if given is not None and not is_none(given) else _GLOBAL
        if provider == _GLOBAL and shared is not None:
            index, provider = max(index, shared[0]), shared[1]
        if provider is None or provider == _GLOBAL:
            return None
        if provider.exports:
            return index
        places = [
            at for at, to in exported
            if to == provider or to == _GLOBAL and shared is not None and shared[1] == provider and at > shared[0]
        ]
        return max(index, places[0]) if places else None

    def _upsets(self, module: Module, node: ast.AST, which: str, known: bool) -> bool:
        """Whether code that may run before tracing is ready may run the whole app, or set tracing up differently."""
        if not isinstance(node, ast.Call):
            return False
        name, dotted = attr_name(node), module.qualname(node.func) or ""
        if name in _RUNNERS:
            return not dotted.startswith("subprocess.")
        if known:  # taken into account already
            return False
        if name == "instrument" and isinstance(node.func, ast.Attribute):
            return self._class_of(module, node.func.value) in (None, which)
        return name == "set_tracer_provider" or dotted == _REGISTER

    def _made(self, module: Module, expr: ast.AST) -> tuple[Module, ast.Call] | None:
        """The one call that makes what an expression stands for."""
        if any(is_none(value) for value in module.lookup(expr)):
            return None
        found = self.values.written(module, expr)
        made = found[0] if len(found) == 1 else None
        return made if made is not None and isinstance(made[1], ast.Call) else None

    def _class_of(self, module: Module, expr: ast.AST) -> str | None:
        """The imported class of an object, if the code plainly makes it."""
        made = self._made(module, expr)
        if made is None or len(made[0].origins(made[1].func)) != 1:
            return None
        root = next(n for n in ast.walk(made[1].func) if isinstance(n, ast.Name))
        is_own = made[0].binding(root) is not None or root.id in self.project.classes_named
        return None if is_own else made[0].qualname(made[1].func)

    def _provider(self, module: Module, expr: ast.AST, depth: int = 3) -> _Provider | None:
        """The tracer provider that an expression stands for, if it keeps every record."""
        made = self._made(module, expr)
        if made is None:
            return None
        module, call = made
        dotted = module.qualname(call.func)
        if dotted == _GET_GLOBAL:
            return _GLOBAL
        if dotted in _PROVIDER_OPTIONS:
            plain = not call.args and all(k.arg in _PROVIDER_OPTIONS[dotted] for k in call.keywords)
            return _Provider(call, dotted == _REGISTER) if plain else None
        found = self.project.find_function(module, call.func)
        returned = found[0].returned.get(found[1], ()) if found is not None else ()
        if len(returned) != 1 or returned[0] is None or not depth:
            return None
        return self._provider(found[0], returned[0], depth - 1)

    def _exports(self, module: Module, call: ast.Call) -> bool:
        """Whether `add_span_processor(...)` is given an exporter that sends or prints the records."""
        made = self._made(module, call.args[0]) if call.args else None
        if made is None or made[0].qualname(made[1].func) not in _PROCESSORS:
            return False
        exporter = made[1].args[0] if made[1].args else keyword(made[1], "span_exporter")
        dotted = self._class_of(made[0], exporter) if exporter is not None else None
        return dotted == _CONSOLE or (dotted or "").startswith(_EXPORTERS)


def names_instrumentor(origin: str, *which: str) -> bool:
    """Whether an import is of one of these instrumentors, or any, or of a package that holds it."""
    return any(dotted == origin or dotted.startswith(origin + ".") for dotted in which or _INSTRUMENTORS)


def _records(instrumentor: _Instrumentor, call: AICall) -> bool:
    """Whether an instrumentor records a call, as far as its source shows. See docs/library-defaults.md."""
    target = call.target
    if not (target.certain or target.api == "graph") or Also.ANOTHER in target.also:
        return False
    if instrumentor.library == "langchain":
        return target.api != "sdk" and call.method not in EMBED_METHODS  # embeddings have no callbacks
    if target.api != "sdk" or _library(target.library) != instrumentor.library:
        return False
    if instrumentor.records is None:
        return True
    written = set(ast.walk(call.node))
    if call.func not in written or any(
        isinstance(n, ast.Attribute) and n.attr in ("with_raw_response", "with_streaming_response") for n in written
    ):
        return False  # the method may have been fetched before it was replaced by one that records
    return (call.kind, call.method) in instrumentor.records


def _is_related(instrumentor: _Instrumentor, call: AICall) -> bool:
    """Whether an instrumentor may record a call. LangChain's models use the SDKs of their providers."""
    library = _library(call.target.library)
    if library == "litellm":
        return instrumentor.library == "openai"  # which it uses for some providers
    if instrumentor.library == "langchain":
        return call.target.api != "sdk"
    return library in (instrumentor.library, "unknown") or not call.target.certain


def _library(name: str) -> str:
    return "openai" if name == "azure" else name


_PLAIN = (ast.Expr, ast.Assign, ast.AnnAssign, ast.Return)


def _evaluated(node: ast.AST) -> Iterator[ast.Call]:
    """The calls that a plain statement or an expression is sure to make, in order."""
    pending = [getattr(node, "value", None) if isinstance(node, _PLAIN) else node]
    found = []
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Await, ast.Attribute)):
            pending.append(node.value)
        elif isinstance(node, ast.Call):
            found.append(node)
            pending += [node.func, *node.args, *(k.value for k in node.keywords)]
    return reversed(found)  # what a call is given is worked out first


def _dotted(module: Module, statement: ast.Import | ast.ImportFrom) -> list[str]:
    """Every file or folder that an import may run, outer ones first."""
    if isinstance(statement, ast.Import):
        names = [alias.name for alias in statement.names]
    else:
        parts = module.dotted.split(".")
        is_package = module.source.rel.endswith(("__init__.py", "__init__.pyw"))
        names = [origin.lstrip(".") for _, origin in _imported_names(statement, parts if is_package else parts[:-1])]
    found = []
    for name in names:
        parts = [part for part in name.split(".") if part != "*"]
        found += [".".join(parts[:length]) for length in range(1, len(parts) + 1)]
    return list(dict.fromkeys(found))


def _is_guard(node: ast.AST) -> bool:
    """Whether this is `if __name__ == "__main__":`."""
    test = node.test if isinstance(node, ast.If) else None
    return (
        isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
        and {getattr(test.left, "id", None) or _text(test.left),
             getattr(test.comparators[0], "id", None) or _text(test.comparators[0])} == {"__name__", "__main__"}
    )


def _is_served(module: Module) -> bool:
    """Whether a server or other program may load this file itself, as with `uvicorn api:app`."""
    return any(
        isinstance(s, FUNCTIONS) and s.name in _STARTED
        or isinstance(s, (ast.Assign, ast.AnnAssign)) and any(attr_name(c) in _SERVED for c in _evaluated(s))
        for s in module.tree.body
    )


def _may_return(module: Module, statement: ast.stmt) -> bool:
    """Whether the function may end at a statement, so that what follows is not sure to run."""
    if isinstance(statement, (*FUNCTIONS, ast.ClassDef)):
        return False
    here = module.function(statement)
    return isinstance(statement, ast.Raise) or any(
        isinstance(n, ast.Return) and module.function(n) is here for n in ast.walk(statement)
    )


def _names(module: Module, node: ast.AST) -> set[str]:
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, ast.Name):
        return {node.id, *(origin.rpartition(".")[2] for origin in module.import_options.get(node.id, ()))}
    return set()


def _text(node: ast.AST) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _is_false(node: ast.AST | None) -> bool:
    return node is not None and not (isinstance(node, ast.Constant) and node.value is True)
