"""Reads LangGraph graphs that are built in plain sight, to clear findings that do not apply to them.

A finding is cleared only if everything it depends on is written out where it can be read. Whatever is not
recognised here keeps the finding, because a missed gap is worse than a false alarm.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from graphlib import CycleError, TopologicalSorter

from .analysis import AICall, Binding, FUNCTIONS, Module, Project, attr_name, keyword
from .later import When, start
from .values import Written

_END = "__end__"
_NODE_OPTIONS = {"cache_policy", "defer", "metadata", "retry_policy"}  # those that run no code of the app as a node
_DATA = (ast.Constant, ast.Dict, ast.DictComp, ast.JoinedStr)  # values that cannot be a Command or Send
_TOOL = ("langchain.tools.tool", "langchain_core.tools.tool")
_TRIES = (ast.Try, ast.TryStar)
_DYNAMIC = ("eval", "exec", "globals", "locals", "vars")  # they can change a graph or function unseen
# With these, a graph inside a node can choose what the outer graph does next.
_LEAVES_INNER_GRAPH = ("PARENT", "ParentCommand", "__parent__", "langgraph_supervisor", "langgraph_swarm")

# Calls that cannot ask an AI model.
_BUILTINS = {
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list", "max", "min",
    "print", "range", "repr", "round", "set", "sorted", "str", "sum", "tuple", "zip",
}
_METHODS = {
    "append", "copy", "endswith", "extend", "format", "get", "items", "join", "keys", "lower", "replace", "split",
    "splitlines", "startswith", "strip", "title", "upper", "values",
}
_LIBRARIES = ("datetime.", "json.", "langchain_core.messages.", "math.", "os.", "re.", "time.", "uuid.")


@dataclass
class Graph:
    nodes: list[ast.expr] = field(default_factory=list)
    routers: list[ast.expr] = field(default_factory=list)
    edges: dict[str, list[str]] | None = field(default_factory=dict)  # None if one of them cannot be read


@dataclass
class _Inside:
    """What the code behind a graph does about the AI calls that it makes."""

    asks: bool = False
    seen: bool = True  # everything it calls is known
    handled: bool = True  # no error of an AI call gets out, other than as one of those in `raised`
    logged: bool = True
    raised: set[ast.ClassDef] = field(default_factory=set)


class Graphs:
    """One is shared by all the rules in a scan."""

    def __init__(self, project: Project, is_log_call: Callable[[Module, ast.AST], bool]):
        self.project = project
        self._is_log_call = is_log_call
        self._read: dict[ast.Call, Graph | None] = {}
        self._insides: dict[ast.Call, _Inside | None] = {}
        self._asks = {call.node: call for call in project.calls}
        self._unfollowed = {use.node for use in project.unfollowed}

    def loop(self, module: Module, compiled: ast.Call) -> list[str] | None:
        """The way round if the edges lead back to a node, [] if the graph cannot loop, or None if that is unclear."""
        graph = self._graph(module, compiled)
        if graph is None or graph.edges is None:
            return None
        try:
            TopologicalSorter(graph.edges).prepare()
        except CycleError as error:
            return error.args[1][::-1]  # the edges are given to it the other way round
        if any(name in self._mentions for name in _LEAVES_INNER_GRAPH):
            return None
        return [] if all(self._stays(module, node) for node in graph.nodes) else None

    def handles(self, run: AICall) -> bool:
        """Whether no error of an AI call made in the graph gets past the place where the graph is run."""
        inside = self._inside(run)
        if inside is None or not inside.handled:
            return False
        return not inside.raised or _at_once(run) and inside.raised <= self._caught_around(run)

    def logs(self, run: AICall) -> bool:
        """Whether every AI call made in the graph is logged there."""
        inside = self._inside(run)
        return inside is not None and inside.logged

    # -- how the graph is built ----------------------------------------------------------

    def _graph(self, module: Module, compiled: ast.Call) -> Graph | None:
        """The graph behind `builder.compile()`, or None if something may be done to it that cannot be read."""
        if compiled not in self._read:
            steps = self._steps(module, compiled)
            self._read[compiled] = self._built(module, steps) if steps is not None else None
        return self._read[compiled]

    def _steps(self, module: Module, compiled: ast.Call) -> list[tuple[ast.Call, dict[str, ast.expr]]] | None:
        """The calls that build a graph, with the values of loop variables in each.

        The builder has to be a variable that is only used to add to the graph and to compile it, in the
        function or file that makes it.
        """
        assert isinstance(compiled.func, ast.Attribute)
        name = _chain(compiled.func.value)[0]
        binding = module.binding(name)
        if not isinstance(name, ast.Name) or binding is None or _is_dynamic(module):
            return None
        scope, made = binding.scope, self._only_value(binding)
        elsewhere = isinstance(scope, ast.Module) and self._mentions.get(name.id, set()) - {module}
        if made is None or elsewhere or module in self._mentions.get("builder", ()):  # `graph.builder` leads to it too
            return None
        first, calls = _chain(made)
        assigned = module.parents[made]
        alone = isinstance(assigned, ast.AnnAssign) or isinstance(assigned, ast.Assign) and len(assigned.targets) == 1
        if not alone or not isinstance(first, ast.Call) or not _is_from_langgraph(module, first.func, "StateGraph"):
            return None
        steps: list[tuple[ast.Call, dict[str, ast.expr]]] = [(call, {}) for call in calls]
        for use in module.uses(None if isinstance(scope, ast.Module) else scope)[name.id]:
            if module.binding(use) is not binding:
                continue
            calls = _calls_on(module, use)
            if not calls or module.scope(use) is not scope:
                return None
            compiles = attr_name(calls[-1]) == "compile"
            rounds = _rounds(module, calls[-1], scope)
            if rounds is None and not (compiles and len(calls) == 1):
                return None  # added under a condition, or in a way that is not plain
            added = calls[:-1] if compiles else calls
            if any(_position(call) > _position(compiled) for call in added):
                return None  # it is changed after this
            steps += [(call, values) for values in rounds or () for call in added]
        return steps

    def _built(self, module: Module, steps: list[tuple[ast.Call, dict[str, ast.expr]]]) -> Graph | None:
        graph = Graph()
        for call, values in steps:
            method, given = attr_name(call), [_value(arg, values) for arg in call.args]
            options = {option.arg for option in call.keywords}
            if method == "add_node" and len(given) in (1, 2) and options <= _NODE_OPTIONS:
                graph.nodes.append(given[-1])
                continue
            if method in ("set_entry_point", "set_finish_point"):
                continue  # nothing leads back to the start, or on from the end
            joined = None
            if method == "add_edge" and len(given) == 2 and not options:
                joined = _names(module, given[0], values), _names(module, given[1], values)
            elif method == "add_conditional_edges" and len(given) in (2, 3) and options <= {"path_map"}:
                path_map = given[2] if len(given) == 3 else keyword(call, "path_map")
                joined = _names(module, given[0], values), self._destinations(module, given[1], path_map, values)
                graph.routers.append(given[1])
            else:
                return None
            if graph.edges is None or joined[0] is None or joined[1] is None:
                graph.edges = None
                continue
            for name in joined[0]:
                graph.edges.setdefault(name, []).extend(joined[1])
        return graph

    def _destinations(
        self, module: Module, router: ast.expr, path_map: ast.expr | None, values: dict[str, ast.expr],
    ) -> list[str] | None:
        """Where a router can lead, or None if that is not written out."""
        known = ["tools", _END] if _is_from_langgraph(module, router, "tools_condition") else None
        found = self._plain(module, router)
        if known is None and found is not None and found[0] is module:
            options = [option for value in _returned(*found) for option in _options(value)]
            names = [_names(module, option, {}) for option in options]
            known = [name for each in names for name in each] if names and None not in names else None
        if path_map is None:
            return known
        if known is None and (found is None or "Send" in self._mentions):
            return None  # a Send gets round the path map
        if isinstance(path_map, ast.Dict) and None not in path_map.keys:
            path_map = ast.List(path_map.values)
        # LangGraph ignores a path map that is empty, or a tuple or set.
        return _names(module, path_map, values) or None if isinstance(path_map, ast.List) else None

    def _stays(self, module: Module, node: ast.expr) -> bool:
        """Whether a node leaves it to the edges where to go next, because all it returns is plain data."""
        if isinstance(node, ast.Call) and _is_from_langgraph(module, node.func, "ToolNode"):
            tools = node.args[0] if len(node.args) == 1 and not node.keywords else None
            return isinstance(tools, ast.List) and all(
                self._returns_data(self._plain(module, item, tool=True)) for item in tools.elts
            )
        return self._returns_data(self._plain(module, node))

    def _returns_data(self, found: Written | None) -> bool:
        if found is None:
            return False
        runs_agent = any(n in self._asks and self._asks[n].target.api in ("agent", "graph") for n in ast.walk(found[1]))
        return not runs_agent and all(isinstance(value, _DATA) for value in _returned(*found))

    def _plain(self, module: Module, expr: ast.expr, tool: bool = False) -> Written | None:
        """The lambda or undecorated project function that an expression certainly stands for. A tool may have @tool."""
        if isinstance(expr, ast.Lambda):
            return module, expr
        found = self.project.find_function(module, expr) if isinstance(expr, (ast.Name, ast.Attribute)) else None
        if found is None:
            return None
        home, function = found
        place = home.scope(function), function.name
        replaced = any(place in names for names in (
            home.bindings, home.sharers, home.class_defs, self.project.set_from_outside,
        ))
        plain = all(tool and home.qualname(d) in _TOOL for d in function.decorator_list)
        return found if plain and not replaced and not _is_dynamic(home) and None not in _returned(*found) else None

    @cached_property
    def _mentions(self) -> dict[str, set[Module]]:
        """The names that each file imports, reads from an object or has as text, and the files."""
        found: dict[str, set[Module]] = {}
        for module in self.project.modules:
            names = {origin for origins in module.import_options.values() for origin in origins}
            names = {name.rpartition(".")[2] for name in names} | {name.partition(".")[0] for name in names}
            for node in module.nodes:
                if isinstance(node, ast.Attribute):
                    names.add(node.attr)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    names.add(node.value)
                elif isinstance(node, ast.Name) and "*" in module.import_options:
                    names.add(node.id)
            for name in names:
                found.setdefault(name, set()).add(module)
        return found

    # -- what its nodes do about AI calls ------------------------------------------------

    def _inside(self, run: AICall) -> _Inside | None:
        """What the nodes and routers do about their AI calls, or None if some of it is out of sight."""
        target = run.target
        known = target.api == "graph" and target.origin is not None and target.module is not None
        if not known or not self._runs_only(run, target.origin):
            return None
        if target.origin not in self._insides:
            graph = self._graph(target.module, target.origin)
            inside = self._follow(target.module, graph) if graph is not None else None
            self._insides[target.origin] = inside if inside is not None and inside.seen and inside.asks else None
        return self._insides[target.origin]

    def _runs_only(self, run: AICall, compiled: ast.Call) -> bool:
        """Whether a run is certainly of this graph alone: `builder.compile().invoke()`, or a variable for just that."""
        graph = run.func.value if isinstance(run.func, ast.Attribute) else None
        if not isinstance(graph, ast.Name):
            return graph is compiled
        behind = self.project.bindings_behind(run.module, graph)
        return len(behind) == 1 and not run.module.partly_hidden(graph) and self._only_value(behind[0]) is compiled

    def _only_value(self, binding: Binding) -> ast.AST | None:
        """The one value that a variable of a function or file is ever given, if that is certain."""
        home, place = binding.module, (binding.scope, binding.name)
        values = [value for value in binding.values if value not in home.annotations]
        changed = place in home.opaque or place in home.shared or place in home.sharers
        certain = len(values) == 1 and not changed and place not in self.project.set_from_outside
        return values[0] if certain and not isinstance(binding.scope, ast.ClassDef) else None

    def _follow(self, module: Module, graph: Graph) -> _Inside:
        """Looks through the nodes, the routers and the project functions that they call."""
        parts = [p for p in graph.nodes + graph.routers if not _is_from_langgraph(module, p, "tools_condition")]
        inside = _Inside()
        # With each function, whether the code that runs it catches its errors, and whether that logs.
        pending = [(self._plain(module, part), False, False) for part in parts]
        followed = set(pending)
        while pending and inside.seen:
            found, safe, logged = pending.pop()
            if found is None:
                inside.seen = False
                break
            called = set(self._look_into(*found, inside, safe, logged)) - followed
            followed |= called
            pending += called
        return inside

    def _look_into(
        self, module: Module, code: ast.AST, inside: _Inside, safe: bool, logged: bool,
    ) -> Iterator[tuple[Written | None, bool, bool]]:
        """Notes what some code does itself, and gives the functions that it calls."""
        logged = logged or any(self._is_log_call(module, n) and _always(module, n, code) for n in ast.walk(code))
        for node in ast.walk(code):
            caught = safe or _is_caught(module, node, code)
            if isinstance(node, ast.Raise) and not caught:
                error = self._error(module, node.exc)
                inside.raised |= {error} - {None}
                inside.handled = inside.handled and error is not None
            elif isinstance(node, ast.Await) and not isinstance(node.value, ast.Call) or node in self._unfollowed:
                inside.seen = False
            elif isinstance(node, (ast.Name, ast.Attribute)) and self._may_run_later(module, node):
                inside.seen = False
            elif isinstance(node, ast.Call) and not self._is_harmless(module, node):
                if not _is_direct(module, node, code):
                    inside.seen = False
                elif node in self._asks:
                    ask = self._asks[node]
                    inside.asks = True
                    inside.handled = inside.handled and caught and _at_once(ask)
                    inside.logged = inside.logged and (logged or ask.wrapper == "logged")
                else:
                    helper = self._plain(module, node.func)
                    waits = isinstance(module.parents[node], ast.Await)
                    if helper is not None and isinstance(helper[1], ast.AsyncFunctionDef) and not waits:
                        helper = None
                    yield helper, caught, logged

    def _may_run_later(self, module: Module, name: ast.Name | ast.Attribute) -> bool:
        """Whether a name is used here for a function that is not called, or for work that was started elsewhere."""
        parent = module.parents[name]
        if isinstance(parent, ast.Attribute) or isinstance(parent, ast.Call) and parent.func is name:
            return False
        if isinstance(name, ast.Attribute):
            return name.attr in self.project.functions
        if name.id in self.project.functions and self.project.find_function(module, name) is not None:
            return True
        return any(
            isinstance(part, ast.GeneratorExp)
            or isinstance(part, ast.Call) and not self._is_harmless(binding.module, part)
            for binding in self.project.bindings_behind(module, name) if binding.scope is not module.scope(name)
            for value in binding.values for part in ast.walk(value)
        )

    def _is_harmless(self, module: Module, call: ast.Call) -> bool:
        """Whether a call plainly has nothing to do with AI, such as logging or handling text."""
        func, origins = call.func, module.origins(call.func)
        if self._is_log_call(module, call) or isinstance(module.parents[call], ast.Raise) and self._error(module, call):
            return True
        if isinstance(func, ast.Name) and not origins:
            return func.id in _BUILTINS and module.binding(func) is None and not module.definitions(func)
        if origins:
            return all(origin.startswith(_LIBRARIES) for origin in origins)
        return isinstance(func, ast.Attribute) and func.attr in _METHODS and func.attr not in self.project.functions

    def _error(self, module: Module, expr: ast.expr | None) -> ast.ClassDef | None:
        """The error class of the project that is named here."""
        found = self.project.find_class(module, expr.func if isinstance(expr, ast.Call) else expr) if expr else None
        return found[1] if found is not None else None

    def _caught_around(self, run: AICall) -> set[ast.ClassDef | None]:
        """The project's own errors that are caught where a graph is run, in the same function."""
        found: set[ast.ClassDef | None] = set()
        for block in _blocks_around(run.module, run.node, run.module.function(run.node)):
            if not any(isinstance(n, ast.Raise) for handler in block.handlers for n in ast.walk(handler)):
                for handler in block.handlers:
                    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
                    found |= {self._error(run.module, kind) for kind in types}
        return found


def _chain(expr: ast.expr) -> tuple[ast.expr, list[ast.Call]]:
    """What a chain such as `g.add_node(...).add_edge(...)` starts from, and its calls, the first one first."""
    calls: list[ast.Call] = []
    while (
        isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
        and expr.func.attr.startswith(("add_", "set_"))
    ):
        calls.insert(0, expr)
        expr = expr.func.value
    return expr, calls


def _calls_on(module: Module, use: ast.expr) -> list[ast.Call]:
    """The calls in a chain that starts from a name, up to `compile()`."""
    calls: list[ast.Call] = []
    node = use
    while isinstance(module.parents[node], ast.Attribute):
        call = module.parents[module.parents[node]]
        if not isinstance(call, ast.Call) or call.func is not module.parents[node]:
            return []
        calls.append(call)
        node = call
        if attr_name(call) == "compile":
            break
    return calls


def _rounds(module: Module, call: ast.Call, scope: ast.AST) -> list[dict[str, ast.expr]] | None:
    """The values of the loop variables each time a statement runs, or None if it is not certain to run."""
    statement = module.parents[call]
    if not isinstance(statement, (ast.Assign, ast.Expr, ast.Return)):
        return None
    loop = module.parents[statement]
    if loop is scope:
        return [{}]
    if (
        not isinstance(loop, ast.For) or module.parents[loop] is not scope or loop.orelse
        or not isinstance(loop.iter, (ast.List, ast.Tuple)) or not all(isinstance(s, ast.Expr) for s in loop.body)
    ):
        return None
    rounds = []
    for item in loop.iter.elts:
        targets, items = [loop.target], [item]
        if isinstance(loop.target, ast.Tuple) and isinstance(item, (ast.List, ast.Tuple)):
            targets, items = loop.target.elts, item.elts
        if len(targets) != len(items) or not all(isinstance(target, ast.Name) for target in targets):
            return None
        rounds.append({target.id: value for target, value in zip(targets, items)})
    return rounds


def _value(expr: ast.expr, values: dict[str, ast.expr]) -> ast.expr:
    return values.get(expr.id, expr) if isinstance(expr, ast.Name) else expr


def _names(module: Module, expr: ast.expr, values: dict[str, ast.expr]) -> list[str] | None:
    """The node names that are written out in an expression, or None if there is anything else in it."""
    expr = _value(expr, values)
    if isinstance(expr, ast.List):
        found = [_names(module, item, values) for item in expr.elts]
        return None if None in found else [name for names in found for name in names]
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    return next(([text] for name, text in (("END", _END), ("START", "__start__"))
                 if _is_from_langgraph(module, expr, name)), None)


def _options(expr: ast.expr) -> list[ast.expr]:
    """What `a if x else b if y else c` can give."""
    options = [expr]
    while conditional := next((option for option in options if isinstance(option, ast.IfExp)), None):
        options.remove(conditional)
        options += [conditional.body, conditional.orelse]
    return options


def _returned(module: Module, code: ast.AST) -> list[ast.expr | None]:
    return [code.body] if isinstance(code, ast.Lambda) else module.returned.get(code, [])


def _is_from_langgraph(module: Module, expr: ast.expr, name: str) -> bool:
    origins = module.origins(expr)
    return bool(origins) and module.binding(expr) is None and not module.partly_hidden(expr) and all(
        origin.startswith("langgraph.") and origin.endswith("." + name) for origin in origins
    )


def _is_dynamic(module: Module) -> bool:
    """Whether names in a file may stand for something other than what it shows."""
    return "*" in module.import_options or any(name in module.uses(None) for name in _DYNAMIC)


def _position(node: ast.expr) -> tuple[int, int]:
    return node.end_lineno or 0, node.end_col_offset or 0


def _at_once(call: AICall) -> bool:
    """Whether an AI call has failed or finished by the time the next statement runs."""
    node, when = start(call)
    waited = isinstance(call.module.parents[node], ast.Await)
    return not call.streaming and (when is When.NOW or waited and when in (When.AWAITED, When.PERHAPS_AWAITED))


def _is_direct(module: Module, node: ast.AST, code: ast.AST) -> bool:
    """Whether a node runs as part of some code, and not in a function, lambda or generator inside it."""
    around = next(n for n in module.ancestors(node) if n is code or isinstance(
        n, (*FUNCTIONS, ast.Lambda, ast.GeneratorExp, ast.ClassDef, ast.arguments)
    ))
    return around is code


def _always(module: Module, node: ast.AST, code: ast.AST) -> bool:
    """Whether a statement runs each time some code gets to the end, unless that returns early."""
    for parent in module.ancestors(node):
        if parent is code:
            return True
        if not isinstance(parent, (ast.Expr, ast.With, ast.AsyncWith, *_TRIES)):
            return False
    return False


def _blocks_around(module: Module, node: ast.AST, code: ast.AST | None) -> Iterator[ast.Try]:
    """The `try` blocks in some code whose errors include those of a node."""
    child = node
    for parent in module.ancestors(node):
        if parent is code:
            return
        if isinstance(parent, ast.Try) and child in parent.body:
            yield parent
        child = parent


def _is_caught(module: Module, node: ast.AST, code: ast.AST) -> bool:
    """Whether any error raised by a node is caught in the same code. Errors raised in handlers are separate."""
    return any(
        handler.type is None or isinstance(handler.type, ast.Name) and handler.type.id in ("Exception", "BaseException")
        for block in _blocks_around(module, node, code) for handler in block.handlers
    )
