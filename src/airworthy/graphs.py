"""Reads LangGraph graphs that are built in plain sight, to tell those that cannot loop from the others.

A graph is cleared only if everything it depends on is written out where it can be read. Whatever is not
recognised here keeps the finding, because a missed gap is worse than a false alarm.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field
from functools import cached_property
from graphlib import CycleError, TopologicalSorter

from .analysis import RUN_METHODS, SUPPORTED_PACKAGES, Binding, Module, Project, attr_name, keyword
from .values import Written

_END = "__end__"
_NODE_OPTIONS = {"cache_policy", "defer", "metadata", "retry_policy"}  # those that run no code of the app as a node
_DATA = (ast.Constant, ast.Dict, ast.DictComp, ast.JoinedStr)  # values that cannot be a Command or Send
_TOOL = ("langchain.tools.tool", "langchain_core.tools.tool")
_DYNAMIC = ("eval", "exec", "globals", "locals", "vars")  # they can change a graph or function unseen
# With these, a graph inside a node can choose what the outer graph does next.
_LEAVES_INNER_GRAPH = ("PARENT", "ParentCommand", "__parent__", "langgraph_supervisor", "langgraph_swarm")
_KNOWN_PACKAGES = sys.stdlib_module_names | SUPPORTED_PACKAGES | {"pydantic"}  # they run no graph of their own

_Step = tuple[ast.Call, dict[str, ast.expr]]


@dataclass
class Graph:
    schemas: list[ast.expr] = field(default_factory=list)  # the types that StateGraph is given
    nodes: list[ast.expr] = field(default_factory=list)
    routers: list[ast.expr] = field(default_factory=list)  # functions that choose the next node
    edges: dict[str, list[str]] | None = field(default_factory=dict)  # None if one of them cannot be read
    sure: dict[str, list[str]] = field(default_factory=dict)  # without those that may never be taken


class Graphs:
    """The graphs of one project."""

    def __init__(self, project: Project):
        self.project = project
        self._agent_runs = {call.node for call in project.calls if call.target.api in ("agent", "graph")}
        self._dynamic: dict[Module, bool] = {}
        self._data_only: dict[ast.AST, bool] = {}

    def loop(self, module: Module, compiled: ast.Call) -> list[str] | None:
        """The way round if the edges lead back to a node, [] if the graph cannot loop, or None if that is unclear."""
        graph = self.graph(module, compiled)
        if graph is None or graph.edges is None:
            return None
        if _way_round(graph.edges):
            return _way_round(graph.sure)
        if self._runs_package_graph or any(name in self._mentions for name in _LEAVES_INNER_GRAPH):
            return None
        return [] if all(self._stays(module, node) for node in graph.nodes) else None

    def graph(self, module: Module, compiled: ast.Call) -> Graph | None:
        """The graph behind `builder.compile()`, or None if something may be done to it that cannot be read."""
        found = self._steps(module, compiled)
        return self._built(module, *found) if found is not None else None

    def _steps(self, module: Module, compiled: ast.Call) -> tuple[ast.Call, list[_Step]] | None:
        """The call that makes a StateGraph, and those that add to it with the values of loop variables in each.

        The builder has to be a variable that is only used to add to the graph and to compile it, in the
        function or file that makes it.
        """
        assert isinstance(compiled.func, ast.Attribute)
        name = _chain(compiled.func.value)[0]
        binding = module.binding(name)
        if not isinstance(name, ast.Name) or binding is None or self.is_dynamic(module):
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
        steps: list[_Step] = [(call, {}) for call in calls]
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
        return first, steps

    def _built(self, module: Module, made: ast.Call, steps: list[_Step]) -> Graph | None:
        graph = Graph(schemas=[*made.args, *(option.value for option in made.keywords)])
        for call, values in steps:
            method, given = attr_name(call), [_value(arg, values) for arg in call.args]
            options = {option.arg for option in call.keywords}
            if method == "add_node" and len(given) in (1, 2) and options <= _NODE_OPTIONS:
                graph.nodes.append(given[-1])
                continue
            if method in ("set_entry_point", "set_finish_point"):
                continue  # nothing leads back to the start, or on from the end
            before = _names(module, given[0], values) if given else None
            if method == "add_edge" and len(given) == 2 and not options:
                after = _names(module, given[1], values)
                # A node that waits for several others may not run again.
                sure = after if before is not None and len(before) == 1 else None
            elif method == "add_conditional_edges" and len(given) in (2, 3) and options <= {"path_map"}:
                graph.routers.append(given[1])
                path_map = given[2] if len(given) == 3 else keyword(call, "path_map")
                after, sure = self._destinations(module, given[1], path_map, values)
            else:
                return None
            if graph.edges is None or before is None or after is None:
                graph.edges = None
                continue
            for name in before:
                graph.edges.setdefault(name, []).extend(after)
                graph.sure.setdefault(name, []).extend(sure or [])
        return graph

    def _destinations(
        self, module: Module, router: ast.expr, path_map: ast.expr | None, values: dict[str, ast.expr],
    ) -> tuple[list[str] | None, list[str]]:
        """Where a router can lead, or None if that is not written out, and those that it is not known to leave out."""
        returned = ["tools", _END] if _is_from_langgraph(module, router, "tools_condition") else None
        found = self.plain(module, router)
        if returned is None and found is not None:
            options = [option for value in _returned(*found) for option in _options(value)]
            names = [_names(found[0], option, {}) for option in options]
            returned = [name for each in names for name in each] if names and None not in names else None
        known = returned if found is None or found[0] is module else None
        if path_map is None:
            return known, known or []
        if known is None and (found is None or "Send" in self._mentions):
            return None, []  # a Send gets round the path map
        if returned is None and self._is_from_package([(found[0], value) for value in _returned(*found)]):
            return None, []  # it may be a Send
        if isinstance(path_map, ast.Dict) and None not in path_map.keys:
            ways = list(zip(path_map.keys, path_map.values))
        else:  # LangGraph ignores a path map that is empty, or a tuple or set.
            ways = [(item, item) for item in path_map.elts] if isinstance(path_map, ast.List) else []
        after = _names(module, ast.List([target for _, target in ways]), values) or None
        used = [way for way in ways if returned is None or set(_names(module, way[0], values) or ()) & set(returned)]
        return after, _names(module, ast.List([target for _, target in used]), values) or []

    def _stays(self, module: Module, node: ast.expr) -> bool:
        """Whether a node leaves it to the edges where to go next, because all it returns is plain data."""
        if isinstance(node, ast.Call) and _is_from_langgraph(module, node.func, "ToolNode"):
            tools = node.args[0] if len(node.args) == 1 and not node.keywords else None
            return isinstance(tools, ast.List) and all(
                self._returns_data(self.plain(module, item, _TOOL)) for item in tools.elts
            )
        return self._returns_data(self.plain(module, node))

    def _returns_data(self, found: Written | None) -> bool:
        if found is None:
            return False
        code = found[1]
        if code not in self._data_only:  # many graphs may share it
            data_only = all(isinstance(value, _DATA) for value in _returned(*found))
            self._data_only[code] = data_only and self._agent_runs.isdisjoint(ast.walk(code))
        return self._data_only[code]

    def plain(self, module: Module, expr: ast.expr, decorators: tuple[str, ...] = ()) -> Written | None:
        """The lambda or project function that an expression certainly stands for, if it has no other decorators."""
        if isinstance(expr, ast.Lambda):
            return module, expr
        found = self.project.find_function(module, expr) if isinstance(expr, (ast.Name, ast.Attribute)) else None
        if found is None:
            return None
        home, function = found
        place = home.scope(function), function.name
        replaced = function.name in self._reassigned or any(place in names for names in (
            home.bindings, home.sharers, home.class_defs, self.project.set_from_outside,
        ))
        plain = all(decorator_name(home, d) in decorators for d in function.decorator_list)
        if replaced or not plain or self.is_dynamic(home) or None in _returned(*found):
            return None
        return found

    @cached_property
    def _reassigned(self) -> set[str]:
        """Names that a file imports and then gives another value, which files that import them from there get."""
        return {
            origin.rpartition(".")[2] for module in self.project.modules
            for name, origins in module.import_options.items() if (module.tree, name) in module.bindings
            for origin in origins
        }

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

    @cached_property
    def _runs_package_graph(self) -> bool:
        """Whether the app runs something from another package that may be a graph, which could lead out of itself."""
        return self._is_from_package([
            (module, call.func) for module in self.project.app_modules for call in module.nodes
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in RUN_METHODS
        ])

    def _is_from_package(self, values: list[Written]) -> bool:
        """Whether one of some values is made by an installed package that may use LangGraph itself."""
        pending = list(values)
        followed: set[ast.AST | Binding] = set()
        while pending:
            module, value = pending.pop()
            if value in followed:
                continue
            followed.add(value)
            for origin in module.origins(value):
                if not self._is_known(module, origin):
                    return True
                place, _, name = origin.rpartition(".")
                home = self.project.find_module(place, module) if place else None
                imported = home.binding_in(home.tree, name) if home is not None else None
                pending += _given(imported, followed)
            pending += _given(module.binding(value), followed)
            if isinstance(value, ast.Call):
                made_by = self.project.find_function(module, value.func)
                pending += [(made_by[0], v) for v in _returned(*made_by) if v is not None] if made_by else []
                pending.append((module, value.func))
            else:
                pending += [(module, part) for part in ast.iter_child_nodes(value) if isinstance(part, ast.expr)]
        return False

    def _is_known(self, module: Module, origin: str) -> bool:
        """Whether an import is of the project itself, or of a package that is known not to lead out of a graph."""
        parts = origin.split(".")
        if parts[0] in _KNOWN_PACKAGES or parts[0].startswith("langchain"):
            return True
        return any(self.project.find_module(".".join(parts[:n]), module) for n in range(1, len(parts) + 1))

    def _only_value(self, binding: Binding) -> ast.AST | None:
        """The one value that a variable of a function or file is ever given, if that is certain."""
        home, place = binding.module, (binding.scope, binding.name)
        values = [value for value in binding.values if value not in home.annotations]
        changed = place in home.opaque or place in home.shared or place in home.sharers
        certain = len(values) == 1 and not changed and place not in self.project.set_from_outside
        return values[0] if certain and not isinstance(binding.scope, ast.ClassDef) else None

    def is_dynamic(self, module: Module) -> bool:
        """Whether names in a file may stand for something other than what it shows."""
        if module not in self._dynamic:
            self._dynamic[module] = (
                "*" in module.import_options or any(name in module.uses(None) for name in _DYNAMIC)
                or any(_is_recaptured(module, node) for node in module.nodes)
            )
        return self._dynamic[module]


def decorator_name(module: Module, decorator: ast.expr) -> str:
    """The imported name of a decorator, with () after it if it is given options, as in `@lru_cache(maxsize=8)`."""
    if isinstance(decorator, ast.Call):
        return f"{module.qualname(decorator.func)}()"
    return module.qualname(decorator) or ""


def _way_round(edges: dict[str, list[str]]) -> list[str] | None:
    try:
        TopologicalSorter(edges).prepare()
    except CycleError as error:
        return error.args[1][::-1]  # the edges are given to it the other way round
    return None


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


def _given(binding: Binding | None, followed: set[ast.AST | Binding]) -> list[Written]:
    """The values of a variable, the first time that it is asked for."""
    if binding is None or binding in followed:
        return []
    followed.add(binding)
    return [(binding.module, value) for value in binding.values]


def _is_recaptured(module: Module, node: ast.AST) -> bool:
    """Whether a `match` pattern gives another value to a name that the file also defines, imports or assigns."""
    if not isinstance(node, (ast.MatchAs, ast.MatchStar, ast.MatchMapping)):
        return False
    name = node.rest if isinstance(node, ast.MatchMapping) else node.name
    return name in module.import_options or any(
        (scope, name) in given for scope in module.enclosing(node)
        for given in (module.defined, module.class_defs, module.bindings)
    )


def _position(node: ast.expr) -> tuple[int, int]:
    return node.end_lineno or 0, node.end_col_offset or 0
