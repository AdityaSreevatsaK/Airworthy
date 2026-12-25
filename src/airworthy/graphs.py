"""Reads LangGraph graphs that are built by hand: whether one can loop, and what its nodes run.

A graph is judged only if everything that is done to it can be seen. If a node or an edge is out of
sight, that is said, so that the rules can stay with "possible".
"""

from __future__ import annotations

import ast
import builtins
from collections.abc import Callable
from dataclasses import dataclass

from .analysis import (
    AICall, Binding, FUNCTIONS, Module, Project, SUPPORTED_PACKAGES, attr_name, is_none, keyword,
)
from .later import ASYNC_LAZY_STREAMS, ASYNC_METHODS, LAZY_STREAMS, When, start, when_called
from .values import Values, Written

_END, _START = "__end__", "__start__"
_BUILDS = {
    "add_node", "add_edge", "add_conditional_edges", "set_entry_point", "set_conditional_entry_point",
    "set_finish_point",
}
_JUMPS = {"Command", "Send"}  # returned by a node or a path function, they can lead anywhere
_HANDOFFS = {"langgraph_supervisor", "langgraph_swarm"}  # their tools return a Command
_LISTS = (ast.List, ast.Tuple, ast.Set)
_GROWS = {"append", "extend", "insert", "add", "remove", "pop", "clear"}
_CALLABLE = (ast.Name, ast.Attribute, ast.Lambda, ast.Call)  # values that show what calling a variable runs
_DATA = (ast.Dict, ast.Constant, ast.JoinedStr, ast.Compare)  # values that cannot be a Command or Send
_MAX_NESTED = 6  # names and calls followed to work out one node name
_MAX_PARTS = 1000  # functions and values looked at behind the nodes of one graph


@dataclass(frozen=True)
class Graph:
    actions: tuple[tuple[Module, ast.expr], ...]  # what the nodes run
    edges: dict[str, set[str]] | None  # None if a node may lead somewhere that cannot be seen


@dataclass(frozen=True)
class Inside:
    """What the nodes of a graph do about the AI calls that they make."""

    handled: bool  # no failure of an AI call leaves a node
    logged: bool


@dataclass(frozen=True)
class _Use:
    """A place in the code that names other code of the project, which it may run."""

    node: ast.expr
    module: Module
    code: ast.AST


def graphs_of(values: Values) -> "Graphs":
    if values.graphs is None:
        values.graphs = Graphs(values)
    return values.graphs


class Graphs:
    """One is shared by all the rules in a scan."""

    def __init__(self, values: Values):
        self.values = values
        self.project: Project = values.project
        self._read: dict[ast.Call, Graph | None] = {}
        self._used: dict[ast.AST, tuple[list[_Use], bool]] = {}
        self._runs: dict[ast.AST, list[AICall]] | None = None
        self._insides: dict[ast.Call, Inside | None] = {}
        self._compiled = {agent.origin for agent in self.project.agents if agent.api == "graph"}
        # Every place that seems to ask an AI, including those that could not be followed.
        self._asks: dict[ast.AST, AICall | None] = {u.node: None for u in self.project.unfollowed if 2 in u.rules}
        self._asks |= {call.node: call for call in self.project.calls}
        self._has_jumps = any(
            _is_jump(origin) or origin == "langgraph.types"
            for module in self.project.app_modules for origins in module.import_options.values() for origin in origins
        )

    def read(self, module: Module, compiled: ast.Call) -> Graph | None:
        """The graph behind `builder.compile()`, or None if other code may add to it."""
        if compiled not in self._read:
            assert isinstance(compiled.func, ast.Attribute)
            builder = _Builder(self.project)
            seen = builder.follow(module, compiled.func.value) and len(builder.made) == 1
            self._read[compiled] = None  # the answer while it is being worked out, if a node uses the graph itself
            self._read[compiled] = self._graph(builder.steps) if seen else None
        return self._read[compiled]

    def runs_of(self, function: ast.AST) -> list[AICall]:
        """The calls that run a graph in which this function is a node."""
        if self._runs is None:
            self._runs = {}
            for call in self.project.calls:
                target = call.target
                if target.api != "graph" or target.origin is None or target.module is None:
                    continue
                graph = self.read(target.module, target.origin)
                for action in graph.actions if graph is not None else ():
                    for _, code in self._functions(*action) or ():
                        self._runs.setdefault(code, []).append(call)
        return self._runs.get(function, [])

    def inside(
        self, module: Module, compiled: ast.Call, stops: Callable[[Module, ast.AST], bool],
        logs: Callable[[Module, ast.AST], bool],
    ) -> Inside | None:
        """What the nodes do about their AI calls. None if some code is out of sight, or no AI call was found.

        `stops` says whether an error raised at a place is dealt with in the same function, and `logs` whether
        a function logs what it does.
        """
        if compiled not in self._insides:
            graph = self.read(module, compiled)
            self._insides[compiled] = self._follow_nodes(graph, stops, logs) if graph is not None else None
        return self._insides[compiled]

    def _follow_nodes(
        self, graph: Graph, stops: Callable[[Module, ast.AST], bool], logs: Callable[[Module, ast.AST], bool],
    ) -> Inside | None:
        pending: list[tuple[Module, ast.AST, bool, bool]] = []
        for action in graph.actions:
            functions = self._functions(*action)
            if functions is None:
                return None
            pending += [(home, code, False, False) for home, code in functions]
        seen = set(pending)
        found, handled, logged = False, True, True
        while pending:
            home, code, safe, recorded = pending.pop()
            recorded = recorded or isinstance(code, FUNCTIONS) and logs(home, code)
            for node in ast.walk(code):
                if node in self._asks:
                    found = True
                    handled = handled and (safe or self._ask_is_handled(home, node, stops))
                    logged = logged and recorded
            uses, clear = self._uses(home, code)
            if not clear or len(seen) > _MAX_PARTS:
                return None
            for use in uses:
                when = when_called(use.module, use.code) if isinstance(use.code, FUNCTIONS) else None
                call = home.parents.get(use.node)
                direct = when is not None and isinstance(call, ast.Call) and call.func is use.node
                part = use.module, use.code, safe or direct and _is_handled(home, call, when, stops), recorded
                if part not in seen:
                    seen.add(part)
                    pending.append(part)
        return Inside(handled, logged) if found else None

    def _ask_is_handled(self, module: Module, node: ast.AST, stops: Callable[[Module, ast.AST], bool]) -> bool:
        call = self._asks[node]
        if call is not None:
            return call.target.has_fallbacks or _is_handled(module, *start(call), stops)
        if not isinstance(node, ast.Call):
            return False  # handed to other code to run
        name = attr_name(node)
        when = When.PERHAPS_AWAITED
        if name in LAZY_STREAMS | ASYNC_LAZY_STREAMS:
            when = When.READ
        elif name in ("invoke", "batch"):
            when = When.NOW
        elif name in ASYNC_METHODS:
            when = When.AWAITED
        return _is_handled(module, node, when, stops)

    # -- nodes and edges --------------------------------------------------------------

    def _graph(self, steps: dict[ast.Call, Module]) -> Graph | None:
        actions: list[tuple[Module, ast.expr]] = []
        edges: dict[str, set[str]] | None = {}
        # In the order they are written, so that a loop is shown from where it starts.
        in_order = sorted(steps.items(), key=lambda s: (s[1].rel, s[0].end_lineno or 0, s[0].end_col_offset or 0))
        for call, module in in_order:
            if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
                return None
            if attr_name(call) == "add_node":
                action = keyword(call, "action") or next(iter(call.args[1:2] or call.args[:1]), keyword(call, "node"))
                if action is None:
                    return None
                handler = keyword(call, "error_handler")
                actions += [(module, a) for a in (action, handler) if a is not None and not is_none(a)]
                continue
            added = self._edges(module, call)
            if added is None or edges is None:
                edges = None
                continue
            for name in added[0]:
                edges.setdefault(name, set()).update(added[1])
        if edges is not None and any(self._may_jump(*action) for action in actions):
            edges = None
        return Graph(tuple(actions), edges)

    def _edges(self, module: Module, call: ast.Call) -> tuple[list[str], list[str]] | None:
        """The nodes that one call joins, or None if some cannot be read."""
        method = attr_name(call)
        given = list(call.args)
        if method in ("set_entry_point", "set_finish_point"):
            names = self._names(module, given[0] if given else keyword(call, "key"))
            if names is None:
                return None
            return ([_START], names) if method == "set_entry_point" else (names, [_END])
        if method == "add_edge":
            starts = self._names(module, given[0] if given else keyword(call, "start_key"))
            ends = self._names(module, given[1] if len(given) > 1 else keyword(call, "end_key"))
            # With several names on both sides, as in `for a, b in zip(...)`, it is not clear which belong together.
            if starts is None or ends is None or len(starts) > 1 and len(ends) > 1:
                return None
            return starts, ends
        starts = [_START]
        if method == "add_conditional_edges":
            starts = self._names(module, given.pop(0) if given else keyword(call, "source"))
        path = given[0] if given else keyword(call, "path")
        mapped = given[1] if len(given) > 1 else keyword(call, "path_map")
        if starts is None or path is None or len(given) > 2 or keyword(call, "then") is not None:
            return None
        ends = self._destinations(module, path, None if is_none(mapped) else mapped)
        return (starts, ends) if ends is not None else None

    def _destinations(self, module: Module, path: ast.expr, mapped: ast.expr | None) -> list[str] | None:
        """Where a path function can lead. LangGraph keeps to the path map or a `Literal` return type, if there is one."""
        if mapped is not None:  # a Send gets round it, and a map that is a tuple or set is not used
            names = self._names(module, mapped) if not isinstance(mapped, (ast.Tuple, ast.Set)) else None
            return None if names is None or self._may_jump(module, path) else names
        if _is_tools_condition(module, path):
            return ["tools", _END]
        if isinstance(path, ast.Lambda):
            return self._names(module, path.body)
        found = self._function(module, path)
        if found is None or found[1].decorator_list or self._may_jump(module, path):
            return None
        home, function = found
        declared = function.returns
        if isinstance(declared, ast.Subscript) and (home.qualname(declared.value) or "").endswith(".Literal"):
            return self._names(home, declared.slice)
        names: list[str] = []
        for value in home.returned.get(function, ()):
            more = self._names(home, value)
            if more is None:
                return None
            names += more
        return names or None

    def _names(self, module: Module, expr: ast.AST | None, depth: int = 0) -> list[str] | None:
        """The node names that an expression can give, or None if they cannot all be read."""
        if expr is None or depth > _MAX_NESTED:
            return None
        if isinstance(expr, ast.Constant):
            return [expr.value] if isinstance(expr.value, str) else None
        if isinstance(expr, _LISTS):
            single = not any(isinstance(item, (*_LISTS, ast.Dict, ast.Starred)) for item in expr.elts)
            return self._all_names(module, expr.elts, depth) if single else None
        if isinstance(expr, ast.Dict):
            return self._all_names(module, expr.values, depth) if None not in expr.keys else None
        if isinstance(expr, ast.IfExp):
            return self._all_names(module, [expr.body, expr.orelse], depth)
        if isinstance(expr, ast.Call):
            return self._names_from_call(module, expr, depth)
        if not isinstance(expr, (ast.Name, ast.Attribute)):
            return None
        dotted = module.qualname(expr) or ""
        if dotted.startswith("langgraph.") and dotted.endswith((".END", ".START")) and module.binding(expr) is None:
            return [_END if dotted.endswith(".END") else _START]
        if module.partly_hidden(expr):  # for name in ("search", "answer"): graph.add_edge(name, END)
            items = module.looped_over(expr) if module.binding(expr) is None else []
            return self._names(module, items[0], depth + 1) if len(items) == 1 else None
        written = self.project.dictionary(module, expr)
        if written is not None:
            return self._names(*written, depth + 1)
        found = self.values.written(module, expr)
        if len(found) != 1 or found[0] is None or isinstance(found[0][1], ast.Dict):
            return None
        home, value = found[0]
        name = expr.attr if isinstance(expr, ast.Attribute) else expr.id
        if isinstance(value, (ast.List, ast.Set)) and (_is_changed(module, name) or _is_changed(home, name)):
            return None
        return self._names(home, value, depth + 1)

    def _all_names(self, module: Module, items: list[ast.expr], depth: int) -> list[str] | None:
        found = [self._names(module, item, depth + 1) for item in items]
        return None if None in found else [name for names in found for name in names]

    def _names_from_call(self, module: Module, call: ast.Call, depth: int) -> list[str] | None:
        """Such as sorted(set(ROUTES.values()))."""
        name = attr_name(call)
        if isinstance(call.func, ast.Name):
            plain = name in ("sorted", "set", "list", "tuple", "frozenset") and module.binding(call.func) is None
            return self._names(module, call.args[0], depth + 1) if plain and len(call.args) == 1 else None
        if name not in ("keys", "values") or call.args or call.keywords:
            return None
        written = self.project.dictionary(module, call.func.value)
        if written is None:
            return None
        home, entries = written
        return self._all_names(home, entries.values if name == "values" else entries.keys, depth)

    # -- what the nodes run -------------------------------------------------------------

    def _function(self, module: Module, expr: ast.AST) -> Written | None:
        """The function that a name or `self.name` certainly stands for."""
        method = module.method(expr)
        if method is not None:
            owner = module.owner(expr)
            return (module, method) if module.binding(expr) is None and not self.project.has_subclasses(owner) else None
        return self.project.find_function(module, expr) if isinstance(expr, (ast.Name, ast.Attribute)) else None

    def _functions(self, module: Module, expr: ast.expr, depth: int = 0) -> list[Written] | None:
        """The code that a node runs, or None if it is something else, such as a chain, or out of sight."""
        if depth > _MAX_NESTED:
            return None
        if isinstance(expr, ast.Lambda):
            return [(module, expr)]
        found = self._function(module, expr)
        if found is not None:
            return [found]
        options: list[Written | None] = []
        if isinstance(expr, ast.IfExp):
            options = [(module, expr.body), (module, expr.orelse)]
        elif isinstance(expr, ast.Name) and module.binding(expr) is not None:
            options = self.values.written(module, expr)
        elif isinstance(expr, ast.Call):
            if _is_tool_node(module, expr):
                return [(module, expr)] if self._shows_tools(module, expr) else None
            made = self._function(module, expr.func)
            if module.qualname(expr.func) == "functools.partial" and expr.args:
                options = [(module, expr.args[0])]
            elif made is not None and not made[1].decorator_list:  # a function that makes the node
                options = [(made[0], v) if v is not None else None for v in made[0].returned.get(made[1], ())]
        code: list[Written] = []
        for option in options:
            more = self._functions(*option, depth + 1) if option is not None else None
            if more is None:
                return None
            code += more
        return code or None

    def _shows_tools(self, module: Module, node: ast.Call) -> bool:
        """Whether all the tools of a ToolNode can be seen. They can ask an AI, or return a Command."""
        given = node.args[0] if node.args else keyword(node, "tools")
        for found in self.values.written(module, given) if given is not None else [None]:
            if found is None or not isinstance(found[1], (ast.List, ast.Tuple)):
                return False
            if not all(self._is_plain(found[0], tool, depth=1) for tool in found[1].elts):
                return False
        name = getattr(given, "id", getattr(given, "attr", ""))
        return not (name and _is_changed(module, name))

    def _may_jump(self, module: Module, expr: ast.expr) -> bool:
        """Whether a node or path function may choose the next node itself, with a Command or Send."""
        if all(_returns_data(*code) for code in self._functions(module, expr) or [(module, expr)]):
            return False
        if not self._is_plain(module, expr):
            return True
        pending: list[Written] = [(module, expr)]
        seen = {expr}
        while pending:
            home, code = pending.pop()
            for node in ast.walk(code):
                if isinstance(node, (ast.Name, ast.Attribute)) and any(map(_is_jump, home.origins(node))):
                    return True
                if node in self._compiled:  # a graph inside this one, whose nodes can also lead out of it
                    graph = self.read(home, node)
                    if graph is None:
                        return True
                    pending += [action for action in graph.actions if action[1] not in seen]
                    seen.update(code for _, code in graph.actions)
            uses, clear = self._uses(home, code)
            if not clear and self._has_jumps or len(seen) > _MAX_PARTS:
                return True
            for use in uses:
                if use.code not in seen:
                    seen.add(use.code)
                    pending.append((use.module, use.code))
        return False

    def _is_plain(self, module: Module, expr: ast.expr, depth: int = 0) -> bool:
        """Whether a node is code of the project or something from LangChain, rather than something out of sight."""
        if self._functions(module, expr) is not None:
            return True
        if depth > _MAX_NESTED or isinstance(expr, ast.Call) and _is_tool_node(module, expr):
            return False
        if isinstance(expr, ast.BinOp):
            return self._is_plain(module, expr.left, depth + 1) and self._is_plain(module, expr.right, depth + 1)
        if isinstance(expr, ast.Name) and module.binding(expr) is not None:
            found = self.values.written(module, expr)
            return bool(found) and all(f is not None and self._is_plain(*f, depth + 1) for f in found)
        func = expr.func if isinstance(expr, ast.Call) else expr
        if not isinstance(func, (ast.Name, ast.Attribute)):
            return False
        origins = module.origins(func)
        if origins and module.binding(func) is None:
            return all(origin.startswith(("langchain", "langgraph")) and not _is_jump(origin) for origin in origins)
        if isinstance(expr, ast.Call) and self._function(module, func) is not None:
            home, function = self._function(module, func)
            returned = home.returned.get(function, [])
            return bool(returned) and all(v is not None and self._is_plain(home, v, depth + 1) for v in returned)
        return isinstance(expr, ast.Call) and isinstance(func, ast.Attribute) and self._is_plain(
            module, func.value, depth + 1  # such as builder.compile() or llm.bind_tools(tools)
        )

    def _uses(self, module: Module, code: ast.AST) -> tuple[list[_Use], bool]:
        """Other code of the project that some code may run, and whether everything it calls can be seen.

        This goes by name wherever an object cannot be traced, so it finds too much rather than too little.
        """
        if code not in self._used:
            found: list[_Use] = []
            clear = True
            for node in ast.walk(code):
                if isinstance(node, ast.Call) and node not in self._asks:
                    clear = clear and isinstance(node.func, (ast.Name, ast.Attribute, ast.Lambda))
                if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
                    continue
                parent = module.parents[node]
                call = parent if isinstance(parent, ast.Call) and parent.func is node else None
                if call is not None and call in self._asks:
                    continue
                places, seen = self._behind(module, node, call)
                clear = clear and (seen or call is None)
                found += [_Use(node, *place) for place in places if place[1] is not code]
            self._used[code] = found, clear
        return self._used[code]

    def _behind(self, module: Module, expr: ast.expr, call: ast.Call | None) -> tuple[list[Written], bool]:
        """The code that a name may stand for, and whether that is all it can be."""
        project = self.project
        root = expr
        while isinstance(root, ast.Attribute):
            root = root.value
        imported = isinstance(root, ast.Name) and module.binding(root) is None and bool(module.origins(root))
        if isinstance(expr, ast.Attribute) and not imported:
            places = self.values.methods_behind(module, expr)
            if module.owner(expr) is None:
                return places, True  # a method of some other object, such as `state.get`
            values, seen = self._values_behind(module, expr)
            return places + values, seen and bool(places or values)
        if module.binding(expr) is not None or module.partly_hidden(expr):
            return self._values_behind(module, expr)
        function = project.find_function(module, expr)
        if function is not None:
            return [function], True
        owner = project.find_class(module, expr)
        if owner is not None:  # making an object, or using it with `with` or as a function
            return [
                (project.classes[each], n) for each in self.values.bases(owner) for n in each.body
                if isinstance(n, FUNCTIONS) and n.name.startswith("__")
            ], True
        if imported:
            values, _ = self._values_behind(module, expr)
            own = [o for o in module.origins(expr) if o.partition(".")[0] not in SUPPORTED_PACKAGES]
            return values, bool(values) or not any(map(project.starts_here, own))
        assert isinstance(expr, ast.Name)
        if expr.id == "getattr" and call is not None and len(call.args) > 1:
            name = call.args[1]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                return [(m, f) for m, f in project.functions.get(name.value, ())], True
        return [], hasattr(builtins, expr.id) and expr.id not in ("getattr", "eval", "exec", "globals", "locals")

    def _values_behind(self, module: Module, expr: ast.expr) -> tuple[list[Written], bool]:
        """What a variable is given, and whether that shows everything that calling it can run."""
        places: list[Written] = []
        seen = not module.partly_hidden(expr)
        for binding in self.project.bindings_behind(module, expr):
            home = binding.module
            for value in binding.values:
                if isinstance(value, ast.arg) or isinstance(home.parents.get(value), ast.arg):  # a parameter
                    passed = self.values.written(module, expr)
                    places += [p for p in passed if p is not None and not isinstance(p[1], ast.arg)]
                    seen = seen and bool(passed) and all(p is not None and isinstance(p[1], _CALLABLE) for p in passed)
                elif value not in home.annotations and not is_none(value):
                    places.append((home, value))
                    seen = seen and isinstance(value, _CALLABLE)
        return places, seen


class _Builder:
    """Finds everything that is done to a StateGraph before, or after, it is compiled."""

    def __init__(self, project: Project):
        self.project = project
        self.steps: dict[ast.Call, Module] = {}
        self.made: set[ast.Call] = set()
        self._seen: set[Binding | ast.AST] = set()

    def follow(self, module: Module, expr: ast.AST) -> bool:
        """Whether every use of the graph behind an expression can be seen. Notes the calls that build it."""
        while isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr in _BUILDS:
            self.steps[expr] = module
            expr = expr.func.value
        if isinstance(expr, ast.Call):
            dotted = module.qualname(expr.func) or ""
            if dotted.startswith("langgraph.") and dotted.endswith(".StateGraph"):
                self.made.add(expr)
                return True
            method = module.method(expr.func)
            if method is not None and self.project.has_subclasses(module.owner(expr.func)):
                return False
            found = (module, method) if method is not None else self.project.find_function(module, expr.func)
            if found is None or found[1].decorator_list:
                return False
            if found[1] in self._seen:
                return True
            self._seen.add(found[1])
            returned = found[0].returned.get(found[1], [])
            return len(returned) == 1 and returned[0] is not None and self.follow(found[0], returned[0])
        behind = self.project.bindings_behind(module, expr) if isinstance(expr, (ast.Name, ast.Attribute)) else []
        return len(behind) == 1 and self._named(behind[0])

    def _named(self, binding: Binding) -> bool:
        if binding in self._seen:
            return True
        self._seen.add(binding)
        home, place = binding.module, (binding.scope, binding.name)
        if (
            isinstance(binding.scope, ast.ClassDef) or place in home.opaque or place in home.shared
            or place in home.sharers or place in self.project.set_from_outside
        ):
            return False
        values = [v for v in binding.values if v not in home.annotations or isinstance(home.parents[v], ast.arg)]
        return (
            bool(values) and all(self.follow(home, value) for value in values)
            and all(self._builds(module, use, binding) for module, use in self._uses(binding))
        )

    def _uses(self, binding: Binding) -> list[tuple[Module, ast.expr]]:
        home = binding.module
        found: list[tuple[Module, ast.expr]] = [
            (home, n) for n in home.uses(None).get(binding.name, ()) if home.binding(n) is binding
        ]
        if isinstance(binding.scope, ast.Module):
            for module in self.project.app_modules:
                if module is not home:
                    found += [
                        (module, n) for n in module.nodes
                        if isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Load)
                        and any(o.rpartition(".")[2] == binding.name for o in module.origins(n))
                        and binding in self.project.bindings_behind(module, n)
                    ]
        return found

    def _builds(self, module: Module, use: ast.expr, binding: Binding) -> bool:
        """Whether one use of the graph only adds to it in a way that is understood, compiles it or returns it."""
        node, parent = use, module.parents[use]
        while isinstance(parent, ast.Attribute):
            call = module.parents[parent]
            if not isinstance(call, ast.Call) or call.func is not parent:
                return False
            if parent.attr == "compile":
                return True
            if parent.attr not in _BUILDS:
                return False
            self.steps[call] = module
            node, parent = call, module.parents[call]
        if isinstance(parent, ast.Assign) and len(parent.targets) == 1:
            named = module.binding(parent.targets[0]) if isinstance(parent.targets[0], ast.Name) else None
            return named is not None and self._named(named)
        if isinstance(parent, ast.Return):  # made anew each time, unless it is kept outside the function
            return binding.scope is module.function(use)
        return isinstance(parent, ast.Expr)


def loop_in(edges: dict[str, set[str]]) -> list[str]:
    """A shortest way round from a node back to itself, or nothing if there is none."""
    shortest: list[str] = []
    for first in edges:
        paths, reached = [[first]], {first}
        while paths and (not shortest or len(paths[0]) + 1 < len(shortest)):
            path = paths.pop(0)
            following = edges.get(path[-1], set())
            if first in following:
                shortest = [*path, first]
                break
            for name in sorted(following - reached):
                reached.add(name)
                paths.append([*path, name])
    return shortest


def _is_handled(module: Module, call: ast.AST, when: When, stops: Callable[[Module, ast.AST], bool]) -> bool:
    """Whether the failure of a call is dealt with in its own function, where it is made or awaited."""
    if when in (When.AWAITED, When.PERHAPS_AWAITED):
        call = module.parents[call]
    return when is not When.READ and (when is When.NOW or isinstance(call, ast.Await)) and stops(module, call)


def _returns_data(module: Module, code: ast.AST) -> bool:
    """Whether a function plainly returns a dictionary, a text or nothing, whatever else it does."""
    if isinstance(code, ast.Lambda):
        return isinstance(code.body, _DATA)
    if not isinstance(code, FUNCTIONS) or code.decorator_list:
        return False
    return all(isinstance(value, _DATA) for value in module.returned.get(code, ()))


def _is_jump(origin: str) -> bool:
    package, name = origin.partition(".")[0], origin.rpartition(".")[2]
    return package == "langgraph" and name in _JUMPS or package in _HANDOFFS


def _is_tools_condition(module: Module, path: ast.expr) -> bool:
    dotted = module.qualname(path) or ""
    return dotted.startswith("langgraph.prebuilt.") and dotted.endswith(".tools_condition")


def _is_tool_node(module: Module, call: ast.Call) -> bool:
    dotted = module.qualname(call.func) or ""
    return dotted.startswith("langgraph.prebuilt.") and dotted.endswith(".ToolNode")


def _is_changed(module: Module, name: str) -> bool:
    """Whether a list with this name seems to be changed after it is made."""
    return name in module.refilled or any(
        isinstance(n, ast.Attribute) and n.attr in _GROWS
        and name == getattr(n.value, "id", getattr(n.value, "attr", "")) for n in module.nodes
    )
