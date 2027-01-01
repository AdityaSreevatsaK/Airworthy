"""Finds time limits on the wait for work given to an executor, as in `pool.submit(ask, q).result(timeout=20)`.

The limit ends the wait, not the work: the thread goes on until the AI call ends. So it counts only if
whoever waits is then free to go on. Leaving a `with ThreadPoolExecutor()` block, or calling `shutdown()`,
waits for the thread all the same.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from enum import IntEnum
from functools import cached_property

from .analysis import AICall, FUNCTIONS, Module, State, attr_name, keyword
from .later import When, start
from .values import Values

_EXECUTORS = {
    f"concurrent.futures.{name}" for name in (
        "ThreadPoolExecutor", "ProcessPoolExecutor", "thread.ThreadPoolExecutor", "process.ProcessPoolExecutor",
    )
}
# What waits for futures, and where its time limit goes if it is not given by name.
_WAITS = {"result": 0, "exception": 0}
_WAITS_FOR_MANY = {"concurrent.futures.as_completed": 1, "concurrent.futures.wait": 1}
_NO_WAIT = {"cancel", "cancelled", "done", "running"}
_MAX_CALLERS_UP = 6


class Wait(IntEnum):
    UNLIMITED = 0
    PERHAPS = 1  # there is a limit, but it is not plain that it frees whoever waits
    LIMITED = 2


class Futures:
    def __init__(self, values: Values):
        self.values = values
        self.project = values.project
        self._waits: dict[tuple[ast.AST, int], Wait] = {}

    def wait(self, call: AICall) -> Wait:
        """Whether the app limits its wait for a sync AI call that runs in an executor."""
        node, when = start(call)
        if when is not When.NOW or call.streaming or call.wrapper is not None or "submit" not in self._read:
            return Wait.UNLIMITED
        return self._around(call.module, node, 0)

    @cached_property
    def _read(self) -> dict[str, list[tuple[Module, ast.Name | ast.Attribute]]]:
        """Where each name or attribute is read. An imported name also counts under its original name."""
        found = defaultdict(list)
        for module in self.project.app_modules:
            for node in module.nodes:
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    found[node.attr].append((module, node))
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    origins = module.import_options.get(node.id, ())
                    for name in {node.id, *(origin.rpartition(".")[2] for origin in origins)}:
                        found[name].append((module, node))
        return dict(found)

    def _around(self, module: Module, node: ast.AST, depth: int) -> Wait:
        """The wait for the function or lambda that some code is in."""
        for scope in module.enclosing(node):
            if isinstance(scope, ast.Lambda):
                return self._handed_on(module, scope)
            if isinstance(scope, FUNCTIONS):
                if isinstance(scope, ast.AsyncFunctionDef) or None in module.returned.get(scope, ()):
                    return Wait.UNLIMITED
                if (scope, depth) not in self._waits:
                    limit = self._by_users(scope, depth) if depth < _MAX_CALLERS_UP else Wait.UNLIMITED
                    self._waits[scope, depth] = limit
                return self._waits[scope, depth]
        return Wait.UNLIMITED

    def _by_users(self, function: ast.FunctionDef, depth: int) -> Wait:
        """The longest wait of everything that calls a function or hands it on."""
        known = []
        for module, node in self._read.get(function.name, ()):
            parent = module.parents[node]
            if not (isinstance(parent, ast.Call) and parent.func is node):
                known.append(self._handed_on(module, node))
            elif isinstance(node, ast.Name) and node.id != function.name:  # imported under another name
                known.append(self._around(module, parent, depth + 1))
        calls = self.values.calls_of(function)
        if calls is None:  # another function has the same name, or a decorator may change what runs
            return Wait.PERHAPS if any(known) else Wait.UNLIMITED
        known += [self._around(m, c, depth + 1) for m, c in calls.known]
        possible = [self._around(m, c, depth + 1) for m, c in calls.possible]
        if not known:
            return Wait.PERHAPS if any(possible) else Wait.UNLIMITED
        return min(*known, Wait.LIMITED if all(w is Wait.LIMITED for w in possible) else Wait.PERHAPS)

    def _handed_on(self, module: Module, function: ast.AST) -> Wait:
        """The wait for a function that is given to other code, which is only followed into `submit`."""
        call = module.parents[function]
        while isinstance(call, ast.Call) and attr_name(call) == "partial" and call.args[:1] == [function]:
            function, call = call, module.parents[call]
        if not (
            isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "submit"
            and call.args[:1] == [function]
        ):
            return Wait.UNLIMITED
        waits = self._waits_for(module, call)
        if waits:
            limits = [self._limit(module, w, _WAITS[w.func.attr]) for w in waits]
            if Wait.UNLIMITED in limits:
                return Wait.PERHAPS if any(limits) else Wait.UNLIMITED
            return min(limits + [self._frees(module, call.func.value, w) for w in waits])
        if waits is None and any(self._frees(module, call.func.value, w) for w in self._limited_waits(module, call)):
            return Wait.PERHAPS
        return Wait.UNLIMITED

    def _waits_for(self, module: Module, call: ast.Call) -> list[ast.Call] | None:
        """Every `result(...)` of the future that `submit` returns, or None if it goes out of sight."""
        parent = module.parents[call]
        if isinstance(parent, ast.Attribute):
            uses: list[ast.expr] = [call]
        elif isinstance(parent, ast.Assign) and len(parent.targets) == 1 and isinstance(parent.targets[0], ast.Name):
            name, function = parent.targets[0], module.function(call)
            binding = module.binding(name)
            shared = (module.scope(name), name.id) in module.shared or function is None
            if binding is None or len(binding.values) != 1 or shared or module.partly_hidden(name):
                return None
            uses = list(module.uses(function).get(name.id, []))
        else:
            return None
        found = []
        for use in uses:
            method = module.parents[use]
            outer = module.parents[method]
            if not (isinstance(method, ast.Attribute) and isinstance(outer, ast.Call) and outer.func is method):
                return None
            if method.attr in _WAITS:
                found.append(outer)
            elif method.attr not in _NO_WAIT:
                return None
        return found

    def _limited_waits(self, module: Module, call: ast.Call) -> list[ast.Call]:
        """Waits with a time limit in the same function, which may be for this work."""
        found = []
        for node in ast.walk(module.function(call) or module.tree):
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else ""
                place = _WAITS.get(name, _WAITS_FOR_MANY.get(module.qualname(node.func) or ""))
                if place is not None and self._limit(module, node, place):
                    found.append(node)
        return found

    def _limit(self, module: Module, wait: ast.Call, position: int) -> Wait:
        given = keyword(wait, "timeout") or next(iter(wait.args[position:]), None)
        if given is None:
            return Wait.PERHAPS if any(k.arg is None for k in wait.keywords) else Wait.UNLIMITED
        option = self.values.state(module, given)
        if option.state is State.SET:
            return Wait.LIMITED
        return Wait.UNLIMITED if option.state is State.NONE and option.certain else Wait.PERHAPS

    def _frees(self, module: Module, executor: ast.expr, wait: ast.Call) -> Wait:
        """Whether whoever waits can go on when the time is up, although the work goes on."""
        made = self.values.written(module, executor)
        plain = bool(made) and all(
            each is not None and isinstance(each[1], ast.Call) and each[0].qualname(each[1].func) in _EXECUTORS
            for each in made
        )
        answer = Wait.LIMITED if plain else Wait.PERHAPS
        name, function, around = _last_name(executor), module.function(wait), list(module.ancestors(wait))
        given = set(module.ancestors(executor))
        if any(isinstance(p, (ast.While, ast.For)) and p not in given for p in around):
            answer = Wait.PERHAPS  # it may wait for the same work again
        calls = {each[1] for each in made if each is not None}
        code = list(ast.walk(function or module.tree))
        if name and any(_last_name(n) == name and _is_handed_on(module, n) for n in code):
            answer = Wait.PERHAPS  # other code may shut it down
        called = {attr_name(n) for n in code if isinstance(n, ast.Call)}
        for home in {module, *(each[0] for each in made if each is not None)}:
            for node in home.nodes:
                if isinstance(node, ast.withitem) and (
                    node.context_expr in calls or name and _last_name(node.context_expr) == name
                ):
                    block = home.parents[node]
                    if block in around:
                        handled = any(isinstance(p, ast.Try) and p.handlers for p in around[:around.index(block)])
                        answer = min(answer, Wait.PERHAPS if handled else Wait.UNLIMITED)
                    else:  # left before the wait, or at some point by whoever keeps the executor
                        here = home is module and home.function(block) is function
                        answer = min(answer, Wait.UNLIMITED if here else Wait.PERHAPS)
                elif isinstance(node, ast.Call) and attr_name(node) == "shutdown" and _waits(node) and (
                    name and isinstance(node.func, ast.Attribute) and _last_name(node.func.value) == name
                ):
                    place = home.function(node)
                    if place is function and home is module:
                        always = any(
                            isinstance(p, ast.Try) and any(node in ast.walk(s) for s in p.finalbody) for p in around
                        )
                        answer = min(answer, Wait.UNLIMITED if always else Wait.PERHAPS)
                    elif place is not None and place.name in called:  # such as self.close()
                        answer = min(answer, Wait.PERHAPS)
        return answer


def _is_handed_on(module: Module, executor: ast.AST) -> bool:
    """Whether an executor is given to other code or gets another name."""
    parent = module.parents[executor]
    return isinstance(parent, (ast.Call, ast.keyword)) and getattr(parent, "func", None) is not executor or (
        isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and parent.value is executor
    )


def _waits(shutdown: ast.Call) -> bool:
    waits = keyword(shutdown, "wait") or next(iter(shutdown.args), None)
    return not (isinstance(waits, ast.Constant) and not waits.value)


def _last_name(expr: ast.AST) -> str:
    return expr.attr if isinstance(expr, ast.Attribute) else getattr(expr, "id", "")
