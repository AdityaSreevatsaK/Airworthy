"""Follows `**options` to the dictionaries that the project itself builds.

A dictionary is followed if it is made in the function that uses it, returned by a project function, or
passed in by callers that can all be seen. Only the keys that are asked about are kept, once for each way
the code can build the dictionary. Anything that may change it out of sight makes it unknown, because
"this option is missing" must never be a guess.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterable
from typing import TYPE_CHECKING

from .analysis import FUNCTIONS, Module, attr_name

if TYPE_CHECKING:
    from .values import Values

# What one key holds. Otherwise it is (module, value).
ABSENT = None
UNSEEN = "unseen"  # it may be anything, or not there at all
# Whole dictionaries that are not tracked key by key.
ESCAPED = "escaped"  # other code has it and may change it at any time
UNBOUND = "unbound"  # not made yet. Using it would fail, so such a path says nothing

_MAX_STATES = 32
_MAX_DEPTH = 6  # builders and callers followed for one dictionary
_MAX_STATEMENTS = 5000  # statements gone through for one name, counting each turn of a loop
_MAX_NESTING = 50
_STATEMENTS = (ast.stmt, ast.match_case)
_TRIES = (ast.Try, getattr(ast, "TryStar", ast.Try))
_BUILTIN_READERS = {"print", "len", "str", "repr", "bool", "sorted", "list", "tuple", "set", "dict", "isinstance"}
_LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log"}
_READING_METHODS = {"get", "items", "keys", "values", "copy"}
_LOGGER = re.compile(r"(?<![a-z])log(s|ger|ging)?\b|logger\b", re.IGNORECASE)  # such as self._log, not catalog

# A set of possible dictionaries: each is a slot for each key asked about, or ESCAPED or UNBOUND.
States = frozenset


class _GiveUp(Exception):
    pass


class Dictionaries:
    def __init__(self, values: Values):
        self.values = values
        self.project = values.project
        self._runs: dict[tuple, dict[ast.AST, States] | None] = {}  # what a name holds before each statement
        self._insides: dict[ast.AST, _Inside] = {}
        self._active: set[tuple] = set()

    def of_call(self, module: Module, call: ast.Call, names: tuple[str, ...]) -> list[tuple]:
        """What the ** arguments of a call may hold for these keys, one entry for each possibility."""
        unseen = (UNSEEN,) * len(names)
        states = frozenset({(ABSENT,) * len(names)})
        try:
            for item in call.keywords:
                if item.arg is None:
                    states = _merge(states, self._evaluate(module, item.value, item.value, names), len(names))
        except (_GiveUp, RecursionError):
            return [unseen]
        found = {unseen if state == ESCAPED else state for state in states if state != UNBOUND}
        return list(found) or [unseen]

    # -- expressions ----------------------------------------------------------------

    def _evaluate(
        self, module: Module, expr: ast.AST, at: ast.AST, names: tuple[str, ...],
        own: tuple[str, States] | None = None, follow: bool = True,
    ) -> States:
        """The dictionaries an expression may be, where `at` is evaluated.

        `own` holds the states of the name that is being gone through. With `follow` off, another name is
        not looked up, because `a = b` makes two names for one dictionary.
        """
        width = len(names)
        unseen = frozenset({(UNSEEN,) * width})

        def inner(part: ast.AST, follow: bool = True) -> States:
            return self._evaluate(module, part, at, names, own, follow)

        if isinstance(expr, ast.Dict):
            states = frozenset({(ABSENT,) * width})
            for key, value in zip(expr.keys, expr.values):
                if key is None:
                    states = _merge(states, inner(value), width)
                elif not isinstance(key, ast.Constant):
                    states = unseen
                elif key.value in names:
                    states = _set(states, names.index(key.value), (module, value))
            return states
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return _merge(inner(expr.left), inner(expr.right), width)
        if isinstance(expr, ast.IfExp):
            return _limited(inner(expr.body, follow) | inner(expr.orelse, follow), width)
        if isinstance(expr, ast.Await):
            return self._built(module, expr.value, names, awaited=True)
        if isinstance(expr, ast.Call):
            func = expr.func
            if isinstance(func, ast.Name) and func.id == "dict" and self._is_builtin(module, func):
                if len(expr.args) > 1 or any(isinstance(a, ast.Starred) for a in expr.args):
                    return unseen
                states = inner(expr.args[0]) if expr.args else frozenset({(ABSENT,) * width})
                for item in expr.keywords:
                    if item.arg is None:
                        states = _merge(states, inner(item.value), width)
                    elif item.arg in names:
                        states = _set(states, names.index(item.arg), (module, item.value))
                return states
            if isinstance(func, ast.Attribute) and func.attr == "copy" and not expr.args and not expr.keywords:
                return inner(func.value)
            return self._built(module, expr, names, awaited=False)
        if isinstance(expr, ast.Name) and follow:
            if own is not None and expr.id == own[0]:
                return own[1]
            return self._local(module, expr, at, names)
        return unseen

    def _is_builtin(self, module: Module, name: ast.Name) -> bool:
        return module.binding(name) is None and name.id not in module.imports and not module.definitions(name)

    def _built(self, module: Module, call: ast.AST, names: tuple[str, ...], awaited: bool) -> States:
        """What a project function or method returns, if it can only be that function."""
        unseen = frozenset({(UNSEEN,) * len(names)})
        if not isinstance(call, ast.Call):
            return unseen
        method = module.method(call.func)
        found = (module, method) if method is not None else self.project.find_function(module, call.func)
        if found is None:
            return unseen
        home, function = found
        name = function.name
        if method is not None:
            # Another class that sets or defines the name, or code that replaces it, may be what runs.
            if len(self.project._giving.get(name, ())) != 1 or name in self.project._given_later:
                return unseen
            if module.binding(call.func) is not None:
                return unseen
        elif (home.tree, name) in self.project.set_from_outside:
            return unseen
        if function in self._active or len(self._active) >= _MAX_DEPTH:
            return unseen
        returned = home.returned.get(function, ())
        if (
            len(self.project.functions[function.name]) != 1 or function.decorator_list
            or isinstance(function, ast.AsyncFunctionDef) is not awaited or any(v is None for v in returned)
        ):
            return unseen
        states: States = frozenset()
        self._active.add(function)
        try:
            for value in returned:
                if not (isinstance(value, ast.Constant) and value.value is None):  # `**None` would fail
                    states |= self._evaluate(home, value, value, names)
        finally:
            self._active.discard(function)
        return _limited(states, len(names)) if states else unseen

    # -- names ----------------------------------------------------------------------

    def _local(self, module: Module, name: ast.Name, at: ast.AST, names: tuple[str, ...]) -> States:
        """What a local variable or parameter holds when `at` is evaluated."""
        unseen = frozenset({(UNSEEN,) * len(names)})
        binding = module.binding(name)
        if binding is None or not isinstance(binding.scope, FUNCTIONS) or module.scope(at) is not binding.scope:
            return unseen  # such as a global, or a variable of an outer function
        key = module, binding.scope, name.id, names
        if key not in self._runs:
            if key in self._active or len(self._active) >= _MAX_DEPTH:
                return unseen
            self._active.add(key)
            try:
                self._runs[key] = self._go_through(module, binding.scope, name.id, names)
            except (_GiveUp, RecursionError):
                self._runs[key] = None
            finally:
                self._active.discard(key)
        before = self._runs[key]
        statement = _statement(module, at)
        return unseen if before is None else before.get(statement, unseen)

    def _go_through(self, module: Module, function: ast.AST, name: str, names: tuple[str, ...]) -> dict:
        if function not in self._insides:
            self._insides[function] = _Inside(function)
        inside = self._insides[function]
        if inside.dynamic or name in inside.shared:
            raise _GiveUp
        uses: dict[ast.AST, list[ast.Name]] = defaultdict(list)
        for use in inside.names.get(name, ()):
            scope = module.scope(use)
            if scope is function:
                uses[_statement(module, use)].append(use)
            elif module.binding(use) is not None and module.binding(use).scope is function:
                if not isinstance(use.ctx, ast.Load) or _action(module, use)[0] != "read":
                    raise _GiveUp  # a function or lambda inside changes it, at a time that is not known
        # A `finally` runs after a `return` in its `try`, so it can change what was returned.
        if any(use in inside.finally_ and _action(module, use)[0] != "read" for found in uses.values() for use in found):
            raise _GiveUp
        # Other statements cannot change the name or where the code goes, so they are passed over.
        relevant: set[ast.AST] = set()
        for node in (*uses, *inside.exits):
            while node is not function and node not in relevant:
                relevant.add(node)
                node = module.parents[node]
        flow = _Flow(self, module, name, names, uses, relevant)
        flow.block(function.body, self._initial(module, function, name, names, uses))
        return flow.before

    def _initial(
        self, module: Module, function: ast.AST, name: str, names: tuple[str, ...], uses: dict,
    ) -> States:
        """What a name holds as its function starts: for a parameter, what the callers pass."""
        spec = function.args
        positional = [*spec.posonlyargs, *spec.args]
        arg = next((a for a in [*positional, *spec.kwonlyargs, spec.vararg, spec.kwarg] if a and a.arg == name), None)
        if arg is None:
            return frozenset({UNBOUND})
        unseen = frozenset({(UNSEEN,) * len(names)})
        special = function.name.startswith("__") and function.name != "__init__"
        if arg in (spec.vararg, spec.kwarg) or special or function.name in self.project._passed_on:
            return unseen
        callers = self.values._callers(module, function)
        if callers is None:
            return unseen
        if arg in positional:
            index = positional.index(arg)
            from_end = len(positional) - index
            default = spec.defaults[-from_end] if from_end <= len(spec.defaults) else None
        else:
            index, default = None, spec.kw_defaults[spec.kwonlyargs.index(arg)]
        states: States = frozenset()
        for caller, call, skipped in callers:
            given = next((k.value for k in call.keywords if k.arg == name), None)
            if any(isinstance(a, ast.Starred) for a in call.args):
                return unseen
            if given is None and index is not None and 0 <= index - skipped < len(call.args):
                given = call.args[index - skipped]
            if given is not None:
                states |= self._evaluate(caller, given, given, names)
            elif any(k.arg is None for k in call.keywords) or default is None:
                return unseen
            elif isinstance(default, ast.Constant) and default.value is None:
                states |= {UNBOUND}  # the code must give it a dictionary before it is used
            else:
                # A default dictionary is shared by all calls, so a change in one is seen by the next.
                changed = any(_action(module, u)[0] != "read" for us in uses.values() for u in us)
                if changed or not isinstance(default, ast.Dict):
                    return unseen
                states |= self._evaluate(module, default, default, names)
        return _limited(states, len(names))


class _Inside:
    """What there is inside one function, gathered once for all the names in it."""

    def __init__(self, function: ast.AST):
        self.names: dict[str, list[ast.Name]] = defaultdict(list)
        self.shared: set[str] = set()  # declared global or nonlocal, here or in a function inside
        self.dynamic = False  # code that can reach any local variable
        self.finally_: set[ast.AST] = set()
        self.exits: list[ast.AST] = []  # statements that leave a block early
        for node in ast.walk(function):
            if isinstance(node, ast.Name):
                self.names[node.id].append(node)
                self.dynamic = self.dynamic or node.id in ("locals", "vars", "eval", "exec")
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                self.shared.update(node.names)
            elif isinstance(node, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                self.exits.append(node)
            elif isinstance(node, _TRIES):
                self.finally_.update(child for statement in node.finalbody for child in ast.walk(statement))


class _Flow:
    """Goes through a function in the order it runs, tracking one name."""

    def __init__(self, owner: Dictionaries, module: Module, name: str, names: tuple[str, ...], uses: dict, relevant: set):
        self.owner, self.module, self.name, self.names, self.uses = owner, module, name, names, uses
        self.relevant = relevant
        self.before: dict[ast.AST, States] = {}
        self.watching: list[set] = []  # every state inside a `try` or `with`, which an error can leave anywhere
        self.loops: list[tuple[set, set]] = []  # the states at each `break` and `continue`
        self.steps = 0

    def block(self, statements: list, states: States) -> States:
        for statement in statements:
            states = self.statement(statement, states)
        return states

    def statement(self, node: ast.AST, states: States) -> States:
        if not states or node not in self.relevant:
            return states  # after a `return` or similar, or nothing to do with the name
        self.steps += 1
        if self.steps > _MAX_STATEMENTS or len(self.watching) + len(self.loops) > _MAX_NESTING:
            raise _GiveUp
        self.before[node] = _limited(self.before.get(node, frozenset()) | states, len(self.names))
        for seen in self.watching:
            seen |= states
        after = self.effects(node, states)
        for seen in self.watching:
            seen |= after
        if isinstance(node, ast.If):
            return self.join(self.block(node.body, after), self.block(node.orelse, after))
        if isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
            return self.loop(node, states)
        if isinstance(node, _TRIES):
            return self.attempt(node, after)
        if isinstance(node, (ast.With, ast.AsyncWith)):
            self.watching.append(set(after))
            out = self.block(node.body, after)
            inside = self.watching.pop()
            return self.join(out, frozenset(inside))  # the context manager may stop an error
        if isinstance(node, ast.Match):
            out = after
            for case in node.cases:
                out = self.join(out, self.statement(case, after))
            return out
        if isinstance(node, ast.match_case):
            return self.block(node.body, after)
        if isinstance(node, (ast.Return, ast.Raise)):
            return frozenset()
        if isinstance(node, (ast.Break, ast.Continue)) and self.loops:
            self.loops[-1][isinstance(node, ast.Continue)].update(after)
            return frozenset()
        return after

    def join(self, *parts: States) -> States:
        return _limited(frozenset().union(*parts), len(self.names))

    def loop(self, node: ast.AST, entry: States) -> States:
        while True:
            header = self.effects(node, entry)
            self.before[node] = self.join(self.before[node], entry)
            breaks: set = set()
            continues: set = set()
            self.loops.append((breaks, continues))
            out = self.block(node.body, header)
            self.loops.pop()
            again = self.join(entry, out, frozenset(continues))
            if again == entry:
                break
            entry = again
        forever = isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and bool(node.test.value)
        normal = frozenset() if forever else self.block(node.orelse, self.effects(node, entry))
        return self.join(normal, frozenset(breaks))

    def attempt(self, node: ast.AST, entry: States) -> States:
        self.watching.append(set(entry))
        out = self.block(node.body, entry)
        raised = frozenset(self.watching.pop())
        self.watching.append(set(raised))
        out = self.block(node.orelse, out)
        for handler in node.handlers:
            out = self.join(out, self.block(handler.body, raised))
        anywhere = frozenset(self.watching.pop())
        if node.finalbody:
            self.block(node.finalbody, anywhere)  # on the way out with an error
            out = self.block(node.finalbody, out)
        return out

    def effects(self, node: ast.AST, states: States) -> States:
        """What one statement, or the first line of a compound one, does to the name."""
        uses = sorted(self.uses.get(node, ()), key=lambda u: (u.lineno, u.col_offset))
        stores = []
        for use in uses:
            if isinstance(use.ctx, ast.Store):
                stores.append(use)
            elif isinstance(use.ctx, ast.Load):
                states = self.apply(node, _action(self.module, use), states)
        for use in stores:  # what is assigned is worked out first
            states = self.rebind(node, use, states)
        return states

    def apply(self, node: ast.AST, action: tuple, states: States) -> States:
        kind, *detail = action
        width = len(self.names)
        if kind == "read":
            return states
        if kind == "escape":
            return frozenset(UNBOUND if s == UNBOUND else ESCAPED for s in states)
        if kind == "clear":
            return _each(states, lambda state: (ABSENT,) * width)
        if kind == "merge":
            call = detail[0]
            if len(call.args) > 1 or any(isinstance(a, ast.Starred) for a in call.args):
                return self.lose(states)
            for part in call.args:
                states = _merge(states, self.evaluate(node, part, states), width)
            for item in call.keywords:
                if item.arg is None:
                    states = _merge(states, self.evaluate(node, item.value, states), width)
                elif item.arg in self.names:
                    states = _set(states, self.names.index(item.arg), (self.module, item.value))
            return states
        key, value = detail
        if not isinstance(key, ast.Constant):
            return self.lose(states)
        if key.value not in self.names:
            return states
        index = self.names.index(key.value)
        slot = UNSEEN if value is UNSEEN else (self.module, value) if value is not None else ABSENT
        if kind == "setdefault":
            return _each(states, lambda s: s if s[index] is not ABSENT else (*s[:index], slot, *s[index + 1:]))
        return _set(states, index, slot)

    def evaluate(self, node: ast.AST, expr: ast.AST, states: States, follow: bool = True) -> States:
        return self.owner._evaluate(self.module, expr, expr, self.names, (self.name, states), follow)

    def lose(self, states: States) -> States:
        return _each(states, lambda state: (UNSEEN,) * len(self.names))

    def rebind(self, node: ast.AST, use: ast.Name, states: States) -> States:
        unseen = frozenset({(UNSEEN,) * len(self.names)})
        if isinstance(node, ast.Assign) and node.targets == [use] or isinstance(node, ast.AnnAssign) and node.target is use:
            if node.value is None:
                return states
            return self.evaluate(node, node.value, states, follow=False)
        if isinstance(node, ast.AugAssign) and node.target is use and isinstance(node.op, ast.BitOr):
            return _merge(states, self.evaluate(node, node.value, states), len(self.names))
        return unseen


def _statement(module: Module, node: ast.AST) -> ast.AST:
    """The statement that a node is part of. For `if x:` and the like, only the first line counts."""
    while not isinstance(node, _STATEMENTS):
        node = module.parents[node]
    return node


def _action(module: Module, use: ast.Name) -> tuple:
    """What one reading of a name does to the dictionary it holds."""
    node: ast.AST = use
    parent = module.parents[node]
    while isinstance(parent, ast.BoolOp) or isinstance(parent, ast.IfExp) and node is not parent.test:
        node, parent = parent, module.parents[parent]
    if isinstance(parent, ast.Subscript) and parent.value is node:
        if isinstance(parent.ctx, ast.Load):
            return ("read",)
        if isinstance(parent.ctx, ast.Del):
            return ("pop", parent.slice, None)
        statement = module.parents[parent]
        assigned = isinstance(statement, ast.Assign) and parent in statement.targets
        assigned = assigned or isinstance(statement, ast.AnnAssign) and statement.value is not None
        return ("set", parent.slice, statement.value if assigned else UNSEEN)
    if isinstance(parent, ast.Attribute):
        call = module.parents[parent]
        if not (isinstance(call, ast.Call) and call.func is parent):
            return ("escape",)
        if parent.attr in _READING_METHODS:
            return ("read",)
        if parent.attr == "update":
            return ("merge", call)
        if parent.attr == "clear":
            return ("clear",)
        if parent.attr in ("pop", "setdefault") and call.args:
            if parent.attr == "pop":
                return ("pop", call.args[0], None)
            return ("setdefault", call.args[0], call.args[1] if len(call.args) > 1 else ast.Constant(None))
        return ("escape",)
    if isinstance(parent, ast.keyword):
        if parent.arg is None:
            return ("read",)  # spread into a call, which gets a copy
        parent = module.parents[parent]
        return ("read",) if _only_reads(module, parent) else ("escape",)
    if isinstance(parent, ast.Call):
        return ("read",) if parent.func is not node and _only_reads(module, parent) else ("escape",)
    if isinstance(parent, ast.Dict):
        spread = any(key is None and value is node for key, value in zip(parent.keys, parent.values))
        return ("read",) if spread else ("escape",)
    if isinstance(parent, ast.BinOp):
        return ("read",) if isinstance(parent.op, ast.BitOr) else ("escape",)
    if isinstance(parent, (ast.Compare, ast.UnaryOp, ast.FormattedValue, ast.Starred, ast.Expr)):
        return ("read",)
    if isinstance(parent, (ast.If, ast.While, ast.IfExp, ast.Assert)) and parent.test is node:
        return ("read",)
    if isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)) and parent.iter is node:
        return ("read",)
    return ("escape",)


def _only_reads(module: Module, call: ast.AST) -> bool:
    """Whether a function certainly leaves a dictionary it is given unchanged."""
    if not isinstance(call, ast.Call):
        return False
    func = call.func
    if isinstance(func, ast.Name):
        return func.id in _BUILTIN_READERS and module.binding(func) is None and not module.definitions(func)
    name = attr_name(call)
    if name in ("dumps", "deepcopy"):
        return True
    return name in _LOG_METHODS and bool(_LOGGER.search(ast.unparse(func.value)))


def _limited(states: Iterable, width: int) -> States:
    states = frozenset(states)
    if len(states) <= _MAX_STATES:
        return states
    return frozenset({ESCAPED if ESCAPED in states else (UNSEEN,) * width})


def _each(states: States, change) -> States:
    """Apply a change to every dictionary that can still be tracked."""
    return frozenset(state if state in (ESCAPED, UNBOUND) else change(state) for state in states)


def _set(states: States, index: int, slot) -> States:
    return _each(states, lambda state: (*state[:index], slot, *state[index + 1:]))


def _merge(first: States, second: States, width: int) -> States:
    """The dictionaries made by putting the entries of the second into the first."""
    found = set()
    for state in first:
        if state in (ESCAPED, UNBOUND):
            found.add(state)
            continue
        for other in second:
            if other == UNBOUND:
                continue
            if other == ESCAPED:
                other = (UNSEEN,) * width
            found.add(tuple(old if new is ABSENT else new for old, new in zip(state, other)))
        if len(found) > _MAX_STATES:
            break
    return _limited(found, width)
