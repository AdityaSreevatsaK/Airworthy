"""Finds the clients and models that a changed setting may belong to, as in `for c in clients: c.timeout = 5`.

passed.py follows a client only where the code settles which one it is. Here the question is the reverse: whether a
change may reach a client at all, because then "no timeout is set" is not certain. So everything that the changed
object may be is followed, through lists, dictionaries, attributes, parameters and functions kept under other names.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

from .analysis import LAYER_METHODS, Binding, Module, Target, attr_name, class_around, keyword, method_of

if TYPE_CHECKING:
    from .passed import Passed

_MAX_STATES = 20000
_MAX_LAYERS = 10
_MAX_PICKS = 5  # deeper than this, any item counts

# Which item of a collection is meant: a key or index written in the code, or one of these.
_ANY = "any one item"
_DEEP = "the object itself, or any item in it at any depth"


@dataclass(frozen=True)
class _Key:
    value: object


Pick = str | _Key
Picks = tuple[Pick, ...]  # the first is the one to take from the expression at hand
Layers = tuple[ast.Call, ...]
Places = Iterator[tuple[Module, ast.AST, Picks]]
State = tuple[ast.AST, Picks, Layers]

_LITERALS = (ast.List, ast.Tuple, ast.Set)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp)
_SAME_ITEMS = {"list", "tuple", "set", "frozenset", "deque", "sorted", "reversed", "iter", "islice", "cycle"}
_REGROUPED = {"zip", "enumerate", "chain", "from_iterable", "filter", "zip_longest", "product", "dict", "defaultdict"}
_ONE_ITEM = {"next", "choice", "min", "max"}
_TAKES_ITEM = {"get", "pop", "popleft", "get_nowait", "setdefault", "__getitem__"}
_KEEPS_ITEMS = {"copy", "values"}
_PUTS_ITEM = {"append": 0, "appendleft": 0, "add": 0, "put": 0, "put_nowait": 0, "insert": 1}
_PUTS_ITEMS = {"extend", "extendleft", "update"}
# Calls whose result still runs a function that they are given.
_WRAPPERS = {"partial", "partialmethod", "staticmethod", "classmethod", *_SAME_ITEMS, *_REGROUPED}
_PROPERTIES = {"property", "cached_property"}


@dataclass(frozen=True)
class _Put:
    """Something put into a collection after it is made."""

    module: Module
    value: ast.AST
    key: Pick | None  # None: all the items of `value` are added
    home: Module  # the file that `holder` is in
    holder: ast.AST  # the collection
    inside: bool = False  # it is put into another collection that is inside this one


@dataclass(frozen=True)
class _Kept:
    """A value given to an attribute, anywhere in the project."""

    module: Module
    holder: ast.AST  # the object, the class, or the call that makes the object
    value: ast.AST


class Reach:
    def __init__(self, passed: Passed):
        self.passed = passed
        self.values = passed.values
        self.project = passed.project
        self._holders: dict[ast.AST, list[Binding]] = {}  # the names that collections are kept under
        self._calls: dict[ast.AST, list[tuple[Module, ast.Call, ast.AST, bool]]] = {}

    def behind(self, starts: list[tuple[Module, ast.AST]]) -> list[tuple[list[Target], bool]]:
        """The clients and models that each expression may stand for, and whether the `openai` module is one of them.

        All are followed together, because in a tangled project most of them lead through the same code.
        """
        numbers: dict[State, int] = {}
        places: list[tuple[Module, State]] = []
        ahead: list[list[int]] = []  # for each state, the numbers of those one step back
        ends: list[Target | None] = []  # None: the `openai` module
        own: dict[int, int] = {}  # the end that a state is, as a bit

        def number(module: Module, state: State) -> int:
            expr, picks, layers = state
            if len(picks) > _MAX_PICKS:
                state = expr, (*picks[:_MAX_PICKS - 1], _DEEP), layers
            if state not in numbers:
                numbers[state] = len(places)
                places.append((module, state))
            return numbers[state]

        first = [number(module, (expr, (), ())) for module, expr in starts]
        for module, state in places:  # which grows on the way
            if len(places) > _MAX_STATES:  # too tangled to follow, so any of them may be meant
                return [(self._all_made(), True)] * len(starts)
            end, following = self._look(module, state)
            if end:
                own[len(ahead)] = 1 << len(ends)
                ends += end
            ahead.append([number(*place) for place in following])
        reached = _all_ahead(ahead, own)
        found = [[end for i, end in enumerate(ends) if reached[each] >> i & 1] for each in first]
        return [([end for end in each if end is not None], None in each) for each in found]

    def _look(self, module: Module, state: State) -> tuple[list[Target | None], list[tuple[Module, State]]]:
        """The client or model that a state is, or None for the `openai` module, and otherwise what is one step back."""
        expr, picks, layers = state
        itself = not picks or picks[0] is _DEEP
        if itself and is_openai(module, expr):
            return [None], []
        made = self.project._constructed(module, expr) if isinstance(expr, ast.Call) else None
        if made is not None:
            return [replace(made, layers=layers)] if itself else [], []
        found = []
        if itself and _makes_copy(expr):
            if len(layers) < _MAX_LAYERS:
                found.append((module, (expr.func.value, picks, (expr, *layers))))
            if expr.func.attr != "copy" or not picks:
                return [], found
        steps = dict.fromkeys(self._step(module, expr, picks))
        return [], found + [(near, (value, rest, layers)) for near, value, rest in steps]

    def _all_made(self) -> list[Target]:
        calls = ((m, n) for m in self.project.app_modules for n in m.nodes if isinstance(n, ast.Call))
        return [made for made in (self.project._constructed(*call) for call in calls) if made is not None]

    def _step(self, module: Module, expr: ast.AST, picks: Picks) -> Places:
        """What an expression may stand for, one step back."""
        if isinstance(expr, (ast.Await, ast.NamedExpr)):
            yield module, expr.value, picks
        elif isinstance(expr, ast.IfExp):
            yield module, expr.body, picks
            yield module, expr.orelse, picks
        elif isinstance(expr, ast.BoolOp):
            for value in expr.values if isinstance(expr.op, ast.Or) else expr.values[-1:]:
                yield module, value, picks
        elif isinstance(expr, ast.BinOp):  # two collections joined
            if picks:
                yield module, expr.left, _any_index(picks)
                yield module, expr.right, _any_index(picks)
        elif isinstance(expr, ast.Subscript):
            key = self.passed.session_values(module, expr)
            if key is not None:
                yield from ((near, value, picks) for near, value in key)
            elif isinstance(expr.slice, ast.Slice):
                yield module, expr.value, _any_index(picks)
            else:
                yield module, expr.value, (_key(expr.slice), *picks)
        elif isinstance(expr, _LITERALS):
            yield from _from_items(module, expr.elts, picks)
        elif isinstance(expr, ast.Dict):
            yield from _from_entries(module, list(zip(expr.keys, expr.values)), picks)
        elif isinstance(expr, _COMPREHENSIONS):
            if picks:
                yield module, expr.elt, _rest(picks)
        elif isinstance(expr, ast.DictComp):
            if picks:
                yield module, expr.value, _rest(picks)
        elif isinstance(expr, ast.Call):
            yield from self._from_call(module, expr, picks)
        elif isinstance(expr, ast.arg):
            yield from self._from_callers(module, expr, picks)
        elif isinstance(expr, ast.Name):
            yield from self._from_name(module, expr, picks)
        elif isinstance(expr, ast.Attribute):
            yield from self._from_attribute(module, expr, picks)

    def _from_name(self, module: Module, expr: ast.Name, picks: Picks) -> Places:
        bindings = self.project._bindings_behind(module, expr)
        for near, value in self._written(module, expr):
            yield near, value, picks
        for binding in bindings:
            near, name = binding.module, binding.name
            yield from ((near, arg, picks) for arg in parameters(binding))  # also if it is given another value
            scopes = [near.shared.get((binding.scope, name)), *near.sharers.get((binding.scope, name), ())]
            for scope in scopes:  # other functions that declare the name global
                other = near.binding_in(scope, name) if scope is not None else None
                yield from ((near, value, picks) for value in (other.values if other is not None else ()))
            yield from _unpacked(near, binding.scope, name, picks)
            for kept in self._kept.get(name, ()) if isinstance(binding.scope, ast.Module) else ():
                dotted = kept.module.qualname(kept.holder)  # such as `shared.client = x` in another file
                if dotted and self.project.find_module(dotted, kept.module) is near:
                    yield kept.module, kept.value, picks
        if not bindings:
            for scope, name in module._hidden_keys(expr):
                yield from _unpacked(module, scope, name, picks)
            if expr.id in module.captured:
                yield from _captured(module, expr)
        for put in self._puts.get(expr.id, ()) if picks and bindings else ():
            if self._is_held_by(put, bindings):
                yield from _from_put(put, picks)

    def _from_attribute(self, module: Module, expr: ast.Attribute, picks: Picks) -> Places:
        """What `x.name` may have been given, also by code outside the class of x."""
        kept_in_session = self.passed.session_values(module, expr)
        if kept_in_session is not None:
            yield from ((near, value, picks) for near, value in kept_in_session)
            return
        for near, value in self._written(module, expr):
            yield near, value, picks
        for near, function in self.project.functions.get(expr.attr, ()):
            if any(_last(d) in _PROPERTIES for d in function.decorator_list):
                yield from self._from_returned(near, function, picks)
        classes = self._classes(module, expr.value)
        for name in (expr.attr, None):  # None: a setattr with a name worked out as the code runs
            for kept in self._kept.get(name, ()):
                if self._may_be_same(classes, self._classes(kept.module, kept.holder)):
                    yield kept.module, kept.value, picks
        owner = module.owner(expr)
        if owner is not None:
            yield from _unpacked(module, owner, "self." + expr.attr, picks)
        # For `shared.clients`, where `shared` is a file of the project, what that file gives the name.
        bindings = self.project._bindings_behind(module, expr) if module.qualname(expr) else []
        for put in self._puts.get(expr.attr, ()) if picks else ():
            holder = put.holder
            if isinstance(holder, ast.Attribute) and self._may_be_same(classes, self._classes(put.home, holder.value)):
                yield from _from_put(put, picks)
            elif self._is_held_by(put, bindings):
                yield from _from_put(put, picks)

    def _is_held_by(self, put: _Put, bindings: list[Binding]) -> bool:
        if not bindings:
            return False
        if put.holder not in self._holders:
            self._holders[put.holder] = self.project._bindings_behind(put.home, put.holder)
        return any(b in bindings for b in self._holders[put.holder])

    def _written(self, module: Module, expr: ast.Name | ast.Attribute) -> list[tuple[Module, ast.AST]]:
        return [place for place in self.values._behind(module, expr) if place is not None]

    def _from_call(self, module: Module, call: ast.Call, picks: Picks) -> Places:
        name, func = attr_name(call), call.func
        kept_in_session = self.passed.session_values(module, call)
        if kept_in_session is not None:
            yield from ((near, value, picks) for near, value in kept_in_session)
            return
        for near, function in self._run_by(module, func):
            yield from self._from_returned(near, function, picks)
        if name == "cast" and len(call.args) == 2:
            yield module, call.args[1], picks
        elif name == "getattr" and len(call.args) > 1:
            read = ast.copy_location(ast.Attribute(call.args[0], _text(call.args[1]) or "", ast.Load()), call)
            yield from self._from_attribute(module, read, picks)
            yield from ((module, default, picks) for default in call.args[2:])
        elif name in _ONE_ITEM:
            yield from ((module, arg, (_ANY, *picks)) for arg in call.args)
        elif name in _TAKES_ITEM and isinstance(func, ast.Attribute):
            yield module, func.value, (_key(call.args[0]) if call.args else _ANY, *picks)
            yield from ((module, default, picks) for default in [*call.args[1:], *(k.value for k in call.keywords)])
        elif not picks:
            return  # a collection, which is not a client itself
        elif name in _KEEPS_ITEMS and isinstance(func, ast.Attribute):
            yield module, func.value, _any_index(picks) if name == "values" else picks
        elif name in ("items", "popitem") and isinstance(func, ast.Attribute):
            yield module, func.value, (_DEEP,)
        elif name in _SAME_ITEMS:
            yield from ((module, arg, _any_index(picks)) for arg in call.args)
        elif name == "map":  # the function is followed by _calls_of
            if call.args:
                yield from self._from_mapped(module, call.args[0], picks)
        elif name in _REGROUPED:
            yield from ((module, _bare(arg), (_DEEP,)) for arg in call.args)
            entries = [(ast.Constant(k.arg) if k.arg else None, k.value) for k in call.keywords]
            yield from _from_entries(module, entries, picks)

    def _from_mapped(self, module: Module, func: ast.expr, picks: Picks) -> Places:
        """The results of `map(func, ...)`."""
        if isinstance(func, ast.Lambda):
            yield module, func.body, _rest(picks)
        for near, function in self._run_by(module, func):
            yield from self._from_returned(near, function, _rest(picks))

    def _run_by(self, module: Module, func: ast.expr) -> list[tuple[Module, ast.AST]]:
        """The project functions that a call may run."""
        method = module.method(func)
        place = self.project.find_function(module, func)
        if method is not None or place is not None:
            own = [(module, method)] if method is not None else [place]
            if method is None or not any(self.project._others(module.owner(func), method.name)):
                return own
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        named = self.project.functions.get(name, ())
        return list(named) if named and self.project._may_call(module, func, name) else []

    def _from_returned(self, module: Module, function: ast.AST, picks: Picks) -> Places:
        for value in module.returned.get(function, ()):
            if value is not None:
                yield module, value, picks
        if None in module.returned.get(function, ()):
            for node in ast.walk(function):
                if isinstance(node, (ast.Yield, ast.YieldFrom)) and node.value is not None:
                    # With @contextmanager, what is yielded is used as it is.
                    yield module, node.value, _rest(picks) if picks and isinstance(node, ast.Yield) else picks

    # -- attributes and collections --------------------------------------------------

    def _classes(self, module: Module, holder: ast.AST) -> set[ast.ClassDef] | None:
        """The project classes an object may be from: none if it is from elsewhere, or None if that is not clear."""
        if isinstance(holder, ast.ClassDef):
            return {holder}
        if holder not in self._classes_found:
            classes = self.project._classes_of(module, holder)
            if classes is None:
                objects = self.values.objects(module, holder)
                owners = [getattr(made, "owner", None) for made in objects]
                classes = set(owners) if objects and None not in owners else None
            self._classes_found[holder] = classes
        return self._classes_found[holder]

    @cached_property
    def _classes_found(self) -> dict[ast.AST, set[ast.ClassDef] | None]:
        return {}

    def _may_be_same(self, classes: set[ast.ClassDef] | None, others: set[ast.ClassDef] | None) -> bool:
        if classes is None or others is None:
            return True
        if not classes or not others:
            return not classes and not others
        return any(self.project._family(owner) & others for owner in classes)

    @cached_property
    def _kept(self) -> dict[str | None, list[_Kept]]:
        found: dict[str | None, list[_Kept]] = defaultdict(list)
        for module in self.project.app_modules:
            for node in module.nodes:
                change = self.values.any_change(module, node)
                if change is not None and change.value is not None:
                    found[change.name].append(_Kept(module, change.holder, change.value))
                elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    around = module.parents[node]
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets if isinstance(around, ast.ClassDef) else ():
                        if isinstance(target, ast.Name):
                            found[target.id].append(_Kept(module, around, node.value))
                elif isinstance(node, ast.Call):
                    for name, value in self._fields_given(module, node):
                        found[name].append(_Kept(module, node, value))
        return found

    def _fields_given(self, module: Module, call: ast.Call) -> Iterator[tuple[str, ast.AST]]:
        """The attributes that making an object gives it without an __init__ that can be read, as for a data class."""
        owner = self.values._own_class(module, call.func)
        if owner is None:
            if attr_name(call)[:1].isupper() and self.project._is_foreign(module, call.func):
                yield from ((k.arg, k.value) for k in call.keywords if k.arg)  # such as SimpleNamespace(client=x)
            return
        line = self.values._bases(owner)
        if any(method_of(each, "__init__") is not None for each in line):
            return
        fields = [n.target.id for each in reversed(line) for n in each.body
                  if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
        yield from zip(dict.fromkeys(fields), call.args)
        yield from ((k.arg, k.value) for k in call.keywords if k.arg)

    @cached_property
    def _puts(self) -> dict[str, list[_Put]]:
        """What is put into collections after they are made, by the name of the collection."""
        found: dict[str, list[_Put]] = defaultdict(list)
        pending = [
            replace(put, holder=_root(put.holder), inside=isinstance(put.holder, ast.Subscript))
            for module in self.project.app_modules for node in module.nodes for put in _puts_by(module, node)
            if not isinstance(put.value, (ast.Constant, ast.JoinedStr))
        ]
        seen = set()
        while pending:
            put = pending.pop()
            if (put.holder, put.value) in seen:
                continue
            seen.add((put.holder, put.value))
            if _last(put.holder):
                found[_last(put.holder)].append(put)
            binding = put.home.binding(put.holder) if isinstance(put.holder, ast.Name) else None
            for arg in parameters(binding):  # the collection belongs to the callers
                given = self._from_callers(put.home, arg, ())
                pending += [replace(put, home=near, holder=_root(expr)) for near, expr, picks in given if not picks]
        return found

    # -- parameters --------------------------------------------------------------------

    def _from_callers(self, module: Module, arg: ast.arg, picks: Picks) -> Places:
        """What may be passed for a parameter."""
        spec = module.parents[arg]
        function = module.parents[spec]
        default = _default(spec, arg)
        if default is not None:
            yield module, default, picks
        name = getattr(function, "name", "")
        callers = None if name in self.project._passed_on else self.values._callers(module, function)
        if callers is not None:
            for near, call, skipped in callers:
                yield from _given(near, call, spec, arg, skipped, picks)
            return
        seen: set[tuple[ast.Call, ast.AST]] = set()
        if function not in self._calls:
            self._calls[function] = list(self._calls_of(module, function))
        for near, call, part, exact in self._calls[function]:
            if (call, part) in seen:
                continue
            seen.add((call, part))
            if exact:
                yield from _given(near, call, spec, arg, self._filled_first(near, call, module, function), picks)
                continue
            # Anything given along with the function may be what it is run on, as in `Thread(target=f, args=(x,))`.
            for value in [*call.args, *(k.value for k in call.keywords)]:
                if value is not part:
                    yield near, _bare(value), (_DEEP,)

    def _filled_first(self, near: Module, call: ast.Call, module: Module, function: ast.AST) -> int:
        """How many parameters a call fills in by itself: one for the object that a method is called on."""
        in_class = isinstance(module.scope(function), ast.ClassDef) and not isinstance(function, ast.Lambda)
        if getattr(function, "name", "") == "__init__" and attr_name(call) != "__init__":
            return 1
        return int(in_class and isinstance(call.func, ast.Attribute) and not self.values._on_the_class(near, call))

    def _calls_of(self, module: Module, function: ast.AST) -> Iterator[tuple[Module, ast.Call, ast.AST, bool]]:
        """Calls that run a function, or that are given it, also where it is kept under another name or in a list.

        Each comes with the part of the call that is the function, and whether the arguments are plainly its own.
        """
        decorators = getattr(function, "decorator_list", [])
        in_class = isinstance(module.scope(function), ast.ClassDef)
        pending = [(near, node, own and not decorators) for near, node, own in self._starts(module, function)]
        for decorator in decorators:
            place = self.project.find_function(module, decorator)
            first = [*place[1].args.posonlyargs, *place[1].args.args][:1] if place is not None else []
            pending += [(near, n, False) for a in first for near, n in self._uses(place[0], place[1], a.arg)]
        seen = set()
        while pending:
            near, node, exact = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            if isinstance(near.parents.get(node), ast.Call) and near.parents[node].func is node:
                yield near, near.parents[node], node, exact
                continue
            exact = exact and not in_class  # a method kept elsewhere may have its object filled in
            while True:
                parent = near.parents.get(node)
                if isinstance(parent, ast.Call) and parent.func is node:
                    if isinstance(node, ast.Attribute) and node.attr in _TAKES_ITEM | _KEEPS_ITEMS | {"items"}:
                        node = parent  # such as hooks.get("setup")
                        continue
                    yield near, parent, node, exact and not isinstance(node, ast.Attribute)
                elif isinstance(parent, ast.Attribute):
                    outer = near.parents[parent]
                    if isinstance(outer, ast.Call) and outer.func is parent:  # such as configure.delay(client)
                        node = parent
                        continue
                elif isinstance(parent, (ast.Call, ast.keyword)):
                    call = parent if isinstance(parent, ast.Call) else near.parents[parent]
                    if not isinstance(call, ast.Call):
                        break
                    yield near, call, parent.value if isinstance(parent, ast.keyword) else node, False
                    given_as = node if parent is call else parent
                    if attr_name(call) in _WRAPPERS:
                        node, exact = call, False
                        continue
                    if attr_name(call) in _PUTS_ITEM.keys() | _PUTS_ITEMS and isinstance(call.func, ast.Attribute):
                        pending += [(m, n, exact) for m, n in self._uses_of(near, call.func.value)]
                    for place, scope, name in self.project._passed_to(near, call, given_as) or ():
                        pending += [(m, n, exact) for m, n in self._uses(place, scope, name)]
                elif isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                    for target in parent.targets if isinstance(parent, ast.Assign) else [parent.target]:
                        for each in target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]:
                            pending += [(m, n, exact) for m, n in self._uses_of(near, each)]
                    if isinstance(parent, ast.NamedExpr):
                        node = parent
                        continue
                elif isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)) and node is parent.iter:
                    for each in ast.walk(parent.target):
                        if isinstance(each, ast.Name):
                            pending += [(m, n, exact) for m, n in self._uses_of(near, each)]
                elif isinstance(parent, ast.Return):
                    outer = near.function(parent)
                    for place, call in self.project.callers.get(outer.name, ()) if outer is not None else ():
                        if (near, outer) in self._run_by(place, call.func):
                            pending.append((place, call, exact))
                elif isinstance(parent, ast.Lambda) and node is parent.body:
                    pass  # what a lambda returns is not followed
                elif isinstance(parent, ast.expr) and not isinstance(parent, (ast.Compare, ast.JoinedStr)):
                    node = parent
                    continue
                break

    def _starts(self, module: Module, function: ast.AST) -> Iterator[tuple[Module, ast.expr, bool]]:
        """Where a function is written or, if it has a name, used, and whether it is plainly this one."""
        if isinstance(function, ast.Lambda):
            yield module, function, True
            return
        owner = module.scope(function)
        if function.name == "__init__" and isinstance(owner, ast.ClassDef):
            family = self.project._family(owner)
            for each in family:
                yield from ((near, node, each is owner) for near, node in self._mentions.get(each.name, ()))
            for near, node in self._mentions.get("__init__", ()):  # such as super().__init__(client)
                if class_around(near, node) in family:
                    yield near, node, False
            for near, call in self.project._self_made:  # such as cls(client)
                if class_around(near, call) in family:
                    yield near, call.func, False
            return
        for near, node in self._mentions.get(function.name, ()):
            place = self.project.find_function(near, node)
            if place is None or place[1] is function:  # not another function with the same name
                yield near, node, True

    def _uses_of(self, module: Module, target: ast.AST) -> list[tuple[Module, ast.expr]]:
        """Where something that is assigned is read."""
        target = _root(target)
        if isinstance(target, ast.Starred):
            target = target.value
        if isinstance(target, ast.Name):
            binding = module.binding(target)
            return self._uses(module, binding.scope if binding is not None else module.scope(target), target.id)
        if not isinstance(target, ast.Attribute):
            return []
        return [
            (near, node) for near, node in self._reads.get(target.attr, ())
            if isinstance(node, ast.Attribute) and node.attr == target.attr
        ]

    def _uses(self, module: Module, scope: ast.AST, name: str) -> list[tuple[Module, ast.expr]]:
        """Where a name of one scope is read, in any file."""
        def own(node: ast.Name) -> bool:
            scopes = module._visible_scopes(node)
            held = (s for s in scopes if (s, name) in module.bindings or (s, name) in module.opaque)
            return next(held, None) is scope

        if isinstance(scope, ast.ClassDef):  # read as an attribute
            attribute = ast.Attribute(ast.Name("self", ast.Load()), name.removeprefix("self."), ast.Load())
            return self._uses_of(module, attribute)
        found = [
            (module, node) for near, node in self._reads.get(name, ())
            if near is module and isinstance(node, ast.Name) and node.id == name and own(node)
        ]
        binding = module.binding_in(scope, name) if isinstance(scope, ast.Module) else None
        for near, node in self._reads.get(name, ()) if binding is not None else ():
            if near is not module:
                origins = [o for o in near.origins(node) if o.rpartition(".")[2] == name]
                if any(self.project._imported_binding(near, origin) is binding for origin in origins):
                    found.append((near, node))
        return found

    @cached_property
    def _mentions(self) -> dict[str, list[tuple[Module, ast.expr]]]:
        """Where the project's functions and classes are used, by their own names."""
        project = self.project
        return {
            name: [(module, node) for module, node in self._reads.get(name, ()) if project._may_call(module, node, name)]
            for name in project.functions.keys() | project.classes_named.keys()
        }

    @cached_property
    def _reads(self) -> dict[str, list[tuple[Module, ast.expr]]]:
        """Where names and attributes are read, by name. An imported one is also listed by its name at home."""
        found: dict[str, list[tuple[Module, ast.expr]]] = defaultdict(list)
        for module in self.project.app_modules:
            for node in module.nodes:
                if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
                    aliased = module.import_options.get(node.id, ()) if isinstance(node, ast.Name) else ()
                    for name in {_last(node), *(origin.rpartition(".")[2] for origin in aliased)}:
                        found[name].append((module, node))
        return found


def _all_ahead(ahead: list[list[int]], own: dict[int, int]) -> list[int]:
    """The bits of `own` that can be reached from each state.

    States that lead to each other share one answer. This is Tarjan's algorithm, which looks at each step once.
    """
    bits = [own.get(each, 0) for each in range(len(ahead))]
    entered: dict[int, int] = {}
    lowest: dict[int, int] = {}
    group: list[int] = []  # states whose answer is not complete yet
    unfinished: set[int] = set()
    for root in range(len(ahead)):
        path = [] if root in entered else [(root, iter(ahead[root]))]
        while path:
            state, rest = path[-1]
            if state not in entered:
                entered[state] = lowest[state] = len(entered)
                group.append(state)
                unfinished.add(state)
            for near in rest:
                if near not in entered:
                    path.append((near, iter(ahead[near])))
                    break
                if near in unfinished:
                    lowest[state] = min(lowest[state], entered[near])
                bits[state] |= bits[near]
            else:
                path.pop()
                if lowest[state] == entered[state]:
                    # Its own bits already hold those of the rest of the group, which were all reached from it.
                    each = None
                    while each != state:
                        each = group.pop()
                        bits[each] = bits[state]
                        unfinished.remove(each)
                if path:
                    above = path[-1][0]
                    lowest[above] = min(lowest[above], lowest[state])
                    bits[above] |= bits[state]
    return bits


def is_openai(module: Module, expr: ast.AST) -> bool:
    """Whether an expression is the `openai` module itself."""
    return module.qualname(expr) == "openai" and module.binding(expr) is None


def _makes_copy(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr in LAYER_METHODS


def _last(expr: ast.AST | None) -> str:
    return expr.attr if isinstance(expr, ast.Attribute) else getattr(expr, "id", "")


def _text(expr: ast.AST) -> str | None:
    return expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None


def _root(holder: ast.AST) -> ast.AST:
    """The collection that `groups["all"][0]` is in."""
    while isinstance(holder, ast.Subscript):
        holder = holder.value
    return holder


def _bare(value: ast.AST) -> ast.AST:
    return value.value if isinstance(value, ast.Starred) else value


def _key(expr: ast.AST) -> Pick:
    plain = isinstance(expr, ast.Constant) and isinstance(expr.value, (str, int))
    return _Key(expr.value) if plain else _ANY


def _rest(picks: Picks) -> Picks:
    return picks if picks[0] is _DEEP else picks[1:]


def _any_index(picks: Picks) -> Picks:
    """The same item where its place in the collection may have changed."""
    return (_ANY, *picks[1:]) if picks and isinstance(picks[0], _Key) and isinstance(picks[0].value, int) else picks


def _from_items(module: Module, items: list[ast.expr], picks: Picks) -> Places:
    """Items of a list or tuple that is written out."""
    if not picks:
        return
    index = picks[0].value if isinstance(picks[0], _Key) else None
    if isinstance(index, str):
        return
    for place, item in enumerate(items):
        if isinstance(item, ast.Starred):
            yield module, item.value, _any_index(picks)
            index = None  # where the ones after it are is not known
        elif index is None or index == place:
            yield module, item, _rest(picks)


def _from_entries(module: Module, entries: list[tuple[ast.expr | None, ast.expr]], picks: Picks) -> Places:
    """Values of a dictionary that is written out. A key of None stands for `**value`."""
    for key, value in entries if picks else ():
        if key is None:
            yield module, value, picks
        elif not (isinstance(key, ast.Constant) and isinstance(picks[0], _Key) and key.value != picks[0].value):
            yield module, value, _rest(picks)


def _puts_by(module: Module, node: ast.AST) -> Iterator[_Put]:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                whole = isinstance(target.slice, ast.Slice)
                yield _Put(module, node.value, None if whole else _key(target.slice), module, target.value)
    elif isinstance(node, ast.AugAssign):
        yield _Put(module, node.value, None, module, node.target)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        name, holder = node.func.attr, node.func.value
        if name in _PUTS_ITEM and len(node.args) > _PUTS_ITEM[name]:
            yield _Put(module, node.args[_PUTS_ITEM[name]], _ANY, module, holder)
        elif name == "setdefault" and len(node.args) == 2:
            yield _Put(module, node.args[1], _key(node.args[0]), module, holder)
        elif name in _PUTS_ITEMS:
            yield from (_Put(module, arg, None, module, holder) for arg in node.args)
            yield from (_Put(module, k.value, _Key(k.arg) if k.arg else None, module, holder) for k in node.keywords)


def _from_put(put: _Put, picks: Picks) -> Places:
    if put.inside:
        yield put.module, put.value, (_DEEP,)
    elif put.key is None:
        yield put.module, put.value, _any_index(picks)
    elif not (isinstance(put.key, _Key) and isinstance(picks[0], _Key) and put.key != picks[0]):
        yield put.module, put.value, _rest(picks)


def _unpacked(module: Module, scope: ast.AST, name: str, picks: Picks) -> Places:
    """What a loop or an assignment such as `a, b = pair` gives a name."""
    own = name.removeprefix("self.")
    for node in module.nodes if (scope, name) in module.opaque else ():
        if not isinstance(node, (ast.Name, ast.Attribute)) or _last(node) != own or not isinstance(node.ctx, ast.Store):
            continue
        if module.owner(node) is not scope if isinstance(node, ast.Attribute) else module.scope(node) is not scope:
            continue
        child, parent, path = node, module.parents[node], picks
        while isinstance(parent, (ast.Tuple, ast.List, ast.Starred)):
            if isinstance(parent, ast.Starred):
                if not path:
                    break  # `*rest` makes a list, which is not a client itself
                path = _rest(path)
            else:
                starred = any(isinstance(e, ast.Starred) for e in parent.elts)
                path = (_ANY if starred else _Key(parent.elts.index(child)), *path)
            child, parent = parent, module.parents[parent]
        if isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)):
            yield module, parent.iter, (_ANY, *path)
        elif isinstance(parent, ast.Assign) and child is not node:
            yield module, parent.value, path
        elif isinstance(parent, ast.withitem) and child is not node:
            yield module, parent.context_expr, path


def _captured(module: Module, expr: ast.Name) -> Places:
    """What a `case` pattern gives a name."""
    for node in module.nodes:
        if not isinstance(node, (ast.MatchAs, ast.MatchStar, ast.MatchMapping)):
            continue
        if expr.id in (getattr(node, "name", None), getattr(node, "rest", None)):
            if module.function(node) is module.function(expr):
                match = next(a for a in module.ancestors(node) if isinstance(a, ast.Match))
                yield module, match.subject, (_DEEP,)


def parameters(binding: Binding | None) -> list[ast.arg]:
    """The parameters among the values of a name. One with a type is listed there by its annotation."""
    places = [(v, binding.module.parents[v]) for v in binding.values] if binding is not None else []
    return [place for pair in places for place in pair if isinstance(place, ast.arg)]


def _default(spec: ast.arguments, arg: ast.arg) -> ast.expr | None:
    positional = [*spec.posonlyargs, *spec.args]
    if arg in positional:
        from_end = len(positional) - positional.index(arg)
        return spec.defaults[-from_end] if from_end <= len(spec.defaults) else None
    return spec.kw_defaults[spec.kwonlyargs.index(arg)] if arg in spec.kwonlyargs else None


def _given(near: Module, call: ast.Call, spec: ast.arguments, arg: ast.arg, skipped: int, picks: Picks) -> Places:
    """What one call gives a parameter, including `*args` and `**kwargs`."""
    positional = [*spec.posonlyargs, *spec.args]
    unpacked = [k.value for k in call.keywords if k.arg is None]
    star = next((i for i, a in enumerate(call.args) if isinstance(a, ast.Starred)), len(call.args))
    if arg is spec.vararg:
        start = max(len(positional) - skipped, 0)
        yield from _from_items(near, [*call.args[start:star]], picks)
        if picks:
            for given in call.args[star:]:
                yield near, _bare(given), (_ANY, *picks[1:]) if isinstance(given, ast.Starred) else _rest(picks)
        return
    if arg is spec.kwarg:
        taken = {a.arg for a in [*spec.args, *spec.kwonlyargs]}
        entries = [(ast.Constant(k.arg), k.value) for k in call.keywords if k.arg and k.arg not in taken]
        yield from _from_entries(near, [*entries, *((None, value) for value in unpacked)], picks)
        return
    named = keyword(call, arg.arg)
    place = positional.index(arg) - skipped if arg in positional else -1
    if named is not None:
        yield near, named, picks
    elif 0 <= place < star:
        yield near, call.args[place], picks
    else:
        for given in call.args[star:] if place >= 0 else ():
            yield near, _bare(given), (_ANY, *picks) if isinstance(given, ast.Starred) else picks
        yield from ((near, value, (_Key(arg.arg), *picks)) for value in unpacked)
