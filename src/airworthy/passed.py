"""Follows a client or model that is passed as a parameter back to where it is created.

Every caller has to be in sight. If anything that may be passed is not, there is no answer, because "no timeout
is set" must never be a guess. A client kept in Streamlit's `session_state` is followed too, but it is never
certain which value is in use there.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

from .analysis import (
    AICall, Also, Binding, CHAT_ANTHROPIC_SETTING, LAYER_METHODS, Module, RUN_METHODS, State, Target, attr_name,
    class_around, is_none, keyword, sdk_of,
)

if TYPE_CHECKING:
    from .values import Assigned, Change, Values

_MAX_STEPS = 200
_MAX_LAYERS = 10
_ALTERNATIVES = {"with_fallbacks", "configurable_alternatives", "configurable_fields"}  # these bring in another model
_SESSION = "streamlit.session_state"
_DICT_READS = {"get", "keys", "values", "items", "copy"}
_READERS = {"print", "len", "str", "repr", "bool", "dumps", "debug", "info", "warning", "error", "exception"}
_NEVER_CLIENTS = (
    ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.GeneratorExp, ast.Compare,
)

Written = tuple[Module, ast.AST]
Layers = tuple[ast.Call, ...]


@dataclass(frozen=True)
class Source:
    """A client or model that may be the one in use. `sure` is False if it may not be."""

    target: Target
    sure: bool


class Passed:
    """One is shared by all the rules in a scan, through Values."""

    def __init__(self, values: Values):
        self.values = values
        self.project = values.project
        self.unsure: set[AICall] = set()  # those in `calls` that may use another client instead

    @cached_property
    def calls(self) -> list[AICall]:
        """The project's AI calls. One on a client passed in is listed once for each client it is known to use."""
        found = []
        for call in self.project.calls:
            sources = self._behind_call(call)
            for source in sources:
                # Which caller sets a time limit is not followed, so with several clients none is certain.
                found.append(replace(call, target=source.target))
                if not source.sure or len(sources) > 1:
                    self.unsure.add(found[-1])
            if not sources:
                found.append(call)
        return found

    def models(self, agent: Target, model: ast.expr) -> list[Source]:
        """The models that may be passed in for an agent, or none if any is out of sight or has added options."""
        assert agent.module is not None
        sources = self._sources(agent.module, model)
        usable = all(s.target.api == "langchain" and s.target.kind == "chat" and not s.target.layers for s in sources)
        return sources if usable else []

    def _behind_call(self, call: AICall) -> list[Source]:
        target = call.target
        if target.origin is not None or target.certain or target.unsupported or not isinstance(call.func, ast.Attribute):
            return []
        if target.api == "sdk":
            _, home, receiver, clear = self.project._sdk_api(call.module, call.func) or (None, None, None, False)
            sources = self._sources(home, receiver) if clear else []
            anthropic = sdk_of(call.kind) == "anthropic"
            usable = all(s.target.api == "sdk" and (s.target.library == "anthropic") == anthropic for s in sources)
        elif target.api == "langchain" and call.func.attr in RUN_METHODS:
            sources = self._sources(call.module, call.func.value)
            usable = all(s.target.api == "langchain" and s.target.kind == target.kind for s in sources)
        else:
            return []
        return sources if usable else []

    def _sources(self, module: Module, expr: ast.AST) -> list[Source]:
        """Everything an expression may stand for, or nothing if some of it is out of sight."""
        found, complete = self._follow(module, expr)
        changed = any(s.target.origin in self.changed_later for s in found)
        return found if complete and not changed else []

    @cached_property
    def changed_later(self) -> dict[ast.Call, list[tuple[Layers, Assigned]]]:
        """Clients with settings that are, or may be, changed through a parameter, as in `client.timeout = 5`.

        Values.changed covers the other changes. Which calls come after one of these is not followed. Each
        change is listed with the layers, such as with_options, of the copy that it is made to.
        """
        found: dict[ast.Call, list[tuple[Layers, Assigned]]] = {}
        for module in self.project.app_modules:
            for node in module.nodes:
                change = self.values.setting_change(module, node)
                if change is None or getattr(change.holder, "id", "") in ("self", "cls"):
                    continue
                seen = {t.origin for t in self.project.resolve_any(module, change.holder)} - {None}
                if seen and not _parameters(module.binding(change.holder)):
                    continue
                for source in self._follow(module, change.holder, loose=True)[0]:
                    target = source.target
                    if target.origin in seen:
                        continue
                    # Only ChatAnthropic has a setting with this name.
                    if change.name != CHAT_ANTHROPIC_SETTING or (target.api, target.library) == ("langchain", "anthropic"):
                        found.setdefault(target.origin, []).append((target.layers, (module, change)))
        return found

    def changes(self, target: Target, name: str) -> list[tuple[Module, Change, State]]:
        """The changes in changed_later that may reach one setting of a client or model, and what each sets."""
        return [
            (module, change, State.UNKNOWN if change.name is None else self.values.changed_to(module, change).state)
            for layers, (module, change) in self.changed_later.get(target.origin, ())
            if change.name in (name, None) and target.layers[:len(layers)] == layers
        ]

    def _follow(self, module: Module, expr: ast.AST, loose: bool = False) -> tuple[list[Source], bool]:
        """The clients and models behind an expression, and whether that is all of them.

        `loose` adds those that may be behind it where the code does not settle it.
        """
        found: list[Source] = []
        complete = True
        pending: list[tuple[Module, ast.AST, Layers, bool]] = [(module, expr, (), True)]
        seen: set[tuple[ast.AST, Layers]] = set()
        while pending:
            module, expr, layers, sure = pending.pop()
            if (expr, layers) in seen or is_none(expr):
                continue  # a call on None fails, so it does not matter here
            seen.add((expr, layers))
            if len(seen) > _MAX_STEPS or len(layers) > _MAX_LAYERS:
                return found, False
            made = self.project._constructed(module, expr) if isinstance(expr, ast.Call) else None
            if made is not None:
                complete = complete and Also.ANOTHER not in made.also
                found.append(Source(replace(made, layers=layers), sure))
                continue
            if isinstance(expr, ast.Call) and _adds_options(expr):
                complete = complete and expr.func.attr not in _ALTERNATIVES
                pending.append((module, expr.func.value, (expr, *layers), sure))
                continue
            options, still_sure = self._step(module, expr, loose)
            complete = complete and bool(options) and None not in options
            pending += [(*option, layers, sure and still_sure) for option in options if option is not None]
        return found, complete and bool(found)

    def _step(self, module: Module, expr: ast.AST, loose: bool) -> tuple[list[Written | None], bool]:
        """What an expression may stand for, one step back, and whether each of these is certain to be used."""
        if isinstance(expr, (ast.Await, ast.NamedExpr)):
            return [(module, expr.value)], True
        if isinstance(expr, ast.IfExp):
            return [(module, expr.body), (module, expr.orelse)], False
        if isinstance(expr, ast.BoolOp):
            values = expr.values if isinstance(expr.op, ast.Or) else expr.values[-1:]
            return [(module, value) for value in values], False
        if isinstance(expr, ast.arg):
            options = self._given(module, expr)
            return options + self._handed_over(module, expr) if loose and None in options else options, True
        key = _session_key(module, expr)
        if key is not None:
            defaults = [(module, d) for d in expr.args[1:]] if isinstance(expr, ast.Call) else []
            return [*self._session.get(key, []), *defaults, *([None] if self._session_hidden else [])], False
        if isinstance(expr, (ast.Name, ast.Attribute)):
            options = self._assigned(module, expr)
            if loose and options == [None]:
                binding = module.binding(expr)
                options += [*self.values._behind(module, expr), *((binding.module, p) for p in _parameters(binding))]
        elif isinstance(expr, ast.Call):
            options = self._returned(module, expr)
            # With several callers, a parameter that is handed back is not the same for each of them.
            return options, len(options) == 1 and options[0] is not None and isinstance(options[0][1], ast.Call)
        else:
            options = [None]
        return options, len(options) == 1

    def _assigned(self, module: Module, expr: ast.Name | ast.Attribute) -> list[Written | None]:
        """What a name or `self.x` is given."""
        binding = module.binding(expr)
        if isinstance(expr, ast.Attribute) and binding is not None:
            if any(self.project._others(binding.scope, expr.attr)):
                return [None]
        if binding is not None and len(binding.values) > 1 and _parameters(binding):
            return [None]  # a parameter that is given another value
        return list(self.values._behind(module, expr))

    def _returned(self, module: Module, call: ast.Call) -> list[Written | None]:
        """What a project function returns."""
        owner, method = module.owner(call.func), module.method(call.func)
        if owner is not None and method is not None:
            if any(self.project._others(owner, method.name)):
                return [None]
            home, function = module, method
        else:
            place = self.project.find_function(module, call.func)
            if place is None:
                return [None]
            home, function = place
        return [(home, value) if value is not None else None for value in home.returned.get(function, ())]

    def _given(self, module: Module, arg: ast.arg) -> list[Written | None]:
        """What the callers pass for a parameter."""
        project, spec = self.project, module.parents[arg]
        function = module.parents[spec]
        name = getattr(function, "name", "")
        if name == "__init__":
            owner = module.scope(function)
            family = project._family(owner) if isinstance(owner, ast.ClassDef) else set()
            if any(class_around(near, call) in family for near, call in project._self_made):
                return [None]  # made with cls(...), which is not followed
            name = getattr(owner, "name", "")
        elif name.startswith("__"):
            return [None]  # Python calls it
        if name in project._passed_on:
            return [None]
        options = list(self.values._arguments(module, arg))
        names = {a.arg for a in ast.walk(spec) if isinstance(a, ast.arg)}
        for option in options:
            # A default is worked out around the function, where its parameters are other names.
            if option is not None and option[1] in [*spec.defaults, *spec.kw_defaults]:
                if any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(option[1])):
                    return [None]
        return options

    def _handed_over(self, module: Module, arg: ast.arg) -> list[Written]:
        """All that may be passed for a parameter where not every call can be read.

        That is anything given to a call of the function, or given along with it, as in `Thread(target=f, args=(x,))`.
        """
        project, function = self.project, module.parents[module.parents[arg]]
        name = getattr(function, "name", "")
        owner = module.scope(function)
        makes = name == "__init__" and isinstance(owner, ast.ClassDef)
        found: list[Written] = []
        for each in {c.name for c in project._family(owner)} if makes else {name}:
            for near, node in self._mentions.get(each, ()):
                place = project.find_function(near, node)
                if place is not None and place[1] is not function:
                    continue  # another function with the same name
                call = near.parents[node]
                call = near.parents[call] if isinstance(call, ast.keyword) else call
                pending = [*call.args, *(k.value for k in call.keywords)] if isinstance(call, ast.Call) else []
                while pending:
                    given = pending.pop()
                    if isinstance(given, (ast.Tuple, ast.List)):
                        pending += given.elts
                    elif isinstance(given, ast.Starred):
                        pending.append(given.value)
                    elif isinstance(given, ast.Dict):
                        pending += given.values
                    elif given is not node:
                        found.append((near, given))
        return found

    @cached_property
    def _mentions(self) -> dict[str, list[tuple[Module, ast.expr]]]:
        """Where the project's functions and classes are used, by their own names."""
        project = self.project
        names = project.functions.keys() | project.classes_named.keys()
        found: dict[str, list[tuple[Module, ast.expr]]] = defaultdict(list)
        for module in project.app_modules:
            for node in module.nodes:
                if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
                    continue
                own = node.attr if isinstance(node, ast.Attribute) else node.id
                aliased = module.import_options.get(own, ()) if isinstance(node, ast.Name) else ()
                for name in {own, *(origin.rpartition(".")[2] for origin in aliased)} & names:
                    if project._may_call(module, node, name):
                        found[name].append((module, node))
        return found

    # -- Streamlit's session_state ---------------------------------------------------

    @property
    def _session_hidden(self) -> bool:
        return self._session_writes[1]

    @property
    def _session(self) -> dict[str, list[Written]]:
        return self._session_writes[0]

    @cached_property
    def _session_writes(self) -> tuple[dict[str, list[Written]], bool]:
        """What the project keeps under each key, and whether it may keep something out of sight."""
        kept: dict[str, list[Written]] = {}
        hidden = False
        for module in self.project.app_modules:
            for node in module.nodes:
                if isinstance(node, (ast.Name, ast.Attribute)) and _is_session(module, node):
                    for written in self._written_to_session(module, node):
                        if written is None:
                            hidden = True
                        else:
                            kept.setdefault(written[0], []).append(written[1])
        return kept, hidden

    def _written_to_session(self, module: Module, session: ast.expr) -> Iterator[tuple[str, Written] | None]:
        """The keys and values that one use of the session gives it. None stands for any out of sight."""
        parent = module.parents[session]
        around = module.parents[parent]
        if isinstance(parent, ast.Subscript) and parent.value is session or isinstance(parent, ast.Attribute):
            if isinstance(parent.ctx, ast.Store):
                yield from self._stored(module, parent)
            elif isinstance(parent, ast.Attribute) and isinstance(around, ast.Call) and around.func is parent:
                yield from _written_by_method(module, parent.attr, around)
            elif isinstance(parent, ast.Attribute) and parent.attr in ("update", "setdefault"):
                yield None
        elif isinstance(parent, ast.Call):
            if session is parent.func or attr_name(parent) not in _READERS:
                yield None
        elif not isinstance(parent, (ast.Compare, ast.For, ast.comprehension, ast.Expr)):
            yield None  # such as another name for it, which is not followed

    def _stored(self, module: Module, place: ast.Subscript | ast.Attribute) -> Iterator[tuple[str, Written] | None]:
        value = _assigned_value(module, place)
        key = place.attr if isinstance(place, ast.Attribute) else _text(place.slice)
        if value is None:
            yield None
        elif key is not None:
            yield key, (module, value)
        elif not isinstance(value, _NEVER_CLIENTS):
            entries = self._looped_entries(module, place, value)
            yield from [None] if entries is None else entries

    def _looped_entries(self, module: Module, place: ast.Subscript, value: ast.AST) -> list[tuple[str, Written]] | None:
        """What `for key, value in defaults.items(): st.session_state[key] = value` keeps."""
        names = [place.slice, value]
        if not all(isinstance(name, ast.Name) for name in names):
            return None
        for loop in module.ancestors(place):
            if isinstance(loop, ast.For) and isinstance(loop.target, ast.Tuple):
                if [getattr(t, "id", None) for t in loop.target.elts] == [name.id for name in names]:
                    break
        else:
            return None
        items = loop.iter
        if not (isinstance(items, ast.Call) and attr_name(items) == "items" and isinstance(items.func, ast.Attribute)):
            return None
        for name in names:  # given a value by this loop, and nowhere else
            holders = module.looped.get((module.scope(name), name.id), [])
            if len(holders) != 1 or module.binding(name) is not None:
                return None
        return self._entries(module, items.func.value)

    def _entries(self, module: Module, expr: ast.AST, depth: int = 4) -> list[tuple[str, Written]] | None:
        """The keys and values of a dictionary, or None if any may be out of sight."""
        if isinstance(expr, ast.Dict):
            keys = [_text(key) if key is not None else None for key in expr.keys]
            return None if None in keys else [(k, (module, v)) for k, v in zip(keys, expr.values)]
        binding = module.binding(expr) if isinstance(expr, ast.Name) else None
        if binding is None or not depth:
            return None
        behind = list(self.values._behind(module, expr))
        added = self._added(binding, expr)
        if len(behind) != 1 or behind[0] is None or added is None or self._used_elsewhere(binding):
            return None
        home, value = behind[0]
        found = added
        for place in self._given(home, value) if isinstance(value, ast.arg) else [(home, value)]:
            entries = self._entries(*place, depth - 1) if place is not None else None
            if entries is None:
                return None
            found = found + entries
        return found

    def _added(self, binding: Binding, passed: ast.Name) -> list[tuple[str, Written]] | None:
        """Entries that a dictionary is given after it is made, or None if other code may change it.

        `passed` is the use that is being followed, which is looked at where it leads.
        """
        module, found = binding.module, []
        for node in module.nodes:
            if not isinstance(node, ast.Name) or node.id != binding.name or node is passed:
                continue
            if isinstance(node.ctx, ast.Store) or module.binding(node) is not binding:
                continue
            parent = module.parents[node]
            if isinstance(parent, ast.Subscript) and parent.value is node:
                if isinstance(parent.ctx, ast.Store):
                    key, value = _text(parent.slice), _assigned_value(module, parent)
                    if key is None or value is None:
                        return None
                    found.append((key, (module, value)))
            elif isinstance(parent, ast.Attribute):
                if parent.attr not in _DICT_READS:
                    return None
            elif isinstance(parent, ast.Call):
                if attr_name(parent) not in _READERS:
                    return None
            elif not isinstance(parent, (ast.Compare, ast.For, ast.comprehension)):
                return None
        return found

    def _used_elsewhere(self, binding: Binding) -> bool:
        """Whether another file may use a module-level name."""
        if not isinstance(binding.scope, ast.Module):
            return False
        for module in self.project.app_modules:
            if module is binding.module:
                continue
            origins = {origin for options in module.import_options.values() for origin in options}
            origins |= {
                module.qualname(node) or "" for node in module.nodes
                if isinstance(node, ast.Attribute) and node.attr == binding.name
            }
            if any(
                origin.endswith("." + binding.name) and self.project._imported_binding(module, origin) is binding
                for origin in origins
            ):
                return True
        return False


def _adds_options(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr in LAYER_METHODS


def _parameters(binding: Binding | None) -> list[ast.arg]:
    """The parameters among the values of a name. One with a type is listed there by its annotation."""
    places = [(v, binding.module.parents[v]) for v in binding.values] if binding is not None else []
    return [place for pair in places for place in pair if isinstance(place, ast.arg)]


def _is_session(module: Module, expr: ast.AST) -> bool:
    if module.qualname(expr) != _SESSION:
        return False
    root = expr.value if isinstance(expr, ast.Attribute) else expr
    return module.binding(root) is None


def _session_key(module: Module, expr: ast.AST) -> str | None:
    """The key that `st.session_state.x`, `st.session_state["x"]` or `st.session_state.get("x")` reads."""
    if isinstance(expr, ast.Call) and attr_name(expr) == "get" and isinstance(expr.func, ast.Attribute):
        return _text(expr.args[0]) if expr.args and _is_session(module, expr.func.value) else None
    if isinstance(expr, ast.Attribute) and _is_session(module, expr.value):
        return expr.attr
    if isinstance(expr, ast.Subscript) and _is_session(module, expr.value):
        return _text(expr.slice)
    return None


def _written_by_method(module: Module, method: str, call: ast.Call) -> Iterator[tuple[str, Written] | None]:
    """What `st.session_state.setdefault("x", y)` or `.update(x=y)` keeps."""
    if method == "setdefault":
        key = _text(call.args[0]) if call.args else None
        value = call.args[1] if len(call.args) > 1 else keyword(call, "default")
        if key is None:
            yield None
        elif value is not None:
            yield key, (module, value)
    elif method == "update":
        written = [(k.arg, k.value) for k in call.keywords]
        for given in call.args:
            if not isinstance(given, ast.Dict):
                yield None
                return
            written += [(_text(k) if k is not None else None, v) for k, v in zip(given.keys, given.values)]
        yield from ((key, (module, value)) if key is not None else None for key, value in written)


def _assigned_value(module: Module, place: ast.expr) -> ast.AST | None:
    """The right side of `place = value`, or None if it is given a value in another way."""
    parent = module.parents[place]
    whole = isinstance(parent, ast.Assign) and place in parent.targets or isinstance(parent, ast.AnnAssign)
    return parent.value if whole else None


def _text(key: ast.AST) -> str | None:
    return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
