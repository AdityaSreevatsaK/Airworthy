"""Follows an option from where it is used back to the values written in the code.

`timeout=LIMIT` looks like a limit, but it is none if LIMIT is None, or if it is a parameter that
callers leave out.
"""

from __future__ import annotations

import ast
import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from .analysis import (
    AICall, Binding, CHAT_ANTHROPIC_SETTING, FUNCTIONS, Module, Project, SERVER_OPTIONS, State, Target, attr_name,
    given, is_none, keyword, method_of, setting,
)
from .dictionaries import ABSENT, UNSEEN, Dictionaries
from .passed import Passed

# Names or assignments followed for one option before the rest are treated as out of sight.
_MAX_STEPS = 200
_MAX_NESTED = 4
_TIMEOUT_PACKAGES = {"openai", "groq", "anthropic", "httpx", "httpx2"}
_LEAVES = (ast.Return, ast.Raise, ast.Continue, ast.Break)

# Settings that clients and models read again for each call, so they can be changed after it is made.
# LangChain passes timeouts to the client it makes at the start, so changing one later has no effect. Only
# ChatAnthropic makes its client when it is first used, and reads its timeout then, once.
_CHANGEABLE = {"timeout", "max_retries", "max_tokens", CHAT_ANTHROPIC_SETTING, *SERVER_OPTIONS}

# Expressions that may leave out part of what is written in them.
_MAY_SKIP = (ast.BoolOp, ast.IfExp, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Compare)

_PLAIN_VALUES = (
    ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.GeneratorExp, ast.Compare,
)
_PLAIN_TYPES = {"str", "int", "float", "bool", "bytes", "dict", "list", "tuple", "set", "Dict", "List"}
_TYPE_WRAPPERS = {"Optional", "Union", "Annotated", "Final", "ClassVar"}

Written = tuple[Module, ast.AST]


@dataclass(frozen=True)
class Change:
    """`client.timeout = 20`, or the same done with setattr."""

    node: ast.expr  # the attribute that is assigned, or the call that assigns it
    holder: ast.expr  # what is changed
    name: str | None  # None: worked out as the code runs, so it may be any setting
    value: ast.AST | None  # None: not written as an expression
    around: ast.AST  # what the statement that makes the change is directly in


Assigned = tuple[Module, Change]


@dataclass(frozen=True)
class Option:
    """What is known about one option. State.NONE also covers other values that mean "no limit".

    `certain` is False if there is no limit only some of the time.
    """

    state: State
    certain: bool = True
    literal: bool = True  # written in the call itself, so it can be replaced there
    shown: str = "None"  # the value that means "no limit"


MISSING = Option(State.MISSING)
_SET, _UNKNOWN = Option(State.SET), Option(State.UNKNOWN)


@dataclass(frozen=True)
class Calls:
    """The calls of one function. A method of another class may have the same name, so some are only possible."""

    known: tuple[tuple[Module, ast.Call], ...] = ()
    possible: tuple[tuple[Module, ast.Call], ...] = ()


@dataclass(frozen=True)
class Made:
    """The class of an object, and the call that makes it if that can be seen."""

    owner: ast.ClassDef
    module: Module | None = None
    call: ast.Call | None = None


_SOMETHING_ELSE = "an object that is not from a class of the project"


class Values:
    """One is shared by all the rules in a scan, so that each name is followed once."""

    def __init__(self, project: Project):
        self.project = project
        self.dictionaries = Dictionaries(self)
        self.passed = Passed(self)
        self._states: dict[tuple, Option] = {}
        self._callbacks: dict[Module, set[tuple[ast.AST | None, str]]] = {}
        self._module_options: dict[str | None, list[Assigned]] | None = None
        self._changes: dict[ast.Call, list[tuple[tuple[ast.Call, ...], Assigned]]] | None = None
        self._first_uses: dict[ast.Call, list[Written]] = {}
        self._calls: dict[ast.AST, Calls | None] = {}
        self._nested = 0
        self._objects: dict[Binding, list[Made | str | None]] = {}
        self._tests: dict[tuple, tuple[bool, set[ast.AST]]] = {}
        self._filled: dict[tuple[Module, str], set[Binding]] = {}
        self.outcomes: dict[tuple, tuple[frozenset, frozenset]] = {}  # kept by later.follow

    def option(self, module: Module, call: ast.Call, names: tuple[str, ...], timeout: bool = False) -> Option:
        """An option on one call. `module` is where the call most likely is."""
        value = given(call, names)
        if value is not None:
            return self.state(self.home(module, call), value, timeout)
        if any(k.arg is None for k in call.keywords):
            return self._from_dictionaries(module, call, names, timeout)
        return Option(setting(call, names))

    def in_dictionaries(self, module: Module, call: ast.Call, names: tuple[str, ...]) -> list[tuple]:
        """What the ** arguments of a call may hold for these names. See dictionaries.py."""
        return self.dictionaries.of_call(self.home(module, call), call, names)

    def may_hold(self, module: Module, call: ast.Call, names: tuple[str, ...]) -> bool:
        """Whether a ** argument of a call may hold one of these names, so that adding it could clash."""
        return any(any(slot is not ABSENT for slot in found) for found in self.in_dictionaries(module, call, names))

    def _from_dictionaries(self, module: Module, call: ast.Call, names: tuple[str, ...], timeout: bool) -> Option:
        """An option that only a ** argument can give. It is certain only if every possibility agrees."""
        found = [self._in_one(slots, timeout) for slots in self.in_dictionaries(module, call, names)]
        if any(option.state is State.UNKNOWN for option in found):
            return _UNKNOWN
        states = {option.state for option in found}
        none = [option for option in found if option.state is State.NONE]
        if none:
            certain = len(none) == len(found) and all(option.certain for option in none)
            return Option(State.NONE, certain, literal=False, shown=none[0].shown)
        if State.MISSING in states:
            return Option(State.MISSING, certain=states == {State.MISSING})
        return _SET

    def _in_one(self, slots: tuple, timeout: bool) -> Option:
        """What one possible dictionary says. As with keywords, a value that is not None comes first."""
        judged = [self.state(*slot, timeout) for slot in slots if slot not in (ABSENT, UNSEEN)]
        for state in (State.SET, State.UNKNOWN):
            if any(option.state is state for option in judged):
                return _SET if state is State.SET else _UNKNOWN
        if UNSEEN in slots:
            return _UNKNOWN
        return judged[0] if judged else MISSING

    def home(self, module: Module, node: ast.AST) -> Module:
        if node in module.parents:
            return module
        return next((m for m in self.project.app_modules if node in m.parents), module)

    def state(self, module: Module, value: ast.AST, timeout: bool = False) -> Option:
        """Whether a value means "no limit". With `timeout`, Timeout(None) and (5, None) do."""
        nothing = _no_limit(value, timeout)
        if nothing:
            return Option(State.NONE, shown=nothing)
        if isinstance(value, ast.Constant):
            return _SET
        if self._tested(module, value):
            return _SET
        binding, path = module.binding(value), _path(value)
        if binding is None and path is None:
            return self._judge(module, value, timeout)
        # Something like `settings.timeout` means the same wherever it is used in one scope.
        key = (binding, timeout) if binding is not None else (module, module.scope(value), path, timeout)
        if key not in self._states:
            self._states[key] = self._judge(module, value, timeout)
        return self._states[key]

    def _judge(self, module: Module, value: ast.AST, timeout: bool) -> Option:
        nothing = []  # for each way to end up with no limit, whether it is certain to be used, and the value
        for found, sure in self._follow(module, value):
            part = _read_timeout(*found) if found is not None and timeout else found
            behind = self._follow(*part) if part is not None and part != found else [(part, True)]
            shown = [(sure and also, _no_limit(b[1], timeout)) for b, also in behind if b is not None]
            nothing += [(certain, text) for certain, text in shown if text]
        if not nothing:
            return _SET
        certain, text = max(nothing)
        return Option(State.NONE, certain, literal=False, shown=text)

    def written(self, module: Module, value: ast.AST) -> list[Written | None]:
        """The expressions a value may come from, following names. None stands for one out of sight."""
        return [found for found, _ in self._follow(module, value)]

    def _follow(self, module: Module, value: ast.AST) -> list[tuple[Written | None, bool]]:
        """The same, each with whether it is certain to be used at some point."""
        found: list[tuple[Written | None, bool]] = []
        pending: list[tuple[Written | None, bool]] = [((module, value), True)]
        seen: set[ast.AST] = set()
        while pending:
            place, sure = pending.pop()
            if place is None:
                found.append((None, sure))
                continue
            module, value = place
            if value in seen:
                continue
            seen.add(value)
            if len(seen) > _MAX_STEPS:
                return [*found, (None, False)]
            options: list[Written | None]
            if isinstance(value, ast.IfExp):
                options = [(module, value.body), (module, value.orelse)]
            elif isinstance(value, ast.BoolOp):
                # `x or 5` is x only if x is not empty, so only the last value can be None.
                options = [None, (module, value.values[-1])] if isinstance(value.op, ast.Or) else [None]
            elif isinstance(value, ast.NamedExpr):
                options = [(module, value.value)]
            elif self._tested(module, value):
                options = [None]
            elif isinstance(value, (ast.Name, ast.Attribute)):
                options = list(self._behind(module, value))
            elif isinstance(value, ast.arg):
                options = list(self._arguments(module, value))
            else:
                found.append((place, sure))
                continue
            # Each caller that can be seen is a real use. Other choices may not happen.
            sure = sure and None not in options and (len(options) == 1 or isinstance(value, ast.arg))
            pending += [(option, sure) for option in options]
        return found

    def _behind(self, module: Module, expr: ast.Name | ast.Attribute) -> Iterator[Written | None]:
        """What a name or `self.x` is given, in any file of the project."""
        binding = module.binding(expr)
        if binding is None:
            owner_name, _, name = (module.qualname(expr) or "").rpartition(".")
            owner = self.project.find_module(owner_name, module) if owner_name else None
            binding = owner.binding_in(owner.tree, name) if owner not in (None, module) else None
            if binding is None:
                yield from self._field(module, expr) if isinstance(expr, ast.Attribute) else ()
                yield None
                return
        module, scope, name = binding.module, binding.scope, binding.name
        if (
            module.partly_hidden(expr) or (scope, name) in module.opaque or (scope, name) in module.shared
            or (scope, name) in module.sharers or (scope, name) in self.project.set_from_outside
        ):
            yield None
        values = []
        for value in binding.values:
            parent = module.parents.get(value)
            if isinstance(parent, ast.arg):
                values.append(parent)  # the annotation of a parameter
            elif value not in module.annotations:
                values.append(value)
        # In `x = None`, then `if y: x = 5`, None is a starting value that is normally replaced.
        replaced = [v for v in values if not is_none(v) and not isinstance(v, ast.arg)]
        for value in replaced or values:
            yield module, value
        if not values or isinstance(scope, ast.ClassDef) and self._may_be_given(module, scope, binding):
            yield None

    def _may_be_given(self, module: Module, owner: ast.ClassDef, binding: Binding) -> bool:
        """Whether an attribute may get a value from a subclass, or as a field of a data class."""
        return self.project.has_subclasses(owner) or any(v in module.annotations for v in binding.values)

    def _arguments(self, module: Module, arg: ast.arg) -> Iterator[Written | None]:
        """What callers pass for a parameter, or its default if they leave it out."""
        spec = module.parents[arg]
        function = module.parents[spec]
        positional = [*spec.posonlyargs, *spec.args]
        if arg in (spec.vararg, spec.kwarg):
            yield None
            return
        if arg in positional:
            index = positional.index(arg)
            from_end = len(positional) - index
            default = spec.defaults[-from_end] if from_end <= len(spec.defaults) else None
        else:
            index = None
            default = spec.kw_defaults[spec.kwonlyargs.index(arg)]
        callers = self._callers(module, function)
        if callers is None:
            yield None
        for caller, call, skipped in callers or [(module, None, 0)]:
            given = None
            if call is not None:
                given = keyword(call, arg.arg)
                place = index - skipped if index is not None else len(call.args)
                if given is None and 0 <= place < len(call.args):
                    given = call.args[place]
                if any(isinstance(a, ast.Starred) for a in call.args) or (
                    given is None and any(k.arg is None for k in call.keywords)
                ):
                    yield None
                    continue
            if given is not None:
                yield caller, given
            elif default is not None:
                yield module, default

    def _callers(self, module: Module, function: ast.AST) -> list[tuple[Module, ast.Call, int]] | None:
        """Every call of a function, with how many parameters are filled in first, or None if unsure."""
        if not isinstance(function, FUNCTIONS):
            return None
        project = self.project
        owner = module.scope(function)
        in_class = isinstance(owner, ast.ClassDef)
        if in_class and function.name == "__init__":
            alone = len(project.classes_named[owner.name]) == 1 and not project.has_subclasses(owner)
            made = project.callers.get(owner.name, []) if alone and not owner.decorator_list else []
            return [(m, c, 1) for m, c in made] or None
        calls = self.calls_of(function)
        # `other.get(...)` may be a different function that happens to have the same name.
        if calls is None or not calls.known or calls.possible:
            return None
        return [(m, c, int(in_class and not self._on_the_class(m, c))) for m, c in calls.known]

    def _on_the_class(self, module: Module, call: ast.Call) -> bool:
        """Whether a method is called as `Service.ask(service, x)`, with the object as the first argument."""
        holder = getattr(call.func, "value", None)
        return holder is not None and (getattr(holder, "id", "") == "cls" or self._own_class(module, holder) is not None)

    def calls_of(self, function: ast.AST, decorated: bool = False) -> Calls | None:
        """The calls of a project function, or None if another has the same name.

        A decorator leaves doubt about what the calls run, so those need to be asked for.
        """
        if function.decorator_list and not decorated:
            return None
        if function not in self._calls:
            self._calls[function] = None  # the answer while it is being worked out, if it depends on itself
            self._calls[function] = self._find_calls(function)
        return self._calls[function]

    def _find_calls(self, function: ast.AST) -> Calls | None:
        if len(self.project.functions[function.name]) != 1:
            return None
        module = self.project.functions[function.name][0][0]
        owner = module.scope(function)
        known, possible = [], []
        for caller, call in self.project.callers.get(function.name, ()):
            if isinstance(owner, ast.ClassDef):
                sure = self._is_on(caller, call.func, owner)
            elif isinstance(call.func, ast.Attribute):
                sure = caller.qualname(call.func) is not None
            else:
                sure = caller.binding(call.func) is None
            if sure is not False:
                (known if sure else possible).append((caller, call))
        return Calls(tuple(known), tuple(possible))

    def _is_on(self, module: Module, func: ast.expr, owner: ast.ClassDef) -> bool | None:
        """Whether `x.name` is a method of a class. False if x is certainly something else, None if unsure."""
        if not isinstance(func, ast.Attribute):
            return None
        binding = module.binding(func.value)
        made = self._objects.get(binding) if binding is not None else None
        if made is None:
            made = self.objects(module, func.value)
            if binding is not None:
                self._objects[binding] = made
        if any(isinstance(m, Made) and owner in self._bases(m.owner) for m in made):
            return True
        return False if made and all(m is _SOMETHING_ELSE for m in made) else None

    def _bases(self, owner: ast.ClassDef) -> list[ast.ClassDef]:
        """A class and the project classes it inherits from."""
        found = [owner]
        for each in found:  # grows as it goes
            for base in each.bases:
                name = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", "")
                found += [c for c in self.project.classes_named.get(name, ()) if c not in found]
        return found

    def _own_class(self, module: Module, expr: ast.AST) -> ast.ClassDef | None:
        """The project class that a name stands for."""
        name = expr.attr if isinstance(expr, ast.Attribute) else getattr(expr, "id", "")
        named = self.project.classes_named.get(name, ())
        if len(named) != 1 or module.binding(expr) is not None:
            return None
        dotted = module.qualname(expr)
        if dotted is None:
            return named[0] if isinstance(expr, ast.Name) else None
        return named[0] if self.project.find_module(dotted.rpartition(".")[0], module) is not None else None

    def objects(self, module: Module, expr: ast.AST, depth: int = 3) -> list[Made | str | None]:
        """What an expression may stand for: objects of project classes, _SOMETHING_ELSE, or None if out of sight."""
        found: list[Made | str | None] = []
        pending: list[Written] = [(module, expr)]
        seen: set[ast.AST] = set()
        while pending:
            module, expr = pending.pop()
            if expr in seen:
                continue
            seen.add(expr)
            if len(seen) > _MAX_STEPS:
                return [*found, None]
            if isinstance(expr, (ast.Await, ast.NamedExpr)):
                pending.append((module, expr.value))
            elif isinstance(expr, ast.IfExp):
                pending += [(module, expr.body), (module, expr.orelse)]
            elif isinstance(expr, ast.BoolOp):
                pending += [(module, value) for value in expr.values]
            elif isinstance(expr, ast.Call):
                made = self._made_by(module, expr)
                found += [made] if not isinstance(made, list) else []
                pending += made if isinstance(made, list) else []
            elif isinstance(expr, (ast.Name, ast.Attribute)):
                values, others = self._named_objects(module, expr, depth)
                pending += values
                found += others
            elif isinstance(expr, ast.arg):
                passed = self._passed(module, expr)
                pending += [each for each in passed if each is not None]
                found += [None] * (None in passed or not passed)
            else:
                found.append(_SOMETHING_ELSE if isinstance(expr, _PLAIN_VALUES) else None)
        return found

    def _passed(self, module: Module, arg: ast.arg) -> list[Written | None]:
        """What callers pass for a parameter, unless finding out already depends on too many other callers."""
        if self._nested >= _MAX_NESTED:
            return [None]
        self._nested += 1
        try:
            return list(self._arguments(module, arg))
        finally:
            self._nested -= 1

    def _made_by(self, module: Module, call: ast.Call) -> Made | str | None | list[Written]:
        """What a call returns or, for a project function, the expressions that it returns."""
        owner = self._own_class(module, call.func)
        if owner is not None:
            return Made(owner, module, call)
        if isinstance(call.func, ast.Attribute):
            owner = self._own_class(module, call.func.value)
            if owner is not None and method_of(owner, call.func.attr) is not None:
                return Made(owner)  # such as Settings.load()
        method = module.method(call.func)
        function = (module, method) if method is not None else self.project.find_function(module, call.func)
        if function is None:
            dotted = module.qualname(call.func) or ""
            return _SOMETHING_ELSE if dotted.rpartition(".")[2][:1].isupper() and not call.args else None
        home, definition = function
        declared = self._declared(home, definition.returns) if definition.returns is not None else None
        if isinstance(declared, Made):
            return declared
        return [(home, value) for value in home.returned.get(definition, ()) if value is not None] or None

    def _declared(self, module: Module, annotation: ast.AST) -> Made | str | None:
        """What an annotation says about an object."""
        pending, others = [annotation], []
        while pending:
            part = pending.pop()
            if isinstance(part, ast.Constant) and isinstance(part.value, str) and part.value.isidentifier():
                part = ast.Name(part.value, ast.Load())  # such as agent: "SupportAgent"
            if isinstance(part, ast.BinOp):
                pending += [part.right, part.left]
            elif isinstance(part, ast.Tuple):
                pending += part.elts
            elif isinstance(part, ast.Subscript) and _path(part.value) and _path(part.value)[-1] in _TYPE_WRAPPERS:
                pending.append(part.slice)
            elif isinstance(part, (ast.Name, ast.Attribute)) and (owner := self._own_class(module, part)) is not None:
                return Made(owner)
            elif not is_none(part):
                others.append(part.value if isinstance(part, ast.Subscript) else part)
        plain = others and all(isinstance(o, ast.Name) and o.id in _PLAIN_TYPES for o in others)
        return _SOMETHING_ELSE if plain else None

    def _named_objects(
        self, module: Module, expr: ast.Name | ast.Attribute, depth: int,
    ) -> tuple[list[Written], list[Made | str | None]]:
        """The values behind a name or attribute, and what is known without following them."""
        if isinstance(expr, ast.Name) and expr.id in ("self", "cls"):
            around = next((s for s in module.enclosing(expr) if isinstance(s, ast.ClassDef)), None)
            return [], [Made(around) if around is not None else None]
        owner = self._own_class(module, expr)
        if owner is not None:
            return [], [Made(owner)]
        binding = module.binding(expr)
        if binding is None:
            dotted = module.qualname(expr) or ""
            file = self.project.find_module(dotted.rpartition(".")[0], module) if "." in dotted else None
            binding = file.binding_in(file.tree, dotted.rpartition(".")[2]) if file is not None else None
        if binding is not None:
            return self._values_of(binding, module.partly_hidden(expr))
        if not isinstance(expr, ast.Attribute) or not depth:
            return [], [None]
        values: list[Written] = []
        others: list[Made | str | None] = []
        for made in self.objects(module, expr.value, depth - 1):  # such as `self.service.agent`
            binding = self._attribute(made.owner, expr.attr) if isinstance(made, Made) else None
            more, rest = self._values_of(binding, False) if binding is not None else ([], [None])
            values, others = values + more, others + rest
        return values, others or [None]

    def _values_of(self, binding: Binding, hidden: bool) -> tuple[list[Written], list[Made | str | None]]:
        module = binding.module
        values: list[Written] = []
        others: list[Made | str | None] = [None] if hidden else []
        for value in binding.values:
            if value in module.annotations:
                declared = self._declared(module, value)
                if declared is not None or isinstance(module.parents[value], ast.arg):
                    others.append(declared)
            elif not is_none(value):
                values.append((module, value))
        return values, others

    def _attribute(self, owner: ast.ClassDef, name: str) -> Binding | None:
        """What a class, or one it inherits from, gives an attribute of its objects."""
        for each in self._bases(owner):
            binding = self.project.classes[each].binding_in(each, "self." + name)
            if binding is not None:
                return binding
        return None

    def _field(self, module: Module, expr: ast.Attribute) -> Iterator[Written | None]:
        """What `settings.timeout` is given when the object is made, or in its class if it is left out there."""
        for made in self.objects(module, expr.value):
            binding = self._attribute(made.owner, expr.attr) if isinstance(made, Made) else None
            if binding is None:
                continue
            home = binding.module
            defaults = [_field_default(v) for v in binding.values if v not in home.annotations]
            replaced = [v for v in defaults if v is not None and not is_none(v)]
            makers = self.project.callers.get(made.owner.name, [])[:_MAX_STEPS]
            if made.call is not None:
                makers = [(made.module, made.call)]
            values = [(m, keyword(call, expr.attr)) for m, call in makers]
            yield from ((m, value) for m, value in values if value is not None)
            if not values or any(value is None for _, value in values):
                yield from ((home, value) for value in replaced or defaults if value is not None)

    def _tested(self, module: Module, value: ast.AST) -> bool:
        """Whether the code around a parameter checks it first, as in `if limit is None: raise`."""
        path, function = _path(value), module.function(value)
        if path is None:
            return False
        if isinstance(value, ast.Name):
            binding = module.binding(value)
            if binding is None or binding.scope is not function or function is None:
                return False
        key = module, function, path
        if key not in self._tests:
            self._tests[key] = self._find_tests(module, function, path)
        leaves, tests = self._tests[key]
        return leaves or bool(tests) and any(around in tests for around in module.ancestors(value))

    def _find_tests(self, module: Module, function: ast.AST | None, path: tuple[str, ...]) -> tuple[bool, set[ast.AST]]:
        """Whether a function leaves early after checking a name, and every `if` that checks it."""
        leaves, tests = False, set()
        for use in module.uses(function).get(path[0], ()):
            if function is None and module.function(use) is not None:
                continue
            test: ast.AST = use
            for name in path[1:]:
                parent = module.parents[test]
                if not (isinstance(parent, ast.Attribute) and parent.attr == name):
                    break
                test = parent
            else:
                parent = module.parents[test]
                while isinstance(parent, (ast.Compare, ast.UnaryOp, ast.BoolOp)):
                    test, parent = parent, module.parents[parent]
                if isinstance(parent, (ast.If, ast.IfExp)) and parent.test is test:
                    tests.add(parent)
                    leaves = leaves or isinstance(parent, ast.If) and isinstance(parent.body[-1], _LEAVES)
        return leaves, tests

    def filled_in(self, module: Module, key: str) -> set[Binding]:
        """Dictionaries that may be given an entry after they are made, as in `config[key] = 5` or `config.update(x)`."""
        if (module, key) not in self._filled:
            found = self._filled[module, key] = set()
            for node in module.nodes:
                changed = None
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                    other = isinstance(node.slice, ast.Constant) and node.slice.value != key
                    changed = node.value if not other else None
                elif isinstance(node, ast.Attribute) and node.attr in ("update", "setdefault"):
                    changed = node.value
                elif isinstance(node, ast.AugAssign):
                    changed = node.target
                binding = module.binding(changed) if changed is not None else None
                if binding is not None:
                    found.add(binding)
        return self._filled[module, key]

    def given_callbacks(self, module: Module) -> set[tuple[ast.AST | None, str]]:
        """Names, each with its function, that are filled in with `config["callbacks"] = [...]`."""
        if module not in self._callbacks:
            self._callbacks[module] = {
                (module.function(node), node.value.id) for node in module.nodes
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                and isinstance(node.value, ast.Name)
                and isinstance(node.slice, ast.Constant) and node.slice.value == "callbacks"
            }
        return self._callbacks[module]

    # -- the settings of the `openai` module itself --------------------------------

    def module_option(self, call: AICall, name: str) -> tuple[Option, ast.AST | None, Module]:
        """What `openai.timeout = 20` and similar say about a call made as `openai.responses.create`.

        The option is UNKNOWN if the assignment may not have run before the call.
        """
        found = self._assigned_options()
        option, change, module = self._in_force(found.get(name, []) + found.get(None, []), call.target, call)
        return option, change.value if change is not None else None, module

    def _in_force(
        self, places: list[Assigned], target: Target, call: AICall | None, made: Option = MISSING,
        users: Sequence[AICall] = (),
    ) -> tuple[Option, Change | None, Module]:
        """What a list of changes to one setting says about a call, and the one that says it.

        `made` is what applies if none of them has run. The list is not in the order they run.
        """
        assert call is not None or target.module is not None
        nowhere = MISSING, None, call.module if call is not None else target.module
        if len(places) > _MAX_STEPS:
            return _UNKNOWN, places[0][1], places[0][0]
        # One with a name worked out as the code runs may undo or replace any other, so nothing is certain.
        for module, change in places:
            if change.name is None and self._runs_before(module, change, target, call) is not False:
                return _UNKNOWN, change, module
        earlier: list[tuple[Module, Change, bool | None]] = []
        next_turn: list[Assigned] = []
        too_late: set[Change] = set()  # those that may come after the only time the setting is read
        for module, change in places:
            runs = self._runs_before(module, change, target, call)
            if runs is not False and change.name == CHAT_ANTHROPIC_SETTING:
                if self._after_first_use(module, change, target, users):
                    continue
                if not self._before_first_use(module, change, target, users):
                    too_late.add(change)
                    runs = None
            if runs is not False:
                earlier.append((module, change, runs))
            elif call is not None and self._in_next_turn(places, module, change, target, call):
                next_turn.append((module, change))
        # One that another is sure to replace before the call no longer counts.
        left = [
            (module, change, runs) for module, change, runs in earlier
            if not any(self._replaces(later, (module, change), call) for later in earlier if later[1] not in too_late)
        ]
        result, now = nowhere, made
        if left:
            options = [self.changed_to(module, change) for module, change, _ in left]
            states = {option.state for option in options}
            if not any(runs for _, _, runs in earlier):
                states.add(made.state)
            chosen = max(range(len(left)), key=lambda i: (bool(left[i][2]), i))
            now = _UNKNOWN if len(states) > 1 else replace(options[chosen], certain=all(o.certain for o in options))
            result = now, left[chosen][1], left[chosen][0]
        # In a loop, a change after the call is in force the next time round. It can only take a limit away.
        for module, change in next_turn:
            if now.state is State.SET and self.changed_to(module, change).state is State.NONE:
                return _UNKNOWN, change, module
        return result

    def changed_to(self, module: Module, change: Change) -> Option:
        """What a setting is after a change."""
        if change.value is None:
            return _SET
        return self.state(module, change.value, timeout=change.name in ("timeout", CHAT_ANTHROPIC_SETTING))

    def _replaces(self, later: tuple, earlier: Assigned, call: AICall | None) -> bool:
        """Whether one change is sure to undo another before the call."""
        module, change, _ = later
        other_module, other = earlier
        reached = call.node if call is not None else None
        function, other_function = module.function(change.holder), other_module.function(other.holder)
        if module is other_module and function is other_function:
            return _after(change.holder, other.holder) and self._follows(module, change, other.node, reached)
        # Code outside every function does not run between a change in a function and the call after it.
        return (
            other_function is None and function is not None and call is not None and module is call.module
            and function is module.function(call.node) and self._follows(module, change, call.node, reached)
        )

    def _follows(self, module: Module, change: Change, node: ast.AST, reached: ast.AST | None) -> bool:
        """Whether a change runs whenever an earlier node does, or a later one in its function is reached.

        `reached` is code that is known to run.
        """
        if change.around is change.node:  # such as `ready and setattr(...)`
            return False
        each: ast.AST = change.node
        while each in module.parents:
            parent = module.parents[each]
            if isinstance(each, ast.stmt):
                block = _block_of(parent, each)
                if _inside(module, node, block):
                    # An error part of the way through a `try` can skip the rest of it.
                    skippable = isinstance(parent, ast.Try) and block is parent.body
                    return not skippable or reached is not None and _inside(module, reached, block)
                if not isinstance(parent, (ast.With, ast.AsyncWith)) and block is not getattr(parent, "finalbody", None):
                    return False
            each = parent
        return False

    def _depends_on(self, module: Module, change: Change) -> tuple[ast.AST, list[ast.stmt]]:
        """The code around a change that decides whether it runs, and the block of it that the change is in.

        A `with` or `finally` block always runs, so the code around that is given instead.
        """
        statement = next(a for a in module.ancestors(change.node) if isinstance(a, ast.stmt))
        around = module.parents[statement]
        if change.around is not around:  # part of a larger expression
            return change.around, []
        while isinstance(around, (ast.With, ast.AsyncWith)) or statement in getattr(around, "finalbody", ()):
            statement, around = around, module.parents[around]
        return around, _block_of(around, statement)

    def _imports_between(self, module: Module, start: ast.expr, end: ast.expr) -> bool:
        return any(
            isinstance(node, (ast.Import, ast.ImportFrom)) and self._runs_project_code(module, node)
            and module.function(node) is module.function(end) and _after(node, start) and not _after(node, end)
            for node in module.nodes
        )

    def _in_next_turn(
        self, places: list[Assigned], module: Module, change: Change, target: Target, call: AICall,
    ) -> bool:
        """Whether a change written after a call runs before it the next time round a loop."""
        if module is not call.module or module.function(change.holder) is not module.function(call.node):
            return False
        around = set(module.ancestors(change.node))
        # A client made again each time round does not keep the change.
        made = set(module.ancestors(target.origin)) if target.origin in module.parents else set()
        loops = [
            loop for loop in module.ancestors(call.node)
            if isinstance(loop, (ast.For, ast.AsyncFor, ast.While)) and loop in around and loop not in made
        ]
        # Unless it is set again, in the loop, before the call.
        return bool(loops) and not any(
            other.name == change.name and loops[0] in module.ancestors(other.node)
            and self._runs_before(module, other, target, call) is not False
            and self._follows(module, other, call.node, call.node)
            for place, other in places if place is module
        )

    def _before_first_use(self, module: Module, change: Change, target: Target, users: Sequence[AICall]) -> bool:
        """Whether a change is sure to come before anything uses the model. `users` are the AI calls that do."""
        assert target.origin is not None
        function = module.function(change.holder)
        made_here = target.origin in module.parents and function is module.function(target.origin)
        made_in = set(module.ancestors(target.origin)) if made_here else set()
        loops = [
            each for each in module.ancestors(change.node)
            if isinstance(each, (ast.For, ast.AsyncFor, ast.While)) and each not in made_in
        ]
        elsewhere = False
        for place, use in self._uses_of(target.origin, users):
            if place is not module or module.function(use) is not function:
                if not made_here:
                    return False
                elsewhere = True
                continue
            if made_here and _after(target.origin, use):
                continue  # of whatever the name stood for before
            if not _after(use, change.holder):
                return False
            # The code may run again with the same model, so a use that goes round the change may come first.
            again = not made_here or any(loop in module.ancestors(use) for loop in loops)
            if again and not self._follows(module, change, use, use):
                return False
        # Project code that runs between the two may be what uses it.
        return not elsewhere or not any(
            self._runs_project_code(module, node) and module.function(node) is function
            and _after(node, target.origin) and not _after(node, change.holder)
            and target.origin not in module.ancestors(node)
            for node in module.nodes
        )

    def _after_first_use(self, module: Module, change: Change, target: Target, users: Sequence[AICall]) -> bool:
        """Whether an AI call before a change in the same function is sure to have used the model, so it has no effect."""
        function = module.function(change.holder)
        made_here = target.origin in module.parents and function is module.function(target.origin)
        for user in users:
            node = user.node
            if (
                user.module is not module or module.function(node) is not function or not _after(change.holder, node)
                or made_here and not _after(node, target.origin)
                or not user.target.certain or user.target.also or user.method not in ("invoke", "ainvoke")
            ):
                continue
            inner = list(itertools.takewhile(lambda n: not isinstance(n, ast.stmt), module.ancestors(node)))
            if user.method == "ainvoke" and not any(isinstance(n, ast.Await) for n in inner[:1]):
                continue
            if any(isinstance(n, _MAY_SKIP) for n in inner):
                continue
            use = Change(node, node, None, None, module.parents[(node, *inner)[-1]])
            if self._follows(module, use, change.node, change.node):
                return True
        return False

    def _runs_project_code(self, module: Module, node: ast.AST) -> bool:
        """Whether a name or an import may run code of the project."""
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.asname or (a.name if isinstance(node, ast.ImportFrom) else a.name.split(".")[0]) for a in node.names]
            return any(self.project._starts_here(o) for name in names for o in module.import_options.get(name, ()))
        if not isinstance(node, (ast.Name, ast.Attribute)):
            return False
        name = node.attr if isinstance(node, ast.Attribute) else node.id
        return name in self.project.functions or name in self.project.classes_named

    def _uses_of(self, origin: ast.Call, users: Sequence[AICall]) -> list[Written]:
        """Calls that use a model, or that it is handed to, except those that only build on it."""
        if origin not in self._first_uses:
            found: list[Written] = [(user.module, user.node) for user in users]
            origins = {origin, *(user.target.origin for user in users)}  # with the agents built from it
            for module in self.project.app_modules:
                for node in module.nodes:
                    if not isinstance(node, ast.Call) or _change(module, node) is not None:
                        continue
                    given = [*node.args, *(k.value for k in node.keywords)]
                    parts = [part for arg in given for part in ast.walk(arg)]
                    parts += [node.func.value] if isinstance(node.func, ast.Attribute) else []
                    if any(
                        target.origin in origins for part in parts
                        if isinstance(part, (ast.Name, ast.Attribute, ast.Call, ast.BinOp))
                        for target in self.project.resolve_any(module, part)
                    ) and not self.project.resolve_any(module, node):
                        found.append((module, node))
            self._first_uses[origin] = found
        return self._first_uses[origin]

    # -- settings changed after a client is made ------------------------------------

    def changed(self, target: Target, name: str, copied_by: ast.Call | None = None) -> list[Assigned]:
        """Changes such as `client.timeout = 20` that reach, or may reach, a setting of a client or model.

        With `copied_by`, a call of with_options, only those made to the copy that it returns.
        """
        if self._changes is None:
            self._changes = {}
            for module in self.project.app_modules:
                for node in module.nodes:
                    change = self.setting_change(module, node)
                    if change is not None:
                        owners = {o.origin: o for o in self.project.resolve_any(module, change.holder)}
                        for origin, owner in owners.items():
                            if origin is not None:
                                self._changes.setdefault(origin, []).append((owner.layers, (module, change)))
        found = self._changes.get(target.origin, []) if target.origin is not None else []
        # A copy made by with_options has its own settings, so a change to it does not reach the original.
        return [
            p for layers, p in found if p[1].name in (name, None) and target.layers[:len(layers)] == layers
            and (copied_by is None or copied_by in layers)
        ]

    @staticmethod
    def setting_change(module: Module, node: ast.AST) -> Change | None:
        """The change to a setting that a node makes, or may make if its name is worked out as the code runs."""
        change = _change(module, node)
        return change if change is not None and (change.name is None or change.name in _CHANGEABLE) else None

    @staticmethod
    def any_change(module: Module, node: ast.AST) -> Change | None:
        """The same for any attribute of any object, such as `service.client = x`."""
        return _change(module, node)

    def later_option(
        self, target: Target, name: str, call: AICall | None = None, made: Option = MISSING,
        users: Sequence[AICall] = (),
    ) -> tuple[Option, ast.expr | None, Module]:
        """The same as module_option, for `client.timeout = 20`. Without a call, when the client is made.

        The second part is the assignment, or the setattr call, that says so. `made` is what the
        client or model is made with, and `users` are all the AI calls that use it, which matter only
        for CHAT_ANTHROPIC_SETTING. The option is MISSING if no change applies.
        """
        option, change, module = self._in_force(self.changed(target, name), target, call, made, users)
        return option, change.node if change is not None else None, module

    def set_by_unknown_name(self, target: Target, name: str, call: AICall | None = None) -> bool:
        """Whether `setattr(client, key, value)` may have replaced a setting. Without a call, at any time."""
        return any(
            change.name is None and self._runs_before(module, change, target, call) is not False
            for module, change in self.changed(target, name)
        )

    def _assigned_options(self) -> dict[str | None, list[Assigned]]:
        """What is set on the `openai` module, by name. None: a name worked out as the code runs."""
        if self._module_options is None:
            self._module_options = {}
            for module in self.project.app_modules:
                for node in module.nodes:
                    change = _change(module, node)
                    if (
                        change is not None and module.qualname(change.holder) == "openai"
                        and module.binding(change.holder) is None
                    ):
                        self._module_options.setdefault(change.name, []).append((module, change))
        return self._module_options

    def _runs_before(self, module: Module, change: Change, target: Target, call: AICall | None) -> bool | None:
        """Whether a change is in force when a call is made. None if the code cannot settle it."""
        # Its position is that of what is changed: in `setattr(OpenAI(), ...)`, the client is not made later.
        assigned, (statement, block) = change.holder, self._depends_on(module, change)
        function = module.function(assigned)
        if call is not None and module is call.module and function is module.function(call.node) and _after(assigned, call.node):
            return False
        if target.origin in module.parents and function is module.function(target.origin):
            if _after(target.origin, assigned):
                return False  # set on whatever the name stood for before
            if call is not None and call.module is not module and function is None:
                if self._imports_between(module, target.origin, assigned):
                    return None  # the call may run when that file is imported
            if statement in module.ancestors(target.origin):
                return True  # set each time the client is made
        if call is None:
            return None
        if module is not call.module and not self._connected(module):
            return False
        if function is not None and function is not module.function(call.node):
            if not self.project.callers.get(function.name):
                return None
        if isinstance(statement, (*FUNCTIONS, ast.Module)) or _inside(module, call.node, block):
            return True
        return None

    def _connected(self, module: Module) -> bool:
        """Whether a file is imported by the project, or imports from it. Otherwise it may never run."""
        def imported(by: Module) -> Iterator[Module | None]:
            for dotted in by.imports.values():
                yield self.project.find_module(dotted, by) or self.project.find_module(dotted.rpartition(".")[0], by)

        if any(m not in (None, module) for m in imported(module)):
            return True
        return any(m is module for other in self.project.app_modules if other is not module for m in imported(other))


def _change(module: Module, node: ast.AST) -> Change | None:
    """`x.name = value`, `setattr(x, "name", value)` or `object.__setattr__(x, "name", value)`."""
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
        parent = module.parents[node]
        return Change(node, node.value, node.attr, getattr(parent, "value", None), module.parents[parent])
    if not (isinstance(node, ast.Call) and _is_setter(module, node.func)):
        return None
    args = node.args
    if len(args) < 2 or isinstance(args[0], ast.Starred):
        return None
    name, value = None, None
    if not any(isinstance(arg, ast.Starred) for arg in args):
        if len(args) != 3:
            return None
        name, value = _text(args[1]), args[2]
    parent = module.parents[node]
    # Inside a larger expression, such as `ready and setattr(...)`, it may not run.
    around = module.parents[parent] if isinstance(parent, ast.Expr) else node
    return Change(node, args[0], name, value, around)


def _is_setter(module: Module, func: ast.expr) -> bool:
    """Whether a function is the builtin setattr or object.__setattr__, and not another with that name."""
    if isinstance(func, ast.Attribute) and func.attr == "__setattr__":
        return _is_builtin(module, func.value, "object")
    return _is_builtin(module, func, "setattr")


def _is_builtin(module: Module, expr: ast.expr, name: str) -> bool:
    if module.qualname(expr) == "builtins." + name:
        return True
    return (
        isinstance(expr, ast.Name) and expr.id == name and name not in module.imports
        and module.binding(expr) is None and not module.partly_hidden(expr)
        and not module.definitions(expr) and not module.definitions(expr, classes=True)
    )


def _text(expr: ast.expr) -> str | None:
    return expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None


def _path(expr: ast.AST) -> tuple[str, ...] | None:
    """The parts of a dotted name such as `self.settings.timeout`."""
    names = []
    while isinstance(expr, ast.Attribute):
        names.append(expr.attr)
        expr = expr.value
    return (expr.id, *reversed(names)) if isinstance(expr, ast.Name) else None


def _field_default(value: ast.AST) -> ast.AST | None:
    """The default inside Field(...) or field(...), or None if there is none to see."""
    if not (isinstance(value, ast.Call) and attr_name(value) in ("Field", "field")):
        return value
    default = keyword(value, "default") or (value.args[0] if value.args else None)
    return None if isinstance(default, ast.Constant) and default.value is ... else default


def _block_of(parent: ast.AST, statement: ast.stmt) -> list[ast.stmt]:
    return next(block for _, block in ast.iter_fields(parent) if isinstance(block, list) and statement in block)


def _inside(module: Module, node: ast.AST, block: list[ast.stmt]) -> bool:
    """Whether a node is in one of these statements."""
    return any(each in block for each in (node, *module.ancestors(node)))


def _after(node: ast.expr, other: ast.expr) -> bool:
    return (node.lineno, node.col_offset) > (other.lineno, other.col_offset)


def _no_limit(value: ast.AST, timeout: bool) -> str:
    """How a value that means "no limit" is written, or "" for any other value."""
    if is_none(value):
        return "None"
    if not timeout and isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
        if isinstance(value.operand, ast.Constant) and isinstance(value.operand.value, int):
            return f"-{value.operand.value}"  # such as max_tokens=-1
    return ""


def _read_timeout(module: Module, value: ast.AST) -> Written | None:
    """The part of a timeout that limits the wait for an answer. In httpx that is `read`."""
    if isinstance(value, ast.Tuple):  # (connect, read, ...)
        return (module, value.elts[1]) if len(value.elts) > 1 else (module, value)
    if isinstance(value, ast.Call) and attr_name(value) == "Timeout":
        if (module.qualname(value.func) or "").split(".")[0] in _TIMEOUT_PACKAGES:
            given = keyword(value, "read") or keyword(value, "timeout") or (value.args[0] if value.args else None)
            if given is None:
                return None
            return _read_timeout(module, given) if isinstance(given, ast.Tuple) else (module, given)
    return module, value
