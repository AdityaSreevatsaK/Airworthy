"""Follows work that is started in one place and fails in another.

A coroutine or task raises its errors where it is awaited, and a stream where it is read. Both can
first be given a name, put in a list, passed to asyncio.gather or returned to a caller.
"""

from __future__ import annotations

import ast
import builtins
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from enum import Enum

from .analysis import AICall, Module, State, attr_name, keyword
from .values import Values

# Methods of LangChain models, chains and agents that return a coroutine.
ASYNC_METHODS = {
    "ainvoke", "abatch", "acall", "arun", "apredict", "apredict_messages", "agenerate",
    "agenerate_prompt", "aembed_query", "aembed_documents",
}
# Those that return an iterator, and send nothing until it is read.
LAZY_STREAMS = {"stream", "stream_events", "batch_as_completed", "transform"}
ASYNC_LAZY_STREAMS = {"astream", "astream_events", "astream_log", "abatch_as_completed", "atransform"}
_THREADS = {"to_thread", "run_in_executor", "run_sync"}


class When(Enum):
    NOW = "it runs where it is called"
    AWAITED = "it runs, or its errors appear, where it is awaited"
    PERHAPS_AWAITED = "the client may be sync or async"
    READ = "it runs while its results are read"


class How(Enum):
    RAISED = "errors are raised here"
    KEPT = "errors are given back as results, as with gather(return_exceptions=True)"
    BY_OTHER_CODE = "other code runs it here, and may deal with errors first"
    HANDED_ON = "other code reads it, here or later"
    UNCLEAR = "errors are not raised here, but may be looked at later"


@dataclass(frozen=True)
class Place:
    """Somewhere that work is awaited or read."""

    module: Module
    node: ast.AST
    how: How = How.RAISED
    limited: bool = False  # asyncio.wait_for or similar sets a time limit on the way here


@dataclass(frozen=True)
class Onward:
    """A name that work is given to or, without a name, a function that returns it to its callers."""

    module: Module
    function: ast.AST | None
    name: str | None = None
    within: ast.AST | None = None  # for the variable of a loop, that loop
    before: int = 0  # the line where the name is given something else, if there is one
    optional: bool = False
    limited: bool = False


@dataclass(frozen=True)
class Step:
    """Where work goes, as far as one name or function shows."""

    places: tuple[Place, ...] = ()
    unknown: bool = False  # it also goes somewhere that cannot be followed
    onward: tuple[Onward, ...] = ()
    leaves: ast.AST | None = None  # the function that returns it, if its callers cannot be seen


_LIMIT_NAMES = ("timeout", "delay", "when", "deadline")


def sets_limit(values: Values, module: Module, call: ast.Call, position: int | None = None) -> bool:
    """Whether a call such as asyncio.wait_for is given a time limit that is not None."""
    limit = next((v for v in (keyword(call, n) for n in _LIMIT_NAMES) if v is not None), None)
    if limit is None and position is not None and len(call.args) > position:
        limit = call.args[position]
    if limit is None:
        return False
    option = values.state(module, limit)
    return not (option.state is State.NONE and option.certain)


_NOWHERE, _OUT_OF_SIGHT = Step(), Step(unknown=True)
_MAX_USES = 200  # uses of one name looked at for a coroutine before it is treated as out of sight


def start(call: AICall) -> tuple[ast.AST, When]:
    """The expression that runs an AI call, and when it does."""
    if call.kind == "tool runner":
        return call.node, When.READ
    if call.target.api != "sdk":
        if call.method in LAZY_STREAMS | ASYNC_LAZY_STREAMS:
            return call.node, When.READ
        when = When.AWAITED if call.method in ASYNC_METHODS else When.NOW
    elif "stream" in call.method or any(
        isinstance(n, ast.Attribute) and n.attr == "with_streaming_response" for n in ast.walk(call.func)
    ):
        when = When.NOW  # these return a context manager, not a coroutine
    else:
        when = {True: When.AWAITED, False: When.NOW, None: When.PERHAPS_AWAITED}[call.target.is_async]
    if call.wrapper == "thread":
        when = When.AWAITED
    return in_thread(call.module, call.node, when)


def when_called(module: Module, function: ast.AST) -> When:
    """When the body of a project function runs."""
    if None in module.returned.get(function, ()):
        return When.READ  # a generator
    return When.AWAITED if isinstance(function, ast.AsyncFunctionDef) else When.NOW


def in_thread(module: Module, node: ast.AST, when: When) -> tuple[ast.AST, When]:
    """For a sync call that a lambda gives to a thread, as in `asyncio.to_thread(lambda: ...)`, the outer call."""
    for parent in module.ancestors(node) if when in (When.NOW, When.PERHAPS_AWAITED) else ():
        if isinstance(parent, ast.Lambda):
            outer = module.parents[parent]
            if isinstance(outer, ast.Call) and isinstance(outer.func, ast.Attribute) and outer.func.attr in _THREADS:
                return outer, When.AWAITED
            break
        if isinstance(parent, ast.stmt):
            break
    return node, when


def follow(
    values: Values, module: Module, node: ast.AST, when: When, judge: Callable[[Step], set], kept_as: Hashable,
) -> set:
    """What `judge` says about every place that the work reaches.

    Answers for a name are kept under `kept_as`, because a file may use one name many times.
    """
    step = _read_step if when is When.READ else _await_step
    first = step(values, Place(module, node))
    found, pending = set(judge(first)), list(first.onward)
    seen = set(pending)
    while pending:
        name = pending.pop()
        key = kept_as, when is When.READ, name
        if key not in values.outcomes:
            uses = _uses(values, name, _MAX_USES if step is _await_step else None)
            steps = [step(values, use, name.optional) for use in uses] if uses is not None else [_OUT_OF_SIGHT]
            values.outcomes[key] = (
                frozenset(o for s in steps for o in judge(s)), frozenset(o for s in steps for o in s.onward),
            )
        outcomes, onward = values.outcomes[key]
        found |= outcomes
        pending += onward - seen
        seen |= onward
    return found


def _uses(values: Values, name: Onward, most: int | None) -> list[Place] | None:
    """Where a name is used, or a function is called. None if there are too many places to look at."""
    if name.name is None:
        calls = values.calls_of(name.function)
        return [Place(m, c, limited=name.limited) for m, c in calls.known] if calls is not None else []
    if name.within is not None:
        found = [
            n for n in ast.walk(name.within)
            if isinstance(n, ast.Name) and n.id == name.name and isinstance(n.ctx, ast.Load)
        ]
    else:
        found = name.module.uses(name.function).get(name.name, [])
    if most is not None and len(found) > most:
        return None
    return [Place(name.module, n, limited=name.limited) for n in found if not name.before or n.lineno <= name.before]


def _returned(values: Values, module: Module, node: ast.Return, place: Place, optional: bool) -> Step:
    function = module.function(node)
    calls = values.calls_of(function) if function is not None else None
    if calls is None or not calls.known:
        return Step(unknown=not optional, leaves=function)
    return Step(
        unknown=bool(calls.possible) and not optional,
        onward=(Onward(module, function, optional=optional, limited=place.limited),),
    )


# -- streams --------------------------------------------------------------------

# Calls that read a stream to its end, and calls that only wrap it in another iterator.
_STREAM_READERS = {
    "list", "tuple", "set", "dict", "sum", "sorted", "min", "max", "any", "all", "join", "next", "anext",
}
_STREAM_WRAPPERS = {"iter", "aiter", "enumerate", "zip", "map", "filter", "islice", "chain"}
_NOT_READING = {"close", "aclose", "response"}


def _read_step(values: Values, place: Place, optional: bool = False) -> Step:
    """Where the stream that an expression evaluates to is read, up to the next name or return.

    Creating a stream sends the request at most. Errors part-way through the answer are raised
    where it is read, so that is the place that needs handling. `optional` means that the
    expression may not be a stream at all, so it does not matter if it goes out of sight.
    """
    module, node = place.module, place.node
    out_of_sight = Step(unknown=not optional)
    while True:
        parent = module.parents[node]
        if isinstance(parent, (ast.Await, ast.IfExp, ast.BoolOp)):
            node = parent
        elif isinstance(parent, (ast.For, ast.AsyncFor, ast.YieldFrom, ast.Starred)):
            return Step((Place(module, parent),))
        elif isinstance(parent, ast.comprehension):
            node = module.parents[parent]
            if not isinstance(node, ast.GeneratorExp):  # a generator reads nothing until it is read
                return Step((Place(module, node),))
        elif isinstance(parent, ast.withitem):
            return _named(module, parent.optional_vars, optional) if parent.optional_vars else _NOWHERE
        elif isinstance(parent, ast.Assign) and len(parent.targets) == 1:
            return _named(module, parent.targets[0], optional)
        elif isinstance(parent, (ast.AnnAssign, ast.NamedExpr)):
            return _named(module, parent.target, optional)
        elif isinstance(parent, ast.Call) and node is not parent.func:
            name = attr_name(parent)
            if name in _STREAM_READERS:
                return Step((Place(module, parent),))
            if name not in _STREAM_WRAPPERS:
                own = name in values.project.functions or name in values.project.classes_named
                return out_of_sight if own or optional else Step((Place(module, parent, How.HANDED_ON),))
            node = parent
        elif isinstance(parent, ast.Attribute):
            outer = module.parents[parent]
            if parent.attr in _NOT_READING:
                return _NOWHERE
            if isinstance(outer, ast.Call) and outer.func is parent:  # such as get_final_completion()
                return Step((Place(module, outer),))
            # An attribute matters only if it is itself iterated, such as text_stream.
            node, optional, out_of_sight = parent, True, _NOWHERE
        elif isinstance(parent, ast.Return):
            return _returned(values, module, parent, place, optional)
        elif isinstance(parent, (ast.Expr, ast.Compare, ast.UnaryOp, ast.If, ast.While)):
            return _NOWHERE  # only tested, or never read
        else:
            return out_of_sight


def _named(module: Module, target: ast.expr, optional: bool) -> Step:
    if not isinstance(target, ast.Name):
        return Step(unknown=not optional)
    return Step(onward=(Onward(module, module.function(target), target.id, optional=optional),))


# -- coroutines and tasks ---------------------------------------------------------

_HOLDERS = (
    ast.Starred, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    ast.BinOp, ast.BoolOp, ast.keyword,
)
_ONLY_TESTS = (ast.Expr, ast.Compare, ast.UnaryOp, ast.If, ast.While, ast.Assert, ast.FormattedValue, ast.Delete)
_HOLDING_CALLS = {"list", "tuple", "set", "dict", "iter", "next", "reversed", "sorted", "enumerate", "filter"}
_HOLDING_METHODS = {"values", "pop", "popleft", "copy"}
_FILLS = {"append", "appendleft", "add", "extend", "insert"}
_NOT_WAITING = {
    *_FILLS, "cancel", "cancelled", "done", "discard", "remove", "clear", "set_name", "get_name", "close",
}
# Functions of asyncio that return something else to await, or a list of such things.
_PASSED_ON = {"create_task", "ensure_future", "shield", "as_completed", "wrap_future", "run_coroutine_threadsafe"}
_LOOPS = {"get_running_loop", "get_event_loop", "new_event_loop"}


def _await_step(values: Values, place: Place, optional: bool = False) -> Step:
    """Where the coroutine, task or list of them that an expression evaluates to is awaited."""
    module, node, limited = place.module, place.node, place.limited
    how = How.RAISED

    def here(at: ast.AST, how: How) -> Step:
        return Step((Place(module, at, how, limited),))

    while True:
        parent = module.parents[node]
        if isinstance(parent, ast.Await):
            return here(parent, how)
        if isinstance(parent, (ast.withitem, ast.Lambda)):
            return here(node, how)  # not a coroutine after all, or one that is run by a helper
        if isinstance(parent, ast.IfExp):
            if node is parent.test:
                return _NOWHERE
            node = parent
        elif isinstance(parent, _HOLDERS) or isinstance(parent, ast.Subscript) and node is parent.value:
            node = parent
        elif isinstance(parent, (ast.For, ast.AsyncFor)) and node is parent.iter:
            return _looped(module, parent.target, parent, limited)
        elif isinstance(parent, ast.comprehension):
            return _looped(module, parent.target, module.parents[parent], limited) if node is parent.iter else _NOWHERE
        elif isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            target = targets[0].value if isinstance(targets[0], ast.Subscript) else targets[0]
            if len(targets) > 1 or not isinstance(target, ast.Name):
                return _OUT_OF_SIGHT
            before = _given_again(module, target, parent) if target is targets[0] else 0
            return _kept_in(module, target, limited, before)
        elif isinstance(parent, ast.Return):
            function = module.function(parent)
            if isinstance(function, ast.AsyncFunctionDef):
                return Step(unknown=True, leaves=function)  # a coroutine that gives back another one
            return _returned(values, module, parent, place, optional)
        elif isinstance(parent, ast.Attribute):
            outer = module.parents[parent]
            if parent.attr in _NOT_WAITING:
                return _NOWHERE
            if not (isinstance(outer, ast.Call) and outer.func is parent):
                return _OUT_OF_SIGHT
            if parent.attr == "result":  # only the future of run_coroutine_threadsafe takes a time limit
                limited = limited or sets_limit(values, module, outer, position=0)
                return here(outer, how)
            if parent.attr not in _HOLDING_METHODS:
                return _OUT_OF_SIGHT
            node = outer
        elif isinstance(parent, ast.Call) and node is not parent.func:
            name, dotted = attr_name(parent), module.qualname(parent.func) or ""
            if isinstance(parent.func, ast.Name) and hasattr(builtins, name) and module.binding(parent.func) is None:
                if name not in _HOLDING_CALLS:
                    return _NOWHERE  # such as len or print
            elif dotted in ("asyncio.run", "asyncio.wait") or name == "run_until_complete":
                if name != "wait":
                    return here(parent, how)
                limited = limited or sets_limit(values, module, parent)
                return here(parent, How.UNCLEAR)
            elif dotted == "asyncio.gather":
                keeps = keyword(parent, "return_exceptions")
                if keeps is not None and not isinstance(keeps, ast.Constant):
                    return here(parent, How.UNCLEAR)
                elif keeps is not None and keeps.value:
                    return here(parent, How.KEPT)
            elif dotted == "asyncio.wait_for":
                limited = limited or sets_limit(values, module, parent, position=1)
            elif name in _FILLS and isinstance(parent.func, ast.Attribute):
                holder = parent.func.value
                return _kept_in(module, holder, limited) if isinstance(holder, ast.Name) else _OUT_OF_SIGHT
            elif name == "create_task" and not dotted:
                group = _task_group(module, parent.func)
                if group is None:
                    return _OUT_OF_SIGHT
                if group is not parent:
                    return here(group, how)  # the group waits for its tasks when its block ends
            elif not (dotted.startswith("asyncio.") and name in _PASSED_ON):
                how = How.BY_OTHER_CODE
                if not _goes_on(module, parent):
                    return here(parent, how)
            node = parent
        elif isinstance(parent, _ONLY_TESTS):
            return _NOWHERE
        else:
            return _OUT_OF_SIGHT


def _kept_in(module: Module, name: ast.Name, limited: bool, before: int = 0) -> Step:
    function = module.function(name)
    scope = module.scope(name)
    if (scope, name.id) in module.shared or (scope, name.id) in module.sharers:
        return _OUT_OF_SIGHT  # a global name, which other functions may await
    return Step(onward=(Onward(module, function, name.id, before=before, limited=limited),))


def _looped(module: Module, target: ast.expr, loop: ast.AST, limited: bool) -> Step:
    if not isinstance(target, ast.Name):
        return _OUT_OF_SIGHT
    return Step(onward=(Onward(module, module.function(target), target.id, within=loop, limited=limited),))


def _given_again(module: Module, name: ast.Name, statement: ast.stmt) -> int:
    """The last line of the next statement in the same block that gives a name something else, or 0.

    As in `results = [ask(q) for q in questions]`, then `results = await asyncio.gather(*results)`.
    """
    binding = module.binding(name)
    place = binding.index.get(getattr(statement, "value", None)) if binding is not None else None
    if binding is None or place is None or place + 1 >= len(binding.values):
        return 0
    following = module.parents[binding.values[place + 1]]
    same_block = isinstance(following, ast.Assign) and module.parents[following] is module.parents[statement]
    return following.end_lineno or 0 if same_block else 0


def _task_group(module: Module, func: ast.expr) -> ast.AST | None:
    """For `x.create_task(...)`, the `with` block of a task group, the call itself for a loop, or None if unknown."""
    if not isinstance(func, ast.Attribute):
        return None
    made = module.lookup(func.value) or [func.value]
    if len(made) != 1 or not isinstance(made[0], ast.Call):
        return None
    if attr_name(made[0]) in _LOOPS:
        return module.parents[func]
    item = module.parents[made[0]]
    return module.parents[item] if isinstance(item, ast.withitem) and attr_name(made[0]) == "TaskGroup" else None


def _goes_on(module: Module, call: ast.Call) -> bool:
    """Whether the result of a call is itself awaited or given to asyncio, so that it is a coroutine too."""
    for parent in module.ancestors(call):
        if isinstance(parent, ast.Await):
            return True
        if isinstance(parent, ast.Call):
            return (module.qualname(parent.func) or "").startswith("asyncio.")
        if not isinstance(parent, _HOLDERS):
            return False
    return False
