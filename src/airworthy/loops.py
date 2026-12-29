"""Judges whether a hand-written endless loop stops by itself or waits for someone on each turn.

A counter limits a loop only if every path to another turn both moves it and checks it. A counter
that is reset, only printed, or only moved after an error does not. So the statements are followed
path by path, keeping what is certain to have happened before the next turn.
"""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict
from collections.abc import Iterator
from enum import Enum

from .analysis import FUNCTIONS, Module, Project, attr_name, keyword


class Ends(Enum):
    YES = "each turn is limited, or waits for a person, a queue or a schedule"
    MAYBE = "there is a limit or a wait, but it may not apply on every turn"
    NO = "nothing was found that ends it"


_WAITING = {
    "input", "recv", "recv_json", "recv_string", "receive", "receive_text", "receive_json", "receive_bytes",
    "receive_str", "receive_message", "receive_messages", "get_message", "ainput", "blpop", "brpop", "brpoplpush",
    "blmove", "bzpopmin", "bzpopmax",
}
_PROMPTS = {
    "rich.prompt.Prompt.ask", "rich.prompt.Confirm.ask", "rich.prompt.IntPrompt.ask", "click.prompt", "click.confirm",
    "typer.prompt", "typer.confirm", "prompt_toolkit.prompt", "sys.stdin.readline",
}
_PROMPT_SESSIONS = {"PromptSession"}  # of prompt_toolkit, used as `session.prompt("> ")`
_THREADS = {"to_thread", "run_in_executor", "run_sync"}
# Arguments that give an AI call its question. Others, such as the list of tools, say nothing about who asks.
_QUESTIONS = {"input", "messages", "prompt", "question", "query", "contents", "config"}
_NOT_QUESTIONS = {"tools", "model", "client"}
# Methods that only change the form of what they are given.
_RESHAPES = {"format", "format_map", "join", "strip", "split", "replace", "dumps", "loads", "copy", "deepcopy"}
_CLOCK = "clock"
_CLOCK_CALLS = {"time", "monotonic", "perf_counter", "process_time", "now", "utcnow"}
_GROWS = {"append", "extend", "insert", "appendleft", "add"}
_SHRINKS = {"pop", "popleft", "popitem", "remove"}
_SAME_SIZE = {"int", "float", "round", "total_seconds"}
_EXITS = {"exit", "quit", "_exit", "abort"}
_TRIES = (ast.Try, getattr(ast, "TryStar", ast.Try))
_NESTED = (*FUNCTIONS, ast.ClassDef, ast.Lambda)
_MAX_DEPTH = 20  # how far into one comparison to look

# Something certain to have happened: ("wait",), ("sleep",), ("moved", counter) or ("checked", counters).
# ("done",) means the loop's own `x is None` can no longer hold, and ("failed",) that an error was caught.
Events = frozenset
_NONE: Events = frozenset()
_DONE, _FAILED = ("done",), ("failed",)
# Methods of a str that always give back something other than None.
_TEXT_METHODS = {"strip", "lstrip", "rstrip", "lower", "upper", "format", "replace"}


Loop = ast.While | ast.For
_ALWAYS = ast.Constant(True)
_ENDLESS = {"itertools.count", "itertools.cycle", "itertools.repeat"}


def is_endless(module: Module, node: ast.AST) -> bool:
    """Whether this is a loop that only its own code can stop: any `while`, or `for n in itertools.count()`."""
    if not isinstance(node, ast.For):
        return isinstance(node, ast.While)
    items = node.iter
    if not isinstance(items, ast.Call) or module.qualname(items.func) not in _ENDLESS:
        return False
    return attr_name(items) != "repeat" or len(items.args) + len(items.keywords) == 1  # repeat(x, 5) ends


def loop_test(loop: Loop) -> ast.expr:
    return loop.test if isinstance(loop, ast.While) else _ALWAYS


def loop_ends(project: Project, module: Module, loop: Loop, uses_tools: bool, asks: list[ast.Call]) -> Ends:
    """How a loop ends. `asks` are the calls in it that ask the AI, themselves or through a function."""
    return _Loop(project, module, loop, asks).judge(uses_tools)


def _walk(node: ast.AST) -> Iterator[ast.AST]:
    """Every node inside, except in functions defined there, which run at some other time."""
    pending = [node]
    while pending:
        node = pending.pop()
        yield node
        pending += [c for c in ast.iter_child_nodes(node) if not isinstance(c, _NESTED)]


def _key(expr: ast.AST) -> str | None:
    """A name for something that can count: `n`, `self.n` or `state["n"]`."""
    parts: list[str] = []
    while len(parts) < 6:
        if isinstance(expr, ast.Name):
            return "".join([expr.id, *reversed(parts)])
        if isinstance(expr, ast.Attribute):
            parts.append("." + expr.attr)
        elif isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Constant):
            parts.append(f"[{expr.slice.value!r}]")
        else:
            return None
        expr = expr.value
    return None


def _size(key: str) -> str:
    return f"len({key})"


def _step(value: ast.AST) -> int | None:
    """The sign of a fixed step such as 1 or -1. None if it is worked out, as in `total += used`."""
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
        inner = _step(value.operand)
        return -inner if inner is not None else None
    if isinstance(value, ast.Constant) and isinstance(value.value, (int, float)):
        return (value.value > 0) - (value.value < 0)
    return None


class _Loop:
    def __init__(self, project: Project, module: Module, loop: Loop, asks: list[ast.Call]):
        self.project, self.module, self.loop = project, module, loop
        self.moves: dict[str, set[int]] = defaultdict(set)  # counter -> directions. 0 stands for a reset
        self.uneven: set[str] = set()  # counters that may step over a value, so `==` can miss it
        self.rebuilt: set[str] = set()  # lists replaced by the result of a function that is given them
        self._waiting: dict[ast.Call, bool] = {}
        self.moved_at: dict[ast.AST, list[str]] = defaultdict(list)
        self.given: dict[str, list[ast.AST]] = defaultdict(list)  # name -> values assigned in the loop
        nodes = list(_walk(loop))
        for node in nodes:
            self._note_change(node)
        self.nodes = nodes
        self.test = loop_test(loop)
        self.flags = {_key(n) for n in ast.walk(self.test)} - {None}
        self.brings = self._new_questions(asks)
        self.done = self._answered()

    def judge(self, uses_tools: bool) -> Ends:
        end, again, _ = self._paths(self.loop.body, inner=False)
        turns = [e for e in (end, *again) if e is not None and _DONE not in e]
        if not turns:
            return Ends.YES  # every path leaves on the first turn
        always = self._events(self.test) | self._checks(self.test, False) | frozenset.intersection(*turns)
        if isinstance(self.loop, ast.For):
            always |= self._events(self.loop.target)
        # A pause between attempts is no limit: if only failures go round, they can go round for ever.
        retrying = all(_FAILED in turn for turn in turns)
        if ("wait",) in always or ("sleep",) in always and not uses_tools and not retrying:
            return Ends.YES
        checks = [e[1] for e in always if e[0] == "checked"]
        if any(all(c == _CLOCK or ("moved", c) in always for c in counters) for counters in checks):
            return Ends.YES
        # A pause makes a loop that uses tools slower, not shorter. A new question each turn may be waited for.
        return Ends.MAYBE if ("sleep",) in always or ("question",) in always or self._has_a_hint() else Ends.NO

    def _has_a_hint(self) -> bool:
        """Whether something waits or checks a counter, but not on every path or to an unclear effect."""
        for node in self.nodes:
            if isinstance(node, ast.Call) and self._waits(node):
                return True
            if not isinstance(node, (ast.If, ast.IfExp, ast.While)):
                continue
            compared = [node.test, *(n for n in ast.walk(node.test) if isinstance(n, ast.Compare))]
            checks = frozenset().union(*(self._checks(c, becomes) for c in compared for becomes in (True, False)))
            if any(c == _CLOCK or c in self.moves for _, counters in checks for c in counters):
                return True
            if isinstance(node, ast.If) and (self._leaves(node.body, False) or self._leaves(node.orelse, False)):
                # What changes the counter is out of sight, as in `messages = add(messages, reply)`.
                if checks or any(
                    isinstance(n, ast.Call) and attr_name(n) == "len" and n.args and _key(n.args[0]) in self.rebuilt
                    for n in ast.walk(node.test)
                ):
                    return True
        return False

    def _runs_out(self, call: ast.Call) -> str:
        """The size of a collection, if this call takes from it on each retry and fails once it is empty.

        As in `except RateLimitError: messages.pop(1)`. The failure has to leave the loop.
        """
        if attr_name(call) not in ("pop", "popleft") or not isinstance(call.func, ast.Attribute) or len(call.args) > 1:
            return ""  # `pop(key, default)` never fails
        key = _key(call.func.value)
        if key is None or call.keywords or self.moves.get(_size(key)) != {-1}:
            return ""
        child, handled = call, False
        for parent in self.module.ancestors(call):
            if parent is self.loop:
                return _size(key) if handled else ""
            if isinstance(parent, _TRIES) and child in parent.body:
                return ""  # the failure may be caught, and the loop go on
            if isinstance(parent, (ast.With, ast.AsyncWith)):
                return ""
            handled = handled or isinstance(parent, ast.ExceptHandler)
            child = parent
        return ""

    # -- loops that run until there is a value ---------------------------------------

    def _answered(self) -> set[ast.AST]:
        """In `while x is None`, the assignments after which x certainly holds something."""
        test = self.test
        if not (
            isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.Is) and len(test.ops) == 1
            and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None
        ):
            return set()
        if not isinstance(test.left, ast.Name):
            return set()
        given = []
        for node in self.nodes:
            if isinstance(node, ast.Name) and node.id == test.left.id and isinstance(node.ctx, ast.Store):
                statement = self.module.parents[node]
                if isinstance(statement, ast.Assign) and node in statement.targets:
                    given.append(statement)
                elif not isinstance(statement, ast.AugAssign):
                    return set()  # such as unpacking, which can give it None
        filled = {n for n in given if self._never_none(self.module, n.value, 0)}
        last_unsure = max((n.lineno for n in given if n not in filled), default=0)
        return {n for n in filled if n.lineno > last_unsure}

    def _never_none(self, module: Module, value: ast.AST, depth: int) -> bool:
        """Whether an expression certainly gives something other than None, if it gives anything."""
        if isinstance(value, ast.Constant):
            return value.value is not None
        if isinstance(value, (ast.JoinedStr, ast.List, ast.Dict, ast.Tuple, ast.ListComp, ast.DictComp)):
            return True
        if not isinstance(value, ast.Call) or depth > 2:
            return False
        if isinstance(value.func, ast.Attribute):
            name, text = value.func.attr, value.func.value
            if name in _TEXT_METHODS or name == "join" and isinstance(text, ast.Constant):  # not `thread.join()`
                return True
        method = module.method(value.func)
        found = (module, method) if method is not None else self.project.find_function(module, value.func)
        if found is None:
            return False
        module, function = found
        if function.decorator_list or not isinstance(function, ast.FunctionDef):
            return False
        nodes = [n for statement in function.body for n in _walk(statement)]
        returns = [n for n in nodes if isinstance(n, ast.Return)]
        if not isinstance(function.body[-1], ast.Return) or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in nodes):
            return False
        for node in returns:
            result = node.value
            if isinstance(result, ast.Name):  # given by the last statement that assigns it, outside any block
                assigned = [
                    n for n in nodes
                    if isinstance(n, ast.Name) and n.id == result.id and isinstance(n.ctx, ast.Store)
                ]
                last = module.parents[max(assigned, key=lambda n: n.lineno)] if assigned else None
                if not (isinstance(last, ast.Assign) and last in function.body):
                    return False
                result = last.value
            if result is None or not self._never_none(module, result, depth + 1):
                return False
        return True

    # -- what changes in the loop ---------------------------------------------------

    def _note_change(self, node: ast.AST) -> None:
        if isinstance(self.loop, ast.For) and node is self.loop.target and attr_name(self.loop.iter) == "count":
            step = keyword(self.loop.iter, "step") or next(iter(self.loop.iter.args[1:2]), None)
            if _key(node) is not None:  # `for n in count()` moves n on every turn
                self._note_step(node, _key(node), ast.Add(), step or ast.Constant(1))
        elif isinstance(node, ast.AugAssign):
            key = _key(node.target)
            if key is not None:
                self._note_step(node, key, node.op, node.value)
        elif isinstance(node, (ast.Assign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                key = _key(target)
                if key is not None:
                    self.given[key].append(node.value)
                    self._note_assignment(node, key, node.value)
                elif isinstance(target, ast.Subscript):  # messages[:] = messages[-10:]
                    self._reset(_key(target.value))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            key = _key(node.func.value)
            if key is not None and node.func.attr in _GROWS | _SHRINKS:
                self._move(node, _size(key), 1 if node.func.attr in _GROWS else -1)
            elif node.func.attr == "clear":
                self._reset(key)
        elif isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) and not isinstance(node.ctx, ast.Load):
            parent = self.module.parents[node]
            if not isinstance(parent, (ast.Assign, ast.AugAssign, ast.NamedExpr)):  # for n in ..., del x[0]
                self._reset(_key(node) or (_key(node.value) if isinstance(node, ast.Subscript) else None))

    def _note_assignment(self, node: ast.AST, key: str, value: ast.AST) -> None:
        if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Sub)):
            if _key(value.left) == key:
                return self._note_step(node, key, value.op, value.right)
            if _key(value.right) == key and isinstance(value.op, ast.Add):
                return self._note_step(node, key, value.op, value.left)
        if isinstance(value, ast.List) and any(isinstance(e, ast.Starred) and _key(e.value) == key for e in value.elts):
            return self._move(node, _size(key), 1)
        if _drops_items(key, value):  # history = history[1:]
            return self._move(node, _size(key), -1)
        if isinstance(value, ast.Call) and any(_key(a) == key for a in value.args):
            self.rebuilt.add(key)
        self._reset(key)

    def _note_step(self, node: ast.AST, key: str, op: ast.operator, value: ast.AST) -> None:
        if not isinstance(op, (ast.Add, ast.Sub)):
            return self._reset(key)
        step = _step(value)
        if step is None:
            self.uneven.add(key)
            step = 1  # such as `total += tokens` or `messages += [reply]`
        elif abs(getattr(value, "value", 1)) != 1:
            self.uneven.add(key)
        self._move(node, key, step if isinstance(op, ast.Add) else -step)
        self._move(node, _size(key), step if isinstance(op, ast.Add) else 0)

    def _move(self, node: ast.AST, key: str, direction: int) -> None:
        self.moves[key].add(direction)
        self.moved_at[node].append(key)

    def _reset(self, key: str | None) -> None:
        if key is not None:
            self.moves[key].add(0)
            self.moves[_size(key)].add(0)

    # -- which way an expression moves ------------------------------------------------

    def _steady(self, expr: ast.AST) -> bool:
        """Whether an expression keeps its value for the whole loop, as far as can be seen."""
        for node in ast.walk(expr):
            key = _key(node) if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) else None
            if key in self.moves or isinstance(node, ast.Call) and attr_name(node) in _CLOCK_CALLS:
                return False
        return True

    def _direction(self, expr: ast.AST, depth: int) -> tuple[int, str]:
        """1 if a value only goes up from turn to turn, -1 if only down, 0 if neither, and what moves it."""
        if depth > _MAX_DEPTH:
            return 0, ""
        depth += 1
        if isinstance(expr, ast.NamedExpr):
            expr = expr.target
        if isinstance(expr, ast.Attribute) and expr.attr == "seconds":
            return self._direction(expr.value, depth)
        key = _key(expr)
        if key is not None:
            if key in self.moves:
                if len(self.moves[key]) == 1 and 0 not in self.moves[key]:
                    return next(iter(self.moves[key])), key
                values = self.given.get(key, [])
                if len(values) == 1 and self.moves[key] == {0}:  # elapsed = time.time() - start
                    way, by = self._direction(values[0], depth)
                    return (way, by) if by == _CLOCK else (0, "")
                return 0, ""
            if isinstance(expr, ast.Attribute):
                # A method called in the loop may move `self.steps`, which is not followed.
                return (1, key) if self._steady(expr.value) else (0, "")
            return 0, ""
        if isinstance(expr, ast.Call):
            return self._call_direction(expr, depth)
        if isinstance(expr, ast.BinOp):
            return self._sum_direction(expr, depth)
        return 0, ""

    def _call_direction(self, call: ast.Call, depth: int) -> tuple[int, str]:
        name = attr_name(call)
        if name == "len" and len(call.args) == 1:
            key = _key(call.args[0])
            if key is None:
                return 0, ""
            ways = self.moves.get(_size(key))
            if ways is None:  # a function called in the loop may add to the list
                return (1, _size(key)) if self._steady(call.args[0]) else (0, "")
            return (next(iter(ways)), _size(key)) if len(ways) == 1 and 0 not in ways else (0, "")
        if name in _CLOCK_CALLS:
            return 1, _CLOCK
        if name in _SAME_SIZE:
            inner = call.args[0] if call.args else getattr(call.func, "value", None)
            return self._direction(inner, depth) if inner is not None else (0, "")
        return 0, ""

    def _sum_direction(self, expr: ast.BinOp, depth: int) -> tuple[int, str]:
        if not isinstance(expr.op, (ast.Add, ast.Sub, ast.Div, ast.FloorDiv)):
            return 0, ""  # such as n % 10, which comes round again
        if self._steady(expr.right):
            return self._direction(expr.left, depth)
        if self._steady(expr.left) and isinstance(expr.op, (ast.Add, ast.Sub)):
            way, by = self._direction(expr.right, depth)
            return (way if isinstance(expr.op, ast.Add) else -way), by
        return 0, ""

    def _pair(self, compare: ast.Compare, index: int) -> tuple[int, str]:
        """The direction of the left side of one comparison relative to its right side."""
        left = compare.left if index == 0 else compare.comparators[index - 1]
        right = compare.comparators[index]
        if self._steady(right):
            way, by = self._direction(left, 0)
            if way:
                return way, by
        if self._steady(left):
            way, by = self._direction(right, 0)
            return -way, by
        return 0, ""

    # -- what a condition is certain to become ------------------------------------------

    def _checks(self, test: ast.AST, becomes: bool) -> Events:
        """The counters that are certain, in the end, to make a condition true or false."""
        return frozenset(("checked", counters) for counters in self._forced(test, becomes, 0))

    def _forced(self, test: ast.AST, becomes: bool, depth: int) -> list[frozenset]:
        """Each item is a set of counters that together force the result."""
        if depth > _MAX_DEPTH:
            return []
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._forced(test.operand, not becomes, depth + 1)
        if isinstance(test, ast.BoolOp):
            parts = [self._forced(v, becomes, depth + 1) for v in test.values]
            if isinstance(test.op, ast.Or) is becomes:  # one is enough
                return [counters for part in parts for counters in part]
            return [frozenset().union(*(part[0] for part in parts))] if all(parts) else []
        if isinstance(test, ast.Compare):
            if becomes and len(test.ops) > 1:
                return []
            pairs = [self._pair_forced(test, i, becomes) for i in range(len(test.ops))]
            return [frozenset({by}) for by in pairs if by]
        key = _key(test)
        if key is not None and not becomes:  # `while tries_left:` and `while waiting_list:`
            for name in (key, _size(key)):
                if self.moves.get(name) == {-1} and name not in self.uneven:
                    return [frozenset({name})]
        return []

    def _pair_forced(self, compare: ast.Compare, index: int, becomes: bool) -> str:
        way, by = self._pair(compare, index)
        op = compare.ops[index]
        if way == 0:
            return ""
        if isinstance(op, (ast.Eq, ast.NotEq)):
            hits = isinstance(op, ast.Eq) is becomes and by in self.moves and by not in self.uneven
            return by if hits else ""
        if isinstance(op, (ast.Gt, ast.GtE)):
            return by if (way > 0) is becomes else ""
        if isinstance(op, (ast.Lt, ast.LtE)):
            return by if (way < 0) is becomes else ""
        return ""

    # -- following the paths to the next turn ---------------------------------------------

    def _events(self, node: ast.AST | None) -> Events:
        if node is None:
            return _NONE
        found = set()
        for part in _walk(node):
            found |= {("moved", key) for key in self.moved_at.get(part, ())}
            if part in self.done:
                found.add(_DONE)
            if isinstance(part, ast.Call) and (emptied := self._runs_out(part)):
                found.add(("checked", frozenset({emptied})))
            if isinstance(part, ast.Call):
                if part in self.brings:
                    found.add(("question",))
                if self._waits(part):
                    found.add(("wait",))
                elif attr_name(part) == "sleep":
                    found.add(("sleep",))
        return frozenset(found)

    def _paths(self, body: list[ast.stmt], inner: bool) -> tuple[Events | None, list[Events], Events]:
        """What has happened when a block ends, at each `continue`, and at the last point it reached.

        The first is None if the block never ends normally. `inner` means inside another loop, where
        `break` and `continue` belong to that one.
        """
        now, again = _NONE, []
        for statement in body:
            if isinstance(statement, ast.Continue):
                return None, [*again, now], now
            if isinstance(statement, (ast.Break, ast.Return, ast.Raise)) or _is_exit(statement):
                return None, again, now
            if isinstance(statement, ast.If):
                ends, more = self._branches(statement, inner)
            elif isinstance(statement, ast.Match):
                now |= self._events(statement.subject)
                parts = [self._paths(case.body, inner) for case in statement.cases]
                ends, more = [end for end, _, _ in parts], [m for _, part, _ in parts for m in part]
                if not any(isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None for c in statement.cases):
                    ends.append(_NONE)
            elif isinstance(statement, _TRIES):
                ends, more = self._try(statement, inner)
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                for item in statement.items:
                    now |= self._events(item.context_expr)
                end, more, _ = self._paths(statement.body, inner)
                ends = [end]
            elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
                header = statement.test if isinstance(statement, ast.While) else statement.iter
                end, turns, reached = self._paths(statement.body, inner=True)
                done = [e for e in (end, *turns) if e is not None]
                # Taken to run at least once: usually it is given work by the answer.
                # What holds only for its own turns says nothing about another turn of this loop.
                inside = (frozenset.intersection(*done) if done else reached) - {_DONE, _FAILED}
                ends, more = [self._events(header) | inside], []
            elif isinstance(statement, _NESTED):
                continue
            else:
                ends, more = [self._events(statement) | self._asserted(statement)], []
            again += [now | m for m in more]
            going_on = [e for e in ends if e is not None]
            if not going_on:
                return None, again, now
            # A path on which the loop's condition can no longer hold puts no doubt on the ones that go round.
            now |= frozenset.intersection(*([e for e in going_on if _DONE not in e] or going_on))
        return now, again, now

    def _branches(self, statement: ast.If, inner: bool) -> tuple[list[Events | None], list[Events]]:
        ends, again, now = [], [], _NONE
        while True:  # not recursive, because generated code can have thousands of elif branches
            now |= self._events(statement.test)
            if self._leaves(statement.body, inner):
                now |= self._checks(statement.test, True)
            if self._leaves(statement.orelse, inner):
                now |= self._checks(statement.test, False)
            others = statement.orelse
            following = others[0] if len(others) == 1 and isinstance(others[0], ast.If) else None
            for block in [statement.body] if following else [statement.body, others]:
                end, more, _ = self._paths(block, inner)
                ends.append(now | end if end is not None else None)
                again += [now | m for m in more]
            if following is None:
                return ends, again
            statement = following

    def _try(self, statement: ast.Try, inner: bool) -> tuple[list[Events | None], list[Events]]:
        end, again, reached = self._paths(statement.body, inner)
        ends: list[Events | None] = [end]
        if end is not None and statement.orelse:
            after, more, _ = self._paths(statement.orelse, inner)
            ends = [end | after if after is not None else None]
            again += [end | m for m in more]
        caught = reached - {_DONE} | {_FAILED}  # the error may have come before anything was assigned
        for handler in statement.handlers:
            after, more, _ = self._paths(handler.body, inner)
            ends.append(caught | after if after is not None else None)
            again += [caught | m for m in more]
        last, more, _ = self._paths(statement.finalbody, inner)
        if last is None:
            return [None], again + more
        return [e | last if e is not None else None for e in ends], [a | last for a in again] + more

    def _asserted(self, statement: ast.stmt) -> Events:
        return self._checks(statement.test, False) if isinstance(statement, ast.Assert) else _NONE

    def _leaves(self, body: list[ast.stmt], inner: bool) -> bool:
        """Whether a block ends the loop, or changes a flag that the loop's own condition reads."""
        for statement in body:
            if isinstance(statement, (ast.Return, ast.Raise)) or _is_exit(statement):
                return True
            if isinstance(statement, ast.Break):
                return not inner
            if isinstance(statement, ast.Continue):
                return False
            if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Constant):
                if any(_key(t) in self.flags for t in statement.targets if _key(t)):
                    return True
        return False

    # -- questions that come from outside the loop --------------------------------------------

    def _new_questions(self, asks: list[ast.Call]) -> set[ast.AST]:
        """Calls that bring the AI something to answer that does not depend on what it said before.

        As in `job = pubsub.next_job()`, then `ask(job)`. The result of a tool does depend on it.
        """
        asked = set(asks)
        sources: dict[str, list[ast.AST]] = defaultdict(list)  # name -> what it is given or what is added to it
        for node in self.nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value is not None:
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    for name in self._names(target):
                        sources[name].append(node.value)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)) and node is not self.loop:
                for name in self._names(node.target):
                    sources[name].append(node.iter)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _GROWS:
                key = _key(node.func.value)
                if key is not None:
                    sources[key] += node.args
        used_by: dict[str, set[str]] = defaultdict(set)
        answers: set[str] = set()  # names worked out from what the AI said
        pending: list[str] = []
        for name, values in sources.items():
            for value in values:
                for read in self._names(value):
                    used_by[read].add(name)
                if any(n in asked for n in _walk(value)):
                    pending.append(name)
        while pending:
            name = pending.pop()
            if name not in answers:
                answers.add(name)
                pending += used_by[name]
        found: set[ast.AST] = set()
        seen: set[str | None] = {None}
        # Everything that a question is made from, each with whether it is known not to depend on an answer.
        parts: list[tuple[ast.AST, bool]] = [
            *((a, False) for call in asks for a in call.args),
            *((k.value, False) for call in asks for k in call.keywords if self._is_question(call, k.arg)),
        ]
        while parts:
            part, independent = parts.pop()
            if part in asked:
                continue
            if isinstance(part, ast.Call) and self._is_outside(part):
                if not independent and self._names(part) & answers:
                    continue
                found.add(part)
                independent = True
            key = _key(part)
            if key not in seen:
                seen.add(key)
                parts += [(value, False) for value in sources.get(key, [])]
            parts += [(c, independent) for c in ast.iter_child_nodes(part) if not isinstance(c, _NESTED)]
        return found

    def _is_question(self, call: ast.Call, name: str | None) -> bool:
        return name in _QUESTIONS or name not in _NOT_QUESTIONS and attr_name(call) in self.project.functions

    def _is_outside(self, call: ast.Call) -> bool:
        """Whether a call may fetch something, rather than only read or change what this code already has."""
        name = attr_name(call)
        if isinstance(call.func, ast.Attribute):
            holders = self.module.lookup(call.func.value)
            if holders and all(isinstance(value, (ast.Dict, ast.List, ast.Constant)) for value in holders):
                return False
        plain = isinstance(call.func, ast.Name) and hasattr(builtins, name) and self.module.binding(call.func) is None
        return not plain and name not in _RESHAPES | _CLOCK_CALLS

    def _names(self, expr: ast.AST) -> set[str]:
        """The names and attributes in an expression, such as `job` and `self.history`."""
        keys = {_key(n) for n in _walk(expr) if isinstance(n, (ast.Name, ast.Attribute, ast.Subscript))}
        return {key for key in keys if key not in (None, "self", "cls")}

    # -- waiting ----------------------------------------------------------------------------

    def _waits(self, call: ast.Call) -> bool:
        """Whether a call waits for a person, a message or a job, here or in a project function."""
        if call not in self._waiting:
            self._waiting[call] = (
                _waits_here(self.module, call) or self._waits_inside(call.func) or self._waits_in_thread(call)
            )
        return self._waiting[call]

    def _waits_in_thread(self, call: ast.Call) -> bool:
        """Such as `asyncio.to_thread(input, "> ")`."""
        given = call.args[int(attr_name(call) == "run_in_executor"):][:1] if attr_name(call) in _THREADS else []
        if not given or not isinstance(given[0], (ast.Name, ast.Attribute)):
            return False
        inner = ast.Call(given[0], [], [])
        return _waits_here(self.module, inner) or self._waits_inside(given[0])

    def _waits_inside(self, func: ast.expr) -> bool:
        method = self.module.method(func)
        found = (self.module, method) if method is not None else self.project.find_function(self.module, func)
        if found is None:
            return False
        module, function = found
        return any(isinstance(n, ast.Call) and _waits_here(module, n) for s in function.body for n in _walk(s))


def _drops_items(key: str, value: ast.AST) -> bool:
    """Whether `key = value` cuts items off one end, as in `key[1:]` or `key[:-1]`."""
    if not (isinstance(value, ast.Subscript) and _key(value.value) == key and isinstance(value.slice, ast.Slice)):
        return False
    lower, upper, step = value.slice.lower, value.slice.upper, value.slice.step
    if step is not None or (lower is None) == (upper is None):
        return False
    bound = lower if upper is None else upper
    if upper is not None:  # `key[:-1]` drops the last, but `key[:10]` drops nothing from a short list
        if not (isinstance(bound, ast.UnaryOp) and isinstance(bound.op, ast.USub)):
            return False
        bound = bound.operand
    return isinstance(bound, ast.Constant) and type(bound.value) is int and bound.value > 0


def _is_exit(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
        and attr_name(statement.value) in _EXITS
    )


def _waits_here(module: Module, call: ast.Call) -> bool:
    name = attr_name(call)
    if name in _WAITING or module.qualname(call.func) in _PROMPTS:
        return True
    if name in ("prompt", "prompt_async") and isinstance(call.func, ast.Attribute):
        made = [call.func.value, *module.lookup(call.func.value)]
        return any(
            isinstance(v, ast.Call) and attr_name(v) in _PROMPT_SESSIONS
            or v in module.annotations and _type_name(v) in _PROMPT_SESSIONS
            for v in made
        )
    if name != "get" or not isinstance(call.func, ast.Attribute):
        return False
    # A queue. `settings.get("x")` is something else, and `get(block=False)` does not wait.
    block = call.args[0] if call.args else keyword(call, "block")
    if any(k.arg not in ("block", "timeout") for k in call.keywords) or len(call.args) > 2:
        return False
    if block is not None and not (isinstance(block, ast.Constant) and block.value is True):
        return False
    base = call.func.value
    if isinstance(module.parents.get(call), ast.Await) or "queue" in (_key(base) or "").lower():
        return True
    return any(_makes_queue(value) for value in module.lookup(base))


def _type_name(value: ast.AST) -> str:
    """The last name of what a call makes or an annotation names, as in `asyncio.Queue[str]`."""
    named = value.func if isinstance(value, ast.Call) else value.value if isinstance(value, ast.Subscript) else value
    return (_key(named) or "").rpartition(".")[2]


def _makes_queue(value: ast.AST) -> bool:
    """Whether a value, or the annotation of a parameter, is a queue."""
    return _type_name(value).endswith("Queue")
