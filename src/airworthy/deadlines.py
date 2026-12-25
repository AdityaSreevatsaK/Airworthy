"""Finds time limits set around an AI call instead of on the client, such as asyncio.wait_for.

These only work on code that gives way while it waits. A sync call inside asyncio.timeout blocks
the event loop, so the limit never gets a chance to stop it.
"""

from __future__ import annotations

import ast

from .analysis import AICall, FUNCTIONS, Module
from .later import How, Step, When, follow, sets_limit, start, when_called
from .values import Values

_BLOCKS = {
    "asyncio.timeout", "asyncio.timeout_at", "async_timeout.timeout", "async_timeout.timeout_at",
    "anyio.fail_after", "anyio.move_on_after",
}
_MAX_CALLERS_UP = 6


class Deadlines:
    """The answers are True, False, or None if only callers that may be calling something else set a limit."""

    def __init__(self, values: Values):
        self.values = values
        self._callers: dict[tuple[ast.AST, int], bool | None] = {}

    def covers(self, call: AICall) -> bool | None:
        node, when = start(call)
        module = call.module
        if call.streaming:
            if when is not When.READ and (call.target.is_async is False or not self._around(module, node, 0)):
                return False
            return self._all(module, call.node, When.READ, 0)
        if when is When.PERHAPS_AWAITED:
            return self._all(module, node, When.AWAITED, 0) or self._around(module, node, 0)
        return False if when is When.NOW else self._all(module, node, when, 0)

    def _all(self, module: Module, node: ast.AST, when: When, depth: int) -> bool | None:
        """Whether there is a limit at every place where work is awaited or read."""

        def judge(step: Step) -> set:
            found: set = {
                place.limited
                or place.how not in (How.UNCLEAR, How.HANDED_ON) and self._around(place.module, place.node, depth)
                for place in step.places
            }
            return found | {False} if step.unknown else found

        return _together(follow(self.values, module, node, when, judge, ("limited", depth)))

    def _around(self, module: Module, node: ast.AST, depth: int) -> bool | None:
        """Whether a block with a time limit, here or around every call of this function, covers some code."""
        child = node
        for parent in module.ancestors(node):
            if isinstance(parent, (ast.With, ast.AsyncWith)) and child in parent.body:
                if any(self._limits(module, item.context_expr) for item in parent.items):
                    return True
            elif isinstance(parent, ast.Lambda):
                return False
            elif isinstance(parent, FUNCTIONS):
                return self._by_callers(module, parent, depth)
            child = parent
        return False

    def _by_callers(self, module: Module, function: ast.AST, depth: int) -> bool | None:
        """Whether every caller sets a limit. Kept for each depth, as for error handling."""
        key = function, depth
        if key not in self._callers:
            calls = self.values.calls_of(function) if isinstance(function, ast.AsyncFunctionDef) else None
            result: bool | None = False
            if calls is not None and depth < _MAX_CALLERS_UP:
                when = when_called(module, function)
                known, possible = (
                    _together({self._all(m, c, when, depth + 1) for m, c in found})
                    for found in (calls.known, calls.possible)
                )
                if calls.known:
                    result = known if known is not True or possible or not calls.possible else None
                else:
                    result = None if possible is not False else False
            self._callers[key] = result
        return self._callers[key]

    def _limits(self, module: Module, block: ast.AST) -> bool:
        return (
            isinstance(block, ast.Call) and module.qualname(block.func) in _BLOCKS
            and sets_limit(self.values, module, block, position=0)
        )


def _together(answers: set) -> bool | None:
    """One answer for several places, all of which need a limit. None at all counts as no limit."""
    if not answers or False in answers:
        return False
    return None if None in answers else True
