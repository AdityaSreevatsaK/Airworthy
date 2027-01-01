"""What the code says about the settings of `litellm.completion` and `litellm.acompletion`.

litellm's behaviour was read in the source of versions 1.60.0, 1.111.1 and 1.116.0; see docs/library-defaults.md.
Where they differ, the answer is "cannot tell", because the version an app runs is not known.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace
from enum import Enum
from weakref import WeakKeyDictionary

from .analysis import AICall, Module, Project, SDK_CLIENTS, State, is_none, keyword
from .values import MISSING, Option, Values, _change

# Where the arguments are when they are given by position, for completion and for acompletion.
_PLACES = {
    False: {"model": 0, "timeout": 2, "stream": 6, "max_completion_tokens": 9, "max_tokens": 10},
    True: {"model": 0, "timeout": 4, "stream": 8, "max_tokens": 11, "max_completion_tokens": 12},
}


def by_place(call: AICall, name: str) -> ast.expr | None:
    """An argument that is given by its position."""
    place = _PLACES[bool(call.target.is_async)].get(name, len(call.args))
    return call.args[place] if place < len(call.args) else None


def unpacks_arguments(call: AICall) -> bool:
    return any(isinstance(arg, ast.Starred) for arg in call.args)


def streams_by_place(call: AICall) -> bool:
    flag = by_place(call, "stream") if call.kind == "litellm" else None
    return flag is not None and not (isinstance(flag, ast.Constant) and not flag.value)


def limit_of(values: Values, call: AICall, names: tuple[str, ...], timeout: bool = False) -> Option:
    """An option that has several names. litellm skips a name that is given as None and looks at the next."""
    if unpacks_arguments(call):
        return Option(State.UNKNOWN)
    found = []
    for name in names:
        placed = by_place(call, name)
        if placed is not None:
            found.append(replace(values.state(call.module, placed, timeout), literal=False))
        else:
            found.append(values.option(call.module, call.node, (name,), timeout))
    for state in (State.SET, State.UNKNOWN):
        option = next((o for o in found if o.state is state), None)
        if option is not None:
            return option
    certain = all(option.certain for option in found)
    none = next((o for o in found if o.state is State.NONE), None)
    if none is None:
        return replace(MISSING, certain=certain)
    return replace(none, certain=certain, literal=all(o.literal for o in found if o.state is State.NONE))


# -- errors -----------------------------------------------------------------------


def catches_litellm(module: Module, dotted: str) -> bool:
    """Whether the base error of a library includes what litellm raises, if this file uses litellm.

    litellm's errors are based on those of `openai`. `litellm.APIError` is only one of them.
    """
    root = dotted.partition(".")[0]
    if root == "litellm":
        return False
    if root not in ("groq", "anthropic") or not any(o.partition(".")[0] == "litellm" for o in module.imports.values()):
        return True
    # A file that also makes the other library's client may mean that one's errors.
    names = (module.qualname(n) or "" for n in module.nodes if isinstance(n, (ast.Name, ast.Attribute)))
    return any((root, name.rpartition(".")[2]) in SDK_CLIENTS for name in names if name.startswith(root + "."))


# -- models -----------------------------------------------------------------------


class Provider(Enum):
    OPENAI = "OpenAI's own chat models"
    GROQ = "Groq"
    PLAIN = "a provider for which litellm sets no answer length limit"
    ANTHROPIC = "Anthropic, for which litellm always sets one"
    OTHER = "cannot tell, or one that was not checked"


_OPENAI_CHAT = re.compile(r"(gpt-(?!oss)|chatgpt-|o\d)(?!.*instruct)")


def providers_of(values: Values, call: AICall) -> set[Provider]:
    """Whose models a call may use."""
    module, node = call.module, call.node
    if _mentions(values, "litellm.model_alias_map"):
        return {Provider.OTHER}
    chosen = keyword(node, "custom_llm_provider")
    if chosen is not None or values.may_hold(module, node, ("custom_llm_provider",)):
        name = chosen.value if isinstance(chosen, ast.Constant) else None
        known = {"anthropic": Provider.ANTHROPIC, "openai": Provider.PLAIN, "azure": Provider.PLAIN, "groq": Provider.PLAIN}
        return {known.get(name, Provider.OTHER)}
    model = by_place(call, "model") or keyword(node, "model")
    if model is not None:
        written = values.written(module, model)
    else:
        slots = [found[0] for found in values.in_dictionaries(module, node, ("model",))]
        written = [w for s in slots for w in (values.written(*s) if isinstance(s, tuple) else [None])]
    return {_provider(found[1] if found is not None else None) for found in written} or {Provider.OTHER}


def _provider(model: ast.AST | None) -> Provider:
    name = model.value if isinstance(model, ast.Constant) else None
    if not isinstance(name, str):
        return Provider.OTHER
    prefix, slash, rest = name.partition("/")
    if prefix == "anthropic" or not slash and name.startswith("claude-") and "@" not in name:
        return Provider.ANTHROPIC
    if _OPENAI_CHAT.match(rest if prefix == "openai" and slash else name):
        return Provider.OPENAI
    if prefix == "groq" and slash:
        return Provider.GROQ
    return Provider.PLAIN if slash and prefix in ("openai", "azure") and "claude" not in rest else Provider.OTHER


# -- settings of the library itself ----------------------------------------------


@dataclass(frozen=True)
class Setting:
    """`litellm.name = value`, or something added to a list that litellm holds."""

    module: Module
    node: ast.AST
    name: str | None  # None: worked out as the code runs
    value: ast.AST | None
    around: ast.AST  # what the statement is directly in
    adds: bool = False


_SETTINGS: WeakKeyDictionary[Project, list[Setting]] = WeakKeyDictionary()
_ADDING = {"append", "extend", "insert", "add"}


def settings_of(values: Values) -> list[Setting]:
    """Everything the app sets on the `litellm` module."""
    project = values.project
    if project not in _SETTINGS:
        _SETTINGS[project] = [
            found for module in project.app_modules for node in module.nodes
            if (found := _setting(module, node)) is not None
        ]
    return _SETTINGS[project]


def _setting(module: Module, node: ast.AST) -> Setting | None:
    change = _change(module, node)
    if change is not None:
        if module.qualname(change.holder) != "litellm":
            return None
        adds = isinstance(module.parents[node], ast.AugAssign)
        return Setting(module, node, change.name, change.value, change.around, adds)
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    holder, _, name = (module.qualname(node.func.value) or "").rpartition(".")
    if holder != "litellm" or name != "logging_callback_manager" and node.func.attr not in _ADDING:
        return None
    value = node.args[-1] if node.args and node.func.attr in _ADDING else None
    if node.func.attr != "extend" and value is not None:
        value = ast.List(elts=[value], ctx=ast.Load())
    parent = module.parents[node]
    return Setting(module, node, name, value, module.parents[parent] if isinstance(parent, ast.Expr) else node, True)


def _sets(values: Values, *names: str) -> bool:
    return any(s.name in names or s.name is None for s in settings_of(values))


def _mentions(values: Values, dotted: str) -> bool:
    return any(
        isinstance(n, ast.Attribute) and m.qualname(n) == dotted for m in values.project.app_modules for n in m.nodes
    )


def may_set_server(values: Values) -> bool:
    return _sets(values, "api_base", "base_url")


def may_set_timeout(values: Values) -> bool:
    """Whether the app sets a time limit for all calls, in a way that only newer versions of litellm follow."""
    if _sets(values, "request_timeout"):
        return True
    return any(
        isinstance(n, ast.Constant) and n.value == "REQUEST_TIMEOUT" or isinstance(n, ast.keyword) and n.arg == "REQUEST_TIMEOUT"
        for module in values.project.app_modules for n in module.nodes
    )


# -- callbacks --------------------------------------------------------------------

_RECORDING = ("callbacks", "success_callback")  # these see calls that succeed
# Names that litellm accepts as callbacks, but that change or block a call instead of recording it.
_NOT_RECORDING = {
    "dynamic_rate_limiter", "dynamic_rate_limiter_v3", "anthropic_cache_control_hook", "vector_store_pre_call_hook",
    "compression_interception", "prefix_block_hashes", "dotprompt", "bitbucket", "gitlab", "humanloop", "litellm_agent",
    "presidio", "lakera_prompt_injection", "detect_prompt_injection", "hide_secrets", "llmguard_moderations",
}


def callbacks_of(values: Values, call: AICall) -> State:
    """Whether litellm hands a call's result to a callback. SET only where nothing can prevent it."""
    given = keyword(call.node, "success_callback")
    if given is not None and _records(values, call.module, given):
        return State.SET
    names = (*_RECORDING, "failure_callback", "logger_fn")
    unclear = unpacks_arguments(call) or any(
        (value := keyword(call.node, name)) is not None and not _is_empty(value) for name in names
    ) or values.may_hold(call.module, call.node, names)
    settings = [s for s in settings_of(values) if s.name is None or "callback" in s.name]
    plain = [
        s for s in settings if s.name in _RECORDING and s.value is not None
        and _records(values, s.module, s.value) and _runs_first(values.project, s, call)
    ]
    for setting in plain:
        others = [s for s in settings if s not in plain and not s.adds and s.name in (setting.name, None)]
        if all(_before(other, setting) for other in others):
            return State.SET
    unclear = unclear or any(s.value is None or not _is_empty(s.value) for s in settings)
    return State.UNKNOWN if unclear else State.MISSING


def _is_empty(value: ast.AST) -> bool:
    return is_none(value) or isinstance(value, (ast.List, ast.Tuple)) and not value.elts


def _records(values: Values, module: Module, value: ast.AST) -> bool:
    """Whether a list of callbacks, written out in place, is sure to hold one that records calls."""
    for item in value.elts if isinstance(value, (ast.List, ast.Tuple)) else ():
        if isinstance(item, ast.Constant):
            if isinstance(item.value, str) and item.value and item.value not in _NOT_RECORDING:
                return True
        elif isinstance(item, (ast.Name, ast.Attribute, ast.Call, ast.Lambda)):
            binding = module.binding(item)
            if binding is None:
                return True  # such as an imported object, a function or one that is made in place
            written = values.written(module, item)
            if None not in written and not any(isinstance(v, ast.Constant) for v in (*binding.values, *(w[1] for w in written))):
                return True
    return False


def _before(setting: Setting, other: Setting) -> bool:
    return setting.module is other.module and setting.around is other.around and setting.node.lineno < other.node.lineno


def _runs_first(project: Project, setting: Setting, call: AICall) -> bool:
    """Whether a setting is sure to be made before a call, with no condition on it."""
    module = setting.module
    if module is call.module:
        in_reach = setting.around in (module.tree, module.function(call.node))
        return in_reach and setting.node.lineno < call.node.lineno
    if setting.around is not module.tree:
        return False
    pending, seen = [(call.module, call.node.lineno)], {call.module}
    while pending:
        near, before = pending.pop()
        for statement in near.tree.body:
            if statement.lineno < before:
                new = _imported_files(project, near, statement) - seen
                seen |= new
                pending += [(file, len(file.source.lines) + 1) for file in new]
    return module in seen


def _imported_files(project: Project, module: Module, statement: ast.stmt) -> set[Module]:
    """The project's files that an import statement runs."""
    if isinstance(statement, ast.Import):
        names = [alias.name for alias in statement.names]
    elif isinstance(statement, ast.ImportFrom):
        names = [module.imports.get(alias.asname or alias.name, "") for alias in statement.names]
        names += [name.rpartition(".")[0] for name in names]
    else:
        return set()
    return {file for name in names if name and (file := project.find_module(name, module)) is not None}
