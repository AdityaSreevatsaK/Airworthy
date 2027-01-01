"""Rules about individual AI calls: timeouts, failures, token limits, logging, step limits.

Library behaviour quoted in the messages was checked in the installed packages;
see docs/library-defaults.md for versions and method.
"""

from __future__ import annotations

import ast
import builtins
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum
from weakref import WeakKeyDictionary

from .analysis import (
    AICall, Also, Binding, CHAT_ANTHROPIC_SETTING, FUNCTIONS, RUN_METHODS, SDK_TOKEN_OPTIONS, SERVER_OPTIONS, Module,
    Project, State, Target, _OTHER_PROVIDER, _init_model_library, attr_name, dict_value, is_none, keyword, literal_text,
    method_of, not_supported, setting,
)
from .deadlines import Deadlines
from .dictionaries import ABSENT, UNSEEN
from .findings import Edit, Finding, Unchecked
from .futures import Futures, Wait
from .graphs import Graphs
from .litellm_calls import callbacks_of, catches_litellm, streams_by_place
from .later import ASYNC_METHODS, How, Place, Step, When, follow, in_thread, start, when_called
from .loops import Ends, Loop, is_endless, loop_ends, loop_test
from .node_errors import NodeErrors
from .tracing import Recorded, Tracing, names_instrumentor
from .values import MISSING, Calls, Change, Option, Values

TIMEOUT = ("timeout", "request_timeout")
CHAT_ANTHROPIC_TIMEOUT = (*TIMEOUT, CHAT_ANTHROPIC_SETTING)
CHAT_TOKENS = ("max_tokens", "max_completion_tokens")

TIMEOUT_SECONDS = {"groq": 30.0}
DEFAULT_TIMEOUT_SECONDS = 60.0
TOKENS_STANDARD, TOKENS_UNKNOWN, TOKENS_REASONING = 2048, 4096, 8192
_REASONING = re.compile(r"(^|[/:])(o\d|gpt-5|gpt-oss|deepseek-r|qwen3|qwq)", re.IGNORECASE)
_PLAIN_CHAT = re.compile(r"(^|[/:])(gpt-3|gpt-4|llama|gemma|mixtral|mistral)", re.IGNORECASE)


_NAMED_MODEL = "the agent is given a model name; pass a chat model object with its limits set instead"


@dataclass(frozen=True)
class FixOptions:
    timeout: float | None = None
    max_tokens: int | None = None


def span(module: Module, node: ast.expr) -> tuple[tuple[int, int], tuple[int, int]]:
    """Convert ast byte offsets into character positions."""

    def position(line: int, offset: int) -> tuple[int, int]:
        text = module.source.lines[line - 1]
        return line, len(text.encode("utf-8")[:offset].decode("utf-8", errors="ignore"))

    assert node.end_lineno is not None and node.end_col_offset is not None
    return position(node.lineno, node.col_offset), position(node.end_lineno, node.end_col_offset)


def check_calls(project: Project, options: FixOptions) -> tuple[list[Finding], list[Unchecked]]:
    values = Values(project)
    for call in project.calls:
        call.stream_in_options = _streams_by_options(values, call) or streams_by_place(call)
    timeouts, unknown_timeouts = check_timeouts(project, options, values)
    tokens, unknown_tokens = check_tokens(project, options, values)
    findings = [
        *timeouts, *check_failures(project, values), *tokens, *check_logging(project, values),
        *check_step_limits(project, values),
    ]
    return findings, unknown_timeouts + unknown_tokens


def _streams_by_options(values: Values, call: AICall) -> bool:
    """Whether a ** dictionary of a call may ask for a stream."""
    slots = [found[0] for found in values.in_dictionaries(call.module, call.node, ("stream",))]
    return any(
        not (isinstance(slot[1], ast.Constant) and not slot[1].value) for slot in slots if slot not in (ABSENT, UNSEEN)
    )


# Why a setting could not be checked.
_VIA_KWARGS = "options are passed in as ** arguments, which could not be followed"
_IN_OPTIONS = "a ** dictionary passed here may already set it, and setting it twice is an error"
_VIA_HTTP_CLIENT = "a custom http_client may set its own limit"
_VIA_CLIENT = "an SDK client is passed to this model, and that client's own timeout applies instead"
_VIA_EXTRAS = "options are passed in a dictionary that could not be followed"
_CREATED_ELSEWHERE = "the client could not be traced to where it is created"
_AGENT_MODEL = "the agent's model could not be traced to where it is created"
_MODULE_TIMEOUT = "openai.timeout is set in code that may not run before this call"
_STREAMED = "the answer is streamed, so the call is left for you to change"
_SET_ELSEWHERE = "the value comes from a variable, a Timeout object or a later change, so change it where it is set"
_SET_LATER = "client.timeout is set in code that may not run before this call"
_MODEL_LATER = "default_request_timeout is set in code that may not run before the model is first used"
_LIMIT_LATER = "max_tokens is set in code that may not run before the model is used"
_SET_BY_NAME = "setattr is given a name worked out as the code runs, so it may change the timeout"
_LIMIT_BY_NAME = "setattr is given a name worked out as the code runs, so it may change max_tokens"
_PASSED_IN = "a client or model passed in may be used instead of the one created in the code"
_ANOTHER = "something other than what was found here may be used in its place, and the change may not suit it"
_MAYBE_LIMITED = "a time limit is set around a call that may be to this code, or to something else with the same name"
_SERVICE_DEFAULT = "the older completions API applies a default that the library does not state"


def _names_other_provider(values: Values, module: Module, model: ast.expr) -> bool:
    """Whether a variable holds the name of a model that is not known to be from OpenAI, Groq or Anthropic."""
    names = values.written(module, model)
    return bool(names) and all(
        found is not None and isinstance(found[1], ast.Constant) and isinstance(found[1].value, str)
        and _init_model_library(ast.Call(func=model, args=[found[1]], keywords=[])) is None
        for found in names
    )


def _hidden_agent_models(project: Project, rule_id: int, values: Values) -> list[Unchecked]:
    """Agents given a model, by variable, whose settings are out of sight.

    Project lists the ones given another provider's model by name in the call itself.
    """
    hidden = []
    for agent in project.agents:
        assert agent.origin is not None and agent.module is not None
        model = agent.origin.args[0] if agent.origin.args else keyword(agent.origin, "model")
        if agent.api != "agent" or model is None or isinstance(model, ast.Constant):
            continue
        target = project.resolve(agent.module, model)
        untraced = target is None or target.origin is None
        other = not_supported(project.unsupported_models(agent.module, model))
        if untraced and not other and values.passed.models(agent, model):
            continue  # judged where those are created
        if untraced or other or Also.PASSED_IN in target.also:
            reason = other or (_AGENT_MODEL if untraced else _PASSED_IN)
            if reason == _AGENT_MODEL and _names_other_provider(values, agent.module, model):
                reason = _OTHER_PROVIDER
            hidden.append(Unchecked(rule_id, agent.module.rel, agent.origin.lineno, reason))
    return hidden


def _why_untraced(target: Target) -> str:
    """Why the settings of a client or model are out of sight, when no supported one was found."""
    return not_supported(target.other_models) or _CREATED_ELSEWHERE


def _effective(
    values: Values, module: Module, layers: list[ast.Call], names: tuple[str, ...], timeout: bool = False,
) -> tuple[Option, ast.Call | None]:
    """The first layer, most specific first, that says anything about an option.

    A layer that sets it only some of the time leaves the later ones to count, with less certainty.
    """
    sometimes = False
    for layer in layers:
        option = values.option(module, layer, names, timeout)
        if option.state is not State.MISSING:
            if sometimes and option.state is State.NONE:
                option = replace(option, certain=False)
            return option, layer
        sometimes = sometimes or not option.certain
    return replace(MISSING, certain=not sometimes), None


def _would_clash(values: Values, module: Module, node: ast.expr, names: tuple[str, ...]) -> bool:
    """Whether adding one of these keywords to a call could repeat a key of its ** arguments."""
    if not isinstance(node, ast.Call) or any(keyword(node, name) is not None for name in names):
        return False  # a keyword that is already there is replaced
    return values.may_hold(module, node, names)


def _calls_by_origin(calls: list[AICall]) -> dict[ast.Call, list[AICall]]:
    users: dict[ast.Call, list[AICall]] = defaultdict(list)
    for call in calls:
        if call.target.origin is not None:
            users[call.target.origin].append(call)
    return users


# -- 1. timeouts ----------------------------------------------------------------


# The clients each SDK takes and, if one sets no timeout, replaces with its own default. Anthropic refuses
# those of `httpx`, and Groq those of `httpx2` (anthropic 2.25.0, groq 1.7.0, openai 3.76.1).
_HTTPX_CLIENTS = {
    library: {f"{package}.{kind}" for package in packages for kind in ("Client", "AsyncClient")}
    for library, packages in (("openai", ("httpx", "httpx2")), ("groq", ("httpx",)), ("anthropic", ("httpx2",)))
}


def _leaves_sdk_timeout(module: Module, client: ast.expr, library: str) -> bool:
    """Whether an http_client is certainly an httpx client that was given no timeout."""
    made = [client]
    if isinstance(client, (ast.Name, ast.Attribute)):
        if module.partly_hidden(client):
            return False
        made = [v for v in module.lookup(client) if v not in module.annotations]
        written = ast.unparse(client) + ".timeout"
        if any(
            isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and ast.unparse(n) == written
            for n in module.nodes
        ):
            return False
    return bool(made) and all(
        isinstance(v, ast.Call) and module.qualname(v.func) in _HTTPX_CLIENTS.get(library, ()) and not v.args
        and all(k.arg not in (None, "timeout") for k in v.keywords)
        for v in made
    )


def _timeout_text(target: Target, none: Option | None, retries: int | None) -> tuple[str, str]:
    """Severity and explanation. See docs/library-defaults.md."""
    if none is not None:
        effect = "switches the time limit off, so the app sets no limit on how long a call may take."
        if none.literal:
            return "high", f"timeout=None {effect}"
        if none.certain:
            return "high", f"The timeout used here is None, which {effect}"
        return "high", f"The timeout used here can be None, which {effect}"
    if target.api == "langchain":
        return "high", (
            "No timeout is set. LangChain passes the unset value on as None, which switches off "
            "the provider library's own limit, so the app sets no limit on how long a call may take."
        )
    if target.library == "groq":
        return "low", (
            "No explicit timeout. The Groq library's default applies: "
            + _longest_wait("60 seconds", 1, retries)
        )
    name = "Anthropic" if target.library == "anthropic" else "OpenAI"
    return "medium", (
        f"No explicit timeout. The {name} library's default applies: " + _longest_wait("10 minutes", 10, retries)
    )


def _longest_wait(attempt: str, minutes: int, retries: int | None) -> str:
    if retries is None:
        return f"{attempt} per attempt, and any retries add to that."
    total = minutes * (retries + 1)
    about = f"so a user could wait about {total} minute{'s' * (total != 1)}."
    if retries == 0:
        return f"{attempt}, with no retries, {about}"
    return f"{attempt} per attempt with {retries} retr{'y' if retries == 1 else 'ies'}, {about}"


DEFAULT_RETRIES = 2  # all three SDKs, see docs/library-defaults.md


def _retries(values: Values, target: Target, calls: tuple[AICall, ...]) -> int | None:
    """The most retries that apply to a client's calls. None if the code does not show a number."""
    assert target.module is not None
    places = [(c.module, c.settings, c) for c in calls] or [(target.module, [target.origin], None)]
    most = 0
    for module, layers, call in places:
        if values.changed(target, "max_retries"):
            return None
        written: list[tuple[Module, ast.expr]] = []
        for layer in layers:
            direct = keyword(layer, "max_retries")
            if direct is not None:
                written.append((values.home(module, layer), direct))
                break
            slots = [found[0] for found in values.in_dictionaries(module, layer, ("max_retries",))]
            if UNSEEN in slots:
                return None
            written += [slot for slot in slots if slot is not ABSENT]
            if ABSENT not in slots:
                break
        else:  # some way through sets none on any layer
            value = None
            if target.origin is None and call is not None:
                option, value, home = values.module_option(call, "max_retries")
                if option.state is State.UNKNOWN:
                    return None
            if value is None:
                most = max(most, DEFAULT_RETRIES)
            else:
                written.append((home, value))
        for home, value in written:
            for found in values.written(home, value):
                number = found[1].value if found is not None and isinstance(found[1], ast.Constant) else None
                if type(number) is not int:
                    return None
                most = max(most, number)
    return most


def _why_unsure(target: Target) -> str:
    """Why an option should not just be added where a client or model is made."""
    if not target.certain:
        return "the AI provider could not be determined"
    return _ANOTHER if Also.ANOTHER in target.also else ""


def _is_chat_anthropic(target: Target) -> bool:
    return target.api == "langchain" and target.library == "anthropic"


def _timeout_names(target: Target) -> tuple[str, ...]:
    return CHAT_ANTHROPIC_TIMEOUT if _is_chat_anthropic(target) else TIMEOUT


def _timeout_setting(target: Target) -> str:
    """The attribute that changes the timeout after a client or model is made, or "" if none does."""
    if _is_chat_anthropic(target):
        return CHAT_ANTHROPIC_SETTING
    return "timeout" if target.api == "sdk" else ""


def _constructor_timeout(values: Values, target: Target) -> tuple[Option, str]:
    """The timeout given to a client, and why it is unknown if it is."""
    assert target.origin is not None and target.module is not None
    option = values.option(target.module, target.origin, _timeout_names(target), timeout=True)

    def in_options(*names: str) -> bool:  # a client that only a ** dictionary may give
        return option.state is State.MISSING and values.may_hold(target.module, target.origin, names)

    if _is_chat_anthropic(target):
        clients = ("client", "async_client")
        if any(setting(target.origin, (name,)) is State.SET for name in clients) or in_options(*clients):
            return Option(State.UNKNOWN), _VIA_CLIENT
        if option.state is State.MISSING and setting(target.origin, ("http_async_client",)) is State.SET:
            return Option(State.UNKNOWN), _VIA_HTTP_CLIENT
        if in_options("http_async_client"):
            return Option(State.UNKNOWN), _VIA_HTTP_CLIENT
    # A custom http_client can carry its own timeout, but only the SDKs and ChatAnthropic honour it.
    honoured = target.api == "sdk" or _is_chat_anthropic(target)
    custom = keyword(target.origin, "http_client") if honoured else None
    if honoured and custom is None and in_options("http_client"):
        return Option(State.UNKNOWN), _VIA_HTTP_CLIENT
    if option.state in (State.SET, State.NONE) or custom is None:
        return option, _VIA_KWARGS
    if target.api == "sdk" and _leaves_sdk_timeout(target.module, custom, target.library):
        return option, _VIA_KWARGS
    for value in [custom, *target.module.lookup(custom)]:
        if isinstance(value, ast.Call):
            carried = values.option(target.module, value, TIMEOUT, timeout=True)
            if carried.state in (State.SET, State.NONE):
                return replace(carried, literal=False), ""
    return Option(State.UNKNOWN), _VIA_HTTP_CLIENT


def _calls_through(project: Project, users: dict[ast.Call, list[AICall]]) -> dict[ast.Call, list[AICall]]:
    """Calls of agents, listed under the model that each agent is built from."""
    through: dict[ast.Call, list[AICall]] = defaultdict(list)
    for agent in project.agents:
        assert agent.origin is not None and agent.module is not None
        model = agent.origin.args[0] if agent.origin.args else keyword(agent.origin, "model")
        target = project.resolve(agent.module, model) if agent.api == "agent" and model is not None else None
        if target is not None and target.origin is not None:
            through[target.origin] += users[agent.origin]
    return through


def _models_passed_to_agents(project: Project, values: Values) -> Iterator[tuple[Target, ast.Call, bool]]:
    """Agents given a model through a parameter, each with where the model is made and whether it is surely that one."""
    for agent in project.agents:
        assert agent.origin is not None
        model = agent.origin.args[0] if agent.origin.args else keyword(agent.origin, "model")
        if agent.api != "agent" or model is None:
            continue
        target = project.resolve(agent.module, model)
        if target is None or target.origin is None:
            sources = values.passed.models(agent, model)
            for source in sources:
                assert source.target.origin is not None
                yield agent, source.target.origin, source.sure and len(sources) == 1


def _changed_timeout(
    values: Values, target: Target, call: AICall | None, users: list[AICall],
) -> tuple[Option, ast.expr | None, str]:
    """What later changes say about a timeout, the change that says so, and why it may be unknown."""
    made, why = _constructor_timeout(values, target) if target.origin is not None else (MISSING, "")
    name = _timeout_setting(target)
    if _is_chat_anthropic(target):
        if target.origin is None or why == _VIA_CLIENT:
            return MISSING, None, ""
        if made.state in (State.MISSING, State.NONE):  # both mean that there is no limit
            made = Option(State.NONE if made.certain else State.UNKNOWN)
    elif not name:
        return MISSING, None, ""
    later, assigned, _ = values.later_option(target, name, call, made, users)
    if later.state is State.NONE and any(s is not State.NONE for *_, s in values.passed.changes(target, name)):
        later = replace(later, certain=False)  # a function that is given the client may set a limit after all
    if values.set_by_unknown_name(target, name, call):
        reason = _SET_BY_NAME
    else:
        reason = _SET_LATER if name == "timeout" else _MODEL_LATER
    return replace(later, literal=False), assigned, reason


def _may_be_replaced(values: Values, target: Target, copied_by: ast.expr) -> bool:
    """Whether the timeout of a copy made by with_options(timeout=None) may be given a limit later."""
    name = _timeout_setting(target)
    later = {state for *_, state in values.passed.changes(target, name, copied_by)}
    later |= {values.changed_to(module, change).state for module, change in values.changed(target, name, copied_by)}
    return bool(later - {State.NONE})


def _taken_away(values: Values, target: Target) -> tuple[Option, ast.expr | None, str]:
    """What later changes say about the timeout of a client that no visible call uses, as in _changed_timeout."""
    name = _timeout_setting(target)
    if not name or _is_chat_anthropic(target) and _constructor_timeout(values, target)[1] == _VIA_CLIENT:
        return MISSING, None, ""
    later, assigned, _ = values.later_option(target, name, made=Option(State.NONE))
    if values.set_by_unknown_name(target, name):
        reason = _SET_BY_NAME
    else:
        reason = _SET_LATER if name == "timeout" else _MODEL_LATER
    return replace(later, literal=False), assigned, reason


def check_timeouts(project: Project, options: FixOptions, values: Values) -> tuple[list[Finding], list[Unchecked]]:
    findings: list[Finding] = []
    unchecked = _hidden_agent_models(project, 1, values)
    ai_calls = [call for call in values.passed.calls if call.kind != "litellm"]  # see litellm_rules.py
    users = _calls_by_origin(ai_calls)
    deadlines = Deadlines(values)
    limited = {call: deadlines.covers(call) for call in ai_calls}
    futures = Futures(values)
    waits = {call: futures.wait(call) for call in ai_calls if limited[call] is False}
    covered = {call for call in ai_calls if limited[call] or waits.get(call) is Wait.LIMITED}
    perhaps = {call for call, wait in waits.items() if wait is Wait.PERHAPS}  # so a missing limit is "possible"

    def add(module: Module, node: ast.expr, target: Target, none: Option | None, possible: bool,
            why_manual="", calls: tuple[AICall, ...] = ()) -> None:
        severity, message = _timeout_text(target, none, _retries(values, target, calls) if none is None else None)
        seconds = format(options.timeout or TIMEOUT_SECONDS.get(target.library, DEFAULT_TIMEOUT_SECONDS), "g")
        if none is not None and not none.literal:
            why_manual = why_manual or _SET_ELSEWHERE
        if not why_manual and _would_clash(values, module, node, _timeout_names(target)):
            why_manual = _IN_OPTIONS
        edit = None
        if not why_manual:
            edit = Edit("timeout", *span(module, node), "timeout", seconds, _timeout_names(target))
        findings.append(Finding(
            1, severity, module.rel, node.lineno, message,
            f"Set an explicit limit, for example timeout={seconds}.",
            possible or none is not None and not none.certain, edit, why_manual,
        ))

    def may_lose(call: AICall, target: Target, changes: list[tuple[Module, Change, State]], reason: str) -> None:
        """List changes that may take a limit away. Whether that is before or after the call is not followed."""
        for module, change, state in changes:
            if state is State.NONE and change.node not in judged:
                judged.add(change.node)
                add(module, change.node, target, Option(State.NONE, certain=False, literal=False), True)
            elif state is State.UNKNOWN:
                unchecked.append(Unchecked(
                    1, call.module.rel, call.node.lineno, _SET_BY_NAME if change.name is None else reason,
                ))

    through = _calls_through(project, users)
    doubted = {(call.target.origin, call) for call in values.passed.unsure}
    run_elsewhere: set[ast.Call] = set()  # models in an agent that is not seen to run
    for agent, made, sure in _models_passed_to_agents(project, values):
        runs = users[agent.origin]
        through[made] += runs
        if not runs:
            run_elsewhere.add(made)
        if not sure:
            doubted |= {(made, run) for run in runs}

    def changed_later(target: Target, call: AICall | None = None) -> tuple[Option, ast.expr | None, str]:
        origin = target.origin
        everyone = [*users.get(origin, ()), *through.get(origin, ())] if origin is not None else []
        return _changed_timeout(values, target, call, everyone)

    given: dict[AICall, tuple[Option, ast.expr | None]] = {}
    by_client: set[AICall] = set()  # those with no limit of their own
    reasons: dict[AICall, str] = {}
    for call in ai_calls:
        layers = [c for c in call.settings if c is not call.target.origin]
        given[call] = (
            (Option(State.SET), None) if call in covered
            else _effective(values, call.module, layers, TIMEOUT, timeout=True)
        )
        reasons[call] = _VIA_KWARGS
        if limited[call] is None and given[call][0].state is not State.SET:
            given[call], reasons[call] = (Option(State.UNKNOWN), None), _MAYBE_LIMITED
        if given[call][0].state is State.MISSING:
            by_client.add(call)
            later, assigned, reason = changed_later(call.target, call)
            if later.state is not State.MISSING:
                given[call], reasons[call] = (later, assigned), reason
        if call in perhaps:
            given[call] = replace(given[call][0], certain=False), given[call][1]

    exposed: list[tuple[Target, AICall]] = []  # calls that have a limit only as long as their client keeps it
    judged: set[ast.expr] = set()  # one with_options(timeout=None) can apply to many calls
    for target in project.constructors:
        assert target.origin is not None and target.module is not None
        option, reason = _constructor_timeout(values, target)
        direct = users[target.origin]
        in_agents: dict[AICall, State] = {}
        why = {c: reasons[c] for c in direct}
        for call in through.get(target.origin, ()):
            # Only a limit around an agent's run, or a change to the model, says anything about the model inside it.
            in_agents[call] = State.SET
            if call not in covered:
                later, assigned, why[call] = changed_later(target, call)
                in_agents[call] = later.state
                if later.state is State.NONE and assigned is not None and assigned not in judged:
                    judged.add(assigned)
                    home = values.home(target.module, assigned)
                    add(home, assigned, target, later, (target.origin, call) in doubted or call in perhaps)
        calls = {c: given[c][0].state for c in direct}
        calls |= in_agents
        limits_all = bool(calls) and State.MISSING not in calls.values() and target.origin not in run_elsewhere
        if option.state is State.SET or limits_all:
            exposed += [(c.target, c) for c in direct if c in by_client and calls[c] in (State.SET, State.MISSING)]
            exposed += [
                (target, c) for c, state in in_agents.items()
                if c not in covered and state in (State.SET, State.MISSING)
            ]
        if option.state is State.SET and not calls:  # used somewhere out of sight, if at all
            later, assigned, reason = _taken_away(values, target)
            if later.state is State.NONE and assigned is not None and assigned not in judged:
                judged.add(assigned)
                add(values.home(target.module, assigned), assigned, target, later, True)
            elif later.state is State.UNKNOWN:
                unchecked.append(Unchecked(1, target.module.rel, target.origin.lineno, reason))
        if option.state is State.SET:
            # The limit it is made with does not count where setattr or a later change may have replaced it.
            unchecked += [
                Unchecked(1, c.module.rel, c.node.lineno, why[c]) for c in direct
                if why[c] == _SET_BY_NAME
                or why[c] in (_SET_LATER, _MODEL_LATER) and given[c][0].state is State.UNKNOWN
            ]
            unchecked += [
                Unchecked(1, c.module.rel, c.node.lineno, why[c])
                for c, state in in_agents.items() if state is State.UNKNOWN
            ]
            continue
        hidden = [c for c, s in calls.items() if s is State.UNKNOWN]
        if limits_all and not hidden:
            continue
        if option.state is State.UNKNOWN:
            unchecked.append(Unchecked(1, target.module.rel, target.origin.lineno, reason))
            continue
        if limits_all:
            unchecked += [Unchecked(1, c.module.rel, c.node.lineno, why[c]) for c in hidden]
            continue
        manual = _why_unsure(target)
        if State.MISSING not in calls.values():  # used somewhere out of sight
            later, _, reason = changed_later(target)
            if later.state is State.UNKNOWN:
                unchecked.append(Unchecked(1, target.module.rel, target.origin.lineno, reason))
            if later.state in (State.SET, State.UNKNOWN):
                unchecked += [Unchecked(1, c.module.rel, c.node.lineno, why[c]) for c in hidden]
                continue
            if later.state is State.NONE:
                manual = manual or _SET_ELSEWHERE  # a limit added here would be replaced
        by_parameter = any(values.passed.changes(t, _timeout_setting(t)) for t in (target, *(c.target for c in direct)))
        if by_parameter:  # it may be given a limit there, or lose the one added here
            manual = manual or _SET_ELSEWHERE
        # With no call that is known to use it, each call may set its own limit.
        missing = [c for c, s in calls.items() if s is State.MISSING]
        sometimes = not option.certain or bool(calls) and not any(
            given[c][0].certain and (target.origin, c) not in doubted for c in missing
        )
        add(target.module, target.origin, target, option if option.state is State.NONE else None,
            not target.certain or not calls or sometimes or by_parameter, manual,
            tuple(c for c in direct if calls[c] is State.MISSING))

    for agent in project.agents:
        if agent.api == "agent" and agent.library != "unknown":  # built from a model name
            assert agent.origin is not None and agent.module is not None
            runs = users[agent.origin]
            if not (runs and covered.issuperset(runs)):
                possible = bool(runs) and (covered | perhaps).issuperset(runs)
                add(agent.module, agent.origin, replace(agent, api="langchain"), None, possible, _NAMED_MODEL)

    for call in ai_calls:
        if call.target.api not in ("sdk", "langchain"):
            continue
        option, layer = given[call]
        if option.state is State.MISSING and call.target.origin is not None and Also.PASSED_IN in call.target.also:
            unchecked.append(Unchecked(1, call.module.rel, call.node.lineno, _PASSED_IN))
        manual = _STREAMED if call.streaming else ""
        if option.state is State.NONE and layer is not None:
            if layer not in judged:
                home = values.home(call.module, layer)
                manual = manual if layer is call.node else ""
                replaced = _may_be_replaced(values, call.target, layer)
                add(home, layer, call.target, option, replaced, manual or (_SET_ELSEWHERE if replaced else ""))
            judged.add(layer)
        elif option.state is State.SET or call.target.origin is not None:
            continue  # visible here, or already judged at the constructor
        elif option.state is State.MISSING and call.target.certain:  # the module-level `openai` client
            sometimes = not option.certain
            option, _, _ = values.module_option(call, "timeout")
            changes = values.passed.module_changes("timeout")
            if option.state is State.UNKNOWN:
                unchecked.append(Unchecked(1, call.module.rel, call.node.lineno, _MODULE_TIMEOUT))
            elif option.state is State.SET:
                may_lose(call, call.target, changes, _MODULE_TIMEOUT)
            else:
                if any(state is not State.NONE for *_, state in changes):
                    sometimes, manual = True, manual or _SET_ELSEWHERE
                none = replace(option, literal=False) if option.state is State.NONE else None
                doubted = Also.ANOTHER in call.target.also
                manual = manual or (_ANOTHER if doubted else "")
                target = replace(call.target, module=call.module)
                add(call.module, call.node, target, none, doubted or sometimes, manual, (call,))
        else:
            reason = reasons[call] if call.target.certain or limited[call] is None else _why_untraced(call.target)
            unchecked.append(Unchecked(1, call.module.rel, call.node.lineno, reason))

    for target, call in exposed:
        reason = _MODEL_LATER if _is_chat_anthropic(target) else _SET_LATER
        may_lose(call, target, values.passed.changes(target, _timeout_setting(target)), reason)
    return findings, unchecked


# -- 2. failures ----------------------------------------------------------------

_TRIES = (ast.Try, getattr(ast, "TryStar", ast.Try))
_CATCH_ALL = {"Exception", "BaseException"}
_BROAD_SDK = {"APIError", "OpenAIError", "GroqError", "AnthropicError"}
_SDK_ROOTS = {"openai", "groq", "anthropic", "litellm", "httpx", "httpx2", "langchain_core", "tenacity"}


class Handling:
    # LOGGED: recorded, then raised again for the caller to deal with.
    YES, LOGGED, PARTLY, SWALLOWED, UNKNOWN, NO = range(6)


class Raises(Enum):
    ALWAYS = "the same error is raised again"
    SOMETIMES = "the same error is raised again on some paths"
    NEVER = "the error stops here, or is replaced by one of the app's own"


_ERROR_REPORTS = {"capture_exception", "print_exc"}


def _raises_again(handler: ast.ExceptHandler) -> Raises:
    """Whether a handler passes on the error it caught, with `raise` or `raise e`."""
    found = leaves_early = False
    pending: list[ast.AST] = list(reversed(handler.body))
    while pending:
        node = pending.pop()
        if isinstance(node, (*FUNCTIONS, ast.Lambda, ast.ExceptHandler)):
            continue  # runs at another time, or catches a different error
        if isinstance(node, ast.Raise) and _same_error(node, handler):
            found = True
        elif isinstance(node, (ast.Return, ast.Continue, ast.Break, ast.Raise)) and not found:
            leaves_early = True
        if isinstance(node, (ast.stmt, ast.match_case)):
            pending += [c for c in ast.iter_child_nodes(node) if isinstance(c, (ast.stmt, ast.match_case))]
    if not found:
        return Raises.NEVER
    last = handler.body[-1]
    always = isinstance(last, ast.Raise) and _same_error(last, handler) and not leaves_early
    return Raises.ALWAYS if always else Raises.SOMETIMES


def _same_error(node: ast.Raise, handler: ast.ExceptHandler) -> bool:
    return node.exc is None or isinstance(node.exc, ast.Name) and node.exc.id == handler.name


def _reports_error(module: Module, handler: ast.ExceptHandler) -> bool:
    return any(
        is_log_call(module, node) or isinstance(node, ast.Call) and attr_name(node) in _ERROR_REPORTS
        for node in ast.walk(handler)
    )


def _handlers_result(module: Module, handlers: list[ast.ExceptHandler]) -> int:
    """What the except clauses of one try do about a failed AI call, taken in order."""
    result, let_through = Handling.NO, False
    for handler in handlers:
        this = _handler_result(module, handler)
        again = _raises_again(handler)
        if again is not Raises.NEVER and this != Handling.NO:
            if _reports_error(module, handler):
                this = max(this, Handling.LOGGED)
            else:
                let_through = let_through or this in (Handling.YES, Handling.PARTLY)
                this = Handling.NO if again is Raises.ALWAYS else max(this, Handling.PARTLY)
        elif let_through:  # `except RateLimitError: raise` comes first, so this one never sees it
            this = max(this, Handling.PARTLY)
        result = min(result, this)
    return result


def _handler_result(module: Module, handler: ast.ExceptHandler) -> int:
    """What one except clause covers, before looking at whether it raises the error again."""
    result = _caught(module, handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type])
    silent = all(
        isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        for s in handler.body
    )
    if silent and result in (Handling.YES, Handling.PARTLY):
        return Handling.SWALLOWED
    return result


def _caught(module: Module, types: list[ast.expr | None]) -> int:
    """Whether these error types include the ones that AI calls raise. None stands for a bare except."""
    result = Handling.NO
    for kind in types:
        dotted = module.qualname(kind) if kind is not None else None
        if kind is None or (isinstance(kind, ast.Name) and kind.id in _CATCH_ALL):
            result = Handling.YES
        elif dotted and dotted.split(".")[0] in _SDK_ROOTS:
            broad = dotted.rpartition(".")[2] in _BROAD_SDK and catches_litellm(module, dotted)
            result = min(result, Handling.YES if broad else Handling.PARTLY)
        elif not (isinstance(kind, ast.Name) and _is_builtin_error(kind.id)):
            result = min(result, Handling.UNKNOWN)
    return result


def _suppressed(project: Project, module: Module, block: ast.With | ast.AsyncWith, follow_helpers: bool) -> int:
    """What the context managers around some code do about failed AI calls."""
    result = Handling.NO
    for item in block.items:
        made = [item.context_expr] if isinstance(item.context_expr, ast.Call) else module.lookup(item.context_expr)
        for call in made:
            if isinstance(call, ast.Call) and attr_name(call) == "suppress":
                caught = _caught(module, call.args)
                result = min(result, Handling.SWALLOWED if caught in (Handling.YES, Handling.PARTLY) else caught)
            elif isinstance(call, ast.Call):
                result = min(result, _manager_handling(project, module, call, follow_helpers))
    return result


def _manager_handling(project: Project, module: Module, call: ast.Call, follow_helpers: bool) -> int:
    """What one of the project's own context managers does about errors in its block."""
    method = module.method(call.func)
    found = (module, method) if method is not None else project.find_function(module, call.func)
    if found is None:
        named = project.classes_named.get(attr_name(call), ())
        exits = [method_of(owner, name) for owner in named for name in ("__exit__", "__aexit__")]
        # An error stops there only if the method returns something true.
        may_stop = any(
            not (isinstance(value, ast.Constant) and not value.value)
            for owner in named for method in exits for value in project.classes[owner].returned.get(method, ())
        )
        return Handling.UNKNOWN if may_stop else Handling.NO
    home, function = found
    if not _decorated_as_manager(function):
        return Handling.NO
    yields = [n for n in ast.walk(function) if isinstance(n, ast.Yield) and home.scope(n) is function]
    if not follow_helpers:
        return Handling.UNKNOWN
    return max((_local_handling(project, home, n, follow_helpers=False) for n in yields), default=Handling.UNKNOWN)


def _is_builtin_error(name: str) -> bool:
    value = getattr(builtins, name, None)
    return isinstance(value, type) and issubclass(value, BaseException)


def _decorated_as_manager(function: ast.AST) -> bool:
    names = (d.attr if isinstance(d, ast.Attribute) else getattr(d, "id", "") for d in function.decorator_list)
    return any(name in ("contextmanager", "asynccontextmanager") for name in names)


def _helper_handling(project: Project, module: Module, function: ast.Lambda) -> int:
    """What a helper does about failures of the lambda it is given, as in `safely(lambda: ...)`."""
    call = module.parents[function]
    named = None
    if isinstance(call, ast.keyword):
        named, call = call.arg, module.parents[call]
    if not isinstance(call, ast.Call) or function is call.func:
        return Handling.NO
    method = module.method(call.func)
    found = (module, method) if method is not None else project.find_function(module, call.func)
    if found is None:
        # These only run it. What any other library does with it is out of sight.
        dotted = module.qualname(call.func) or attr_name(call)
        plain = dotted.split(".")[0] in ("asyncio", "functools") or hasattr(builtins, dotted)
        return Handling.NO if plain or attr_name(call) in ("run_in_executor", "submit") else Handling.UNKNOWN
    owner, helper = found
    if named is None:
        position = call.args.index(function) + int(method is not None)
        given = [*helper.args.posonlyargs, *helper.args.args][position:position + 1]
        named = given[0].arg if given else None
    runs = [
        use for use in owner.uses(helper).get(named, ())
        if isinstance(owner.parents[use], ast.Call) and owner.parents[use].func is use
    ]
    if not runs:
        return Handling.UNKNOWN  # passed on to something else
    return max(_local_handling(project, owner, run, follow_helpers=False) for run in runs)


def _local_handling(project: Project, module: Module, node: ast.AST, follow_helpers: bool = True) -> int:
    """How failures of `node` are handled inside its own function.

    `follow_helpers` allows one step into a helper or context manager that runs the code.
    """
    result, child = Handling.NO, node
    for parent in module.ancestors(node):
        if isinstance(parent, _TRIES) and child in parent.body:
            result = min(result, _handlers_result(module, parent.handlers))
        elif isinstance(parent, (ast.With, ast.AsyncWith)) and child in parent.body:
            result = min(result, _suppressed(project, module, parent, follow_helpers))
        elif isinstance(parent, ast.Lambda) and follow_helpers:
            result = min(result, _helper_handling(project, module, parent))
        elif isinstance(parent, FUNCTIONS):
            break
        child = parent
    return result


_MAX_CALLERS_UP = 6


def _handling(values: Values, module: Module, node: ast.AST, when: When, depth: int = 0) -> int:
    """What happens to failures of a call, judged where they are raised: here, or where it is awaited or read."""
    node, when = in_thread(module, node, when)
    if when is When.NOW:
        return _handling_at(values, module, node, depth)

    def judge(step: Step) -> set[tuple[int, bool]]:
        found = {(_place_handling(values, place, depth), _shows_waiting(place)) for place in step.places}
        return found | {(Handling.UNKNOWN, False)} if step.unknown else found

    kind = When.READ if when is When.READ else When.AWAITED
    outcomes = follow(values, module, node, kind, judge, ("handling", depth))
    results = {result for result, waits in outcomes if waits or when is not When.PERHAPS_AWAITED}
    if when is When.PERHAPS_AWAITED and (not results or len(results) < len(outcomes)):
        results.add(_handling_at(values, module, node, depth))  # what it does if the client is a sync one
    if not results:  # never awaited, so nothing sees the error, or never read, so nothing was sent
        return Handling.UNKNOWN if when is When.READ else Handling.NO
    return results.pop() if len(results) == 1 else Handling.UNKNOWN


def _shows_waiting(place: Place) -> bool:
    return isinstance(place.node, ast.Await) or place.how in (How.KEPT, How.UNCLEAR)


def _place_handling(values: Values, place: Place, depth: int) -> int:
    if place.how is How.KEPT:
        return Handling.YES
    if place.how is How.UNCLEAR:
        return Handling.UNKNOWN
    result = _handling_at(values, place.module, place.node, depth)
    if place.how is How.HANDED_ON:  # it may be read later, outside any handling here
        return Handling.NO if result == Handling.NO else Handling.UNKNOWN
    return Handling.UNKNOWN if place.how is How.BY_OTHER_CODE and result == Handling.NO else result


def _handling_at(values: Values, module: Module, node: ast.AST, depth: int) -> int:
    """Handling in this function or, failing that, in the functions that call it."""
    local = _local_handling(values.project, module, node)
    function = module.function(node)
    if local in (Handling.YES, Handling.SWALLOWED):
        return local
    if function is None:
        above = Handling.NO
    elif function.decorator_list and _may_run_later(module, node):
        above = Handling.UNKNOWN  # by then, the decorator may have finished
    else:
        above = _caller_handling(values, module, function, depth)
    return _with_what_follows(local, above)


def _may_run_later(module: Module, node: ast.AST) -> bool:
    """Whether code is in a lambda or generator expression, which may run after its function has returned."""
    inner = {node}
    for parent in module.ancestors(node):
        if isinstance(parent, FUNCTIONS):
            return False
        # What a generator expression goes through is worked out at once, but the rest is not.
        if isinstance(parent, ast.Lambda) or (
            isinstance(parent, ast.GeneratorExp) and parent.generators[0].iter not in inner
        ):
            return True
        inner.add(parent)
    return False


def _with_what_follows(local: int, above: int) -> int:
    """What happens to an error, given what one place does about it and what is done further up."""
    if local in (Handling.YES, Handling.SWALLOWED):
        return local
    if local == Handling.LOGGED:
        # Logging an error and leaving it to the caller is a decision, unless no caller handles it.
        return Handling.YES if above == Handling.UNKNOWN else above
    return min(local, above)


def _decorator_handling(project: Project, module: Module, function: ast.AST) -> list[int] | None:
    """What each decorator does about failures, the outermost first. None if one does not plainly run the function."""
    if function.decorator_list and _is_generator(module, function):
        return None
    results = []
    for decorator in function.decorator_list:
        found = project.find_function(module, decorator)
        result = _wrapper_handling(project, *found, type(function)) if found is not None else None
        if result is None:
            return None
        results.append(result)
    return results


def _wrapper_handling(project: Project, module: Module, decorator: ast.AST, kind: type) -> int | None:
    """The same for one decorator, kept because many functions may share it. `kind` is async or not."""
    key = (decorator, kind)
    kept = project.decorator_handling
    if key not in kept:
        run = _plain_run(module, decorator, kind)
        kept[key] = _local_handling(project, module, run) if run is not None else None
    return kept[key]


def _plain_run(module: Module, decorator: ast.AST, kind: type) -> ast.Call | None:
    """Where a decorator's wrapper runs the function, if it always does so once and returns the result.

    Anything else, such as a decorator that registers the function, may retry or takes arguments, is not followed.
    """
    spec, wrappers = decorator.args, [n for n in decorator.body if isinstance(n, FUNCTIONS)]
    given = [*spec.posonlyargs, *spec.args]
    others = [n for n in decorator.body if n not in wrappers]
    if (
        len(given) != 1 or len(wrappers) != 1 or spec.vararg or spec.kwarg or spec.kwonlyargs
        or decorator.decorator_list or isinstance(decorator, ast.AsyncFunctionDef)
        or type(wrappers[0]) is not kind  # async for async, so that errors appear where it is awaited
        or not all(isinstance(n, (ast.Expr, ast.Assign, ast.Return)) for n in others)
        or (module.scope(decorator), decorator.name) in module.bindings
    ):
        return None
    name, wrapper = given[0].arg, wrappers[0]
    returned = module.returned.get(decorator, [])
    is_wrapper = len(returned) == 1 and isinstance(returned[0], ast.Name) and returned[0].id == wrapper.name
    if not is_wrapper or (decorator, wrapper.name) in module.bindings or _is_generator(module, wrapper):
        return None
    if any(module.qualname(getattr(d, "func", d)) != "functools.wraps" for d in wrapper.decorator_list):
        return None
    if len(module.uses(decorator).get(wrapper.name, ())) != 1:
        return None  # also kept somewhere, so not every caller can be seen
    runs = []
    for use in (n for n in ast.walk(decorator) if isinstance(n, ast.Name) and n.id == name):
        parent = module.parents[use]
        if isinstance(parent, ast.Call) and parent.func is use and module.scope(use) is wrapper:
            runs.append(parent)
        elif not isinstance(parent, ast.Attribute) and parent not in wrapper.decorator_list:
            return None  # replaced, or handed to other code
    if len(runs) != 1 or len(module.binding_in(decorator, name).values) != 1:
        return None
    return runs[0] if _always_returns(module, wrapper, runs[0]) else None


def _always_returns(module: Module, wrapper: ast.AST, run: ast.Call) -> bool:
    """Whether a wrapper runs a call each time and returns its result, unless the call fails."""
    result = module.parents[run] if isinstance(wrapper, ast.AsyncFunctionDef) else run
    if result is not run and not isinstance(result, ast.Await):
        return False
    statement = module.parents[result]
    kept = statement.targets[0] if isinstance(statement, ast.Assign) and len(statement.targets) == 1 else None
    if not isinstance(statement, ast.Return) and not isinstance(kept, ast.Name):
        return False
    child: ast.AST = statement
    for parent in module.ancestors(statement):
        if parent is wrapper:
            break
        if not isinstance(parent, (*_TRIES, ast.With, ast.AsyncWith)) or child not in parent.body:
            return False  # under a condition or in a loop, so it may not run, or may run again
        child = parent

    def after_failure(node: ast.AST) -> bool:
        return any(isinstance(a, ast.ExceptHandler) for a in module.ancestors(node))

    if isinstance(kept, ast.Name):
        values = module.lookup(kept)
        if module.partly_hidden(kept) or any(
            v is not result and not is_none(v) and not after_failure(v) for v in values
        ):
            return False
    exits = [n for n in ast.walk(wrapper) if isinstance(n, ast.Return) and module.scope(n) is wrapper]
    return any(not after_failure(n) for n in exits) and all(
        after_failure(n) or n is statement or isinstance(kept, ast.Name) and isinstance(n.value, ast.Name)
        and n.value.id == kept.id and _follows(module, statement, n)
        for n in exits
    )


def _follows(module: Module, statement: ast.stmt, later: ast.Return) -> bool:
    """Whether a return comes after a statement, and not in a `finally`, where it would also hide errors."""
    child: ast.AST = later
    for parent in module.ancestors(later):
        if isinstance(parent, _TRIES) and child in parent.finalbody:
            return False
        child = parent
    return later.lineno > statement.lineno


def _is_generator(module: Module, function: ast.AST) -> bool:
    return any(isinstance(n, (ast.Yield, ast.YieldFrom)) and module.scope(n) is function for n in ast.walk(function))


def _caller_handling(values: Values, module: Module, function: ast.AST, depth: int) -> int:
    """What every caller of a function does about its failures, or UNKNOWN if they differ.

    A function's plain calls to itself are left out, because their errors come back to the same
    function and on to its other callers. Answers are kept for each depth, because functions that call
    each other many times would otherwise multiply.
    """
    key = (function, depth)
    kept = values.project.caller_handling
    if key not in kept:
        result = Handling.UNKNOWN
        # A decorator may handle failures or register a framework route.
        around = _decorator_handling(values.project, module, function)
        if around and function in _leaving(values):
            around = None
        follow_up = around is not None and depth < _MAX_CALLERS_UP
        calls = _callers(values, module, function) if follow_up else None
        when = when_called(module, function)
        known, possible = [
            [(m, c) for m, c in group if not _comes_back(m, c, function, when)]
            for group in ((calls.known, calls.possible) if calls is not None else ((), ()))
        ]
        if known:
            results = {_handling(values, m, c, when, depth + 1) for m, c in known}
            result = results.pop() if len(results) == 1 else Handling.UNKNOWN
            # A call that may be to this function counts only against what the known ones show.
            if result in (Handling.YES, Handling.SWALLOWED) and any(
                _handling(values, m, c, when, depth + 1) not in (Handling.YES, Handling.SWALLOWED)
                for m, c in possible
            ):
                result = Handling.UNKNOWN
        for local in around or ():
            result = _with_what_follows(local, result)
        kept[key] = result
    return kept[key]


def _callers(values: Values, module: Module, function: ast.AST) -> Calls | None:
    """The calls of a project function, also if another has its name but every call shows which one it means."""
    calls = values.calls_of(function, decorated=True)
    if calls is None and isinstance(module.scope(function), ast.ClassDef):
        return _method_callers(values.project, function)
    if calls is not None or module.scope(function) is not module.tree:
        return calls
    found = [(m, c, values.project.find_function(m, c.func)) for m, c in values.project.callers.get(function.name, ())]
    if any(target is None for _, _, target in found):
        return None
    return Calls(tuple((m, c) for m, c, target in found if target[1] is function))


def _method_callers(project: Project, method: ast.AST) -> Calls | None:
    """The calls of a method that shares its name, sorted by what the code shows about the object each is on."""
    name = method.name
    by_name = any(len(c.args) > 1 and literal_text(c.args[1]) == name for _, c in project.callers.get("getattr", ()))
    # Python itself runs methods such as __init__ and __call__, and other code those that are handed to it.
    if name.startswith("__") and name.endswith("__") or by_name or name in project._passed_on:
        return None  # not every caller can be seen
    known, possible = [], []
    for module, call in project.callers.get(name, ()):
        sure = project.runs_method(module, call.func, method)
        if sure is not False:
            (known if sure else possible).append((module, call))
    return Calls(tuple(known), tuple(possible))


def _comes_back(module: Module, call: ast.Call, function: ast.AST, when: When) -> bool:
    """Whether a call is a function's call to itself, with any error raised right back in that function."""
    if module.function(call) is not function or _may_run_later(module, call):
        return False
    parent = module.parents[call]
    if when is When.NOW:
        return True
    if when is When.AWAITED:
        return isinstance(parent, ast.Await)
    return isinstance(parent, ast.YieldFrom) or isinstance(parent, (ast.For, ast.AsyncFor)) and call is parent.iter


def _leaving(values: Values) -> set[ast.AST]:
    """Functions that may return a coroutine to callers that cannot be seen, if the client is an async one.

    It fails where it is awaited, which is outside any decorator, so what a decorator does proves nothing.
    """
    if values.project.leaving is None:
        found: set[ast.AST] = set()
        for node, when, module in ((*start(call), call.module) for call in values.project.calls):
            if when is When.PERHAPS_AWAITED:
                found |= follow(values, module, node, When.AWAITED, lambda step: {step.leaves} - {None}, "leaving")
        values.project.leaving = found
    return values.project.leaving


def _unhandled_stream(values: Values, call: AICall) -> tuple[bool, bool]:
    """Whether errors while reading a stream escape, and whether that is only possible."""

    def judge(step: Step) -> set[int]:
        found = {_reading_handling(values, place) for place in step.places}
        return found | {Handling.UNKNOWN} if step.unknown else found

    results = follow(values, call.module, call.node, When.READ, judge, "stream")
    escapes = Handling.NO in results
    return escapes or Handling.UNKNOWN in results, not escapes


def _reading_handling(values: Values, place: Place) -> int:
    if place.how is not How.RAISED:
        return Handling.UNKNOWN
    result = _handling_at(values, place.module, place.node, 0)
    function = place.module.function(place.node)
    if result == Handling.UNKNOWN and _local_handling(values.project, place.module, place.node) == Handling.NO:
        # With no caller or decorator to look at, what this function shows is all there is.
        if function is not None and not function.decorator_list:
            calls = values.calls_of(function)
            if calls is None and not values.project.callers.get(function.name) or calls is not None and not (
                calls.known or calls.possible
            ):
                return Handling.NO
    return result


def _raised_again_here(module: Module, node: ast.AST) -> bool:
    child = node
    for parent in module.ancestors(node):
        if isinstance(parent, FUNCTIONS):
            return False
        if isinstance(parent, _TRIES) and child in parent.body:
            for handler in parent.handlers:
                if _raises_again(handler) is not Raises.NEVER and _handler_result(module, handler) != Handling.NO:
                    return True
        child = parent
    return False


def check_failures(project: Project, values: Values) -> list[Finding]:
    findings = []
    fix = (
        "Catch the library's base error (openai.APIError, groq.APIError, anthropic.APIError), or the errors "
        "your LangChain model raises, and return a safe fallback."
    )
    litellm_fix = (
        "Catch openai.APIError, which litellm's errors are based on, and return a safe fallback. litellm.APIError "
        "does not include rate limits or timeouts."
    )
    messages = {
        Handling.PARTLY: "Only some failures of this AI call are caught; others would reach the user.",
        Handling.SWALLOWED: "Failures of this AI call are caught but silently ignored, so nobody will know.",
        Handling.UNKNOWN: "No failure handling was found for this AI call in this function. "
                          "It may be handled by a caller that could not be traced.",
        Handling.NO: "If this AI call finally fails, after any built-in retries, nothing handles the error.",
    }
    raised_again = {
        Handling.UNKNOWN: "Errors from this AI call are caught but raised again, so they are not handled here. "
                          "A caller that could not be traced may handle them.",
        Handling.NO: "Errors from this AI call are caught but raised again, and nothing after that handles them.",
    }
    nodes = NodeErrors(project, Graphs(project), is_log_call)
    stream_fix = "Read the stream inside the same try block as the call, and decide what the user sees if it stops early."
    for call in project.calls:
        if call.target.has_fallbacks:
            continue
        node, when = start(call)
        result = _handling(values, call.module, node, when)
        if result == Handling.YES:
            # A LangChain stream sends nothing until it is read, so it has been judged there already.
            judged = when is When.READ or not call.streaming
            escapes, possible = _unhandled_stream(values, call) if not judged else (False, False)
            if escapes:
                text = (
                    "Starting this streamed answer is covered by error handling, but it may be read somewhere "
                    "that is not. An error part-way through is raised where it is read."
                    if possible else
                    "Starting this streamed answer is covered by error handling, but reading it is not. An error "
                    "part-way through is raised where it is read, outside that handling."
                )
                findings.append(Finding(
                    2, "high", call.module.rel, call.node.lineno, text, stream_fix,
                    possible or not call.visibly_streams,
                ))
            continue
        if call.target.api == "graph" and result != Handling.SWALLOWED and nodes.handled(call):
            continue
        message = messages[result]
        if result in (Handling.UNKNOWN, Handling.NO) and _raised_again_here(call.module, call.node):
            message = raised_again[result]
        # `invoke` and the like say what they do, but `transform`, `run` or a direct call may be to anything.
        doubted = Also.ANOTHER in call.target.also and call.target.api != "sdk" and call.method not in RUN_METHODS
        possible = result in (Handling.PARTLY, Handling.UNKNOWN) or call.target.api == "graph" or doubted
        severity = "medium" if result == Handling.SWALLOWED else "high"
        findings.append(
            Finding(
                2, severity, call.module.rel, call.node.lineno, message,
                litellm_fix if call.kind == "litellm" else fix, possible,
            )
        )
    return findings


# -- 3. token limits ------------------------------------------------------------


_SERVER = "the parameter name depends on the Azure or custom server version"
_SERVER_BY_NAME = "setattr is given a name worked out as the code runs, so it may change the server"
_PASSED_IN_SERVER = "a client passed in may be used here, and its server may not accept this option"
_OLD_NAME = "max_tokens is used here, which reasoning models reject, so replace it with max_completion_tokens"
_FILLS_CONTEXT = "the limit has to leave room for the prompt, because this older model counts both together"


def _model_name(call: ast.Call) -> str:
    model = keyword(call, "model") or keyword(call, "model_name")
    if model is None and call.args:
        model = call.args[0]
    return model.value if isinstance(model, ast.Constant) and isinstance(model.value, str) else ""


def _token_budget(call: ast.Call, options: FixOptions) -> int:
    if options.max_tokens:
        return options.max_tokens
    name = _model_name(call)
    if _REASONING.search(name):
        return TOKENS_REASONING
    return TOKENS_STANDARD if _PLAIN_CHAT.search(name) else TOKENS_UNKNOWN


def _with_extras(state: State, extras: ast.expr | None, names: tuple[str, ...]) -> State:
    """Look inside a dictionary of extra options when the call itself sets no limit."""
    if state is not State.MISSING or extras is None:
        return state
    return min((dict_value(extras, n) for n in names), key=list(State).index)


def _other_server(values: Values, target: Target, call: AICall | None = None) -> str:
    """Why a client or model may not accept the usual options, or "" if it uses the provider's own server."""
    if Also.OTHER_SERVER in target.also:
        return _SERVER
    changes = [change for name in SERVER_OPTIONS for _, change in values.changed(target, name)]
    if changes:
        return _SERVER if any(change.name for change in changes) else _SERVER_BY_NAME
    if target.origin is not None:
        return _PASSED_IN_SERVER if call is not None and Also.PASSED_IN in target.also else ""
    if target.library == "azure":
        return _SERVER
    if call is None or not target.certain:
        return ""
    changed = (values.module_option(call, name)[0].state for name in (*SERVER_OPTIONS, "api_type"))
    return _SERVER if any(state in (State.SET, State.UNKNOWN) for state in changed) else ""  # openai.base_url = "..."


def _old_name(call: ast.Call, name: str, option: Option) -> str:
    """Why `max_tokens=None` should not just be given a number: the edit would keep a name some models reject."""
    if option.state is not State.NONE or not option.literal or keyword(call, name) is not None:
        return ""
    return "" if _PLAIN_CHAT.search(_model_name(call)) else _OLD_NAME


def check_tokens(project: Project, options: FixOptions, values: Values) -> tuple[list[Finding], list[Unchecked]]:
    findings: list[Finding] = []
    unchecked = _hidden_agent_models(project, 3, values)
    users = _calls_by_origin(values.passed.calls)
    in_agents: dict[ast.Call, bool] = {}  # models passed to an agent, which sets no limit, and whether that is sure
    for _, made, sure in _models_passed_to_agents(project, values):
        in_agents[made] = sure or in_agents.get(made, False)
    traced = {call.node for call in values.passed.calls if call.target.origin is not None}

    def add(module: Module, node: ast.Call, name: str, names, option: Option, possible: bool, manual: str) -> None:
        budget = _token_budget(node, options)
        text = "No limit on answer length was found for this model."
        if option.state is State.NONE:
            text = f"The answer length limit is set to {option.shown}, which means no limit."
            if not option.certain:
                text = f"The answer length limit used here can be {option.shown}, which means no limit."
                possible = True
            if not option.literal:
                manual = manual or _SET_ELSEWHERE
        if not manual and _would_clash(values, module, node, names):
            manual = _IN_OPTIONS
        edit = None
        if not manual:
            edit = Edit("tokens", *span(module, node), name, str(budget), names)
        findings.append(Finding(
            3, "medium", module.rel, node.lineno, text,
            f"Set {name}, for example {name}={budget}. Too tight a limit can cut answers off, and "
            "reasoning models may return an empty answer.",
            possible, edit, manual,
        ))

    for call in project.calls:
        if call.target.api == "langchain" and call.target.kind == "chat":
            created = call.target.origin
            if _is_chat_anthropic(call.target) and (created is None or Also.PASSED_IN not in call.target.also):
                continue  # it always sets a limit itself, which depends on the model
            if created is None and call.node not in traced or created is not None and Also.PASSED_IN in call.target.also:
                state = _effective(
                    values, call.module, [layer for layer in call.settings if layer is not created], CHAT_TOKENS
                )[0].state
                if state in (State.MISSING, State.UNKNOWN):
                    reason = _why_untraced(call.target) if created is None else _PASSED_IN
                    unchecked.append(Unchecked(3, call.module.rel, call.node.lineno, reason))
        if call.target.api != "sdk" or call.kind not in SDK_TOKEN_OPTIONS:
            continue
        names = SDK_TOKEN_OPTIONS[call.kind]
        option = values.option(call.module, call.node, names)
        direct = option.state
        state = _with_extras(direct, keyword(call.node, "extra_body"), names)
        if state is State.MISSING and keyword(call.node, "extra_body") is None:
            if values.may_hold(call.module, call.node, ("extra_body",)):
                state = State.UNKNOWN
        if state is State.UNKNOWN:
            reason = _VIA_KWARGS if direct is State.UNKNOWN else _VIA_EXTRAS
            unchecked.append(Unchecked(3, call.module.rel, call.node.lineno, reason))
        if state in (State.SET, State.UNKNOWN):
            continue
        if call.kind == "completions":
            unchecked.append(Unchecked(3, call.module.rel, call.node.lineno, _SERVICE_DEFAULT))
            continue
        name = names[-1]
        # One in extra_body would override a limit added to the call.
        option = replace(option, state=state, literal=option.literal and state is direct)
        manual = _other_server(values, call.target, call)
        if call.target.origin is None and not call.target.certain:
            manual = _CREATED_ELSEWHERE
        elif Also.ANOTHER in call.target.also:
            manual = _ANOTHER
        elif call.streaming:
            manual = manual or _STREAMED
        manual = manual or _old_name(call.node, name, option)
        # The limit belongs to the call, so it does not matter which client of the SDK makes it.
        is_sdk_call = (call.target.certain or call.target.is_async is not None) and Also.ANOTHER not in call.target.also
        add(call.module, call.node, name, names, option, not is_sdk_call or not option.certain, manual)

    for agent in project.agents:
        if agent.api == "agent" and agent.library not in ("unknown", "anthropic"):
            assert agent.origin is not None and agent.module is not None
            add(agent.module, agent.origin, "max_tokens", CHAT_TOKENS, MISSING, False, _NAMED_MODEL)

    for target in project.constructors:
        if target.api != "langchain" or target.kind == "embeddings" or _is_chat_anthropic(target):
            continue
        assert target.origin is not None and target.module is not None
        extra = keyword(target.origin, "model_kwargs")
        option = values.option(target.module, target.origin, CHAT_TOKENS)
        direct = option.state
        state = _with_extras(direct, extra, CHAT_TOKENS)
        if state is State.MISSING and extra is None and values.may_hold(target.module, target.origin, ("model_kwargs",)):
            state = State.UNKNOWN
        # The limit it is made with does not count where setattr or a later change may have replaced it.
        if state is State.SET:
            made = replace(option, state=state)
            after = {
                c: values.later_option(target, "max_tokens", c, made)[0] for c in users[target.origin]
                if _effective(
                    values, c.module, [layer for layer in c.settings if layer is not target.origin], CHAT_TOKENS
                )[0].state is State.MISSING
            }
            unchecked += [
                Unchecked(3, c.module.rel, c.node.lineno, _LIMIT_BY_NAME
                          if values.set_by_unknown_name(target, "max_tokens", c) else _LIMIT_LATER)
                for c, limit in after.items() if limit.state is State.UNKNOWN
            ]
            cleared = [limit for limit in after.values() if limit.state is State.NONE]
            if cleared:
                add(target.module, target.origin, "max_tokens", CHAT_TOKENS, replace(cleared[0], literal=False),
                    not target.certain, "")
        # LangChain limits the older text models itself, unless told not to with max_tokens=-1.
        if state is State.SET or target.kind == "text" and state is not State.NONE:
            continue
        limits = {
            c: _effective(
                values, c.module, [layer for layer in c.settings if layer is not target.origin], CHAT_TOKENS
            )[0]
            for c in users[target.origin]
        }
        calls = {c: limit.state for c, limit in limits.items()}
        reasons = dict.fromkeys(calls, _VIA_KWARGS)
        cleared_later = False  # a limit added where the model is made would be taken away again
        for call, given in calls.items():
            later = values.later_option(target, "max_tokens", call)[0].state
            cleared_later = cleared_later or given is State.MISSING and later is State.NONE
            if given is State.MISSING and later in (State.SET, State.UNKNOWN):
                by_name = values.set_by_unknown_name(target, "max_tokens", call)
                calls[call], reasons[call] = later, _LIMIT_BY_NAME if by_name else _LIMIT_LATER
        if not calls and values.changed(target, "max_tokens"):
            reason = _LIMIT_BY_NAME if values.set_by_unknown_name(target, "max_tokens") else _LIMIT_LATER
            unchecked.append(Unchecked(3, target.module.rel, target.origin.lineno, reason))
            continue
        hidden = [c for c, s in calls.items() if s is State.UNKNOWN]
        if calls and target.origin not in in_agents and all(s is State.SET for s in calls.values()):
            continue
        if state is State.UNKNOWN:
            reason = _VIA_KWARGS if direct is State.UNKNOWN else _VIA_EXTRAS
            unchecked.append(Unchecked(3, target.module.rel, target.origin.lineno, reason))
            continue
        if calls and target.origin not in in_agents and all(s in (State.SET, State.UNKNOWN) for s in calls.values()):
            unchecked += [Unchecked(3, c.module.rel, c.node.lineno, reasons[c]) for c in hidden]
            continue
        manual = _why_unsure(target)
        if target.kind == "text":
            manual = _FILLS_CONTEXT
        elif server := _other_server(values, target):
            manual = server
        elif cleared_later:
            manual = _SET_ELSEWHERE
        elif extra is not None:
            manual = "model_kwargs is also used here, so the two could conflict"
        elif any(c.streaming for c in calls):
            manual = "this model's answers are streamed, so it is left for you to change"
        missing = [c for c, s in calls.items() if s is State.MISSING]
        # If nothing sets a limit, it does not matter which of the calls really use this model.
        mixed = len(missing) < len(calls)
        used = [limits[c].certain and not (mixed and c in values.passed.unsure) for c in missing]
        if target.origin in in_agents:
            used.append(in_agents[target.origin] or not mixed)
        sometimes = not option.certain or bool(used) and not any(used)
        add(target.module, target.origin, "max_tokens", CHAT_TOKENS,
            replace(option, state=state), not target.certain or sometimes, manual)
    return findings, unchecked


# -- 4. logging -----------------------------------------------------------------

_LOG_WORDS = {"log", "logs", "logger", "loggers", "logging"}
_NOT_LOGS = ("catalog", "dialog", "blog", "backlog", "analog", "prolog", "epilog", "changelog")
_LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log", "success", "trace"}
_TRACING = {"langsmith", "langfuse", "opentelemetry", "mlflow", "wandb", "traceloop", "phoenix", "logfire", "helicone"}
# Methods that return a logger, called on another logger.
_LOGGER_METHODS = {"bind", "unbind", "try_unbind", "new", "opt", "patch", "getChild"}
# Whether each name is given a logger, because a file may use one name many times.
_LOGGERS: WeakKeyDictionary[Binding, bool] = WeakKeyDictionary()


def _is_logger(module: Module, expr: ast.AST) -> bool:
    """Whether an expression makes a logger, or is named like one."""
    while isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr in _LOGGER_METHODS:
        expr = expr.func.value
    if isinstance(expr, ast.Call):
        return attr_name(expr) in ("getLogger", "get_logger")
    dotted = module.qualname(expr) or ""
    if dotted == "logging" or dotted.startswith(("loguru", "structlog")):
        return True
    return _named_like_a_logger(expr.attr if isinstance(expr, ast.Attribute) else getattr(expr, "id", ""))


def _named_like_a_logger(name: str) -> bool:
    """Such as log, _logger, auditLog or applog, but not catalog or login."""
    words = [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)]
    return any(w in _LOG_WORDS or w.endswith(("log", "logger")) and not w.endswith(_NOT_LOGS) for w in words)


def is_log_call(module: Module, node: ast.AST) -> bool:
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return False
    if node.func.attr not in _LOG_METHODS:
        return False
    if _is_logger(module, node.func.value):
        return True
    binding = module.binding(node.func.value)
    if binding is None:
        return False
    if binding not in _LOGGERS:
        _LOGGERS[binding] = any(isinstance(v, ast.Call) and _is_logger(module, v) for v in binding.values)
    return _LOGGERS[binding]


def _logs_by_function(module: Module) -> dict[ast.AST | None, list[ast.AST]]:
    """Log calls in each function, counting those in functions nested inside it. None is module level."""
    logs: dict[ast.AST | None, list[ast.AST]] = defaultdict(list)
    for node in module.nodes:
        if is_log_call(module, node):
            around = [s for s in module.enclosing(node) if isinstance(s, FUNCTIONS)]
            for function in around or [None]:
                logs[function].append(node)
    return logs


def _decorator_logs(project: Project, module: Module, function: ast.AST | None) -> list[tuple[Module, ast.AST]]:
    """Log calls made by project decorators each time they run the function that makes the call."""
    logs = []
    for decorator in function.decorator_list if function is not None else ():
        found = project.find_function(module, decorator.func if isinstance(decorator, ast.Call) else decorator)
        if found is None:
            continue
        owner, definition = found
        for node in ast.walk(definition):
            if is_log_call(owner, node) and _runs_a_parameter(owner, owner.function(node), definition):
                logs.append((owner, node))
    return logs


def _runs_a_parameter(module: Module, function: ast.AST | None, decorator: ast.AST) -> bool:
    """Whether this is the wrapper inside a decorator: a nested function that calls what it was given."""
    if function is None or function is decorator:
        return False  # runs once, when the decorator is applied
    given = {
        a.arg for f in module.ancestors(function) if isinstance(f, FUNCTIONS)
        for a in [*f.args.posonlyargs, *f.args.args, *f.args.kwonlyargs]
    }
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in given for n in ast.walk(function)
    )


def _logs_around(project: Project, module: Module, function: ast.AST | None, own: list[ast.AST]) -> tuple[bool, bool]:
    """Whether calls made in a function are logged when they succeed, and when they fail."""
    logs = [(module, n) for n in own] + _decorator_logs(project, module, function)
    on_failure = [any(isinstance(a, ast.ExceptHandler) for a in m.ancestors(n)) for m, n in logs]
    return not all(on_failure), any(on_failure)


def _logging_blocker(call: AICall) -> str:
    if call.streaming:
        return "streamed answers arrive after the call returns, so wrapping would record wrong figures"
    if call.wrapper == "thread":
        return "the call is run through asyncio.to_thread"
    if call.kind == "tool runner":
        return "the tool runner sends its requests later, while it is read, so wrapping this call would record nothing"
    if "batch" in call.method or call.kind == "message batch":
        return "a batch is several calls in one, so a single record would mislead"
    if call.target.api == "graph":
        return "it is not certain that this graph calls an AI model"
    if call.target.api == "sdk":
        if call.target.origin is None and not call.target.certain:
            return "the client could not be traced, so it may be sync or async"
    if Also.ANOTHER in call.target.also:
        return _ANOTHER
    if call.target.api == "sdk":
        if call.target.is_async is None:
            return "the client may be sync or async, depending on how this code is reached"
        if not call.target.is_async and isinstance(call.module.parents[call.node], ast.Await):
            return "the call is awaited, but the client that was found is not an async one"
    return ""


def _callbacks(values: Values, call: AICall) -> State:
    """Whether LangChain or litellm callbacks are given to a call, in any of the ways it accepts them."""
    if call.kind == "litellm":
        return callbacks_of(values, call)
    if call.target.api == "sdk":
        return State.MISSING
    given: list[tuple[Module, ast.expr | None]] = []
    unseen = False
    for layer in call.settings:
        module = values.home(call.module, layer)
        given.append((module, keyword(layer, "callbacks")))
        configs = [keyword(layer, "config")]
        if layer is call.node:
            configs += call.args[1:2]
        elif attr_name(layer) == "with_config":
            configs += layer.args[:1]
            unseen = unseen or setting(layer, ("callbacks",)) is State.UNKNOWN
        for config in configs:
            if isinstance(config, ast.Name) and (module.function(config), config.id) in values.given_callbacks(module):
                return State.SET
            for found in values.written(module, config) if config is not None else ():
                entries = list(_config_entries(*found)) if found is not None else [None]
                unseen = unseen or None in entries
                given += [entry for entry in entries if entry is not None]
    for module, value in given:
        for found in values.written(module, value) if value is not None else ():
            if found is None:
                unseen = True
            elif isinstance(found[1], (ast.List, ast.Tuple)) and not found[1].elts:
                unseen = unseen or found[1] is not value  # a list that starts empty may be filled later
            elif not is_none(found[1]):
                return State.SET
    return State.UNKNOWN if unseen else State.MISSING


def _config_entries(module: Module, config: ast.AST) -> Iterator[tuple[Module, ast.expr] | None]:
    """The callbacks in a config dictionary or RunnableConfig(...). None stands for one out of sight."""
    if isinstance(config, ast.List):  # batch accepts one config for each input
        for item in config.elts[:1]:
            yield from _config_entries(module, item) if isinstance(item, (ast.Dict, ast.Call)) else [None]
    elif isinstance(config, ast.Dict):
        for key, value in zip(config.keys, config.values):
            if key is None:
                yield None
            elif isinstance(key, ast.Constant) and key.value == "callbacks":
                yield module, value
    elif isinstance(config, ast.Call) and attr_name(config) in ("dict", "RunnableConfig"):
        value = keyword(config, "callbacks")
        if value is not None:
            yield module, value
        elif config.args or any(k.arg is None for k in config.keywords):
            yield None
    elif not is_none(config):
        yield None


def check_logging(project: Project, values: Values) -> list[Finding]:
    findings = []
    traced = any(
        v.split(".")[0] in _TRACING or v.startswith("openinference") and not names_instrumentor(v)
        for m in project.app_modules for v in m.imports.values()
    )
    tracing = Tracing(values)
    module_logs: dict[Module, dict[ast.AST | None, list[ast.AST]]] = {}
    logged: dict[tuple[Module, ast.AST | None], tuple[bool, bool]] = {}
    for call in project.calls:
        module = call.module
        if call.wrapper == "logged":
            continue
        if module not in module_logs:
            module_logs[module] = _logs_by_function(module)
        place = module, module.function(call.node)
        if place not in logged:
            logged[place] = _logs_around(project, *place, module_logs[module].get(place[1], []))
        on_success, on_failure = logged[place]
        callbacks = _callbacks(values, call) if not on_success else State.MISSING
        if on_success or callbacks is State.SET:
            continue
        recorded = tracing.of(call)
        if recorded is Recorded.YES:
            continue
        elsewhere = bool(module_logs[module])
        if on_failure:
            message = "Failures of this AI call are logged, but successful calls leave no record."
        else:
            message = "No logging was found in the code that makes this AI call."
        if recorded is Recorded.PERHAPS:
            message += " The app's tracing may record it, but the code does not plainly show that."
        manual = _logging_blocker(call)
        edit = None
        if not manual:
            is_async = call.target.is_async if call.target.api == "sdk" else call.method in ASYNC_METHODS
            wrapper = "logged_acall" if is_async else "logged_call"
            edit = Edit("logging", *span(module, call.node), wrapper=wrapper)
        findings.append(Finding(
            4, "medium", module.rel, call.node.lineno, message,
            "Record model, time taken, tokens and error type for each call, without prompt or answer text.",
            bool(
                elsewhere or traced or recorded is Recorded.PERHAPS or callbacks is State.UNKNOWN
                or call.target.api == "graph"
                or call.target.library == "unknown" and call.target.api == "sdk"
            ),
            edit, manual,
        ))
    return findings


# -- 8. step limits -------------------------------------------------------------

class Steps(Enum):
    SET = "a limit is set for the run"
    LIBRARY = "langchain-core's own limit of 25 applies"
    LOST = "a limit was set with with_config, but 25 applies instead"
    UNKNOWN = "cannot tell"
    MISSING = "about 10,000 steps are allowed"


def _recursion_state(values: Values, module: Module, config: ast.expr | None) -> State:
    if config is None:
        return State.MISSING
    written = module.lookup(config) if isinstance(config, ast.Name) else []
    state = dict_value(written[-1] if written else config, "recursion_limit")
    if state is State.MISSING and written:
        changed = module.partly_hidden(config) or module.binding(config) in values.filled_in(module, "recursion_limit")
        return State.UNKNOWN if changed else state
    return state


def _layer_state(values: Values, module: Module, layer: ast.Call) -> State:
    direct = setting(layer, ("recursion_limit",))
    if direct is not State.MISSING:
        return direct
    return _recursion_state(values, module, layer.args[0] if layer.args else keyword(layer, "config"))


def _step_limit(values: Values, call: AICall) -> Steps:
    """The step limit that applies to one run of an agent.

    batch, abatch, astream_events, astream_log, chains and fallbacks hand the agent a config filled in by
    langchain-core, whose limit of 25 replaces one set with with_config on the agent itself.
    See docs/library-defaults.md.
    """
    given = keyword(call.node, "config") or (call.args[1] if len(call.args) > 1 else None)
    at_run = _recursion_state(values, call.module, given)
    if at_run is State.SET:
        return Steps.SET
    layers = call.target.layers
    names = [attr_name(layer) for layer in layers]
    chained = call.target.piped_after
    on_agent = None  # the last with_config applied directly to the agent
    unsure = at_run is State.UNKNOWN
    # How many layers there are before the first that is not with_config.
    plain = next((i for i, name in enumerate(names) if name != "with_config"), len(names))
    for index, layer in enumerate(layers):
        if names[index] != "with_config":
            continue
        state = _layer_state(values, call.module, layer)
        direct = index < plain and (chained is None or index < chained)
        if state is State.SET and not direct:
            return Steps.SET
        if state is State.SET:
            on_agent = layer
        unsure = unsure or state is State.UNKNOWN
    # A retry or bind around the agent shields it from the chain's config.
    bare = chained is not None and set(names[:chained]) <= {"with_config"}
    if bare or "batch" in call.method or call.method in ("astream_events", "astream_log") or "with_fallbacks" in names:
        if on_agent is None or unsure or _is_core_default(on_agent):
            return Steps.LIBRARY
        return Steps.LOST
    if on_agent is not None:
        return Steps.SET
    if unsure:
        return Steps.UNKNOWN
    assert call.target.origin is not None
    if "with_retry" in names and attr_name(call.target.origin) != "create_agent":
        return Steps.LIBRARY  # create_agent sets its own limit, which survives a retry wrapper
    return Steps.MISSING


def _is_core_default(layer: ast.Call) -> bool:
    return any(isinstance(n, ast.Constant) and n.value == 25 for n in ast.walk(layer))


class Stops(Enum):
    YES, MAYBE, ONLY_REFUSES, NO = range(4)


def _middleware_stops(module: Module, middleware: ast.expr | None) -> Stops:
    """Whether middleware ends a run that goes on too long."""
    results = {_stops(item) for item in _middleware_items(module, middleware)}
    return min(results, key=lambda r: r.value, default=Stops.NO)


def _middleware_items(module: Module, node: ast.AST | None, depth: int = 3):
    """The middleware in a list, following local names. None stands for one that is out of sight."""
    pending = [(node, depth)] if node is not None else []
    while pending:
        node, depth = pending.pop()
        if isinstance(node, (ast.List, ast.Tuple)):
            pending += [(item, depth) for item in reversed(node.elts)]
        elif isinstance(node, ast.Starred):
            pending.append((node.value, depth))
        elif isinstance(node, ast.BinOp):
            pending += [(node.right, depth), (node.left, depth)]
        elif isinstance(node, (ast.Name, ast.Attribute)):
            values = module.lookup(node) if depth else []
            if values:
                pending.append((values[-1], depth - 1))
            else:
                yield None
        else:
            yield node if isinstance(node, ast.Call) else None


def _stops(item: ast.Call | None) -> Stops:
    if item is None:
        return Stops.MAYBE
    name = attr_name(item)
    if name == "ModelCallLimitMiddleware":
        return Stops.YES
    if name != "ToolCallLimitMiddleware":
        return Stops.NO if name[:1].isupper() else Stops.MAYBE  # a function may return anything
    behaviour = keyword(item, "exit_behavior")
    if behaviour is None:
        return Stops.MAYBE if setting(item, ("exit_behavior",)) is State.UNKNOWN else Stops.ONLY_REFUSES
    if not isinstance(behaviour, ast.Constant):
        return Stops.MAYBE
    if behaviour.value not in ("end", "error"):
        return Stops.ONLY_REFUSES
    # A limit on one named tool leaves the agent free to loop with the others.
    return Stops.YES if setting(item, ("tool_name",)) in (State.MISSING, State.NONE) else Stops.MAYBE


_LONGEST_WAY = 80  # characters of node names shown for a loop
_NO_PRACTICAL_LIMIT = "about 10,000 steps (LangChain 1.7.1, LangGraph 1.3.6), which is no practical limit."


def _run_by_executor(project: Project) -> set[ast.Call]:
    """Agents given to an AgentExecutor. It runs them one step at a time, so its own limit counts."""
    given = set()
    for executor in project.agents:
        if executor.api == "executor" and executor.origin is not None and executor.module is not None:
            agent = keyword(executor.origin, "agent") or next(iter(executor.origin.args), None)
            target = project.resolve(executor.module, agent) if agent is not None else None
            if target is not None and target.origin is not None:
                given.add(target.origin)
    return given


def check_step_limits(project: Project, values: Values) -> list[Finding]:
    findings = []
    graphs = Graphs(project)
    users = _calls_by_origin(project.calls)
    stepped = _run_by_executor(project)
    for agent in project.agents:
        assert agent.origin is not None and agent.module is not None
        node, module = agent.origin, agent.module
        if agent.api == "executor":
            unlimited = setting(node, ("max_iterations",)) is State.NONE
            if unlimited and setting(node, ("max_execution_time",)) in (State.MISSING, State.NONE):
                findings.append(Finding(
                    8, "high", module.rel, node.lineno,
                    "max_iterations=None removes the agent's step limit, and no time limit replaces it.",
                    "Set max_iterations to a small number, such as 10.",
                ))
            continue
        if node in stepped and not users[node]:
            continue
        stops = _middleware_stops(module, keyword(node, "middleware"))
        if stops is Stops.YES:
            continue
        loop = graphs.loop(module, node) if agent.api == "graph" else None
        if loop == []:
            continue
        runs = [(call, _step_limit(values, call)) for call in users[node]]
        for call, steps in runs:
            if steps is Steps.LOST:
                findings.append(Finding(
                    8, "low", call.module.rel, call.node.lineno,
                    "The step limit set with with_config on this agent is not used here. In a batch, a chain, "
                    "fallbacks, astream_events or astream_log, LangChain's default of 25 steps replaces it "
                    "(langchain-core 1.9.6).",
                    'Pass config={"recursion_limit": ...} in this call, or call with_config on the whole chain.',
                ))
        kinds = {steps for _, steps in runs}
        if runs and not kinds & {Steps.MISSING, Steps.UNKNOWN}:
            continue
        fix = 'Pass config={"recursion_limit": 25} when running it.'
        if (module.qualname(node.func) or "").endswith(".create_agent"):  # the only one that takes middleware
            fix = fix[:-1] + ", or add ModelCallLimitMiddleware(run_limit=10)."
        if loop:
            way = " -> ".join(loop)
            text = (
                f"The edges of this graph lead back to an earlier node{f' ({way})' if len(way) <= _LONGEST_WAY else ''}, "
                "and no step limit is set for it. LangGraph's default allows about 10,000 steps (1.3.6). If the graph "
                "counts its own turns and stops, that is a limit too."
            )
        elif agent.api == "graph":
            text = "No step limit is set for this graph. If it can loop, LangGraph's default allows about 10,000 steps (1.3.6)."
        elif stops is Stops.ONLY_REFUSES:
            text = (
                'ToolCallLimitMiddleware does not stop this agent. With exit_behavior="continue", the default, it '
                "only refuses more tool calls, and the agent can go on for " + _NO_PRACTICAL_LIMIT
            )
            fix = 'Set exit_behavior="end" on ToolCallLimitMiddleware, or add ModelCallLimitMiddleware(run_limit=10).'
        else:
            text = "No step limit is set for this agent. When run directly, it is allowed " + _NO_PRACTICAL_LIMIT
        findings.append(Finding(
            8, "medium" if agent.api == "graph" else "high", module.rel, node.lineno, text, fix,
            agent.api == "graph" or not runs or Steps.UNKNOWN in kinds or stops is Stops.MAYBE,
        ))
    return findings + _check_tool_runners(project, values) + _check_hand_written_loops(project, values)


def _check_tool_runners(project: Project, values: Values) -> list[Finding]:
    """Anthropic's tool runner asks the model again for as long as it wants tools, unless max_iterations is set."""
    findings = []
    for call in project.calls:
        if call.kind != "tool runner":
            continue
        option = values.option(call.module, call.node, ("max_iterations",))
        if option.state is State.SET:
            continue
        places = follow(values, call.module, call.node, When.READ, _reading_ends, "tool runner")
        findings.append(Finding(
            8, "high", call.module.rel, call.node.lineno,
            "No step limit is set for this tool runner. The Anthropic library sets none, so it goes on for as long as "
            "the model asks for tools (anthropic 2.25.0).",
            "Set max_iterations to a small number, such as 10.",
            places != {Ends.NO} or option.state is State.UNKNOWN or not option.certain,
        ))
    return findings


def _reading_ends(step: Step) -> set[Ends]:
    """Whether the code that reads a tool runner may stop it, as a `for` loop with a `break` does."""
    found = {Ends.MAYBE} if step.unknown else set()
    for place in step.places:
        exits = isinstance(place.node, (ast.For, ast.AsyncFor)) and any(
            isinstance(n, (ast.Break, ast.Return, ast.Raise)) for n in ast.walk(place.node)
        )
        one_turn = isinstance(place.node, ast.Call) and attr_name(place.node) in ("next", "anext")
        found.add(Ends.MAYBE if exits or one_turn or place.how is not How.RAISED else Ends.NO)
    return found


# Kinds of call that answer nothing an agent could act on, such as making an image or an embedding.
_NOT_AGENTS = {"image", "audio", "embeddings", "moderation", "video", "message batch"}


def _check_hand_written_loops(project: Project, values: Values) -> list[Finding]:
    findings = []
    loops: dict[Loop, tuple[Module, list[ast.Call], bool]] = {}  # with the calls that ask the AI, and any doubt
    followed: set[ast.AST] = set()  # functions whose callers have been looked at
    for call in project.calls:
        if call.kind in _NOT_AGENTS or call.target.kind == "embeddings":
            continue
        nodes = [(call.module, call.node, True)]
        function = call.module.function(call.node)
        if function is not None and function not in followed:
            followed.add(function)
            calls = values.calls_of(function, decorated=True)
            if calls is not None:
                nodes += [(m, c, True) for m, c in calls.known] + [(m, c, False) for m, c in calls.possible]
        for module, node, sure in nodes:
            for parent in module.ancestors(node):
                if is_endless(module, parent):
                    _, asks, known = loops.get(parent, (module, [], False))
                    asks.append(node)
                    loops[parent] = module, asks, known or sure
                if isinstance(parent, FUNCTIONS):
                    break
    for loop, (module, asks, sure) in loops.items():
        inside = list(ast.walk(loop))
        tools = any(
            (isinstance(n, ast.Attribute) and n.attr in ("tool_calls", "function_call"))
            or (isinstance(n, ast.keyword) and n.arg == "tools")
            or (isinstance(n, ast.Constant) and n.value in ("tool_use", "tool_result"))  # in Anthropic's messages
            for n in inside
        )
        ends = loop_ends(project, module, loop, tools, asks)
        if ends is Ends.YES:
            continue
        text = "This loop keeps calling the AI, and no maximum number of turns was found."
        if ends is Ends.MAYBE:
            text = "This loop keeps calling the AI. It has a counter or a wait, but nothing that clearly limits every turn."
        test = loop_test(loop)
        endless = isinstance(test, ast.Constant) and bool(test.value)
        findings.append(Finding(
            8, "high" if tools else "medium", module.rel, loop.lineno,
            text,
            "Replace it with a bounded loop, such as for step in range(10), and handle running out of steps.",
            ends is Ends.MAYBE or not (tools and endless and sure),
        ))
    return findings
