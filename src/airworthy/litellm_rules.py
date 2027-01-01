"""Rules 1 and 3 for `litellm.completion` and `acompletion`, which have no client to set a limit on."""

from __future__ import annotations

from dataclasses import replace

from .analysis import AICall, Project, State, is_none, keyword
from .call_rules import (
    CHAT_TOKENS, DEFAULT_TIMEOUT_SECONDS, TIMEOUT, FixOptions, _IN_OPTIONS, _MAYBE_LIMITED, _SERVER, _SET_ELSEWHERE,
    _STREAMED, _VIA_EXTRAS, _VIA_KWARGS, _longest_wait, _old_name, _token_budget, _with_extras, _would_clash, span,
)
from .deadlines import Deadlines
from .findings import Edit, Finding, Unchecked
from .futures import Futures, Wait
from .litellm_calls import (
    Provider, by_place, limit_of, may_set_server, may_set_timeout, providers_of, unpacks_arguments,
)
from .values import Option, Values

_VIA_ARGS = "arguments are passed in with *, which is not followed"
_VIA_MODEL_LIST = "the entries of model_list may set their own limits"
_NEWER_ONLY = (
    "a time limit may be set for all of litellm, with litellm.request_timeout or REQUEST_TIMEOUT. Newer versions follow "
    "it here (1.111.1 and 1.116.0 do), but 1.60.0 does not"
)
_STREAM_ONLY = (
    "stream_timeout is set, which limits a stream in newer versions of litellm (1.111.1 and 1.116.0), but not in 1.60.0"
)
_BY_PLACE = "it is given by its position, so change it there"
_MANY_PROVIDERS = "litellm sets a limit itself for some models, and it is not clear which provider this one is from"


def check_litellm(project: Project, options: FixOptions) -> tuple[list[Finding], list[Unchecked]]:
    findings: list[Finding] = []
    unchecked: list[Unchecked] = []
    calls = [call for call in project.calls if call.kind == "litellm"]
    if not calls:
        return findings, unchecked
    values = Values(project)
    deadlines, futures = Deadlines(values), Futures(values)
    for call in calls:
        limited = deadlines.covers(call)
        wait = futures.wait(call) if limited is False else Wait.UNLIMITED
        for rule, found in (
            (1, "" if wait is Wait.LIMITED else _check_timeout(values, call, options, limited)),
            (3, _check_tokens(values, call, options)),
        ):
            if rule == 1 and wait is Wait.PERHAPS and isinstance(found, Finding):
                found = replace(found, possible=True)
            if isinstance(found, Finding):
                findings.append(found)
            elif found:
                unchecked.append(Unchecked(rule, call.module.rel, call.node.lineno, found))
    return findings, unchecked


def _check_timeout(values: Values, call: AICall, options: FixOptions, limited: bool | None) -> Finding | str:
    """The finding, why there is no answer, or "" if there is a limit. `limited` is about one set around the call."""
    option = limit_of(values, call, TIMEOUT, timeout=True)
    if limited or option.state is State.SET:
        return ""
    if limited is None:
        return _MAYBE_LIMITED
    reason = _out_of_sight(values, call, option)
    if reason:
        return reason
    if call.streaming and limit_of(values, call, ("stream_timeout",), timeout=True).state is State.SET:
        return _STREAM_ONLY
    if may_set_timeout(values):
        return _NEWER_ONLY
    wait = "litellm's default applies: " + _longest_wait("10 minutes", 10, None)
    severity, possible = "medium", not option.certain
    if option.state is State.MISSING:
        message = "No explicit timeout. " + wait
    elif limit_of(values, call, TIMEOUT).state is State.NONE:
        given = "timeout=None" if option.literal else "The timeout used here is None, which"
        given = given if option.certain else "The timeout used here can be None, which"
        message = f"{given} sets no limit in litellm. It counts as not set, so {wait}"
    else:  # such as httpx.Timeout(None)
        severity, possible = "high", True
        message = (
            "The timeout used here sets no limit on the wait for an answer. litellm passes that on to some providers, "
            "such as OpenAI, and uses its default of 10 minutes for others."
        )
    seconds = format(options.timeout or DEFAULT_TIMEOUT_SECONDS, "g")
    manual = _why_manual(values, call, option, TIMEOUT)
    edit = None if manual else Edit("timeout", *span(call.module, call.node), "timeout", seconds, TIMEOUT)
    return Finding(
        1, severity, call.module.rel, call.node.lineno, message,
        f"Set an explicit limit, for example timeout={seconds}.", possible, edit, manual,
    )


def _check_tokens(values: Values, call: AICall, options: FixOptions) -> Finding | str:
    providers = providers_of(values, call)
    if providers == {Provider.ANTHROPIC}:
        return ""  # as for ChatAnthropic, litellm always sends a limit
    option = limit_of(values, call, CHAT_TOKENS)
    if option.state is State.SET:
        return ""
    reason = _out_of_sight(values, call, option)
    if reason:
        return reason
    extra = keyword(call.node, "extra_body")
    state = _with_extras(State.MISSING, extra, CHAT_TOKENS)
    if state is State.SET:
        return ""
    if state is State.UNKNOWN or extra is None and values.may_hold(call.module, call.node, ("extra_body",)):
        return _VIA_EXTRAS
    unclear = bool(providers & {Provider.ANTHROPIC, Provider.OTHER})
    message = "No limit on answer length was found for this model."
    if option.state is State.NONE:
        used = "is set to" if option.certain else "used here can be"
        message = f"The answer length limit {used} {option.shown}, which means no limit."
    if unclear:
        message += " litellm sets one itself for Anthropic's models and a few others."
    name, budget = CHAT_TOKENS[-1], _token_budget(call.node, options)
    manual = _why_manual(values, call, option, CHAT_TOKENS) or _old_name(call.node, name, option)
    if unclear:
        manual = _MANY_PROVIDERS
    elif Provider.PLAIN in providers or may_set_server(values) or any(
        keyword(call.node, n) is not None or values.may_hold(call.module, call.node, (n,)) for n in ("api_base", "base_url")
    ):
        manual = _SERVER
    edit = None if manual else Edit("tokens", *span(call.module, call.node), name, str(budget), CHAT_TOKENS)
    return Finding(
        3, "medium", call.module.rel, call.node.lineno, message,
        f"Set {name}, for example {name}={budget}. Too tight a limit can cut answers off, and "
        "reasoning models may return an empty answer.",
        unclear or not option.certain, edit, manual,
    )


def _out_of_sight(values: Values, call: AICall, option: Option) -> str:
    if option.state is State.UNKNOWN:
        return _VIA_ARGS if unpacks_arguments(call) else _VIA_KWARGS
    given = keyword(call.node, "model_list")
    if given is not None and not is_none(given) or values.may_hold(call.module, call.node, ("model_list",)):
        return _VIA_MODEL_LIST
    return ""


def _why_manual(values: Values, call: AICall, option: Option, names: tuple[str, ...]) -> str:
    """Why an option should not just be added to the call, or changed there."""
    if call.streaming:
        return _STREAMED
    if any(by_place(call, name) is not None for name in names):
        return _BY_PLACE
    if option.state is State.NONE and not option.literal:
        return _SET_ELSEWHERE
    return _IN_OPTIONS if _would_clash(values, call.module, call.node, names) else ""
