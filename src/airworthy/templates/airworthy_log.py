"""Records one log line per AI call: model, time taken, tokens and errors.

Copied into this app by Airworthy. It needs only the standard library, so the app
does not depend on Airworthy. It never records prompt text, answer text or error
messages, because error messages can repeat prompts or keys.

    response = logged_call(client.chat.completions.create, model="...", messages=[...])
    response = await logged_acall(async_client.chat.completions.create, ...)

Records go to the "airworthy.calls" logger as JSON. If the app has not set up
logging, they are written to stderr so that they are not silently lost.
"""

import contextvars
import json
import logging
import re
import sys
import time

logger = logging.getLogger("airworthy.calls")


class _Stderr(logging.StreamHandler):
    """Writes to stderr, but only while the app has no log handler of its own.

    The app may set up logging after its first AI call, so this is decided for each record.
    """

    def __init__(self):
        logging.Handler.__init__(self)  # StreamHandler would hold on to the current sys.stderr

    @property
    def stream(self):
        return sys.stderr

    def emit(self, record):
        handlers, source = [], logger
        while source:
            handlers += source.handlers
            source = source.parent if source.propagate else None
        # Another copy of this file may have added its own, so only the first one writes.
        if handlers[0] is self and all(type(h).__name__ == "_Stderr" for h in handlers):
            super().emit(record)


_stderr = _Stderr()
_langchain_usage = contextvars.ContextVar("airworthy_langchain_usage", default=None)
_langchain_ready = False


def logged_call(func, /, *args, **kwargs):
    """Call func, record the outcome, and return its result or raise its error."""
    started = time.perf_counter()
    usage, token = _watch_langchain()
    result = error = None
    try:
        result = func(*args, **kwargs)
    except BaseException as caught:
        error = caught
    finally:
        _stop_watching(token)
    _record(func, kwargs, started, usage, result, error)
    try:
        if error is not None:
            _raise_again(error)
        return result
    finally:
        del error  # it refers back to this frame, which would keep the prompt in memory


async def logged_acall(func, /, *args, **kwargs):
    """Async version of logged_call."""
    started = time.perf_counter()
    usage, token = _watch_langchain()
    result = error = None
    try:
        result = await func(*args, **kwargs)
    except BaseException as caught:
        error = caught
    finally:
        _stop_watching(token)
    _record(func, kwargs, started, usage, result, error)
    try:
        if error is not None:
            _raise_again(error)
        return result
    finally:
        del error  # it refers back to this frame, which would keep the prompt in memory


def _watch_langchain():
    """Collect token counts inside LangChain chains and agents, whose results omit them.

    Nothing is imported here: every chain or model loads langchain_core.callbacks, so if that
    is missing there is nothing to count. Reading the usage counter from it makes LangChain
    load the counter's own module, and with it tracers.context. Versions of LangChain that
    lack either one are logged without these counts.
    """
    callbacks = sys.modules.get("langchain_core.callbacks")
    if callbacks is None:
        return None, None
    try:
        usage = callbacks.UsageMetadataCallbackHandler()
        _register_hook(sys.modules["langchain_core.tracers.context"].register_configure_hook)
        return usage, _langchain_usage.set(usage)
    except Exception:
        return None, None


def _register_hook(register):
    """Register once, because LangChain keeps every hook for the life of the process."""
    global _langchain_ready
    if _langchain_ready:
        return
    _stderr.acquire()  # unlike a plain lock, logging makes this one safe if the process forks
    try:
        if not _langchain_ready:
            register(_langchain_usage, inheritable=True)
            _langchain_ready = True
    finally:
        _stderr.release()


def _stop_watching(token):
    if token is not None:
        try:
            _langchain_usage.reset(token)
        except ValueError:  # finished in a different context from where it started
            pass


def _raise_again(error):
    """Raise an error as if it had never been caught.

    Errors are recorded after they are caught, not while they are being handled. If the
    app's log handler fails while an error is being handled, Python prints both to stderr,
    and the text of the first can repeat the prompt.
    """
    context = error.__context__
    try:
        raise error
    finally:
        error.__context__ = context  # raising it again can replace this
        del error


def _record(func, kwargs, started, usage, result, error):
    """Write one record. A logging problem must never affect the app."""
    try:
        by_model = dict(usage.usage_metadata) if usage is not None else {}
        names = [name for name in map(_model_name, by_model) if name]
        input_tokens, output_tokens = _tokens(func, result)
        if by_model:
            input_tokens = sum(_first_int(u, "input_tokens") or 0 for u in by_model.values())
            output_tokens = sum(_first_int(u, "output_tokens") or 0 for u in by_model.values())
        record = {
            "event": "ai_call",
            "ok": error is None,
            "model": ", ".join(sorted(names)) or _requested_model(func, kwargs),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        if error is not None:
            name = type(error).__name__
            record["error_type"] = name if name.isidentifier() else None
            record["status_code"] = _first_int(error, "status_code")
        if logger.level == logging.NOTSET:
            logger.setLevel(logging.INFO)
        if not logger.hasHandlers():
            logger.addHandler(_stderr)  # adding the same one again has no effect
        _write(logging.INFO if error is None else logging.ERROR, json.dumps(record))
    except Exception:
        pass


class _WritingRecord(Exception):
    pass


def _write(level, text):
    """Log the text so that a failing log handler cannot print an error the app is handling.

    Python prints an error together with the one being handled when it was raised, and the
    app may be handling one whose text repeats a prompt. Here that is always this harmless one.
    """
    try:
        raise _WritingRecord("could not write an AI call record; any earlier error is left out")
    except _WritingRecord as harmless:
        harmless.__context__ = None
        logger.log(level, text)


def _requested_model(func, kwargs):
    """The model the app asked for.

    Never taken from the result: structured output can be any object, and its `model`
    field is then part of the answer.
    """
    model = _model_name(kwargs.get("model"))
    client = _read(func, "__self__")
    if model is None and _is_langchain(client, "language_models", "BaseLanguageModel"):
        model = _model_name(_read(client, "model_name")) or _model_name(_read(client, "model"))
    return model


def _model_name(value):
    """The value if it looks like a model name. Text with spaces is not one."""
    return value if isinstance(value, str) and re.fullmatch(r"[\w.:/@+-]{1,200}", value) else None


def _is_langchain(value, module, name):
    kind = _read(sys.modules.get(f"langchain_core.{module}"), name)
    return kind is not None and isinstance(value, kind)


def _tokens(func, result):
    """Input and output tokens, or None where the result does not report them."""
    client = _read(func, "__self__")
    if _is_langchain(client, "runnables", "Runnable") and not _is_langchain(result, "messages", "AIMessage"):
        return None, None  # the result may be the answer itself, with a `usage` field of its own
    usage = _read(result, "usage") or _read(result, "usage_metadata")
    input_tokens = _first_int(usage, "prompt_tokens", "input_tokens")
    if input_tokens is not None and _first_int(usage, "prompt_tokens") is None:
        # Anthropic counts the part of a prompt that is written to or read from its cache separately.
        cached = ("cache_creation_input_tokens", "cache_read_input_tokens")
        input_tokens += sum(_first_int(usage, name) or 0 for name in cached)
    return input_tokens, _first_int(usage, "completion_tokens", "output_tokens")


def _first_int(source, *names):
    for name in names:
        value = source.get(name) if isinstance(source, dict) else _read(source, name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _read(source, name):
    """An attribute, or None if it is missing or is a property that fails."""
    try:
        return getattr(source, name, None)
    except Exception:
        return None
