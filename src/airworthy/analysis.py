"""Works out which calls are AI calls and which settings apply to them.

Everything here is static. When a client cannot be traced to its constructor,
the result is marked uncertain so that rules can say "possible" or stay silent.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property

from .source import SourceFile, module_name

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.Lambda, ast.ClassDef, ast.Module)

# (package, class) -> (library, is async)
SDK_CLIENTS = {
    ("openai", "OpenAI"): ("openai", False),
    ("openai", "Client"): ("openai", False),
    ("openai", "AsyncOpenAI"): ("openai", True),
    ("openai", "AsyncClient"): ("openai", True),
    ("openai", "AzureOpenAI"): ("azure", False),
    ("openai", "AsyncAzureOpenAI"): ("azure", True),
    ("groq", "Groq"): ("groq", False),
    ("groq", "Client"): ("groq", False),
    ("groq", "AsyncGroq"): ("groq", True),
    ("groq", "AsyncClient"): ("groq", True),
    ("anthropic", "Anthropic"): ("anthropic", False),
    ("anthropic", "Client"): ("anthropic", False),
    ("anthropic", "AsyncAnthropic"): ("anthropic", True),
    ("anthropic", "AsyncClient"): ("anthropic", True),
}
# (package, class) -> (library, kind). Text models have an answer length limit by default, and
# embeddings have no answer, so only chat models need a limit to be set.
LANGCHAIN_MODELS = {
    (package, name): (library, kind)
    for package in ("langchain_openai", "langchain_community", "langchain")
    for name, library, kind in (
        ("ChatOpenAI", "openai", "chat"), ("AzureChatOpenAI", "azure", "chat"),
        ("OpenAI", "openai", "text"), ("AzureOpenAI", "azure", "text"),
        ("OpenAIEmbeddings", "openai", "embeddings"), ("AzureOpenAIEmbeddings", "azure", "embeddings"),
    )
} | {
    ("langchain_groq", "ChatGroq"): ("groq", "chat"), ("langchain_anthropic", "ChatAnthropic"): ("anthropic", "chat"),
}
# Model classes of other providers, by package. Their defaults and option names have not been checked, so the
# report only names them. In the packages below them, every class in these modules is a model.
_OTHER_MODELS = {
    "langchain_anthropic": {"AnthropicLLM"},
    "langchain_aws": {"ChatBedrock", "ChatBedrockConverse", "BedrockLLM"},
    "langchain_cohere": {"ChatCohere", "Cohere"},
    "langchain_deepseek": {"ChatDeepSeek"},
    "langchain_fireworks": {"ChatFireworks", "Fireworks"},
    "langchain_google_genai": {"ChatGoogleGenerativeAI", "GoogleGenerativeAI"},
    "langchain_google_vertexai": {"ChatVertexAI", "VertexAI"},
    "langchain_huggingface": {"ChatHuggingFace", "HuggingFaceEndpoint", "HuggingFacePipeline"},
    "langchain_mistralai": {"ChatMistralAI"},
    "langchain_ollama": {"ChatOllama", "OllamaLLM"},
    "langchain_together": {"ChatTogether", "Together"},
    "langchain_xai": {"ChatXAI"},
}
_OLDER_PACKAGES, _MODEL_MODULES = {"langchain_community", "langchain"}, {"chat_models", "llms"}
# Annotations that say "some model", without saying which.
LANGCHAIN_MODEL_TYPES = {"BaseChatModel", "BaseLanguageModel", "BaseLLM", "LanguageModelLike"}
AGENT_FACTORIES = {"create_agent", "create_react_agent"}

# Where the SDKs offer AI calls: path on the client -> method -> kind. See docs/library-defaults.md.
ANTHROPIC_APIS: dict[tuple[str, ...], dict[str, str]] = {
    ("messages",): {**dict.fromkeys(("create", "parse", "stream"), "messages"), "tool_runner": "tool runner"},
    ("messages", "batches"): {"create": "message batch"},
}
ANTHROPIC_KINDS = {kind for methods in ANTHROPIC_APIS.values() for kind in methods.values()}
_AUDIO = {"create": "audio"}
SDK_APIS: dict[tuple[str, ...], dict[str, str]] = {
    ("chat", "completions"): dict.fromkeys(("create", "parse", "stream"), "chat"),
    ("responses",): dict.fromkeys(("create", "parse", "stream"), "responses"),
    ("completions",): {"create": "completions"},
    ("threads", "runs"): {
        **dict.fromkeys(("create", "create_and_poll", "create_and_stream", "stream"), "run"),
        **dict.fromkeys(
            ("submit_tool_outputs", "submit_tool_outputs_and_poll", "submit_tool_outputs_stream"), "tool outputs"
        ),
    },
    ("threads",): dict.fromkeys(("create_and_run", "create_and_run_poll", "create_and_run_stream"), "run"),
    ("images",): dict.fromkeys(("generate", "edit", "create_variation"), "image"),
    ("audio", "speech"): _AUDIO,
    ("audio", "transcriptions"): _AUDIO,
    ("audio", "translations"): _AUDIO,
    ("embeddings",): {"create": "embeddings"},
    ("moderations",): {"create": "moderation"},
    ("videos",): {"create": "video", "create_and_poll": "video"},
    ("threads", "messages"): {},  # adding a message to an OpenAI thread runs no model
    **ANTHROPIC_APIS,
}
SDK_METHODS = {method for methods in SDK_APIS.values() for method in methods}
# The kinds that have an answer length limit, and its names, the preferred one last. Other calls would
# reject these arguments, or in Anthropic's case cannot be made without one.
SDK_TOKEN_OPTIONS = {
    "chat": ("max_tokens", "max_completion_tokens"), "responses": ("max_output_tokens",),
    "completions": ("max_tokens",), "run": ("max_completion_tokens",),
}
# Resources whose calls name a model but do not run it.
_SDK_SETUP = {"assistants", "fine_tuning", "models", "evals", "voices", "input_tokens", "client_secrets", "agents"}
# Calls that start work for a model without naming it: the last part of the path, and the method.
_STARTS_WORK = {
    ("batches", "create"), ("sessions", "create"), ("events", "send"), ("deployments", "create"),
    ("deployments", "run"), ("dreams", "create"), ("messages", "thread"),
}
_OLD_OPENAI = {"ChatCompletion", "Completion", "Image", "Embedding", "Audio", "Edit", "Moderation"}

RUN_METHODS = {
    "invoke", "ainvoke", "stream", "astream", "stream_events", "astream_events", "astream_log",
    "batch", "abatch", "batch_as_completed", "abatch_as_completed",
}
# Methods of older chains and models, and ones that are rarely called directly. Some are common words, so
# they count only on a known model or chain.
OLD_RUN_METHODS = {
    "run", "arun", "predict", "apredict", "acall", "generate", "agenerate", "predict_messages", "apredict_messages",
    "generate_prompt", "agenerate_prompt", "transform", "atransform",
}
EMBED_METHODS = {"embed_query", "embed_documents", "aembed_query", "aembed_documents"}
LAYER_METHODS = {
    "with_options", "copy", "bind", "bind_tools", "with_config", "with_retry",
    "with_fallbacks", "with_structured_output", "with_types", "with_listeners", "with_alisteners",
    "configurable_fields", "configurable_alternatives",
}
CHAT_ANTHROPIC_SETTING = "default_request_timeout"  # its own name for the timeout
PIPE_METHODS = {"pipe", "assign", "map", "pick"}  # chain methods that work like `|`
# LangChain objects that run what they are given. Others with "chain" or similar in the name need a model.
_CONTAINERS = {
    "RunnableParallel", "RunnableMap", "RunnableSequence", "RunnableBranch", "RunnableWithMessageHistory",
    "RouterRunnable", "RunnableEach", "RunnableAssign", "RunnableWithFallbacks",
}
_FUNCTION_STEPS = {"RunnableLambda", "RunnableGenerator", "RunnablePassthrough"}
LOG_WRAPPERS = {"logged_call", "logged_acall"}
# with_options, bind and similar calls followed on one client. Any before these are treated as
# options that cannot be seen, so settings they may hold are listed as "could not be checked".
MAX_LAYERS = 100
_UNSEEN_LAYER = ast.parse("unseen.with_config(**options)", mode="eval").body
assert isinstance(_UNSEEN_LAYER, ast.Call)
SUPPORTED_PACKAGES = {
    "openai", "groq", "anthropic", "langchain", "langchain_openai", "langchain_groq", "langchain_anthropic", "langgraph",
    "litellm",
}
# The functions of litellm that are checked, and whether each is async. See litellm_calls.py for its settings.
LITELLM_CALLS = {
    f"{package}.{name}": name == "acompletion"
    for package in ("litellm", "litellm.main") for name in ("completion", "acompletion")
}
# Options that send a client's calls to a server other than the provider's own.
SERVER_OPTIONS = ("base_url", "azure_endpoint", "openai_api_base", "groq_api_base")


class Also(Enum):
    """What else may be used in place of the client or model that was found."""

    PASSED_IN = "one passed in as a parameter"
    LEFT_OUT = "a parameter that no caller gives a value"
    TYPE_ONLY = "one that is only known by an annotation, which does not prove that it is sync or async"
    OTHER_SERVER = "one that uses Azure or a custom server, including the one found"
    ANOTHER = "something out of sight or of another kind, so an edit that suits what was found may not suit it"


class State(Enum):
    SET = "set"
    NONE = "explicitly None"
    MISSING = "missing"
    UNKNOWN = "cannot tell"


@dataclass
class Target:
    """What an expression resolves to: a client, chat model, chain or agent."""

    api: str  # sdk | langchain | agent | executor | graph
    library: str = "unknown"  # openai | azure | groq | anthropic | unknown
    is_async: bool | None = None  # None when it is not known, or may be either
    origin: ast.Call | None = None
    module: "Module | None" = None
    layers: tuple[ast.Call, ...] = ()
    certain: bool = True
    piped_after: int | None = None  # how many layers were applied before it joined a chain
    kind: str = "chat"  # of a LangChain model: chat | text | embeddings
    partly_hidden: bool = False  # the same chain seems to use another model, which is out of sight
    also: frozenset[Also] = frozenset()
    unsupported: frozenset[str | None] = frozenset()  # see _Found

    @property
    def other_models(self) -> frozenset[str]:
        """The unsupported model classes it is made with, or none if another model may be used too."""
        return frozenset() if None in self.unsupported else self.unsupported

    @property
    def answers(self) -> bool:
        """Whether it can be a step of a chain that asks an AI model."""
        return self.api != "sdk" and self.kind != "embeddings"

    @property
    def has_fallbacks(self) -> bool:
        return any(attr_name(c) == "with_fallbacks" for c in self.layers)


@dataclass(eq=False)  # compared by identity, so calls can be dictionary keys
class AICall:
    module: "Module"
    node: ast.Call
    func: ast.expr
    args: list[ast.expr]
    target: Target
    kind: str  # langchain, or one of the kinds in SDK_APIS
    wrapper: str | None = None  # logged | thread
    stream_in_options: bool = False  # a ** dictionary may ask for a stream, as far as it can be followed

    @property
    def method(self) -> str:
        """The method that runs the call, or "" for a chain that is called directly, as in `self.chain(...)`."""
        name = self.func.attr if isinstance(self.func, ast.Attribute) else ""
        return name if name in SDK_METHODS | RUN_METHODS | OLD_RUN_METHODS | EMBED_METHODS else ""

    @property
    def settings(self) -> list[ast.Call]:
        """Calls that can set options, the most specific first."""
        layers = [self.node, *reversed(self.target.layers)]
        return layers + ([self.target.origin] if self.target.origin else [])

    @cached_property
    def streaming(self) -> bool:
        """Whether the answer is streamed, or may be because a flag decides at run time."""
        flag = self._stream_flag
        if flag is not None and not isinstance(flag, ast.Constant):
            return True
        return self.stream_in_options or self.visibly_streams

    @property
    def visibly_streams(self) -> bool:
        if "stream" in self.method or "transform" in self.method:
            return True
        if any(isinstance(n, ast.Attribute) and n.attr == "with_streaming_response" for n in ast.walk(self.func)):
            return True
        flag = self._stream_flag
        return isinstance(flag, ast.Constant) and bool(flag.value)

    @cached_property
    def _stream_flag(self) -> ast.expr | None:
        """The stream argument, given directly or in a ** dictionary written in this file."""
        for item in self.node.keywords:
            if item.arg == "stream":
                return item.value
            if item.arg is None:
                flag = _stream_entry([item.value]) or self.module.stream_entry(item.value)
                if flag is not None:
                    return flag
        return None


@dataclass(frozen=True)
class Unfollowed:
    """A use of AI that cannot be followed, and the rules that could not be applied to it."""

    module: "Module"
    node: ast.expr | ast.stmt
    rules: tuple[int, ...]
    reason: str


SAFEGUARDS = (1, 2, 3, 4)  # the rules about single calls: timeout, failures, answer length and logging
_NOT_TRACED = "the model, chain or agent run here could not be followed"
_NO_MODEL = "the model inside this agent could not be traced to where it is created"
_OTHER_MODEL = "this chain also seems to use a model that could not be traced to where it is created"
_HANDED_ON = "this AI call is handed to other code to run, which is not followed"
_OTHER_API = "this part of the AI library is not covered"
_OLD_API = "this is the OpenAI library's interface from before version 1, which is not covered"
_MAYBE_SDK = "this looks like an OpenAI, Groq or Anthropic call, but the client could not be traced"
_OTHER_PROVIDER = "this agent's model could not be matched to OpenAI, Groq or Anthropic, so its settings were not checked"
_UNUSUAL = "this file uses a supported AI library, but no AI call in it could be followed"


def not_supported(names: frozenset[str]) -> str:
    """Says that model classes are not covered, or "" if there are none."""
    if not names:
        return ""
    are = "are not supported model classes" if len(names) > 1 else "is not a supported model class"
    return f"{' and '.join(sorted(names))} {are}, so this was not checked"


def _stream_entry(values: list[ast.AST]) -> ast.expr | None:
    for value in values:
        for key, flag in zip(value.keys, value.values) if isinstance(value, ast.Dict) else ():
            if isinstance(key, ast.Constant) and key.value == "stream":
                return flag
    return None


@dataclass(eq=False)  # compared by identity, so bindings can be dictionary keys
class Binding:
    """The values one name or `self.x` is given in one scope, in the order the code gives them."""

    module: "Module"
    scope: ast.AST
    name: str
    values: list[ast.AST]
    index: dict[ast.AST, int] = field(init=False)
    _may_hold: dict[str, bool] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.index = {value: i for i, value in enumerate(self.values)}

    @cached_property
    def stream_entry(self) -> ast.expr | None:
        return _stream_entry(self.values)

    def may_hold(self, key: str) -> bool:
        """Whether one of the values is a dictionary with this key, or something else."""
        if key not in self._may_hold:
            self._may_hold[key] = any(
                not isinstance(value, ast.Dict) or dict_value(value, key) is not State.MISSING for value in self.values
            )
        return self._may_hold[key]

    def before(self, node: ast.AST) -> int | None:
        """How many values come before the one that `node` helps to work out, if it does.

        In `chain = chain | step`, the inner `chain` can only be one of the earlier values.
        """
        value = self.module.within.get(node)
        while value is not None:
            if value in self.index:
                return self.index[value]
            value = self.module.within.get(self.module.parents[value])
        return None


@dataclass(eq=False)
class Module:
    source: SourceFile
    dotted: str
    nodes: list[ast.AST] = field(default_factory=list)  # every node, outer ones first
    parents: dict[ast.AST, ast.AST] = field(default_factory=dict)
    scopes: dict[ast.AST, ast.AST] = field(default_factory=dict)  # the nearest enclosing scope
    within: dict[ast.AST, ast.AST] = field(default_factory=dict)  # the assigned value a node is part of
    imports: dict[str, str] = field(default_factory=dict)
    import_options: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    bindings: dict[tuple[ast.AST, str], list[ast.AST]] = field(
        default_factory=lambda: defaultdict(list)
    )
    # Names also given values that are not followed, such as loop variables.
    opaque: set[tuple[ast.AST, str]] = field(default_factory=set)
    # For those names, what a loop takes the values from: `tools` for `for t in tools`, or None if it is not clear.
    looped: dict[tuple[ast.AST, str], list[ast.expr | None]] = field(default_factory=lambda: defaultdict(list))
    # Functions that declare a name global or nonlocal -> the scope that owns it, and the reverse.
    shared: dict[tuple[ast.AST, str], ast.AST] = field(default_factory=dict)
    sharers: dict[tuple[ast.AST, str], list[ast.AST]] = field(default_factory=lambda: defaultdict(list))
    annotations: set[ast.AST] = field(default_factory=set)
    # What each function returns, not counting functions inside it. None stands for a yield.
    returned: dict[ast.AST, list[ast.expr | None]] = field(default_factory=lambda: defaultdict(list))
    defined: dict[tuple[ast.AST, str], list[ast.AST]] = field(default_factory=lambda: defaultdict(list))  # functions
    class_defs: dict[tuple[ast.AST, str], list[ast.AST]] = field(default_factory=lambda: defaultdict(list))
    _found: dict[tuple[ast.AST, str], Binding | None] = field(default_factory=dict)
    _init_calls: dict[ast.ClassDef, int] = field(default_factory=dict)
    _uses: dict[ast.AST | None, dict[str, list[ast.Name]]] = field(default_factory=dict)

    @property
    def rel(self) -> str:
        return self.source.rel

    @property
    def tree(self) -> ast.Module:
        assert self.source.tree is not None
        return self.source.tree

    def ancestors(self, node: ast.AST):
        while node in self.parents:
            node = self.parents[node]
            yield node

    def scope(self, node: ast.AST) -> ast.AST:
        return self.scopes.get(node, self.tree)

    def enclosing(self, node: ast.AST):
        """The scopes around a node, from the inside out."""
        while node in self.scopes:
            node = self.scopes[node]
            yield node

    def function(self, node: ast.AST) -> ast.AST | None:
        return next((s for s in self.enclosing(node) if isinstance(s, FUNCTIONS)), None)

    def owner(self, expr: ast.AST) -> ast.ClassDef | None:
        """The class that `self.x` or `cls.x` belongs to."""
        if (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.value, ast.Name)
            and expr.value.id in ("self", "cls")
        ):
            return next((s for s in self.enclosing(expr) if isinstance(s, ast.ClassDef)), None)
        return None

    def qualname(self, expr: ast.AST) -> str | None:
        """The imported dotted name an expression refers to, following aliases."""
        names = []
        while isinstance(expr, ast.Attribute):
            names.append(expr.attr)
            expr = expr.value
        base = self.imports.get(expr.id) if isinstance(expr, ast.Name) else None
        return ".".join([base, *reversed(names)]) if base else None

    def origins(self, expr: ast.AST) -> list[str]:
        """Every imported name an expression may refer to, as `try: from a import x`, else from b."""
        names = []
        while isinstance(expr, ast.Attribute):
            names.append(expr.attr)
            expr = expr.value
        options = self.import_options.get(expr.id, ()) if isinstance(expr, ast.Name) else ()
        return [".".join([base, *reversed(names)]) for base in sorted(options)]

    def definitions(self, name: ast.Name, classes: bool = False) -> list[ast.AST]:
        """The functions, or classes, with this name in the nearest scope that has one."""
        defined = self.class_defs if classes else self.defined
        return next((d for s in self._visible_scopes(name) if (d := defined.get((s, name.id)))), [])

    def binding_in(self, scope: ast.AST, name: str) -> Binding | None:
        """What a scope gives a name. In a class, `self.x` also covers `x` set in the class body."""
        key = (scope, name)
        if key not in self._found:
            values = self.bindings.get(key, [])
            if name.startswith("self."):
                values = [*self.bindings.get((scope, name[len("self."):]), []), *sorted(values, key=self._after_init)]
            self._found[key] = Binding(self, scope, name, values) if values else None
        return self._found[key]

    def _after_init(self, value: ast.AST) -> bool:
        return getattr(self.function(value), "name", "") != "__init__"

    def last_init_call(self, owner: ast.ClassDef) -> int:
        """The last line of a class's __init__ that runs the __init__ of a base class, or 0."""
        if owner not in self._init_calls:
            made = method_of(owner, "__init__")
            calls = [n for n in ast.walk(made) if isinstance(n, ast.Call)] if made is not None else []
            self._init_calls[owner] = max((c.lineno for c in calls if attr_name(c) == "__init__"), default=0)
        return self._init_calls[owner]

    def _visible_scopes(self, expr: ast.Name):
        nearest = True
        for scope in self.enclosing(expr):
            is_class = isinstance(scope, ast.ClassDef)
            if nearest and is_class and self._in_header(expr, scope):
                continue  # such as a base class, which is looked up around the class and not in it
            if nearest or not is_class:  # methods do not see class bodies
                yield scope
            nearest = False

    def _in_header(self, node: ast.AST, owner: ast.ClassDef) -> bool:
        while self.parents[node] is not owner:
            node = self.parents[node]
        return not isinstance(node, ast.stmt)

    def binding(self, expr: ast.AST) -> Binding | None:
        """What a name or `self.x` refers to, as seen from where it is used."""
        if isinstance(expr, ast.Attribute):
            owner = self.owner(expr)
            return self.binding_in(owner, "self." + expr.attr) if owner is not None else None
        if isinstance(expr, ast.Name):
            for scope in self._visible_scopes(expr):
                found = self.binding_in(scope, expr.id)
                if found is not None:
                    return found
        return None

    def lookup(self, expr: ast.AST) -> list[ast.AST]:
        """Values assigned to a name or `self.x`, in the order the code gives them."""
        found = self.binding(expr)
        return found.values if found is not None else []

    def stream_entry(self, expr: ast.AST) -> ast.expr | None:
        found = self.binding(expr)
        return found.stream_entry if found is not None else None

    def partly_hidden(self, expr: ast.AST) -> bool:
        """Whether a name may also hold a value that is not followed, such as a loop variable."""
        return bool(self._hidden_keys(expr))

    def looped_over(self, expr: ast.AST) -> list[ast.expr | None]:
        """What a name with hidden values is taken from: `tools` for the `t` of `for t in tools`."""
        return [holder for key in self._hidden_keys(expr) for holder in self.looped[key]]

    def _hidden_keys(self, expr: ast.AST) -> set[tuple[ast.AST, str]]:
        if isinstance(expr, ast.Attribute):
            owner = self.owner(expr)
            return {(owner, "self." + expr.attr), (owner, expr.attr)} & self.opaque
        if isinstance(expr, ast.Name):
            for scope in self._visible_scopes(expr):
                if (scope, expr.id) in self.opaque:
                    return {(scope, expr.id)}
                if (scope, expr.id) in self.bindings:
                    break
        return set()

    def uses(self, function: ast.AST | None) -> dict[str, list[ast.Name]]:
        """Where each name is read inside a function or, without one, anywhere in the file."""
        if function not in self._uses:
            names: dict[str, list[ast.Name]] = defaultdict(list)
            for node in ast.walk(function or self.tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    names[node.id].append(node)
            self._uses[function] = names
        return self._uses[function]

    @cached_property
    def refilled(self) -> set[str]:
        """Names of dictionaries that are changed after they are made, as in `options["base_url"] = url`."""
        found = set()
        for node in self.nodes:
            if isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
                found.add(_last_name(node.value))
            elif isinstance(node, ast.Attribute) and node.attr in ("update", "setdefault"):
                found.add(_last_name(node.value))
            elif isinstance(node, ast.AugAssign):
                found.add(_last_name(node.target))
        return found

    @cached_property
    def shared_values(self) -> set[Binding]:
        """Names whose value other code may change, because it is passed on, given another name or global."""
        found = {self.binding_in(*key) for key in self.sharers}
        for node in self.nodes:
            if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
                continue
            parent = self.parents[node]
            call = self.parents[parent] if isinstance(parent, ast.keyword) and parent.arg is not None else parent
            passed_on = isinstance(call, ast.Call) and node is not call.func and attr_name(call) not in _ONLY_READ
            if passed_on or isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                found.add(self.binding(node))
        return found - {None}

    @cached_property
    def captured(self) -> set[str]:
        """Names that `except ... as x` or a `case` pattern fills in, which are not kept as bindings."""
        kinds = (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)
        found = {n.name for n in self.nodes if isinstance(n, kinds)}
        return found | {n.rest for n in self.nodes if isinstance(n, ast.MatchMapping)}

    def method(self, expr: ast.AST) -> ast.AST | None:
        """The function behind `self.name`, when the same class defines it."""
        owner = self.owner(expr)
        return method_of(owner, expr.attr) if owner is not None else None


# Functions that do not change what they are given.
_ONLY_READ = {"print", "len", "str", "repr", "dumps", "debug", "info", "warning", "error", "exception"}


def method_of(owner: ast.ClassDef, name: str) -> ast.AST | None:
    return next((n for n in owner.body if isinstance(n, FUNCTIONS) and n.name == name), None)


def attr_name(call: ast.Call) -> str:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


def is_none(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def given(call: ast.Call, names: tuple[str, ...]) -> ast.expr | None:
    """The value of an option on one call, under any of its names. One that is not None comes first."""
    values = [v for v in (keyword(call, name) for name in names) if v is not None]
    return next((v for v in values if not is_none(v)), values[0] if values else None)


def setting(call: ast.Call, names: tuple[str, ...]) -> State:
    """State of an option on one call."""
    value = given(call, names)
    if value is not None:
        return State.NONE if is_none(value) else State.SET
    if any(k.arg is None for k in call.keywords):
        return State.UNKNOWN
    return State.MISSING


def dict_value(node: ast.AST | None, key: str) -> State:
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and k.value == key:
                return State.NONE if is_none(v) else State.SET
        return State.UNKNOWN if None in node.keys else State.MISSING
    if isinstance(node, ast.Call):  # dict(...) or RunnableConfig(...)
        return setting(node, (key,))
    return State.UNKNOWN


def literal_text(node: ast.AST | None) -> str | None:
    """The fixed text in a string, f-string or joined strings."""
    parts: list[str] = []
    found = False
    pending = [node]
    while pending:  # not recursive, because generated code can join thousands of strings
        node = pending.pop()
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found = True
            parts.append(node.value)
        elif isinstance(node, ast.JoinedStr):
            found = True
            pending += reversed(node.values)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending += [node.right, node.left]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            found = True
            pending.append(node.left)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("format", "strip", "join"):
                pending.append(node.func.value)
            elif node.func.attr == "dedent" and node.args:
                pending.append(node.args[0])
    return "".join(parts) if found else None


def build_module(source: SourceFile) -> Module:
    dotted = module_name(source.rel)
    is_package = dotted == "__init__" or dotted.endswith(".__init__")
    if is_package:
        dotted = dotted[: -len("__init__")].rstrip(".")
    module = Module(source, dotted)
    package = dotted.split(".") if is_package else dotted.split(".")[:-1]
    module.nodes.append(module.tree)
    for node in module.nodes:  # grows as it goes
        scope = node if isinstance(node, SCOPES) else module.scope(node)
        assigned = [value for _, value in _assignments(node)]
        inside = module.within.get(node)
        for child in ast.iter_child_nodes(node):
            module.nodes.append(child)
            module.parents[child] = node
            module.scopes[child] = scope
            part_of = child if child in assigned else inside
            if part_of is not None:
                module.within[child] = part_of
    for node in module.nodes:
        _record_imports(module, node, package)
        if not _stands_in_for_import(module, node, package):
            _record_bindings(module, node)
    for values in module.bindings.values():
        values.sort(key=lambda v: (v.lineno, v.col_offset))
    for node in module.nodes:
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            _record_shared(module, node)
        elif isinstance(node, ast.Return) and node.value is not None:
            module.returned[module.scope(node)].append(node.value)
        elif isinstance(node, (ast.Yield, ast.YieldFrom)):
            module.returned[module.scope(node)].append(None)
        elif isinstance(node, FUNCTIONS):
            module.defined[(module.scope(node), node.name)].append(node)
        elif isinstance(node, ast.ClassDef):
            module.class_defs[(module.scope(node), node.name)].append(node)
    return module


def _record_imports(module: Module, node: ast.AST, package: list[str]) -> None:
    for name, origin in _imported_names(node, package):
        module.imports[name] = origin
        module.import_options[name].add(origin)


def _imported_names(node: ast.AST, package: list[str]):
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = alias.name.split(".")[0]
            yield (alias.asname, alias.name) if alias.asname else (root, root)
    elif isinstance(node, ast.ImportFrom):
        base = node.module or ""
        if node.level:
            parents = package[: len(package) - (node.level - 1)]
            base = ".".join([*parents, *([base] if base else [])])
        for alias in node.names:
            origin = f"{base}.{alias.name}".lstrip(".")
            if node.level and origin.partition(".")[0] in SUPPORTED_PACKAGES:
                origin = "." + origin  # the project's own openai.py, not the library
            yield alias.asname or alias.name, origin


_NOT_INSTALLED = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


def _stands_in_for_import(module: Module, node: ast.AST, package: list[str]) -> bool:
    """Whether this is the None of `except ImportError: litellm = None`, after a `try` that imports the name.

    None is never called, so what is done with the name is done with the library.
    """
    if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is None):
        return False
    handler = module.parents[node]
    if not isinstance(handler, ast.ExceptHandler):
        return False
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    if not any(t is None or isinstance(t, ast.Name) and t.id in _NOT_INSTALLED for t in types):
        return False
    imported = {name for tried in module.parents[handler].body for name, _ in _imported_names(tried, package)}
    return all(isinstance(target, ast.Name) and target.id in imported for target in node.targets)


def _assignments(node: ast.AST) -> list[tuple[ast.AST, ast.AST]]:
    """Pairs of (target, value). An annotation counts as a value, because it gives the type."""
    if isinstance(node, ast.Assign):
        return [(target, node.value) for target in node.targets]
    if isinstance(node, ast.AnnAssign):
        return [(node.target, v) for v in (node.annotation, node.value) if v is not None]
    if isinstance(node, ast.NamedExpr):
        return [(node.target, node.value)]
    if isinstance(node, ast.withitem) and node.optional_vars is not None:
        return [(node.optional_vars, node.context_expr)]
    return []


def _record_bindings(module: Module, node: ast.AST) -> None:
    if isinstance(node, ast.AnnAssign):
        module.annotations.add(node.annotation)
    elif isinstance(node, (*FUNCTIONS, ast.Lambda)):
        spec = node.args
        for arg in [*spec.posonlyargs, *spec.args, *spec.kwonlyargs, spec.vararg, spec.kwarg]:
            if arg is not None:
                # An unannotated parameter still hides a module-level name.
                module.bindings[(node, arg.arg)].append(arg.annotation or arg)
                if arg.annotation is not None:
                    module.annotations.add(arg.annotation)
    elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Store):
        parent = module.parents[node]
        key = _binding_key(module, node)
        if key is not None and not any(target is node for target, _ in _assignments(parent)):
            module.opaque.add(key)
            module.looped[key].append(_looped_items(module, node))
    for target, value in _assignments(node):
        key = _binding_key(module, target)
        if key is not None:
            module.bindings[key].append(value)


def _looped_items(module: Module, target: ast.AST) -> ast.expr | None:
    """The collection that a loop goes through to fill in a variable, such as `tools` for enumerate(tools)."""
    places: list[int] = []  # where the variable is in what the loop unpacks, from the outside in
    parent = module.parents[target]
    while isinstance(parent, (ast.Tuple, ast.List)):
        places.insert(0, parent.elts.index(target))
        target, parent = parent, module.parents[parent]
    if not isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)):
        return None
    expr = parent.iter
    while isinstance(expr, ast.Call):
        name = attr_name(expr)
        if name == "zip" and places and places[0] < len(expr.args):
            expr = expr.args[places.pop(0)]
            continue
        if name not in _SAME_ITEMS or not (isinstance(expr.func, ast.Attribute) or expr.args):
            break
        if name in ("enumerate", "items"):
            places = places[1:]
        expr = expr.func.value if isinstance(expr.func, ast.Attribute) else expr.args[0]
    return expr


_SAME_ITEMS = {"enumerate", "list", "tuple", "set", "sorted", "reversed", "iter", "values", "items", "copy"}


def _items_name(expr: ast.AST | None) -> str:
    """The name of a collection: "tools" for state["tools"] or get_tools(), and "tool" for tool_map."""
    while isinstance(expr, (ast.Await, ast.Subscript)):
        if isinstance(expr, ast.Subscript) and _text_key(expr.slice):
            return _text_key(expr.slice)
        expr = expr.value
    if isinstance(expr, ast.Call):
        return attr_name(expr)
    return re.sub(r"_?(map|dict|list|registry|lookup|table)$", "", _last_name(expr), flags=re.IGNORECASE)


def _text_key(key: ast.expr) -> str:
    return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else ""


def _binding_key(module: Module, target: ast.AST) -> tuple[ast.AST, str] | None:
    if isinstance(target, ast.Name):
        return module.scope(target), target.id
    owner = module.owner(target)
    return (owner, "self." + target.attr) if owner is not None else None


def _record_shared(module: Module, node: ast.Global | ast.Nonlocal) -> None:
    user = module.scope(node)
    for name in node.names:
        owner: ast.AST | None = module.tree
        if isinstance(node, ast.Nonlocal):
            owner = next((s for s in module.enclosing(user) if (s, name) in module.bindings), None)
        if owner is not None and owner is not user and (user, name) in module.bindings:
            module.shared[(user, name)] = owner
            module.sharers[(owner, name)].append(user)


@dataclass(frozen=True)
class _Found:
    """What is known about the value of an expression.

    `modes` holds whether it may be async: True, False, or None for a possible value that could
    not be followed. With no target, empty modes mean that it is certainly not a client.
    """

    target: Target | None = None
    kinds: frozenset = frozenset()
    modes: frozenset = frozenset()
    declared: bool = False  # an annotation gives the type, so values out of sight must match it
    hidden: int = 0  # with no target, how likely it is to run an AI model that is out of sight
    also: frozenset[Also] = frozenset()  # the same as on the target, if there is one
    # Model classes of providers that are not supported, which the code makes here. None stands for another model
    # that is out of sight. This is also the same as on the target.
    unsupported: frozenset[str | None] = frozenset()

    @staticmethod
    def of(target: Target) -> "_Found":
        modes = frozenset({target.is_async}) if target.api == "sdk" else frozenset()
        return _Found(
            target, frozenset({(target.api, target.library)}), modes, also=target.also, unsupported=target.unsupported,
        )

    @property
    def out_of_sight(self) -> bool:
        """Whether it may be a model that is made where the code does not show it."""
        if self.unsupported or Also.PASSED_IN in self.also:
            return not self.unsupported
        untraced = self.target is not None and self.target.answers and self.target.origin is None and not self.declared
        return (untraced or None in self.modes) and Also.LEFT_OUT not in self.also

    def naming(self, unsupported: frozenset[str | None]) -> "_Found":
        if self.unsupported == unsupported:
            return self
        target = replace(self.target, unsupported=unsupported) if self.target is not None else None
        return replace(self, target=target, unsupported=unsupported)

    def merge(self, other: "_Found", target: Target | None) -> "_Found":
        also = self.also | other.also
        return _Found(
            replace(target, also=also) if target is not None and target.also != also else target,
            self.kinds | other.kinds, self.modes | other.modes, self.declared or other.declared,
            max(self.hidden, other.hidden) if target is None else 0, also,
            target.unsupported if target is not None else frozenset(),
        ).naming(_unsupported_in([self, other]))

    def then(self, later: "_Found", always: bool = False) -> "_Found":
        """The effect of a later assignment to the same name. `always` means that no path avoids it."""
        # A constructor says more about the settings than an annotation does.
        keep = later.target is None or (
            later.target.origin is None and self.target is not None and self.target.origin is not None
        )
        if always and (self.target is None or not keep):
            return replace(self, also=frozenset()).merge(later, later.target).naming(later.unsupported)
        return self.merge(later, self.target if keep else later.target)

    def otherwise(self, other: "_Found") -> "_Found":
        """Another possible value, such as a second return statement."""
        return self.merge(other, self.target or other.target)

    def either(self, other: "_Found") -> "_Found":
        """One of the options in `a or b`. One with a constructor says the most about the settings."""
        targets = [found.target for found in (self, other) if found.target is not None]
        made = next((target for target in targets if target.origin is not None), None)
        merged = self.merge(other, made or self.target or other.target)
        unseen = [target for target in targets if target.origin is None]
        if made is None or not unseen:
            return merged
        marks = {Also.TYPE_ONLY}
        if not all(target.also & {Also.PASSED_IN, Also.LEFT_OUT} for target in unseen):
            marks.add(Also.PASSED_IN)  # such as a typed field, so its settings are out of sight
        return merged.merge(_Found(also=frozenset(marks)), merged.target)

    def updated(self, new: "_Found", keep: bool) -> "_Found":
        """A better answer to the same question. Certainty is only ever lost, so this comes to an end."""
        if self.target is None or new.target is None:
            return self.merge(new, self.target or new.target)
        return self.merge(new, replace(
            self.target if keep else new.target,
            certain=self.target.certain and new.target.certain,
            is_async=self.target.is_async if self.target.is_async == new.target.is_async else None,
        ))

    def beside(self, other: "_Found") -> "_Found":
        """The same value, given what else may be in its place. Its settings are still the ones seen here."""
        settled = self.settled()
        if settled.unsupported and other != _NOTHING:
            settled = settled.naming(settled.unsupported | {None})
        if settled.target is None:
            return settled
        is_sdk = settled.target.api == "sdk"
        also = other.also & {Also.ANOTHER, Also.OTHER_SERVER}
        if Also.PASSED_IN in other.also or any((api == "sdk") != is_sdk for api, _ in other.kinds):
            also |= {Also.ANOTHER}
        return settled.merge(_Found(modes=other.modes if is_sdk else frozenset(), also=also), settled.target).settled()

    def settled(self) -> "_Found":
        """One answer for all the possible values, less certain if they differ."""
        trusted = self.declared and None in self.modes
        modes = self.modes - {None} if trusted else self.modes
        also = self.also - {Also.ANOTHER} if trusted else self.also
        if self.target is None:
            return replace(
                _UNKNOWN if modes else _NOTHING, hidden=self.hidden, also=also, unsupported=self.unsupported,
            )
        certain = self.target.certain and len(self.kinds) == 1 and not modes >= {True, False}
        unproven = also & {Also.TYPE_ONLY, Also.ANOTHER}
        is_async = next(iter(modes)) if len(modes) == 1 and not unproven else None
        return _Found.of(replace(self.target, certain=certain, is_async=is_async, also=also))

    def unsure(self) -> "_Found":
        """The same, but not certain to be the value in use."""
        return _Found.of(replace(self.target, certain=False)) if self.target else self

    def named(self, name: str) -> "_Found":
        """The same, with the name taken into account if the value itself says nothing."""
        if self.target is not None or not (self.modes or self.hidden):
            return self
        return replace(self, hidden=_suggests_model(name, self.hidden))


UNLIKELY, POSSIBLE, LIKELY = range(3)  # values of `hidden`
_NOTHING = _Found()
_UNKNOWN = _Found(modes=frozenset({None}), hidden=POSSIBLE, also=frozenset({Also.ANOTHER}))
_OWN_OBJECT = _Found(also=frozenset({Also.ANOTHER}))  # from a class of the project, so not a client or model
_PASSED_IN = _Found(also=frozenset({Also.PASSED_IN}))
_LEFT_OUT = _Found(also=frozenset({Also.LEFT_OUT}))
_DECLARED = _Found(hidden=POSSIBLE)  # given no value where it is declared, so another class must give it one


def _unsupported_in(parts: list[_Found]) -> frozenset[str | None]:
    """The unsupported models among some values, with None if another of the values may be a model out of sight."""
    names = frozenset().union(*(part.unsupported for part in parts))
    return names | {None} if names and any(part.out_of_sight for part in parts) else names


def _any_of(options: list[_Found]) -> _Found:
    """What other values may be in a place where a client or model was found, for _Found.beside."""
    result = _NOTHING
    for option in options:
        result = result.merge(option if option.target is not None else _UNKNOWN, None)
    return result


def _together(steps: list[_Found]) -> _Found:
    """Steps that all run, as in a chain. The first model found stands for the whole."""
    models = [s.target for s in steps if s.target is not None and s.target.answers]
    likely = any(s.target is None and s.hidden == LIKELY for s in steps)
    # Every step runs, so one that is not likely to be a model leaves no doubt about the others.
    unsupported = _unsupported_in([s for s in steps if s.target is not None or s.unsupported or s.hidden == LIKELY])
    if not models:
        return replace(
            _UNKNOWN, hidden=max((s.hidden for s in steps if s.target is None), default=UNLIKELY),
            unsupported=unsupported,
        )
    first, *others = models
    return _Found.of(replace(
        first,
        piped_after=len(first.layers) if first.piped_after is None else first.piped_after,
        partly_hidden=likely or first.partly_hidden or any(o.partly_hidden or o.origin is None for o in others),
        unsupported=unsupported,
    ))


_MODEL_WORDS = {"llm", "model", "chat", "chain", "agent", "assistant", "qa", "rag"}
_OTHER_WORDS = {
    "retriever", "prompt", "template", "parser", "tool", "store", "vectorstore", "loader", "splitter", "embedding",
    "embedder", "index", "formatter", "context", "question", "query", "input", "output", "history", "memory",
    "message", "document", "doc", "text", "getter", "itemgetter", "name", "id", "key", "type", "kwargs", "config",
    "params", "options", "schema", "state", "middleware", "checkpointer", "saver", "callback", "handler", "self", "cls",
}


def _main_word(name: str) -> str:
    """What a name is about: "llm" for llm_with_tools, or "chain" for ragChain."""
    words = [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)]
    joins = [i for i, word in enumerate(words) if word in ("with", "by", "for", "from") and i]
    words = words[:joins[0]] if joins else words
    return words[-1] if words else ""


def _suggests_model(name: str, otherwise: int) -> int:
    """How likely a name such as rag_chain or llm_with_tools is to stand for something that runs a model."""
    last = _main_word(name)
    if last in _MODEL_WORDS or last.removesuffix("s") in _MODEL_WORDS:
        return LIKELY
    return UNLIKELY if last in _OTHER_WORDS or last.removesuffix("s") in _OTHER_WORDS else otherwise


_TOOL_WORDS = {"tool", "tools"}


def _suggests_item(name: str, otherwise: int) -> int:
    """The same, for a collection. Only tools rule a model out, because one named `options` can hold anything."""
    found = _suggests_model(name, otherwise)
    return found if found != UNLIKELY or _main_word(name) in _TOOL_WORDS else otherwise


_NEVER_CLIENTS = (
    ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.SetComp,
    ast.DictComp, ast.GeneratorExp, ast.Compare, ast.Lambda,
)
_NOT_OURS = "an object that is not from a class of the project"
# Class decorators that leave the methods written in the class as they are.
_PLAIN_CLASS_DECORATORS = {"dataclass", "final", "runtime_checkable", "total_ordering"}
_TYPE_WORDS = {"typing", "t", "Optional", "Union", "Annotated", "Final", "ClassVar"}
_PLAIN_TYPES = {"str", "int", "float", "bool", "bytes", "dict", "list", "tuple", "set", "Dict", "List"}
# Base classes, and metaclasses, that give their classes no client, and the packages they come from.
_PLAIN_BASES = {"object", "ABC", "ABCMeta", "Protocol", "Generic", "BaseModel", "TypedDict", "Enum"}
_PLAIN_PACKAGES = {"abc", "enum", "langchain_core", "pydantic", "typing", "typing_extensions"}
# Functions that set an attribute, given an object, a name and a value: setattr, object.__setattr__, patch.object.
_SETTERS = {"setattr", "__setattr__", "object"}


# Asks one of the questions below, given as a method and its arguments.
_Ask = Callable[..., _Found]
# A base class that gives a value: its file, the class, what it assigns, or else the method.
_Provider = tuple[Module, ast.AST, "Binding | None", "ast.AST | None"]
_MAX_BASES = 100  # classes looked at above one class, before giving up
# Something that another class or other code gives an attribute: its file, and a value or the method that returns it.
_Rival = tuple[Module, ast.AST]
# For a call of a project function, what that returns, or None if it cannot be seen.
_Results = Callable[[Module, ast.expr], list[tuple[Module, ast.AST]] | None]
# How often the target of one question may change while a cycle is worked out.
_MAX_CHANGES = 8


class Project:
    def __init__(self, sources: list[SourceFile]):
        self.modules = [build_module(s) for s in sources if s.tree is not None]
        self.app_modules = [m for m in self.modules if not m.source.is_test]
        # The folders around the project, because `from shop.clients import x` works inside `shop` too.
        self._around = _folders_around(sources)
        self._by_suffix: dict[str, list[Module]] = defaultdict(list)
        for module in self.modules:
            parts = module.dotted.split(".")
            for start in range(len(parts)):
                self._by_suffix[".".join(parts[start:])].append(module)
        self.functions: dict[str, list[tuple[Module, ast.AST]]] = defaultdict(list)
        self.classes: dict[ast.ClassDef, Module] = {}  # including those in tests
        self.classes_named: dict[str, list[ast.ClassDef]] = defaultdict(list)
        # Classes to the ones they are or may be based on, and the reverse.
        self._above: dict[ast.ClassDef, set[ast.ClassDef]] = defaultdict(set)
        self._below: dict[ast.ClassDef, set[ast.ClassDef]] = defaultdict(set)
        self._open_classes: set[ast.ClassDef] = set()  # those with a base that could not be followed
        self._loose_classes: set[ast.ClassDef] = set()  # those with a base that may be any class of the project
        self._families: dict[ast.ClassDef, set[ast.ClassDef]] = {}
        self._lines: dict[ast.ClassDef, set[ast.ClassDef]] = {}
        self._rivals: dict[tuple[ast.ClassDef, str], tuple[list[_Rival], bool]] = {}
        # Module-level names and class attributes that other code assigns to, as in `shared.client = x`.
        self.set_from_outside: set[tuple[ast.AST, str]] = set()
        # Attributes that other code gives objects, by name: where, the value if it can be seen, and the classes
        # the object may be from, or None if that is not known. The name is None if it is worked out as the code runs.
        self._given_later: dict[str | None, list[tuple[Module, ast.AST | None, set[ast.ClassDef] | None]]] = (
            defaultdict(list)
        )
        # The clients that count while a question is answered. For a call in OpenAI's style, an Anthropic client is
        # an object like any other, and the reverse, because an app may keep either one under the same name.
        self._sdk = "openai"
        self._answers_for: dict[str, dict[tuple, _Found]] = defaultdict(dict)
        self._base_classes: dict[ast.ClassDef, list[tuple[Module, ast.AST] | None]] = {}
        self._provided: dict[tuple[ast.ClassDef, str], list[_Provider]] = {}
        self._runs: dict[ast.expr, set[ast.AST | str | None]] = {}  # the methods that each call may run
        self._runs_below: dict[tuple[ast.ClassDef, str], set[ast.AST | None]] = {}
        self._graphs: dict[Binding | ast.AST, Module | None] = {}  # where each StateGraph is made
        # Answers kept by the rules in call_rules.py, so that shared code is judged once.
        self.caller_handling: dict[tuple[ast.AST, int], int] = {}
        self.decorator_handling: dict[tuple[ast.AST, type], int | None] = {}
        self.leaving: set[ast.AST] | None = None
        self.callers: dict[str, list[tuple[Module, ast.Call]]] = defaultdict(list)
        self._calls_in_tests: dict[str, list[ast.Call]] = defaultdict(list)
        self.constructors: list[Target] = []
        self.agents: list[Target] = []
        self.calls: list[AICall] = []
        self.unfollowed: list[Unfollowed] = []
        self.other_models: list[tuple[Module, ast.Call]] = []  # where models of unsupported providers are made
        self.uses_langchain = any(_imports_langchain(m) for m in self.app_modules)
        self.uses_sdk = {sdk: any(_imports_sdk(m, sdk) for m in self.app_modules) for sdk in _SDK_PACKAGES}
        self._aliased: set[ast.AST] = set()  # methods given a name that a followed call uses
        for module in self.app_modules:
            for node in module.nodes:
                if isinstance(node, FUNCTIONS):
                    self.functions[node.name].append((module, node))
                elif isinstance(node, ast.ClassDef):
                    self.classes_named[node.name].append(node)
                elif isinstance(node, ast.Call):
                    self.callers[attr_name(node)].append((module, node))
        for module in self.modules:
            for node in module.nodes if module.source.is_test else ():
                if isinstance(node, ast.Call):
                    self._calls_in_tests[attr_name(node)].append(node)
        for name in self.functions.keys() | self.classes_named.keys():
            if name in self.callers:
                self.callers[name] = [(m, c) for m, c in self.callers[name] if self._may_call(m, c.func, name)]
        self.classes = {node: m for m in self.modules for node in m.nodes if isinstance(node, ast.ClassDef)}
        for owner, module in self.classes.items():
            if not module.source.is_test:  # a stand-in used in a test does not change the app
                self._link(module, owner)
        for module in self.app_modules:
            for node in module.nodes:
                if isinstance(node, ast.Attribute):
                    self._record_outside(module, node)
                elif isinstance(node, ast.Call) and attr_name(node) in _SETTERS and len(node.args) > 2:
                    self._record_given(module, node.args[0], _text_key(node.args[1]) or None, node.args[2])
                elif isinstance(node, ast.Call) and attr_name(node) == "type" and len(node.args) == 3:
                    # A class made as the code runs, with attributes of its own.
                    self._given_later[None].append((module, None, self._classes_in(module, node.args[1])))
        for module in self.app_modules:
            for node in module.nodes:
                if isinstance(node, ast.Call):
                    self._classify(module, node)
        for module in self.app_modules:
            for node in module.nodes:
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    self._check_handed_on(module, node)
        self.untraced = self._untraced_files()
        self.tests_with_ai_calls = self._tests_with_ai_calls()

    def _tests_with_ai_calls(self) -> list[str]:
        """Test files that make AI calls themselves. The rules do not check those calls."""
        return [
            m.rel for m in self.modules if m.source.is_test
            and any(isinstance(n, ast.Call) and self._ai_call(m, n) for n in m.nodes)
        ]

    def _link(self, module: Module, owner: ast.ClassDef) -> None:
        """Record what a class is based on, including classes that it only may be based on."""
        metaclass = [k.value for k in owner.keywords if k.arg == "metaclass"]
        for base in [*owner.bases, *metaclass]:
            base = base.value if isinstance(base, ast.Subscript) else base
            if self._is_plain(module, base):
                continue
            place = self._find(module, base, classes=True)
            if place is None:
                self._open_classes.add(owner)
            parents = {place[1]} if place is not None else self._classes_in(module, base)
            if not parents and not self._is_foreign(module, base):
                self._loose_classes.add(owner)  # such as `class Fast(base)` in a function that is given `base`
            for parent in parents:
                self._above[owner].add(parent)
                self._below[parent].add(owner)

    def _is_plain(self, module: Module, base: ast.AST) -> bool:
        """Whether a base class is one such as ABC, and not another class with that name."""
        if _last_name(base) not in _PLAIN_BASES:
            return False
        origins = module.origins(base)
        if origins:
            return all(origin.partition(".")[0] in _PLAIN_PACKAGES for origin in origins)
        return not self.classes_named.get(_last_name(base)) and module.binding(base) is None

    def _classes_in(self, module: Module, expr: ast.AST) -> set[ast.ClassDef]:
        """The project's classes that an expression mentions, also under another name."""
        found: set[ast.ClassDef] = set()
        pending, seen = [(module, expr)], set()
        while pending and len(seen) < _MAX_BASES:
            near, part = pending.pop()
            if part in seen:
                continue
            seen.add(part)
            for node in ast.walk(part):
                if not isinstance(node, (ast.Name, ast.Attribute)):
                    continue
                origins = near.origins(node)
                for name in {_last_name(node), *(origin.rpartition(".")[2] for origin in origins)}:
                    found.update(self.classes_named.get(name, ()))
                behind = [near.binding(node), *(self._imported_binding(near, origin) for origin in origins)]
                pending += [(b.module, value) for b in behind if b is not None for value in b.values]
        return found

    def has_subclasses(self, owner: ast.ClassDef) -> bool:
        return bool(self._below.get(owner))

    def _family(self, owner: ast.ClassDef) -> set[ast.ClassDef]:
        """The classes whose code runs for objects that have this class's methods.

        These are the class, everything based on it, and all the classes that those are based on.
        """
        if owner not in self._families:
            self._families[owner] = _reach(_reach({owner}, self._below), self._above)
        return self._families[owner]

    def _line(self, owner: ast.ClassDef) -> set[ast.ClassDef]:
        """A class and everything that it is based on."""
        if owner not in self._lines:
            self._lines[owner] = _reach({owner}, self._above)
        return self._lines[owner]

    def _record_outside(self, module: Module, target: ast.Attribute) -> None:
        """Note an attribute that is set on an object from elsewhere, as in `service.client = x`."""
        if target.attr == "__dict__":
            parent = module.parents[target]
            if isinstance(getattr(parent, "ctx", None), ast.Store) or getattr(parent, "attr", "") in _DICT_CHANGES:
                self._record_given(module, target.value, None, None)
        if isinstance(target.ctx, ast.Load) or module.owner(target) is not None:
            return
        dotted = module.qualname(target.value)
        owner = self.find_module(dotted, module) if dotted else None
        if owner is not None:
            self.set_from_outside.add((owner.tree, target.attr))
            return
        value = next((v for t, v in _assignments(module.parents[target]) if t is target), None)
        self._record_given(module, target.value, target.attr, value)

    def _record_given(self, module: Module, holder: ast.expr, name: str | None, value: ast.AST | None) -> None:
        classes = self._classes_of(module, holder)
        if classes is None and (name is None or isinstance(value, _NEVER_CLIENTS)):
            return
        if classes == set() or is_none(value):
            return
        self._given_later[name].append((module, value, classes))
        for owner in classes or () if name is not None else ():
            self.set_from_outside.add((owner, "self." + name))

    def _classes_of(self, module: Module, expr: ast.AST) -> set[ast.ClassDef] | None:
        """The project classes that an object may be from, or that a name stands for. None if it is not clear."""
        found: set[ast.ClassDef] = set()
        pending: list[tuple[Module, ast.AST]] = [(module, expr)]
        seen: set[ast.AST] = set()
        while pending:
            near, value = pending.pop()
            if value in seen or is_none(value):
                continue
            seen.add(value)
            around = _around_self(near, value)
            maker = value.func if isinstance(value, ast.Call) else value
            place = self._find(near, maker, classes=True)
            if len(seen) > _MAX_BASES or near.partly_hidden(value):
                return None
            if around is not None:
                found.add(around)
            elif value in near.annotations:
                named = self._classes_in(near, value)
                if any(_last_name(base) == "Protocol" for owner in named for base in owner.bases):
                    return None  # which any class may satisfy
                if not named and not self._is_foreign_type(near, value):
                    return None
                found |= named
            elif place is not None:
                found.add(place[1])
            elif isinstance(value, ast.Call):
                if not self._is_foreign(near, maker) or not _last_name(maker)[:1].isupper():
                    return None  # such as copy(service), which may return an object of the project
            else:
                behind = [near.binding(value), *(self._imported_binding(near, o) for o in near.origins(value))]
                values = [(b.module, v) for b in behind if b is not None for v in b.values]
                if not values and not self._is_foreign(near, value):
                    return None
                pending += values
        return found

    def _is_foreign(self, module: Module, expr: ast.AST) -> bool:
        """Whether a name was imported from another package."""
        origins = module.origins(expr)
        return bool(origins) and not any(map(self._starts_here, origins))

    def _is_foreign_type(self, module: Module, annotation: ast.AST) -> bool:
        """Whether an annotation rules out objects of the project's classes, unlike Any or a type they are based on."""
        bases = {_last_name(base) for owner in self.classes for base in owner.bases}
        in_typing = any(o.partition(".")[0] in ("typing", "typing_extensions") for o in module.origins(annotation))
        return self._is_foreign(module, annotation) and not in_typing and _last_name(annotation) not in bases

    def _classify(self, module: Module, node: ast.Call) -> None:
        built = self._constructed(module, node)
        if built and built.api in ("sdk", "langchain"):
            self.constructors.append(built)
        elif built and built.api in ("agent", "executor", "graph"):
            self.agents.append(built)
            if built.api == "executor" and not self._shows_model(module, node):
                self.unfollowed.append(Unfollowed(module, node, (1, 3), _NO_MODEL))
            if built.api == "agent" and built.library == "unknown" and _names_its_model(node):
                self.unfollowed.append(Unfollowed(module, node, (1, 3), _OTHER_PROVIDER))
        elif self._other_models(module, node.func):
            self.other_models.append((module, node))
        call = self._ai_call(module, node)
        if call:
            self.calls.append(call)
            if (call.target.partly_hidden or call.target.other_models) and call.target.origin is not None:
                reason = not_supported(call.target.other_models) or _OTHER_MODEL
                self.unfollowed.append(Unfollowed(module, node, (1, 3), reason))
        elif not built:
            reason = self._why_not_followed(module, node)
            if reason:
                self.unfollowed.append(Unfollowed(module, node, SAFEGUARDS, reason))

    # -- resolving expressions -------------------------------------------------

    def _named(self, dotted: str) -> list[Module]:
        """The files whose path ends with a dotted name, wherever the project's imports start from."""
        dotted = dotted.lstrip(".")
        if dotted in self._by_suffix:
            return self._by_suffix[dotted]
        parts = dotted.split(".")
        for length in range(1, len(parts) + 1):
            if tuple(parts[:length]) == self._around[-length:]:
                rest = ".".join(parts[length:])
                return [m for m in self._by_suffix.get(rest, []) if m.dotted == rest]
        return []

    def has_own(self, dotted: str, near: Module, seen: frozenset[Module] = frozenset()) -> bool:
        """Whether an imported name, such as `agents.Runner`, is the project's own and not an installed package's.

        A file may share its name with a package, so it has to define the name. `near` is the file that uses it.
        """
        parts = dotted.split(".")
        for length in range(len(parts), 0, -1):
            files = [m for m in self._named(".".join(parts[:length])) if m is not near and m not in seen]
            if length == len(parts) == 1:  # only the name of a module: one that an import finds from the top
                files = [m for m in files if m.dotted.removeprefix("src.") == dotted]
            if files:
                return length == len(parts) or any(self._defines(m, parts[length], seen | {near}) for m in files)
        return False

    def _defines(self, module: Module, name: str, seen: frozenset[Module]) -> bool:
        place = (module.tree, name)
        if any(place in kept for kept in (module.bindings, module.opaque, module.defined, module.class_defs)):
            return True
        if (module.tree, "__getattr__") in module.defined:
            return True
        package = module.dotted.rpartition(".")[2]
        if any(
            origin.partition(".")[0] != package or self.has_own(origin, module, seen)
            for origin in module.import_options.get(name, ())
        ):
            return True
        stars = module.import_options.get("*", ())
        return any(self.has_own(f"{origin[:-1]}{name}", module, seen) for origin in stars)

    def _candidates(self, dotted: str, near: Module | None) -> list[Module]:
        """The files that an import may mean. There are none if it comes from outside the project.

        A match on the end of a path is not enough. Another package's `clients` is not our `shop/clients.py`
        when `shop` is a package, unless the import is in `shop` itself.
        """
        found = []
        dotted = dotted.lstrip(".")
        for module in self._named(dotted):
            if module.dotted.endswith("." + dotted):
                if dotted.partition(".")[0] in SUPPORTED_PACKAGES:
                    continue
                folder = module.dotted[: -len(dotted) - 1]
                inside = near is None or f"{near.dotted}.".startswith(folder + ".")
                if not inside and any(m.dotted == folder for m in self._by_suffix.get(folder, ())):
                    continue
            found.append(module)
        return found

    def _may_call(self, module: Module, func: ast.expr, name: str) -> bool:
        """Whether a call can be to one of the project's functions or classes with that name."""
        root = func
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and module.binding(root) is None:
            origins = module.origins(func)
            if origins and not any(self._starts_here(origin) for origin in origins):
                return False  # such as subprocess.run, or a function imported from another package
            if origins:
                return True
        if name in self.classes_named or module.binding(func) is not None:
            return True
        methods = {isinstance(m.scope(f), ast.ClassDef) for m, f in self.functions[name]}
        return isinstance(func, ast.Attribute) in methods  # `x.ask()` runs a method, and `ask()` does not

    def _starts_here(self, dotted: str) -> bool:
        parts = dotted.split(".")
        return any(self._named(".".join(parts[:length])) for length in range(1, len(parts) + 1))

    def find_module(self, dotted: str, near: Module | None = None) -> Module | None:
        matches = self._candidates(dotted, near)
        if near and len(matches) > 1:
            folder = near.dotted.rpartition(".")[0]
            siblings = [m for m in matches if m.dotted == f"{folder}.{dotted}".lstrip(".")]
            matches = siblings or [m for m in matches if m.dotted == dotted]
        return matches[0] if len(matches) == 1 else None

    def resolve(self, module: Module, expr: ast.AST, sdk: str = "openai") -> Target | None:
        """The client, model, chain or agent that an expression refers to, if one can be found.

        `sdk` says whose clients to look for. `is_async` is None when the possible values differ, or when one of
        them is out of sight.
        """
        return self._answer((self._expression, module, expr, True), sdk).target

    def resolve_any(self, module: Module, expr: ast.AST) -> list[Target]:
        """The same, for the clients of every library."""
        found = [self.resolve(module, expr, sdk) for sdk in _SDK_PACKAGES]
        return [target for target in found if target is not None]

    def unsupported_models(self, module: Module, expr: ast.AST, sdk: str = "openai") -> frozenset[str]:
        """The model classes of unsupported providers behind an expression, or none if there may be another model."""
        found = self._answer((self._expression, module, expr, True), sdk).unsupported
        return frozenset() if None in found else found

    def _answer(self, question: tuple, sdk: str = "openai") -> _Found:
        """Answer a question, and everything it depends on, once.

        A question is one of the methods below with its arguments. It gets the answers it needs by
        calling `ask`, always for the same questions whatever the replies. So the first pass can
        find out what depends on what, and the second can work from the bottom up. Nothing calls
        itself, so long chains cannot exhaust the stack.

        Questions that depend on each other, as in a loop or a recursive function, form a group
        and are answered together. That makes each answer the same whichever was asked first.
        This is Tarjan's algorithm for strongly connected components.
        """
        self._sdk, self._answers = sdk, self._answers_for[sdk]
        if question in self._answers:
            return self._answers[question]
        asks: dict[tuple, list[tuple]] = {}
        order: dict[tuple, int] = {}
        lowest: dict[tuple, int] = {}  # the earliest open question reachable from each
        waiting: list[tuple] = []  # visited, but not yet known to form a complete group
        path: list[tuple[tuple, Iterator[tuple]]] = []

        def visit(new: tuple) -> None:
            order[new] = lowest[new] = len(order)
            waiting.append(new)
            asks[new] = self._questions_behind(new)
            path.append((new, iter(asks[new])))

        visit(question)
        while path:
            current, remaining = path[-1]
            for needed in remaining:
                if needed in self._answers:
                    continue
                if needed not in order:
                    visit(needed)
                    break
                lowest[current] = min(lowest[current], order[needed])
            else:
                path.pop()
                if path:
                    lowest[path[-1][0]] = min(lowest[path[-1][0]], lowest[current])
                if lowest[current] == order[current]:
                    group = [waiting.pop()]
                    while group[-1] != current:
                        group.append(waiting.pop())
                    self._answer_group(group, asks)
        return self._answers[question]

    def _questions_behind(self, question: tuple) -> list[tuple]:
        asked: list[tuple] = []

        def note(*needed) -> _Found:
            asked.append(needed)
            return _NOTHING

        question[0](note, *question[1:])
        return asked

    def _answer_group(self, group: list[tuple], asks: dict[tuple, list[tuple]]) -> None:
        """Answer questions that depend on each other, given the answers to all the others.

        Each starts from _NOTHING. In every round, the ones whose replies changed are worked out
        again from the replies of the round before, so the order within a round does not matter.
        """
        answers = dict.fromkeys(group, _NOTHING)
        if len(group) == 1 and group[0] not in asks[group[0]]:
            question = group[0]
            self._answers[question] = question[0](lambda *needed: self._answers[needed], *question[1:])
            return
        users: dict[tuple, list[tuple]] = defaultdict(list)
        for question in group:
            for needed in set(asks[question]) & answers.keys():
                users[needed].append(question)

        def ask(*needed) -> _Found:
            return answers[needed] if needed in answers else self._answers[needed]

        changes: dict[tuple, int] = defaultdict(int)
        due = set(group)
        while due:
            changed = {}
            for question in due:
                old = answers[question]
                new = old.updated(question[0](ask, *question[1:]), keep=changes[question] >= _MAX_CHANGES)
                if new != old:
                    changed[question] = new
                    changes[question] += 1
            answers.update(changed)
            due = {user for question in changed for user in users[question]}
        self._answers.update(answers)

    # Each method below answers one kind of question for _answer. The questions it asks must not
    # depend on the replies to earlier ones.

    def _expression(self, ask: _Ask, module: Module, expr: ast.AST, alone: bool = False) -> _Found:
        """The value of an expression. `alone` means it is not being used to work out another value."""
        if isinstance(expr, (ast.Name, ast.Attribute)):
            return self._name(ask, module, expr, alone)
        if isinstance(expr, ast.Call):
            return self._call_result(ask, module, expr)
        if isinstance(expr, ast.Await):
            return ask(self._expression, module, expr.value)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return _together([ask(self._expression, module, side) for side in (expr.left, expr.right)])
        if isinstance(expr, ast.Dict):  # a step that runs each of its values
            values = [v for v in expr.values if not isinstance(v, ast.Constant)]
            found = _together([ask(self._expression, module, value) for value in values])
            return found if found.target is not None else replace(
                _NOTHING, hidden=found.hidden, unsupported=found.unsupported,
            )
        if isinstance(expr, ast.Subscript):
            return self._item(ask, module, expr.value, expr.slice)
        if isinstance(expr, (ast.IfExp, ast.BoolOp)):
            options = expr.values if isinstance(expr, ast.BoolOp) else [expr.body, expr.orelse]
            result = _NOTHING
            for option in options:
                found = ask(self._expression, module, option)
                is_condition = isinstance(getattr(expr, "op", None), ast.And) and option is not options[-1]
                if found.target is not None or not is_condition:
                    result = result.either(found)
            return result.settled().unsure()
        return _NOTHING if isinstance(expr, _NEVER_CLIENTS) else _UNKNOWN

    def _name(self, ask: _Ask, module: Module, expr: ast.AST, alone: bool) -> _Found:
        binding = module.binding(expr)
        if binding is not None:
            earlier = None if alone else binding.before(expr)
            found = ask(self._bound, binding) if earlier is None else ask(self._assigned, binding, earlier)
            if module.partly_hidden(expr):
                found = found.merge(self._from_a_loop(ask, module, expr), found.target)
            return found.settled().named(_last_name(expr))
        owner = module.owner(expr)
        method = module.method(expr)
        if owner is not None and method is not None:  # a property that returns the client
            return self._method_result(ask, module, owner, method)
        if owner is not None and self._providers(owner, expr.attr):
            found = ask(self._inherited, module, owner, expr.attr)
            if module.partly_hidden(expr):
                found = found.merge(_UNKNOWN, found.target).settled()
            return found.named(expr.attr)
        if self.find_function(module, expr):
            return _NOTHING  # a function used as a step of a chain. AI calls inside it are seen there.
        origins = module.origins(expr)
        if not origins and module.partly_hidden(expr):
            return self._from_a_loop(ask, module, expr).named(_last_name(expr))
        return self._from_imports(ask, module, origins).named(_last_name(expr))

    def _from_imports(self, ask: _Ask, module: Module, origins: list[str]) -> _Found:
        found = [ask(self._imported, module, origin) for origin in origins]
        if len(found) < 2:
            return found[0] if found else _UNKNOWN
        result = _NOTHING
        for option in found:
            result = result.otherwise(option)
        return result.settled().unsure()

    def _imported(self, ask: _Ask, module: Module, dotted: str) -> _Found:
        """A client created in another file. Which settings apply there is less certain."""
        binding = self._imported_binding(module, dotted)
        return ask(self._bound, binding).unsure() if binding is not None else _UNKNOWN

    def _imported_binding(self, module: Module, dotted: str) -> Binding | None:
        owner_name, _, name = dotted.rpartition(".")
        owner = self.find_module(owner_name, module) if owner_name else None
        return owner.binding_in(owner.tree, name) if owner not in (None, module) else None

    def _assigned(self, ask: _Ask, binding: Binding, count: int) -> _Found:
        """The effect of the first `count` assignments to a name."""
        if count == 0:
            return _NOTHING
        before = ask(self._assigned, binding, count - 1)
        module, value = binding.module, binding.values[count - 1]
        found = self._annotated(module, value) if value in module.annotations else ask(self._expression, module, value)
        parameter = value if isinstance(value, ast.arg) else module.parents.get(value)
        if isinstance(parameter, ast.arg) and (found.modes or found.target is not None):
            mark = _LEFT_OUT if self._left_out(module, parameter) else _PASSED_IN
            found = replace(found, also=found.also - {Also.ANOTHER}).merge(mark, found.target)
        return before.then(found, _always_runs(binding, value))

    def _left_out(self, module: Module, parameter: ast.arg) -> bool:
        """Whether calls of the function can be seen, and none in the app itself gives this parameter a value."""
        spec = module.parents[parameter]
        function = module.parents[spec]
        if not isinstance(function, FUNCTIONS) or function.decorator_list:
            return False
        owner = module.scope(function)
        in_class = isinstance(owner, ast.ClassDef)
        makes = in_class and function.name == "__init__"
        name = owner.name if makes else function.name
        if len(self.functions[name]) + len(self.classes_named[name]) != 1 or in_class and self.has_subclasses(owner):
            return False
        if name in self._passed_on:
            return False
        calls = [call for _, call in self.callers.get(name, ())]
        if makes:  # with cls(...) or type(self)(...)
            family = self._family(owner)
            calls += [call for near, call in self._self_made if class_around(near, call) in family]
        positional = [*spec.posonlyargs, *spec.args]
        place = positional.index(parameter) - in_class if parameter in positional else None

        def leaves_out(call: ast.Call) -> bool:
            unclear = any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords)
            given_by_place = place is not None and place < len(call.args)
            return not unclear and not given_by_place and keyword(call, parameter.arg) is None

        in_app = [leaves_out(call) for call in calls]
        return all(in_app) and (bool(in_app) or any(map(leaves_out, self._calls_in_tests.get(name, ()))))

    @cached_property
    def _passed_on(self) -> set[str]:
        """Functions and classes that are also used in other ways than to call them, so not all calls can be seen."""
        names = self.functions.keys() | self.classes_named.keys()
        found = set()
        for module in self.app_modules:
            for alias, origins in module.import_options.items():
                found |= {o.rpartition(".")[2] for o in origins if o.rpartition(".")[2] != alias}
            for node in module.nodes:
                name = _last_name(node) if isinstance(node, (ast.Name, ast.Attribute)) else ""
                if name not in names or not isinstance(node.ctx, ast.Load) or name in found:
                    continue
                parent = module.parents[node]
                is_base = isinstance(parent, ast.ClassDef) and node in parent.bases
                if is_base or isinstance(parent, ast.Attribute) or isinstance(parent, ast.Call) and parent.func is node:
                    continue
                if module.binding(node) is not None or _only_a_type(module, node):
                    continue
                if self._may_call(module, node, name):
                    found.add(name)
        return found

    @cached_property
    def _self_made(self) -> list[tuple[Module, ast.Call]]:
        """Calls in a class that make another object of the same class."""
        return [
            (module, call) for name in ("cls", "__class__", "") for module, call in self.callers.get(name, ())
            if _around_self(module, call.func) is not None
        ]

    def _bound(self, ask: _Ask, binding: Binding) -> _Found:
        """Every value a name may have, including those given from outside its own scope."""
        module, scope, name = binding.module, binding.scope, binding.name
        found = ask(self._assigned, binding, len(binding.values))
        elsewhere = []
        if isinstance(scope, ast.ClassDef) and name.startswith("self."):
            elsewhere.append(ask(self._elsewhere, scope, name[len("self."):]))
            if all(map(is_none, binding.values)):
                found = _DECLARED
        else:
            owner = module.shared.get((scope, name), scope)
            if (owner, name) in module.sharers:
                elsewhere.append(ask(self._in_functions, module, owner, name))
            if isinstance(owner, ast.Module) and name in module.imports:
                elsewhere.append(self._from_imports(ask, module, sorted(module.import_options[name])))
            if (scope, name) in self.set_from_outside:
                elsewhere.append(_UNKNOWN)
        found = found.settled()
        for other in elsewhere:
            found = found.beside(other)
        return found

    def _in_functions(self, ask: _Ask, module: Module, owner: ast.AST, name: str) -> _Found:
        """Values given to a shared name by its own scope and by functions that declare it global."""
        result = _NOTHING
        for scope in [owner, *module.sharers[(owner, name)]]:
            binding = module.binding_in(scope, name)
            if binding is not None:
                result = result.otherwise(ask(self._assigned, binding, len(binding.values)))
            if (scope, name) in module.opaque:
                result = result.otherwise(_UNKNOWN)
        return result

    def _elsewhere(self, ask: _Ask, owner: ast.ClassDef, name: str) -> _Found:
        """What `self.name` may be in this class's methods, other than the value nearest to the class."""
        rivals, unclear = self._others(owner, name)
        found = [
            ask(self._returned if isinstance(value, FUNCTIONS) else self._expression, module, value)
            for module, value in rivals
        ]
        return _any_of([*found, _UNKNOWN] if unclear else found)

    def _others(self, owner: ast.ClassDef, name: str) -> tuple[list[_Rival], bool]:
        """Everything that may give `self.name` a value in place of the one nearest to the class.

        That is any class in its family and any other code that sets the attribute. The second part of the
        answer is whether some of it is out of sight. Everything that follows an attribute asks this first,
        because an edit that suits one client can break the app for another.
        """
        key = owner, name
        if key in self._rivals:
            return self._rivals[key]
        private = _is_private(name)  # Python keeps these apart for each class
        family = {owner} if private else self._family(owner)
        nearest = [owner] if self._gives(owner, name) else [place[1] for place in self._providers(owner, name)]
        ways = {near: _how_set(self.classes[near], near, name) for near in nearest}
        rivals: list[_Rival] = []
        unclear = not private and any(
            not any(how and each in self._line(near) for near, how in ways.items())
            for each in family & self._open_classes
        )
        for each in self._giving.get(name, ()):
            if each not in family and (private or each not in self._loose_classes):
                continue
            module = self.classes[each]
            unclear = unclear or bool({(each, name), (each, "self." + name)} & module.opaque)
            method, binding = method_of(each, name), module.binding_in(each, "self." + name)
            values = [] if each in nearest or binding is None else binding.values
            if method is not None and (each not in nearest or binding is not None):
                values = [*values, method]
            rivals += [
                (module, value) for value in values if value not in module.annotations and not is_none(value)
                and not self._is_replaced(module, each, value, ways)
            ]
            given, unseen = self._given_as_field(module, each, name)
            rivals += given
            unclear = unclear or unseen
        inside = f"_{owner.name.lstrip('_')}{name}" if private else name
        for module, value, classes in [*self._given_later.get(inside, ()), *self._given_later.get(None, ())]:
            if classes is None or classes & family:
                rivals += [(module, value)] if value is not None else []
                unclear = unclear or value is None
        self._rivals[key] = ([], True) if unclear else (rivals, False)
        return self._rivals[key]

    def _given_as_field(self, module: Module, owner: ast.ClassDef, name: str) -> tuple[list[_Rival], bool]:
        """What is passed for an attribute when an object is made, if it is a field, as in a data class."""
        is_field = any(isinstance(n, ast.AnnAssign) and _last_name(n.target) == name for n in owner.body)
        if not is_field or not (owner.decorator_list or owner.bases) or method_of(owner, "__init__") is not None:
            return [], False
        rivals: list[_Rival] = []
        unclear = False
        for made in _reach({owner}, self._below):
            unclear = unclear or made.name in self._passed_on
            calls = [*self.callers.get(made.name, ()), *(c for c in self._self_made if class_around(*c) is made)]
            for near, call in calls:
                value = keyword(call, name)
                rivals += [(near, value)] if value is not None and not is_none(value) else []
                unclear = unclear or value is None and (bool(call.args) or any(k.arg is None for k in call.keywords))
        return rivals, unclear

    def _is_replaced(
        self, module: Module, parent: ast.ClassDef, value: ast.AST, ways: dict[ast.ClassDef, str | None],
    ) -> bool:
        """Whether a value from a base class is certain to give way to the one from a class nearer by."""
        place = _place_of(module, parent, value)
        if place not in ("class", "__init__"):
            return False  # a method that may run later, or a condition
        is_property = isinstance(value, FUNCTIONS) and bool(value.decorator_list)
        return any(
            (how == "__init__" and not is_property or how == place == "class")
            and near is not parent and parent in self._line(near)
            for near, how in ways.items()
        )

    def _gives(self, owner: ast.ClassDef, name: str) -> bool:
        binding = self.classes[owner].binding_in(owner, "self." + name)
        return binding is not None or method_of(owner, name) is not None

    @cached_property
    def _giving(self) -> dict[str, list[ast.ClassDef]]:
        """The classes that set each attribute or have a method with that name."""
        found: dict[str, dict[ast.ClassDef, None]] = defaultdict(dict)
        for module in self.app_modules:
            for scope, name in [*module.bindings, *sorted(module.opaque, key=lambda key: key[1]), *module.defined]:
                if isinstance(scope, ast.ClassDef):
                    found[name.removeprefix("self.")][scope] = None
        return {name: list(classes) for name, classes in found.items()}

    def _bases(self, owner: ast.ClassDef) -> list[tuple[Module, ast.AST] | None]:
        """The classes that a class is based on. None stands for one that is not certain to be in the project."""
        if owner not in self._base_classes:
            module = self.classes[owner]
            bases = [b.value if isinstance(b, ast.Subscript) else b for b in owner.bases]
            self._base_classes[owner] = [
                self._find(module, base, classes=True) for base in bases if not self._is_plain(module, base)
            ]
        return self._base_classes[owner]

    def _providers(self, owner: ast.ClassDef, name: str) -> list[_Provider]:
        """The nearest base classes that set `self.name` or have a method with that name."""
        key = owner, name
        if key not in self._provided:
            found: list[_Provider] = []
            pending, seen = [] if _is_private(name) else list(self._bases(owner)), {owner}
            while pending and len(seen) <= _MAX_BASES:
                place = pending.pop(0)
                if place is None or place[1] in seen:
                    continue
                near, parent = place
                seen.add(parent)
                binding, method = near.binding_in(parent, "self." + name), method_of(parent, name)
                if binding is not None or method is not None:
                    found.append((near, parent, binding, method))
                else:
                    pending += self._bases(parent)
            self._provided[key] = [] if pending else found
        return self._provided[key]

    def _inherited(self, ask: _Ask, module: Module, owner: ast.ClassDef, name: str) -> _Found:
        """What a class gets from its base classes for an attribute that it does not set itself."""
        result = _NOTHING
        for near, parent, binding, method in self._providers(owner, name):
            if binding is not None:
                found = ask(self._bound, binding)
            else:
                found = self._method_result(ask, near, parent, method)
            result = result.otherwise(found.unsure() if near is not module else found)
        return result.beside(ask(self._elsewhere, owner, name))

    def _annotated(self, module: Module, value: ast.AST) -> _Found:
        """A name annotated as a client: the type is known, its settings are not."""
        result = _NOTHING
        others = False
        for node in ast.walk(value):
            if isinstance(node, (ast.Name, ast.Attribute)):
                known = self._known_class(module, node, self._sdk) or self._some_model(module, node)
                if known:
                    result = result.otherwise(_Found.of(known))
                else:
                    others = others or isinstance(node, ast.Name) and node.id not in _TYPE_WORDS
        if result.target is None:
            # A parameter may be anything. A variable's values are judged by themselves.
            if self._plain_type(module, value):
                return _NOTHING
            return _UNKNOWN if isinstance(module.parents.get(value), ast.arg) else replace(_NOTHING, hidden=POSSIBLE)
        return replace(result.settled().unsure(), declared=not others)

    def _known_class(self, module: Module, func: ast.AST, sdk: str | None = None) -> Target | None:
        """The client or model that a class makes. With `sdk`, only the clients of that library count."""
        dotted = module.qualname(func)
        if not dotted or "." not in dotted:
            return None
        key = (dotted.split(".")[0], dotted.rpartition(".")[2])
        if key in SDK_CLIENTS:
            library, is_async = SDK_CLIENTS[key]
            if sdk is not None and (library == "anthropic") != (sdk == "anthropic"):
                return None
            is_async = None if _may_be_another_class(module, func) else is_async
            return Target("sdk", library, is_async, module=module, also=self._also(module, func))
        if key in LANGCHAIN_MODELS:
            library, kind = LANGCHAIN_MODELS[key]
            return Target("langchain", library, module=module, kind=kind, also=self._also(module, func))
        return None

    def _also(self, module: Module, func: ast.AST) -> frozenset[Also]:
        """Whether the name of a library's class may stand for something that is not from a supported library."""
        origins = module.origins(func)
        others = any(not _is_langchain(o) and o.partition(".")[0] not in SUPPORTED_PACKAGES for o in origins)
        rebound = isinstance(func, ast.Name) and (
            module.binding(func) is not None or module.partly_hidden(func) or module.definitions(func, classes=True)
        )
        return frozenset({Also.ANOTHER}) if others or rebound else frozenset()

    def _some_model(self, module: Module, annotation: ast.AST) -> Target | None:
        dotted = module.qualname(annotation) or ""
        if _is_langchain(dotted) and dotted.rpartition(".")[2] in LANGCHAIN_MODEL_TYPES:
            return Target("langchain", module=module)
        return None

    def _plain_type(self, module: Module, annotation: ast.AST) -> bool:
        """Whether an annotation only allows values that are certainly not a model or client."""
        names = [n for n in ast.walk(annotation) if isinstance(n, (ast.Name, ast.Attribute))]
        return bool(names) and all(
            isinstance(n, ast.Name) and n.id in _TYPE_WORDS | _PLAIN_TYPES
            or _is_langchain(module.qualname(n) or "") and _suggests_model(_last_name(n), POSSIBLE) == UNLIKELY
            or self._own_class(module, n) == UNLIKELY and not self._is_abstract(n)
            for n in names
        )

    def _is_abstract(self, name: ast.AST) -> bool:
        return any({"ABC", "Protocol"} & set(map(_last_name, c.bases)) for c in self.classes_named[_last_name(name)])

    def _is_own(self, module: Module, expr: ast.AST) -> bool:
        """Whether a name was not imported from outside the project."""
        dotted = module.qualname(expr)
        return dotted is None or self.find_module(dotted.rpartition(".")[0], module) is not None

    def _own_class(self, module: Module, expr: ast.AST) -> int | None:
        """How likely an object of one of the project's classes is to be a model itself, or None for other classes."""
        if _last_name(expr) not in self.classes_named or not self._is_own(module, expr):
            return None
        pending, seen, result = list(self.classes_named[_last_name(expr)]), set(), UNLIKELY
        while pending:
            owner = pending.pop()
            if owner in seen:
                continue
            seen.add(owner)
            for base in owner.bases:
                base = base.value if isinstance(base, ast.Subscript) else base
                name = _last_name(base)
                if name in self.classes_named:
                    pending += self.classes_named[name]
                elif name not in _PLAIN_BASES:  # a project class with such a name was dealt with above
                    result = max(result, _suggests_model(name, POSSIBLE))
        return result

    def _other_models(self, module: Module, func: ast.AST) -> frozenset[str]:
        """The class that a call makes, if it is certain to be a model of a provider that is not supported.

        It can have two names, as in `try: from langchain_ollama import OllamaLLM`, else the older Ollama.
        """
        names = {_other_model(origin) for origin in module.origins(func)}
        if None in names or self._is_own(module, func) or self._also(module, func):
            return frozenset()
        return frozenset(names)

    def _constructed(self, module: Module, call: ast.Call, sdk: str | None = None) -> Target | None:
        known = self._known_class(module, call.func, sdk)
        if known:
            return replace(known, origin=call, also=known.also | _server_of(module, call, known.library))
        dotted = module.qualname(call.func) or ""
        root, _, _ = dotted.partition(".")
        name = dotted.rpartition(".")[2]
        if root == "langchain" and name == "init_chat_model":
            library = _init_model_library(call)
            if library is None:
                return None  # a provider outside the supported scope
            return Target(
                "langchain", library, origin=call, module=module, certain=library != "unknown",
                also=_server_of(module, call, library),
            )
        if root in ("langchain", "langgraph") and name in AGENT_FACTORIES:
            library = _init_model_library(call) if _names_its_model(call) else None
            return Target("agent", library or "unknown", origin=call, module=module)
        if root in ("langchain", "langchain_classic") and "AgentExecutor" in dotted.split("."):
            return Target("executor", origin=call, module=module)
        if isinstance(call.func, ast.Attribute) and call.func.attr == "compile":
            if self._state_graph(module, call.func.value) is not None:
                return Target("graph", origin=call, module=module, certain=False)
        return None

    def _state_graph(self, module: Module, expr: ast.AST) -> Module | None:
        """The file that makes the StateGraph behind a value, if it is one.

        Looks through the graph's own methods, names and functions that return it.
        """
        start = _graph_itself(expr)
        key = module.binding(start) or start
        if key not in self._graphs:
            self._graphs[key] = self._find_state_graph(module, start)
        return self._graphs[key]

    def _find_state_graph(self, module: Module, start: ast.AST) -> Module | None:
        pending = [(module, start)]
        followed: set[Binding | ast.AST] = set()  # names and functions
        while pending and len(followed) < 100:
            module, value = pending.pop()
            behind: list[tuple[Module, Binding | ast.AST, list[ast.AST]]] = []
            if isinstance(value, ast.Call):
                built = module.qualname(value.func) or ""
                if built.startswith("langgraph.") and built.endswith("StateGraph"):
                    return module
                method = module.method(value.func)
                found = (module, method) if method is not None else self.find_function(module, value.func)
                if found is not None:
                    behind = [(*found, [v for v in found[0].returned.get(found[1], ()) if v is not None])]
            else:
                imported = [self._imported_binding(module, origin) for origin in module.origins(value)]
                behind = [(b.module, b, b.values) for b in (module.binding(value), *imported) if b is not None]
            for home, key, values in behind:
                if key not in followed:
                    followed.add(key)
                    pending += [(home, _graph_itself(v)) for v in reversed(values)]
        return None

    def _call_result(self, ask: _Ask, module: Module, call: ast.Call) -> _Found:
        built = self._constructed(module, call, self._sdk)
        if built:
            return _Found.of(built)
        other = self._other_models(module, call.func)
        if other:
            return replace(_UNKNOWN, hidden=LIKELY, unsupported=other)
        if isinstance(call.func, ast.Attribute) and call.func.attr in LAYER_METHODS:
            base = ask(self._expression, module, call.func.value)
            others = _inputs(call) if call.func.attr in ("with_fallbacks", "configurable_alternatives") else []
            either = _together([base, *(ask(self._expression, module, e) for e in others)])
            if base.target is None or call in base.target.layers:  # the second is a loop
                return base
            layers = (*base.target.layers, call)
            if len(layers) > MAX_LAYERS:
                layers = (_UNSEEN_LAYER, *layers[-MAX_LAYERS // 2:])
            hidden = either.target.partly_hidden if either.target is not None else False
            also = base.target.also
            if call.func.attr in ("with_options", "copy"):
                also |= _server_of(module, call, base.target.library)
            return _Found.of(replace(
                base.target, layers=layers, partly_hidden=hidden, also=also, unsupported=either.unsupported,
            ))
        owner = module.owner(call.func)
        method = module.method(call.func)
        if owner is not None and method is not None:
            return self._method_result(ask, module, owner, method).named(method.name)
        if owner is not None and self._inherits(owner, call.func.attr, methods=True):
            return ask(self._inherited, module, owner, call.func.attr).named(call.func.attr)
        dotted = module.qualname(call.func) or ""
        if _is_langchain(dotted) and not self._is_own(module, call.func):
            return self._langchain_object(ask, module, call, dotted)
        found = self.find_function(module, call.func)
        if found:
            return ask(self._returned, *found).named(attr_name(call))
        if isinstance(call.func, ast.Attribute) and call.func.attr in PIPE_METHODS:
            return _together([ask(self._expression, module, e) for e in (call.func.value, *_inputs(call))])
        own = self._own_class(module, call.func)
        if own is not None:
            return _OWN_OBJECT if own == UNLIKELY else replace(_UNKNOWN, hidden=own)
        if attr_name(call) == "get" and isinstance(call.func, ast.Attribute) and call.args:
            return self._item(ask, module, call.func.value, *call.args[:2], by_get=True)  # as in tool_map.get(name)
        if attr_name(call) == "next" and call.args and isinstance(call.args[0], ast.GeneratorExp):
            chosen = call.args[0].elt
            found, looped = ask(self._expression, module, chosen).unsure(), self._from_a_loop(ask, module, chosen)
            likely = _suggests_item(_last_name(chosen), looped.hidden)
            defaults = [ask(self._expression, module, d) for d in call.args[1:2] if not is_none(d)]
            return found.beside(_any_of(defaults)) if found.target is not None else replace(_UNKNOWN, hidden=likely)
        return _UNKNOWN.named(attr_name(call))

    def _item(
        self, ask: _Ask, module: Module, holder: ast.expr, key: ast.expr, default: ast.expr | None = None,
        by_get: bool = False,
    ) -> _Found:
        """One of the values in a dictionary or list."""
        found, contents = ask(self._expression, module, holder), ask(self._contents, module, holder)
        written = self._dictionary(module, holder)
        entry = _entry(written[1], key) if written is not None else None
        defaults = [ask(self._expression, module, default)] if default is not None and not is_none(default) else []
        chosen = ask(self._expression, written[0], entry) if entry is not None else None
        others = ask(self._entries, *written) if written is not None else _UNKNOWN
        if found.target is not None and found.target.answers:
            if chosen is not None:
                return chosen.unsure()
            return found.unsure().beside(others).beside(_any_of(defaults))
        if contents.target is not None:
            return replace(_UNKNOWN, hidden=LIKELY)
        name = _text_key(key)
        if contents.hidden == UNLIKELY or _holds_tools(holder, contents):
            likely = UNLIKELY
        elif by_get:  # which any object may have, so a name such as `agents` says little
            likely = POSSIBLE
        else:
            likely = _suggests_item(_last_name(holder), max(found.hidden, contents.hidden))
        return replace(_UNKNOWN, hidden=(_suggests_item if by_get else _suggests_model)(name, likely))

    def _entries(self, ask: _Ask, module: Module, written: ast.Dict) -> _Found:
        """Every value in a dictionary, when it is not known which one is used."""
        return _any_of([ask(self._expression, module, value) for value in written.values if not is_none(value)])

    def _dictionary(self, module: Module, holder: ast.AST) -> tuple[Module, ast.Dict] | None:
        """The dictionary behind an expression, if it is written out in full and nothing seems to change it."""
        keys: list[ast.expr] = []
        while isinstance(holder, ast.Subscript):  # one inside another, as in `parts["models"]["main"]`
            keys.append(holder.slice)
            holder = holder.value
        if isinstance(holder, (ast.Name, ast.Attribute)):
            behind = self._bindings_behind(module, holder)
            name = _last_name(holder)
            if len(behind) != 1 or module.partly_hidden(holder) or name in module.refilled | behind[0].module.refilled:
                return None
            owner, place = module.owner(holder), (behind[0].scope, behind[0].name)
            if place in self.set_from_outside or place in behind[0].module.sharers or place in behind[0].module.shared:
                return None
            if owner is not None and any(self._others(owner, name)):
                return None
            module = behind[0].module
            values = [v for v in behind[0].values if v not in module.annotations]
            holder = values[0] if len(values) == 1 else None
        while keys and isinstance(holder, ast.Dict):
            holder = _entry(holder, keys.pop())
        return (module, holder) if isinstance(holder, ast.Dict) and None not in holder.keys else None

    def _from_a_loop(self, ask: _Ask, module: Module, expr: ast.AST) -> _Found:
        """A value that is not followed. In `for t in tools`, `tools` can show what `t` is, or suggest it."""
        likely = []
        for holder in module.looped_over(expr):
            contents = ask(self._contents, module, holder) if holder is not None else _UNKNOWN
            if contents.target is not None:
                likely.append(LIKELY)
            else:
                likely.append(UNLIKELY if _holds_tools(holder, contents) else POSSIBLE)
        return replace(_UNKNOWN, hidden=max(likely, default=POSSIBLE))

    def _contents(self, ask: _Ask, module: Module, value: ast.AST) -> _Found:
        """What a list or dictionary holds, as far as the code shows. With a target, it holds a model or chain."""
        seen = True
        if isinstance(value, (ast.Name, ast.Attribute)):
            bindings = self._bindings_behind(module, value)
            seen = bool(bindings) and _last_name(value) not in module.refilled
            found = [ask(self._contents_given, binding) for binding in bindings]
        elif isinstance(value, ast.Starred):
            found = [ask(self._contents, module, value.value)]
        elif isinstance(value, ast.BinOp):  # two collections joined
            found = [ask(self._contents, module, side) for side in (value.left, value.right)]
        else:
            items, groups = _items_in(value)
            seen = bool(items or groups)
            found = [ask(self._expression, module, i) for i in items] + [ask(self._contents, module, g) for g in groups]
        result = _together(found)
        return result if seen or result.target is not None else replace(result, hidden=max(result.hidden, POSSIBLE))

    def _contents_given(self, ask: _Ask, binding: Binding) -> _Found:
        return _together([ask(self._contents, binding.module, value) for value in binding.values])

    def _bindings_behind(self, module: Module, expr: ast.AST) -> list[Binding]:
        """Where a name gets its values, including from another file or a base class."""
        owner = module.owner(expr)
        found = [module.binding(expr), *(self._imported_binding(module, origin) for origin in module.origins(expr))]
        if owner is not None and found[0] is None:
            found += [binding for _, _, binding, _ in self._providers(owner, expr.attr)]
        return [binding for binding in found if binding is not None]

    def _inherits(self, owner: ast.ClassDef, name: str, methods: bool) -> bool:
        """Whether a name comes from base classes that all define a method, or that all set a value."""
        providers = self._providers(owner, name)
        return bool(providers) and all((binding is None) == methods for _, _, binding, _ in providers)

    def _langchain_object(self, ask: _Ask, module: Module, call: ast.Call, dotted: str) -> _Found:
        """What LangChain makes from its arguments: a chain, if one of them is a model or a chain."""
        found = _together([ask(self._expression, module, e) for e in _inputs(call)])
        if found.target is not None:
            return found
        parts = dotted.split(".")
        name = next((p for p in reversed(parts) if p[:1].isupper()), parts[-1])
        if name in _CONTAINERS or parts[-1] == "assign":
            return found
        if name in _FUNCTION_STEPS:
            return _NOTHING
        likely = _suggests_library_model(dotted, name)
        if likely == UNLIKELY:  # such as a prompt, unless it is a retriever that asks a model for better queries
            asks_model = parts[-1] == "from_llm" or keyword(call, "llm") is not None or name.startswith("create_")
            return found if asks_model and found.hidden == LIKELY else _NOTHING
        if "chains" in parts or likely == LIKELY and re.search(r"chain|agent|qa", name, re.IGNORECASE):
            return _Found.of(Target(
                "langchain", module=module, certain=False, piped_after=0, unsupported=found.unsupported,
            ))
        return replace(_UNKNOWN, hidden=likely, unsupported=found.unsupported)

    def _method_result(self, ask: _Ask, module: Module, owner: ast.ClassDef, method: ast.AST) -> _Found:
        found = ask(self._returned, module, method)
        other = ask(self._elsewhere, owner, method.name)
        if _only_declares(method) and all(map(is_none, module.returned.get(method, ()))):
            return _DECLARED.named(method.name)
        return found.beside(other)

    def _returned(self, ask: _Ask, module: Module, function: ast.AST) -> _Found:
        result = _NOTHING
        for value in module.returned.get(function, ()):
            result = result.otherwise(ask(self._expression, module, value) if value is not None else _UNKNOWN)
        return result.settled().unsure()

    def find_function(self, module: Module, expr: ast.AST) -> tuple[Module, ast.AST] | None:
        """The project function that a name or `module.name` refers to, if the code leaves no doubt.

        A function that only has the same name is not enough: an edit based on it could break the app.
        """
        return self._find(module, expr)

    def _find(self, module: Module, expr: ast.AST, classes: bool = False) -> tuple[Module, ast.AST] | None:
        """The same, for a function or a class."""
        places = [(module, origin, False) for origin in module.origins(expr)]
        if isinstance(expr, ast.Name):
            if module.binding(expr) is not None or module.partly_hidden(expr):
                return None  # such as a parameter that holds some other function
            own = module.definitions(expr, classes)
            if own:
                return (module, own[0]) if len(own) == 1 and not places else None
            places = places or _star_imports(module, expr.id)
        found: set[tuple[Module, ast.AST] | None] = set()
        seen: set[tuple[Module, str, bool]] = set()
        while places:  # follows names that one file imports from another and passes on
            place = places.pop()
            if place in seen:
                continue
            seen.add(place)
            near, dotted, from_star = place
            owner_name, _, name = dotted.rpartition(".")
            files = self._candidates(owner_name, near) if owner_name else []
            here = [
                (m, f) for m in files if not m.source.is_test
                for f in (m.class_defs if classes else m.defined).get((m.tree, name), ())
            ]
            if here:
                found.add(here[0] if len(here) == 1 else None)
                continue
            further = []
            for file in files:
                passed_on = [(file, origin, False) for origin in file.import_options.get(name, ())]
                further += passed_on or _star_imports(file, name)
            places += further
            if not further and not from_star:
                found.add(None)
        return found.pop() if len(found) == 1 else None

    # -- recognising AI calls --------------------------------------------------

    def _unwrapped(self, module: Module, node: ast.Call) -> tuple[ast.expr, list[ast.expr], str | None]:
        """The function that a call runs and its arguments, looking through wrappers such as to_thread."""
        func, args = node.func, node.args
        if args:
            dotted = module.qualname(func) or ""
            owner, _, name = dotted.rpartition(".")
            if name in LOG_WRAPPERS and owner.endswith("airworthy_log"):
                return args[0], args[1:], "logged"
            if dotted == "asyncio.to_thread":
                return args[0], args[1:], "thread"
        return func, args, None

    def _ai_call(self, module: Module, node: ast.Call) -> AICall | None:
        func, args, wrapper = self._unwrapped(module, node)
        shortcut = self._only_value(module, func)
        alias = shortcut[1] if shortcut is not None and shortcut[0] is module else None
        sure = True
        if alias is not None and alias.attr in SDK_METHODS | RUN_METHODS | OLD_RUN_METHODS:
            func, sure = alias, shortcut[2]  # such as `create = client.chat.completions.create`
        target = self._litellm_target(module, func)
        if target is not None:
            return AICall(module, node, func, args, target, "litellm", wrapper)
        found = self._sdk_target(module, node, func) if isinstance(func, ast.Attribute) else None
        if found is None:
            target = self._langchain_target(module, node, func)
            found = ("langchain", target) if target is not None else None
        if found is None:
            return None
        self._aliased.add(func)
        kind, target = found
        return AICall(module, node, func, args, target if sure else _doubted(target), kind, wrapper)

    def _litellm_target(self, module: Module, func: ast.expr) -> Target | None:
        """What `litellm.completion` is, if the name can only mean that. Others are listed by other_libraries.py."""
        kinds = {LITELLM_CALLS.get(origin) for origin in module.origins(func)}
        if len(kinds) != 1 or None in kinds or self._litellm_replaced:
            return None
        root = func
        while isinstance(root, ast.Attribute):
            root = root.value
        assert isinstance(root, ast.Name)
        binding = module.binding(root)
        if binding is not None and not all(map(is_none, binding.values)):
            return None  # a None until the library is imported is never called
        place = (binding.scope, root.id) if binding is not None else (module.tree, root.id)
        if (
            place in self.set_from_outside or place in module.sharers or place in module.shared
            or module.partly_hidden(root) or root.id in module.captured
            or module.definitions(root) or module.definitions(root, classes=True)
        ):
            return None
        folder = module.dotted.rpartition(".")[0]
        for other in self._named_litellm:  # the project's own litellm.py, which may be what is imported
            start = other.dotted.partition("litellm")[0].rstrip(".")
            if other is not module and start in ("", "src", folder):
                return None
        return Target("sdk", "litellm", next(iter(kinds)), module=module)

    @cached_property
    def _named_litellm(self) -> list[Module]:
        return [m for m in self.modules if "litellm" in m.dotted.split(".")]

    @cached_property
    def _litellm_replaced(self) -> bool:
        """Whether the app puts something else in place of litellm's functions, as in `litellm.completion = traced`."""
        for module in self.app_modules:
            for node in module.nodes:
                if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
                    if LITELLM_CALLS.keys() & set(module.origins(node)):
                        return True
                elif isinstance(node, ast.Call) and attr_name(node) in _SETTERS and len(node.args) > 2:
                    if f"{module.qualname(node.args[0])}.{_text_key(node.args[1])}" in LITELLM_CALLS:
                        return True
        return False

    def _langchain_target(self, module: Module, node: ast.Call, func: ast.expr) -> Target | None:
        if isinstance(func, ast.Attribute) and func.attr in RUN_METHODS | OLD_RUN_METHODS | EMBED_METHODS:
            target = self.resolve(module, func.value)
            return target if target and _can_run(target, func.attr) else None
        # Older chains and models can be called directly.
        owner = module.owner(func)
        named = module.binding(func) is not None or (
            owner is not None and module.method(func) is None and self._inherits(owner, func.attr, methods=False)
        )
        if (node.args or node.keywords) and (isinstance(func, ast.Call) or named):
            target = self.resolve(module, func)
            return target if target and _can_run(target, "run") else None
        return None

    def _sdk_target(self, module: Module, node: ast.Call | None, func: ast.Attribute) -> tuple[str, Target] | None:
        found = self._sdk_api(module, func)
        if found is None:
            return None
        kind, home, receiver, sure = found
        if home.qualname(receiver) == "openai" and home.binding(receiver) is None:
            target = Target("sdk", "openai", False, module=home)
            return kind, target if sure else _doubted(target)
        sdk = sdk_of(kind)
        target = self.resolve(home, receiver, sdk)
        if target and target.api == "sdk":
            target = replace(target, certain=target.certain and home is module)
            return kind, target if sure else _doubted(target)
        makers = [receiver, *home.lookup(receiver)]
        if any(isinstance(m, ast.Call) and (home.qualname(m.func) or "").startswith("litellm.") for m in makers):
            return None  # litellm's own client, which other_libraries.py lists
        # `x.chat.completions.create(...)` is distinctive even when x is unknown;
        # `x.responses.create(...)` is not, so it needs supporting evidence.
        named = {k.arg for k in node.keywords} if node is not None else set()
        likely = _describes_ai_call(named) or (
            _imports_sdk(module, sdk) and _may_ask_a_model(module, node, func.attr, kind)
        )
        distinctive = kind in ("chat", "run", "tool outputs", "tool runner", "message batch")
        if distinctive or likely and not self._from_another_library(home, receiver, sdk):
            return kind, Target(
                "sdk", layers=_visible_layers(home, receiver), certain=False,
                unsupported=self.unsupported_models(home, receiver, sdk),
            )
        return None

    def _may_be_sdk(self, module: Module, node: ast.Call, func: ast.Attribute) -> bool:
        """Whether a call such as `x.responses.create(**options)` may be to an SDK that this file does not import."""
        found = self._sdk_api(module, func)
        if found is None or not self.uses_sdk[sdk_of(found[0])]:
            return False
        kind, home, receiver, _ = found
        # Arguments alone say little here, because a database row can have a prompt or an input too.
        likely = _describes_ai_call(_visible_arguments(module, node)) or (
            _names_a_client(home, receiver) and _may_ask_a_model(module, node, func.attr, kind)
        )
        return likely and not self._from_another_library(home, receiver, sdk_of(kind))

    def _only_value(self, module: Module, expr: ast.AST) -> tuple[Module, ast.Attribute, bool] | None:
        """What a name stands for, if it is given an attribute such as `client.chat.completions` in one place.

        The last part of the answer is whether that is certain to be the value in use.
        """
        binding, sure = module.binding(expr), True
        inherited = _follows_super(expr)
        owner = class_around(module, expr) if inherited else module.owner(expr)
        if owner is not None:
            holders = [owner]
            if binding is None:
                if not inherited and method_of(owner, expr.attr) is not None:
                    return None  # the class's own method, which comes before anything that it inherits
                providers = self._providers(owner, expr.attr)
                if not providers:
                    return None
                holders, binding = [owner, providers[0][1]], providers[0][2]
                sure = len(providers) == 1 and not inherited
            sure = sure and not any(any(self._others(holder, expr.attr)) for holder in holders)
        elif module.partly_hidden(expr):
            return None
        if binding is None or len(binding.values) != 1:
            return None
        value, place = binding.values[0], (binding.scope, binding.name)
        if not isinstance(value, ast.Attribute) or value in binding.module.annotations:
            return None
        if place in self.set_from_outside or place in binding.module.shared or place in binding.module.sharers:
            sure = False
        return binding.module, value, sure

    def _sdk_api(self, module: Module, func: ast.Attribute) -> tuple[str, Module, ast.expr, bool] | None:
        """The kind of AI call that a method such as `client.chat.completions.create` makes, and its client.

        The last part of the answer is whether every name on the way to the client can only mean one thing.
        """
        if func.attr not in SDK_METHODS:
            return None
        # From the method outwards, each with what it is an attribute of.
        path: list[tuple[str, Module, ast.expr]] = []
        expr, sure = func.value, True
        for _ in range(12):
            shortcut = self._only_value(module, expr)
            if shortcut is not None:
                module, expr, clear = shortcut  # such as `completions = client.chat.completions`
                sure = sure and clear
                continue
            if not isinstance(expr, ast.Attribute):
                break
            if not expr.attr.startswith("with_"):  # with_raw_response, with_streaming_response
                path.append((expr.attr, module, expr.value))
            expr = expr.value
        for length in (2, 1):
            names = tuple(name for name, _, _ in reversed(path[:length]))
            if len(path) >= length and names in SDK_APIS:
                kind = SDK_APIS[names].get(func.attr)
                if kind is None:
                    return None
                _, home, receiver = path[length - 1]
                if kind == "completions" and _last_name(receiver).lower().strip("_") == "chat":
                    kind = "chat"
                while isinstance(receiver, ast.Attribute) and (
                    receiver.attr == "beta" or receiver.attr.startswith("with_")
                ):
                    receiver = receiver.value
                return kind, home, receiver, sure
        return None

    def _from_another_library(self, module: Module, receiver: ast.expr, sdk: str) -> bool:
        """Whether every value seen is made by a class that has nothing to do with an SDK."""
        own = "|".join(_SDK_PACKAGES[sdk])
        makers = [module.qualname(v.func) if isinstance(v, ast.Call) else None for v in module.lookup(receiver)]
        return bool(makers) and all(
            m is not None and m.rpartition(".")[2][:1].isupper() and not re.search(own, m, re.IGNORECASE)
            for m in makers
        )

    # -- AI calls that cannot be followed ----------------------------------------

    def _shows_model(self, module: Module, executor: ast.Call) -> bool:
        """Whether the model used by an AgentExecutor can be traced, at least to the code that builds its agent."""
        agent = keyword(executor, "agent") or (executor.args[0] if executor.args else None)
        if agent is None:
            return False
        for value in [agent, *module.lookup(agent)]:
            for expr in [value, *(_inputs(value) if isinstance(value, ast.Call) else ())]:
                target = self.resolve(module, expr)
                if target is not None and target.origin is not None:
                    return True
        return False

    def _why_not_followed(self, module: Module, node: ast.Call) -> str:
        """Why a call that seems to use AI could not be followed, or "" if it does not seem to."""
        func = self._unwrapped(module, node)[0]
        if not isinstance(func, ast.Attribute):
            return ""
        parts = (module.qualname(func) or "").split(".")
        if parts[0] == "openai" and len(parts) > 2 and parts[1] in _OLD_OPENAI:
            return _OLD_API
        starts_work = (_last_name(func.value), func.attr) in _STARTS_WORK
        if (func.attr in RUN_METHODS or func.attr in ("run", "arun")) and not starts_work:
            aws_lambda = keyword(node, "FunctionName") is not None
            if aws_lambda or not self._may_run_model(module, func):
                return ""
            return not_supported(self.unsupported_models(module, func.value)) or _NOT_TRACED
        if self._may_be_sdk(module, node, func):
            return _MAYBE_SDK
        return _OTHER_API if self._uses_other_api(module, node, func) else ""

    def _may_run_model(self, module: Module, func: ast.Attribute) -> bool:
        found = self._answer((self._expression, module, func.value, True))
        if found.target is not None or found.hidden == UNLIKELY:
            return False
        if found.hidden == LIKELY and func.attr in RUN_METHODS:
            return self.uses_langchain
        # Words such as "stream" and "run" have many other uses.
        distinctive = func.attr not in ("stream", "batch", "run", "arun")
        return (distinctive or found.hidden == LIKELY) and _imports_langchain(module)

    def _uses_other_api(self, module: Module, node: ast.Call, func: ast.Attribute) -> bool:
        """Whether this runs a model through a part of a supported library that is not in SDK_APIS."""
        names, expr = [], func.value
        while isinstance(expr, ast.Attribute) and len(names) < 6:
            names.append(expr.attr)
            expr = expr.value
        starts_work = (*names[:1], func.attr) in _STARTS_WORK and names[1:2] != ["realtime"]
        # Such as `completions.create` on an Anthropic client, which version 2.25.0 no longer has.
        if not starts_work and self._sdk_api(module, func) is None and (
            keyword(node, "model") is None or _SDK_SETUP & set(names) or "types" in names
            or func.attr in ("list", "retrieve", "update", "delete", "count_tokens")
        ):
            return False
        expr = func.value
        for _ in names:
            assert isinstance(expr, ast.Attribute)
            expr = expr.value
            if module.qualname(expr) == "openai" and module.binding(expr) is None:
                return True
            if any(target.api == "sdk" for target in self.resolve_any(module, expr)):
                return True
        return False

    def _check_handed_on(self, module: Module, node: ast.Attribute) -> None:
        """List a method such as `chain.invoke` that is passed to other code instead of being called."""
        if node.attr not in SDK_METHODS | RUN_METHODS | OLD_RUN_METHODS or node in self._aliased:
            return
        parent = module.parents[node]
        if isinstance(parent, ast.Attribute) or isinstance(parent, ast.Call) and (
            parent.func is node or self._unwrapped(module, parent)[0] is node
        ):
            return
        found = self._sdk_target(module, None, node)
        if found is not None:
            kind, target = found
            rules = (2, 3, 4) if kind in SDK_TOKEN_OPTIONS else (2, 4)
        else:
            target = self.resolve(module, node.value)
            if target is None and node.attr in RUN_METHODS and self._may_run_model(module, node):
                rules = SAFEGUARDS
            elif target is not None and _can_run(target, node.attr):
                rules = (2, 4) if target.origin is not None else SAFEGUARDS
            elif isinstance(parent, ast.Call) and self._may_be_sdk(module, parent, node):
                rules = SAFEGUARDS  # as in submit(self.client.responses.create, **options)
            else:
                return
        if target is not None and target.origin is None:
            rules = (1, *rules) if 1 not in rules else rules
        self.unfollowed.append(Unfollowed(module, node, rules, _HANDED_ON))

    def _untraced_files(self) -> list[str]:
        """Files that use a supported library, but show no AI call, model or client that could be followed."""
        active = {c.module for c in self.calls} | {t.module for t in self.constructors + self.agents}
        active |= set(self._graphs.values())  # one that is compiled in another file is followed there
        listed = {u.module for u in self.unfollowed}
        files = []
        for module in self.app_modules:
            if module in active:
                continue
            use = None
            if module not in listed:
                use = self._unusual_use(module) or _idle_import(module) or self._lost_client(module)
            if use is not None:
                self.unfollowed.append(Unfollowed(module, use, SAFEGUARDS, _UNUSUAL))
            if use is not None or module in listed:
                files.append(module.rel)
        return files

    def _unusual_use(self, module: Module) -> ast.expr | None:
        """The first use of a client, model or chain, not counting imports and type annotations."""
        for node in module.nodes:
            if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
                continue
            if isinstance(module.parents[node], ast.Attribute):
                continue
            dotted = module.qualname(node)
            if dotted and _names_a_model(dotted) and not self._is_own(module, node) and not _only_a_type(module, node):
                return node
        return None


    def _lost_client(self, module: Module) -> ast.expr | None:
        """The first use of an object typed as an Anthropic client that hands it to something not followed.

        Project functions that it is passed to are followed too, so this is a list of names still to look at,
        each with the use in this file that led there.
        """
        pending = [(module, scope, name, None) for scope, name in _typed_clients(module)]
        seen: set[tuple[ast.AST, str]] = set()
        while pending:
            near, scope, name, start = pending.pop(0)
            if (scope, name) in seen:
                continue
            seen.add((scope, name))
            binding = near.binding_in(scope, name)
            for node in near.nodes:
                if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
                    continue
                if binding is None or near.binding(node) is not binding:
                    continue
                further = self._goes_to(near, node)
                if further is None:
                    return start or node
                pending += [(*place, start or node) for place in further]
        return None

    def _goes_to(self, module: Module, node: ast.AST) -> list[tuple[Module, ast.AST, str]] | None:
        """The names that one use of a client passes it on to, or None if it cannot be followed from here."""
        while True:
            parent = module.parents[node]
            if isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
                return []  # something is put into a holder of clients
            if isinstance(parent, ast.Attribute):
                if parent.attr in _CLIENT_PARTS or parent.attr.startswith("with_"):
                    node = parent
                    continue
                call = module.parents[parent]
                called = isinstance(call, ast.Call) and call.func is parent
                # An AI call is followed or listed by itself, and other attributes such as base_url hide nothing.
                return None if called and parent.attr not in SDK_METHODS | _CLIENT_SETUP else []
            if isinstance(parent, ast.Call) and parent.func is node:
                if not (isinstance(node, ast.Attribute) and node.attr.startswith("with_")):
                    return None
                node = parent  # a copy with other settings, which is a client too
            elif isinstance(parent, (ast.Call, ast.keyword, ast.Starred)):
                call = parent if isinstance(parent, ast.Call) else module.parents[parent]
                if not isinstance(call, ast.Call):
                    node = parent
                elif attr_name(call) == "cast":
                    node = call
                else:
                    return self._passed_to(module, call, node if parent is call else parent)
            elif isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node is parent.value:
                targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
                return self._stored_in(module, targets)
            elif isinstance(parent, ast.withitem):
                return self._stored_in(module, [parent.optional_vars] if parent.optional_vars else [])
            elif isinstance(parent, ast.IfExp) and node is parent.test:
                return []
            elif isinstance(parent, ast.Subscript) and node is parent.slice:
                return []
            elif isinstance(parent, (ast.Await, ast.BoolOp, ast.IfExp, ast.Subscript, *_COLLECTIONS)):
                node = parent
            elif isinstance(parent, _KEEPS_CLIENT):
                return []
            else:
                return None

    def _stored_in(self, module: Module, targets: list[ast.expr]) -> list[tuple[Module, ast.AST, str]] | None:
        places = []
        for target in targets:
            while isinstance(target, ast.Subscript):
                target = target.value
            key = _binding_key(module, target)
            if key is not None:
                places.append((module, *_as_attribute(*key)))
            elif not isinstance(target, ast.Attribute) or self._is_foreign(module, target):
                return None
        return places

    def _passed_to(
        self, module: Module, call: ast.Call, given_as: ast.AST
    ) -> list[tuple[Module, ast.AST, str]] | None:
        """The parameters that receive an argument, or None unless it goes to code of the project."""
        if attr_name(call) in _ONLY_READ | {"isinstance", "hasattr", "id", "type"}:
            return []
        func = call.func
        if attr_name(call) in ("append", "add") and isinstance(func, ast.Attribute):
            return self._stored_in(module, [func.value])
        if isinstance(given_as, ast.keyword):
            index, word = None, given_as.arg
        else:
            func, args, _ = self._unwrapped(module, call)
            index, word = next((i for i, arg in enumerate(args) if arg is given_as), None), None
            if index is None or any(isinstance(arg, ast.Starred) for arg in args[: index + 1]):
                return None
        functions = self._functions_run(module, func)
        if functions is None:
            return None
        places = []
        for near, function, bound in functions:
            spec = function.args
            positional = [*spec.posonlyargs, *spec.args]
            if bound and "staticmethod" not in map(_last_name, function.decorator_list):
                positional = positional[1:]
            if index is not None:
                taken = positional[index] if index < len(positional) else spec.vararg
            else:
                named = [a for a in (*spec.args, *spec.kwonlyargs) if a.arg == word]
                taken = named[0] if named else spec.kwarg if word is not None else None
            if taken is None:
                return None
            places.append((near, function, taken.arg))
            if any(isinstance(r, ast.Name) and r.id == taken.arg for r in near.returned.get(function, ())):
                onward = self._goes_to(module, call)  # the function hands the client back
                if onward is None:
                    return None
                places += onward
        return places

    def _functions_run(self, module: Module, func: ast.expr) -> list[tuple[Module, ast.AST, bool]] | None:
        """The project's functions that a call may run, each with whether its first parameter is filled already.

        The list is empty for a class that only stores what it is given, and None means other code.
        """
        owner = class_around(module, func) if _follows_super(func) else module.owner(func)
        if owner is not None:
            line = self._line(owner) - ({owner} if _follows_super(func) else set())
            methods = [(self.classes[c], m, True) for c in line if (m := method_of(c, func.attr)) is not None]
            return methods or None
        found = self._find(module, func)
        if found is not None:
            return [(*found, False)]
        made = self._find(module, func, classes=True)
        if made is not None:
            near, owner = made
            initial = method_of(owner, "__init__")
            if initial is not None:
                return [(near, initial, True)]
            plain = all(_last_name(b) in _PLAIN_BASES or _last_name(b) in self.classes_named for b in owner.bases)
            return [] if plain else None
        if not isinstance(func, ast.Attribute) or not self._may_call(module, func, func.attr):
            return None
        for value in module.lookup(func.value):
            if self._is_foreign(module, value.func if isinstance(value, ast.Call) else value):
                return None  # an object of another package, whatever the project names its own methods
        if self._classes_of(module, func.value) is None:
            return None  # an object of unknown origin, which may have another method with that name
        methods = [(m, f, True) for m, f in self.functions[func.attr] if isinstance(m.scope(f), ast.ClassDef)]
        return methods or None

    def runs_method(self, module: Module, func: ast.expr, method: ast.AST) -> bool | None:
        """Whether a call of `x.name` runs this method, and not another with its name. None if unsure."""
        if func not in self._runs:
            self._runs[func] = self._methods_of_call(module, func)
        run = self._runs[func]
        if run == {method}:
            return True
        return None if None in run or method in run else False

    def _methods_of_call(
        self, module: Module, func: ast.expr, results: _Results | None = None,
    ) -> set[ast.AST | str | None]:
        """What _methods_run gives for a call of `x.name`, also if it is `super().name` or a function in a file."""
        found = self.find_function(module, func)
        if found is not None:
            return {found[1]}
        if not isinstance(func, ast.Attribute):
            return {None}
        if _follows_super(func):
            around, given = class_around(module, func), func.value.args
            if around is not None and given and _last_name(given[0]) != around.name:
                around = None  # super(Other, self) starts from another class
            return {self._method_run(around, func.attr, inherited=True)} if around is not None else {None}
        return self._methods_run(module, func.value, func.attr, results)

    def _methods_run(
        self, module: Module, holder: ast.expr, name: str, results: _Results | None = None,
    ) -> set[ast.AST | str | None]:
        """The methods that `holder.name()` may run, with _NOT_OURS for an object that is not from the project.

        None stands for something out of sight. A subclass may stand in for the class of `self` or of an
        annotation, but not for one that is called to make the object. `results` gives what a project function
        returns, for a caller that wants to look through those.
        """
        run: set[ast.AST | str | None] = set()
        pending: list[tuple[Module, ast.AST]] = [(module, holder)]
        seen: set[ast.AST] = set()
        while pending and len(seen) < _MAX_BASES:
            near, value = pending.pop()
            if value in seen:
                continue
            seen.add(value)
            around = _around_self(near, value)
            made = isinstance(value, ast.Call)
            maker = value.func if made else value
            if isinstance(near.parents.get(value), ast.withitem) or _is_other_self(near, value):
                run.add(None)  # `with Model() as m` gives what the class's __enter__ returns
            elif value in near.annotations:
                owner = self._declared_class(near, value)
                run |= self._methods_below(owner, name) if owner is not None else {None}
            elif around is not None:
                run |= self._methods_below(around, name)
            elif isinstance(value, _NEVER_CLIENTS):
                run.add(_NOT_OURS)
            elif (place := self._find(near, maker, classes=True)) is not None:
                known = not self._is_renamed(*place) and not (made and self._may_make_another(place[1]))
                run.add(self._method_run(place[1], name) if known else None)
            elif made and results is not None and (returned := results(near, maker)) is not None:
                pending += returned
            elif made:
                # One that is given something, as in `Retrying(model)`, may pass the call on to it.
                foreign = self._is_foreign(near, maker) and _last_name(maker)[:1].isupper()
                run.add(_NOT_OURS if foreign and not value.args and not value.keywords else None)
            else:
                imported = [self._imported_binding(near, o) for o in near.origins(value)]
                bindings = [b for b in [near.binding(value), *imported] if b is not None]
                hidden = near.partly_hidden(value) or _last_name(value) in near.captured
                if not bindings or None in imported or hidden or any(map(self._may_be_replaced, bindings)):
                    run.add(None)
                pending += [(b.module, v) for b in bindings for v in b.values if not is_none(v)]
        return run | {None} if pending or not run else run

    def _is_renamed(self, module: Module, owner: ast.ClassDef) -> bool:
        """Whether the name of a class may stand for something else by the time it is used."""
        scope = module.scope(owner)
        return module.binding_in(scope, owner.name) is not None or (scope, owner.name) in self.set_from_outside

    def _may_make_another(self, owner: ast.ClassDef) -> bool:
        """Whether calling a class may give an object of another one, through `__new__` or a metaclass."""
        return any(
            method_of(each, "__new__") is not None
            or any(k.arg == "metaclass" and not self._is_plain(self.classes[each], k.value) for k in each.keywords)
            for each in self._line(owner)
        )

    def _may_be_replaced(self, binding: Binding) -> bool:
        """Whether a name or `self.x` may get a value from a subclass or from code elsewhere."""
        module, scope, name = binding.module, binding.scope, binding.name
        if any((scope, name) in keys for keys in (self.set_from_outside, module.opaque, module.shared, module.sharers)):
            return True
        return isinstance(scope, ast.ClassDef) and self._others(scope, name.removeprefix("self.")) != ([], False)

    def _declared_class(self, module: Module, annotation: ast.AST) -> ast.ClassDef | None:
        """The one project class that an annotation allows, as in `Model` or `Model | None`."""
        spec = module.parents.get(module.parents[annotation])
        if module.parents[annotation] in (getattr(spec, "vararg", None), getattr(spec, "kwarg", None)):
            return None  # it is about each argument, and the name holds all of them
        options, owners = [annotation], set()
        while options:
            part = options.pop()
            if isinstance(part, ast.BinOp):
                options += [part.left, part.right]
            elif isinstance(part, ast.Subscript) and _last_name(part.value) == "Optional":
                options.append(part.slice)
            elif not is_none(part):
                place = self._find(module, part, classes=True)
                owners.add(place[1] if place is not None else None)
        owner = owners.pop() if len(owners) == 1 else None
        if owner is None or self._is_renamed(self.classes[owner], owner):
            return None
        bases = [b.value if isinstance(b, ast.Subscript) else b for b in owner.bases]
        # Any class may satisfy a protocol without naming it.
        return None if any(_last_name(b) == "Protocol" for b in bases) else owner

    def _methods_below(self, owner: ast.ClassDef, name: str) -> set[ast.AST | None]:
        """The methods that `x.name()` runs for objects of a class and of those based on it."""
        key = owner, name
        if key not in self._runs_below:
            run = {self._method_run(each, name) for each in _reach({owner}, self._below)}
            # A class whose base is not known may be based on this one.
            loose = self._loose_classes.intersection(self._giving.get(name, ()))
            self._runs_below[key] = run | {None} if loose else run
        return self._runs_below[key]

    def _method_run(self, owner: ast.ClassDef, name: str, inherited: bool = False) -> ast.AST | None:
        """The method that an object of exactly this class runs, or None if that is not certain.

        `inherited` leaves out the class's own method, as `super()` does.
        """
        if inherited and any(len(self._above[each]) > 1 for each in _reach({owner}, self._below)):
            return None  # another base of a subclass may come next
        own = not inherited and ((owner, name) in self.classes[owner].defined or self._gives(owner, name))
        homes = [owner] if own else [place[1] for place in self._providers(owner, name)]
        if len(homes) != 1:
            return None
        home = homes[0]
        module = self.classes[home]
        methods = module.defined.get((home, name), [])
        line = self._line(owner)
        between = line - self._line(home)
        if (
            len(methods) != 1 or home is not owner and between & self._open_classes
            or any(self._may_hide_method(each, name) for each in line)
            or any(_last_name(d) not in _PLAIN_CLASS_DECORATORS for each in between | {owner, home}
                   for d in (getattr(d, "func", d) for d in each.decorator_list))
            or any(classes is None or classes & line for key in (name, None)
                   for _, _, classes in self._given_later.get(key, ()))
        ):
            return None
        return methods[0]

    def _may_hide_method(self, owner: ast.ClassDef, name: str) -> bool:
        """Whether a class, or code elsewhere, gives its objects a value under the name of a method."""
        module, key = self.classes[owner], (owner, "self." + name)
        hidden = {key, (owner, name)} & module.opaque
        return bool(hidden) or module.binding_in(*key) is not None or key in self.set_from_outside


def _as_attribute(scope: ast.AST, name: str) -> tuple[ast.AST, str]:
    """A name in a class body is read as `self.name`."""
    in_class = isinstance(scope, ast.ClassDef) and not name.startswith("self.")
    return scope, f"self.{name}" if in_class else name


def _typed_clients(module: Module) -> list[tuple[ast.AST, str]]:
    """The parameters, variables and attributes whose type names an Anthropic client class."""
    found = []
    for node in module.nodes:
        if isinstance(node, ast.AnnAssign):
            key = _binding_key(module, node.target)
            if key is not None and _names_anthropic_client(module, node.annotation):
                found.append(_as_attribute(*key))
        elif isinstance(node, FUNCTIONS):
            spec = node.args
            for arg in (*spec.posonlyargs, *spec.args, *spec.kwonlyargs, spec.vararg, spec.kwarg):
                if arg is not None and arg.annotation and _names_anthropic_client(module, arg.annotation):
                    found.append((node, arg.arg))
    return found


def _names_anthropic_client(module: Module, annotation: ast.expr) -> bool:
    for node in ast.walk(annotation):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                quoted = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                continue
            if _names_anthropic_client(module, quoted):
                return True
        dotted = module.qualname(node) if isinstance(node, (ast.Name, ast.Attribute)) else None
        if dotted and dotted.startswith("anthropic.") and _names_a_model(dotted):
            return True
    return False


def _folders_around(sources: list[SourceFile]) -> tuple[str, ...]:
    if not sources or sources[0].path is None:
        return ()
    return sources[0].path.parts[: -len(sources[0].rel.split("/"))]


def _star_imports(module: Module, name: str) -> list[tuple[Module, str, bool]]:
    return [(module, origin[:-1] + name, True) for origin in sorted(module.import_options.get("*", ()))]


def _graph_itself(expr: ast.AST) -> ast.AST:
    """The graph that `graph.add_node(...).add_edge(...)` returns."""
    while (
        isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
        and expr.func.attr.startswith(("add_", "set_"))
    ):
        expr = expr.func.value
    return expr


def _always_runs(binding: Binding, value: ast.AST) -> bool:
    """Whether nothing in a function or file can skip an assignment. Methods run in an order that is not known."""
    module = binding.module
    statement = module.parents[value]
    place = module.parents.get(statement)
    while isinstance(place, (ast.With, ast.AsyncWith, ast.Try)):
        place = module.parents[place]
    return isinstance(statement, (ast.Assign, ast.AnnAssign)) and place is binding.scope


def _server_of(module: Module, call: ast.Call, library: str) -> frozenset[Also]:
    elsewhere = library == "azure" or setting(call, SERVER_OPTIONS) is State.SET or any(
        _may_hold(module, k.value, SERVER_OPTIONS) for k in call.keywords if k.arg is None
    )
    return frozenset({Also.OTHER_SERVER}) if elsewhere else frozenset()


def _may_hold(module: Module, options: ast.expr, names: tuple[str, ...]) -> bool:
    """Whether a ** dictionary may hold one of these options. One that is out of sight may."""
    if isinstance(options, ast.Dict):
        return any(dict_value(options, name) is not State.MISSING for name in names)
    binding = module.binding(options)
    if binding is None or module.partly_hidden(options) or _last_name(options) in module.refilled:
        return True
    return any(binding.may_hold(name) for name in names)


def _last_name(expr: ast.AST) -> str:
    return expr.attr if isinstance(expr, ast.Attribute) else getattr(expr, "id", "")


def _is_langchain(dotted: str) -> bool:
    return dotted.partition(".")[0].startswith(("langchain", "langgraph"))


def _other_model(dotted: str) -> str | None:
    """The name of an imported model class if its provider is not supported."""
    parts = dotted.split(".")
    if parts[-1].startswith("from_"):  # such as HuggingFacePipeline.from_model_id
        parts.pop()
    package, name = parts[0], parts[-1]
    if (package, name) in LANGCHAIN_MODELS or (package, name) in SDK_CLIENTS:
        return None
    if package == "anthropic":  # such as AnthropicBedrock, whose defaults were not checked
        return name if re.fullmatch(r"(Async)?Anthropic\w+(?<!Error)", name) else None
    older = package in _OLDER_PACKAGES and len(parts) > 2 and parts[1] in _MODEL_MODULES
    is_model = older and name[:1].isupper() and not name.endswith(("Error", "Exception"))
    return name if is_model or name in _OTHER_MODELS.get(package, ()) else None


def _imports_langchain(module: Module) -> bool:
    return any(map(_is_langchain, module.imports.values()))


# The libraries whose clients work alike. Groq's copies OpenAI's.
_SDK_PACKAGES = {"openai": ("openai", "groq"), "anthropic": ("anthropic",)}


def sdk_of(kind: str) -> str:
    return "anthropic" if kind in ANTHROPIC_KINDS else "openai"


def _imports_sdk(module: Module, sdk: str) -> bool:
    return any(origin.partition(".")[0] in _SDK_PACKAGES[sdk] for origin in module.imports.values())


# What shows that a call to an API with a common name is an AI call, by method or by kind. A database call such as
# `survey.responses.create(text=...)`, or a text message sent with Twilio's `messages.create`, has none of these.
_AI_ARGUMENTS = {
    "stream": ("model", "input", "prompt", "response_id"), "create_variation": ("image",),
    "responses": ("model", "input", "prompt"), "completions": ("prompt", "messages"), "embeddings": ("input",),
    "audio": ("model",), "image": ("prompt",), "moderation": ("input",), "video": ("prompt",),
    "messages": ("model", "max_tokens", "messages"),
}


def _may_ask_a_model(module: Module, node: ast.Call | None, method: str, kind: str) -> bool:
    """Whether a call on an unknown object has an argument of an AI call, or one that is out of sight."""
    if node is None:
        return True  # the method is handed to other code, so its arguments are out of sight
    signs = (*_AI_ARGUMENTS.get(method, _AI_ARGUMENTS.get(kind, ())), "extra_body")
    options = [k.value for k in node.keywords if k.arg is None]
    return (
        any(k.arg in signs for k in node.keywords) or any(isinstance(a, ast.Starred) for a in node.args)
        or any(_may_hold(module, v, signs) or module.binding(v) in module.shared_values for v in options)
    )


def _describes_ai_call(names: set[str | None]) -> bool:
    return "model" in names and bool(names & {"input", "prompt", "messages", "file"})


def _visible_arguments(module: Module, node: ast.Call) -> set[str | None]:
    """The names of a call's arguments, including those in ** dictionaries written in the same file."""
    dicts = [d for k in node.keywords if k.arg is None for d in (k.value, *module.lookup(k.value))]
    keys = [key for d in dicts if isinstance(d, ast.Dict) for key in d.keys if key is not None]
    return {k.arg for k in node.keywords} | {_text_key(key) for key in keys}


_CLIENT_NAME = re.compile(r"(client|llm|(^|_)ai)s?_*$|openai|groq|anthropic|claude", re.IGNORECASE)


def _names_a_client(module: Module, receiver: ast.expr) -> bool:
    """Whether what an API is reached through, or the value it was given, is called something like `client`."""
    for expr in (receiver, *module.lookup(receiver)):
        while isinstance(expr, (ast.Await, ast.Subscript, ast.Call)):
            passes_on = isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and (
                expr.func.attr in LAYER_METHODS or expr.func.attr == "get"
            )
            expr = expr.func.value if passes_on else expr.func if isinstance(expr, ast.Call) else expr.value
        if _CLIENT_NAME.search(_last_name(expr)):
            return True
    return False


_TOOL_PACKAGES = {"langchain_tavily", "langchain_mcp_adapters"}


def _suggests_library_model(dotted: str, name: str) -> int:
    """The same as _suggests_model, for a LangChain class or function."""
    found = _suggests_model(name, POSSIBLE)
    parts = dotted.split(".")
    is_tool = parts[0] in _TOOL_PACKAGES or {"tools", "utilities"} & set(parts) or re.search(
        r"Search(Run|Results|API\w*)?$", name
    )
    if found == POSSIBLE and is_tool:
        return UNLIKELY  # such as TavilySearch, which looks things up
    is_chat_class = re.match(r"Chat[A-Z]", name) and ("chat_models" in dotted or dotted.count(".") == 1)
    return LIKELY if found == POSSIBLE and is_chat_class else found


def _names_a_model(dotted: str) -> bool:
    """Whether an imported name is a client, model, chain or agent, rather than a type, prompt or parser."""
    parts = dotted.split(".")
    if parts[0] in ("openai", "groq"):
        resources = {path[0] for path in SDK_APIS} | {"beta"} | _OLD_OPENAI
        return len(parts) == 1 or (parts[0], parts[1]) in SDK_CLIENTS or parts[1] in resources
    if parts[0] == "anthropic":
        known = (parts[0], parts[-1]) in SDK_CLIENTS or parts[1:2] == ["resources"]
        return len(parts) == 1 or known or _other_model(dotted) is not None
    if not _is_langchain(dotted) or len(parts) == 1:
        return False
    name = next((p for p in reversed(parts) if p[:1].isupper()), parts[-1])
    if dotted == "langchain_core.runnables.chain":
        return False  # a decorator, so the function's own code shows what it calls
    return (
        (parts[0], name) in LANGCHAIN_MODELS or name in AGENT_FACTORIES or name in ("AgentExecutor", "StateGraph")
        or _suggests_library_model(dotted, name) == LIKELY
    )


def _idle_import(module: Module) -> ast.stmt | None:
    """An import of an Anthropic client that the file never uses, so that its purpose is out of sight."""
    for node in module.nodes:
        for name, origin in _imported_names(node, []):
            if origin.startswith("anthropic") and _names_a_model(origin) and name not in module.uses(None):
                return node
    return None


# For following a client that is only named as a type: what on it leads to AI calls, its methods that generate
# nothing, and the places where using it hides nothing.
_CLIENT_PARTS = {"beta", "messages", "completions", "batches"}
_CLIENT_SETUP = {"count_tokens", "list", "retrieve", "delete", "cancel", "results", "close", "aclose", "is_closed"}
_KEEPS_CLIENT = (
    ast.Return, ast.Yield, ast.YieldFrom, ast.Lambda, ast.Expr, ast.If, ast.While, ast.Assert, ast.Compare,
    ast.UnaryOp, ast.FormattedValue,
)


def _only_a_type(module: Module, node: ast.AST) -> bool:
    """Whether a class is only named as a type: in an annotation, an except clause or isinstance."""
    for parent in module.ancestors(node):
        if node in module.annotations or getattr(parent, "returns", None) is node:
            return True
        if isinstance(parent, ast.ExceptHandler) and parent.type is node:
            return True
        if isinstance(parent, ast.Call) and attr_name(parent) in ("isinstance", "issubclass", "cast"):
            return True
        if isinstance(parent, ast.stmt):
            return False
        node = parent
    return False


def _can_run(target: Target, method: str) -> bool:
    if method in EMBED_METHODS or target.kind == "embeddings":
        return method in EMBED_METHODS and target.kind == "embeddings"
    if method in RUN_METHODS or method in ("transform", "atransform"):  # which agents and graphs have too
        return target.api != "sdk"
    return target.api in ("langchain", "executor")


_COLLECTIONS = (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Starred)


def _items_in(value: ast.AST) -> tuple[list[ast.expr], list[ast.expr]]:
    """The items of a list or dictionary that is written out, and the other collections inside it."""
    if isinstance(value, ast.Dict):
        spread = [v for k, v in zip(value.keys, value.values) if k is None]
        items = [v for k, v in zip(value.keys, value.values) if k is not None]
    else:
        spread = []
        items = getattr(value, "elts", [])
        if isinstance(value, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            items = [value.elt]
        elif isinstance(value, ast.DictComp):
            items = [value.value]
    nested = [i for i in items if isinstance(i, _COLLECTIONS)]
    return [i for i in items if not isinstance(i, _COLLECTIONS)], spread + nested


def _holds_tools(holder: ast.AST | None, contents: _Found) -> bool:
    """Whether a collection is named after tools, and nothing in it seems to be a model."""
    return contents.target is None and contents.hidden != LIKELY and _main_word(_items_name(holder)) in _TOOL_WORDS


def _only_declares(method: ast.AST) -> bool:
    """Whether a method is only there for other classes to replace, as an abstract one is."""
    last = method.body[-1]
    if isinstance(last, ast.Return):
        return last.value is None or is_none(last.value)
    is_text = isinstance(last, ast.Expr) and isinstance(last.value, ast.Constant)  # or `...`
    return is_text or isinstance(last, (ast.Pass, ast.Raise))


def _inputs(call: ast.Call) -> list[ast.expr]:
    """The arguments of a call, with lists and tuples opened up."""
    found: list[ast.expr] = []
    pending = [*(k.value for k in reversed(call.keywords)), *reversed(call.args)]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.List, ast.Tuple)):
            pending += reversed(node.elts)
        elif isinstance(node, ast.Starred):
            pending.append(node.value)
        elif not isinstance(node, ast.Constant):
            found.append(node)
    return found


def _reach(start: set[ast.ClassDef], links: dict[ast.ClassDef, set[ast.ClassDef]]) -> set[ast.ClassDef]:
    """The classes given, and all those that can be reached from them."""
    found, pending = set(start), list(start)
    while pending:
        new = links.get(pending.pop(), set()) - found
        found |= new
        pending += new
    return found


def _place_of(module: Module, owner: ast.ClassDef, value: ast.AST) -> str | None:
    """Where a class sets an attribute: "class" for its body, or the name of the method. None under a condition."""
    if isinstance(value, FUNCTIONS):
        return "class"
    place = module.parents.get(module.parents[value])
    if place is owner:
        return "class"
    return place.name if isinstance(place, FUNCTIONS) and module.scope(place) is owner else None


def _how_set(module: Module, owner: ast.ClassDef, name: str) -> str | None:
    """The place where a class sets an attribute that counts for the most, or None if it may not set it at all."""
    binding = module.binding_in(owner, "self." + name)
    values = [v for v in binding.values if v not in module.annotations] if binding is not None else []
    places = {_place_of(module, owner, value): value for value in values}
    # A base class's __init__ that runs later can set it again.
    if "__init__" in places and module.last_init_call(owner) <= places["__init__"].lineno:
        return "__init__"
    if "class" in places or method_of(owner, name) is not None:
        return "class"
    return next((place for place in places if place not in (None, "__init__")), None)


def _is_private(name: str) -> bool:
    """Whether Python gives each class its own attribute with this name."""
    return name.startswith("__") and not name.endswith("__")


def class_around(module: Module, node: ast.AST) -> ast.ClassDef | None:
    return next((s for s in module.enclosing(node) if isinstance(s, ast.ClassDef)), None)


def _around_self(module: Module, expr: ast.AST) -> ast.ClassDef | None:
    """The class that `self`, `cls`, `type(self)` or `self.__class__` is about."""
    if isinstance(expr, ast.Call) and attr_name(expr) == "type" and len(expr.args) == 1:
        expr = expr.args[0]
    elif isinstance(expr, ast.Attribute) and expr.attr == "__class__":
        expr = expr.value
    is_self = isinstance(expr, ast.Name) and expr.id in ("self", "cls")
    return class_around(module, expr) if is_self else None


def _is_other_self(module: Module, expr: ast.AST) -> bool:
    """Whether the `self` or `cls` in `self`, `self.x` or `type(self)` may not be the object that a method is on."""
    while isinstance(expr, ast.Attribute) or isinstance(expr, ast.Call) and attr_name(expr) == "type" and expr.args:
        expr = expr.value if isinstance(expr, ast.Attribute) else expr.args[0]
    if not isinstance(expr, ast.Name) or expr.id not in ("self", "cls"):
        return False
    binding = module.binding(expr)
    method = binding.scope if binding is not None else None
    if not isinstance(method, FUNCTIONS) or not isinstance(module.scope(method), ast.ClassDef):
        return True
    first = [*method.args.posonlyargs, *method.args.args][:1]
    static = any(_last_name(d) == "staticmethod" for d in method.decorator_list)
    return static or len(binding.values) != 1 or module.partly_hidden(expr) or [a.arg for a in first] != [expr.id]


def _follows_super(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Call) and attr_name(expr.value) == "super"


def _doubted(target: Target) -> Target:
    """The same, when something else may be used in its place."""
    unsupported = target.unsupported and target.unsupported | {None}
    return replace(target, is_async=None, also=target.also | {Also.ANOTHER}, unsupported=unsupported)


_DICT_CHANGES = {"update", "setdefault"}


def _entry(written: ast.Dict, key: ast.expr) -> ast.expr | None:
    """The value that a dictionary has for a key written in the code."""
    if not isinstance(key, ast.Constant):
        return None
    same = [v for k, v in zip(written.keys, written.values) if isinstance(k, ast.Constant) and k.value == key.value]
    return same[-1] if same else None


def _may_be_another_class(module: Module, func: ast.AST) -> bool:
    """Whether a client class name may stand for the other kind of client.

    Such as `from openai import AsyncOpenAI as Client` in one branch and `OpenAI as Client` in another.
    """
    if not isinstance(func, ast.Name):
        return False
    options = {o.rpartition(".")[2].startswith("Async") for o in module.import_options[func.id]}
    return len(options) > 1 or module.binding(func) is not None or module.partly_hidden(func)


def _visible_layers(module: Module, expr: ast.AST) -> tuple[ast.Call, ...]:
    """Options added with with_options and similar to a client that is itself unknown."""
    layers: list[ast.Call] = []
    while len(layers) < 10:
        if isinstance(expr, ast.Name):
            values = module.lookup(expr)
            expr = values[-1] if values else expr
        if not (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr in LAYER_METHODS
        ):
            break
        layers.insert(0, expr)
        expr = expr.func.value
    return tuple(layers)


# How model names start, for each provider that init_chat_model works out from the name in LangChain 1.7.1.
_MODEL_STARTS = {"openai": ("gpt-", "o1", "o3", "chatgpt", "text-davinci"), "anthropic": ("claude",)}


def _names_its_model(agent: ast.Call) -> bool:
    """Whether an agent is given the name of a model, instead of an object made elsewhere."""
    return isinstance(agent.args[0] if agent.args else keyword(agent, "model"), ast.Constant)


def _init_model_library(call: ast.Call) -> str | None:
    model = call.args[0] if call.args else keyword(call, "model")
    provider = keyword(call, "model_provider")
    if isinstance(provider, ast.Constant):
        name = str(provider.value)
    elif provider is None and isinstance(model, ast.Constant) and isinstance(model.value, str):
        prefix, colon, _ = model.value.partition(":")
        starts = (known for known, words in _MODEL_STARTS.items() if model.value.lower().startswith(words))
        name = prefix if colon else next(starts, "")
    else:
        return "unknown"
    return name if name in ("openai", "groq", "anthropic") else None
