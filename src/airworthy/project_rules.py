"""Rules that look at text or at the project as a whole."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby
from os.path import commonprefix

from .analysis import (
    ANTHROPIC_APIS, FUNCTIONS, Binding, Module, Project, attr_name, keyword, literal_text,
)
from .call_rules import is_log_call
from .findings import Finding
from .privacy import (
    BEARER_PATTERN, EMAIL_PATTERN, PRIVATE_KEY_PATTERN, SECRET_PATTERN, URL_PASSWORD_PATTERN, Strings, Text,
    is_distinctive, is_secret_name, loosely_named_values, mask, may_be_secret_name, name_of, named_values,
    personal_kinds, secret_kind, shared_secret_parts, words,
)
from .source import SourceFile, is_eval_tool, module_name


def check_project(project: Project, partial: bool = False) -> list[Finding]:
    """`partial` means that some of the project was not seen, so what is missing here may be there."""
    return [
        *check_prompts(project),
        *check_model_names(project),
        *check_personal_data(project),
        *check_answer_tests(project, partial),
    ]


# -- 5. secrets -----------------------------------------------------------------

_SECRET_FIX = (
    "Cancel this key now, create a new one, and read it from an environment variable or "
    "secret store. Remove it from version history too."
)
# The full form of each issuer's keys. Anything looser is reported only as possible.
_KEY_FORM = re.compile(
    r"sk-(?:[A-Za-z0-9]{32,}|(?:proj|svcacct|admin|None)-[\w-]{32,}|ant-[a-z]{3,6}\d\d-[\w-]{32,}|or-v1-[0-9a-f]{32,}"
    r"|lf-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
    r"|gsk_[A-Za-z0-9]{40,}|hf_[A-Za-z0-9]{34}|gh[oprsu]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9]{22}_[A-Za-z0-9]{59}|sk_(?:live|test)_[A-Za-z0-9]{24,}|glpat-[\w-]{20,}"
    r"|lsv2_[a-z]{2}_[0-9a-f]{32}_[0-9a-f]{10}|xox[abeprs]-\d{8,}-[\w-]{20,}|AIza[\w-]{35}|AKIA[A-Z2-7]{16}"
)
# Samples that Stripe, GitHub, Slack, jwt.io and AWS publish, without the start that makes them look like keys.
_PUBLISHED_SAMPLES = (
    "4eC39HqLyjWDarjtT1zdp7dc", "BQokikJOvBiI2HlWgH4olfQ2", "16C7e42F292c6912E7710c838347Ae178B4a",
    "pdFZKVeTuE8sk7oOHcbrzqqy", "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
    "K7MDENG/bPxRfiCYEXAMPLEKEY",
)
# Invented keys marked like this are reported, so that scans can be tried out safely.
_MARKED_FAKE = re.compile(r"FAKE|NOT.?REAL|(?<![A-Za-z])(?i:fake|not.?real)(?![A-Za-z])")
_PLACEHOLDER_IN_KEY = re.compile(r"your|example|placeholder|change.?me|goes.?here|dummy|redacted", re.IGNORECASE)
_FIREBASE_SETTING = re.compile(r"authDomain|projectId|storageBucket|messagingSenderId")
_PRIVATE_KEY_BODY = re.compile(r"KEY-----(?:\s|\\[nr])*[A-Za-z0-9+/=]{24}")

_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9]*(_[A-Z0-9]+)+$")
# Text with a space, in brackets or with a part to be filled in, and patterns and types such as VARCHAR(255).
_NOT_A_VALUE = re.compile(
    r"\s|^<.*>$|^\[.*\]$|\{\w*\}|%\(\w+\)s|\.\.\.$|^\$\w+$|^\w+\(.*\)$|\[[^\]]+\][+*{]|\\[sSwWdDbB]|\(\?[a-z:=!]"
)
# An address, an entry in a secret store, or the hash of a password.
_REFERENCE = re.compile(
    r"^[a-z][a-z0-9+.-]*://|^(?:arn|vault|env|file|ssm|op|keyring|kv):|^\$(?:2[abxy]|argon2\w*|[156])\$"
)
_BLANK_WORDS = {
    "your", "placeholder", "example", "dummy", "changeme", "change", "replace", "insert", "goes", "redacted",
    "missing", "undefined", "disabled", "required", "needed", "unused", "optional", "string", "none", "null",
}
# Words that name a field without being a value for it, as in API_KEY = "X-API-Key".
_LABEL_WORDS = {
    "x", "api", "key", "authorization", "bearer", "client", "user", "id", "name", "field", "header", "label",
    "input", "new", "old", "current", "confirm", "enter", "reset", "forgot", "auth", "hash", "hashed",
    "wrong", "invalid", "incorrect", "missing", "expired",
}
_ADDRESS_WORDS = "user username pass passwd password pwd pw secret"
_FIXTURE_WORDS = re.compile(r"(?i:test|dummy|mock|sample|secret|password)|fake")
_CHUNK = re.compile(r"[A-Z]?[^\W\d_A-Z]+|[A-Z]+|\d+")


def check_secrets(sources: list[SourceFile]) -> tuple[list[Finding], frozenset[str]]:
    """Return findings and the secret values, which callers must keep out of output.

    Ordinary words are left out of the values, because hiding "openai" everywhere would spoil the
    report. `hide_in_source` still hides them where they are used as a secret.
    """
    findings: list[Finding] = []
    values: set[str] = set()
    seen_lines: dict[str, set[int]] = defaultdict(set)

    def add(secret: _Secret) -> None:
        source, lines = secret.source, range(secret.first, secret.last + 1)
        if seen_lines[source.rel].isdisjoint(lines):
            findings.append(Finding(
                5, "critical", source.rel, secret.first, secret.text, _SECRET_FIX,
                possible=secret.possible or source.is_test,
            ))
        seen_lines[source.rel].update(lines)

    for source in sources:
        # Raw lines, so that comments are covered too. The surest key of a line is the one reported.
        for secret in sorted(_keys_in_lines(source), key=lambda s: (s.first, s.possible)):
            values.add(secret.value)
            add(secret)
    files = [_File(source) for source in sources if source.tree is not None]
    modules: dict[str, list[_File]] = defaultdict(list)
    for file in files:
        modules[file.module.rpartition(".")[2]].append(file)
    for file in files:
        for secret in (*_keys_in_strings(file), *_named_secrets(file, modules), *_secrets_in_strings(file)):
            if is_distinctive(secret.value):
                values.add(secret.value)
            if not secret.label and (secret.known_form or not secret.source.is_test or _is_random(secret.value)):
                add(secret)
        # Too doubtful to report, but not to hide.
        doubtful = ((name, _literal_text(node)) for name, node in file.doubtful)
        values.update(value for name, value in doubtful if _is_worth_hiding(name, value))
    values |= shared_secret_parts(file.strings.tree for file in files)
    return findings, frozenset(values)


@dataclass
class _Secret:
    source: SourceFile
    first: int  # line numbers
    last: int
    value: str
    text: str
    possible: bool = True
    known_form: bool = False  # recognised by its form, not by its name
    label: bool = False  # only a name, as in "API_KEY=": kept out of output to be safe, but not reported


class _File:
    """What the names in one file stand for."""

    def __init__(self, source: SourceFile):
        assert source.tree is not None
        self.source = source
        self.module = module_name(source.rel).removesuffix(".__init__")
        self.strings = Strings(source.tree)
        self.classes = {"self", "cls"}
        self.imports: dict[str, tuple[str, str]] = {}  # name used here: module, and name in that module
        entries: set[int] = set()
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Dict):
                entries.update(map(id, node.values))
            elif isinstance(node, ast.ClassDef):
                self.classes.add(node.name)
            elif isinstance(node, ast.Import):
                self.imports |= {a.asname or a.name.rpartition(".")[2]: (a.name, "") for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.imports |= {a.asname or a.name: (node.module or "", a.name) for a in node.names}
        # Name, value, and whether the two only stand side by side, as in {"password": "string"}.
        named = [(name, node, id(node) in entries) for name, node in named_values(source.tree)]
        named += [(name, node, True) for name, node in loosely_named_values(source.tree)]
        self.named = [n for n in named if secret_kind(n[0])]
        self.doubtful = [(name, node) for name, node, _ in named if may_be_secret_name(name)]

    def definitions(self, node: ast.AST, modules: dict[str, list[_File]]) -> list[tuple[_File, ast.expr]]:
        """What a constant such as KEY, config.KEY or Config.KEY is set to, here or in an imported file."""
        name, owner = name_of(node), name_of(node.value) if isinstance(node, ast.Attribute) else ""
        if (not owner or owner in self.classes) and name in self.strings.assigned:
            return [(self, self.strings.assigned[name])]
        module, original = self.imports.get(owner or name, ("", ""))
        places = [(module, name), (f"{module}.{original}", name)] if owner else [(module, original)]
        for module, name in places:
            file = self._imported(module.strip("."), modules)
            if file is not None and name in file.strings.assigned:
                return [(file, file.strings.assigned[name])]
        return []

    def _imported(self, module: str, modules: dict[str, list[_File]]) -> _File | None:
        found = [f for f in modules.get(module.rpartition(".")[2], ()) if f".{f.module}".endswith(f".{module}")]
        # If several files fit, the nearest one.
        return max(found, key=lambda f: len(commonprefix([f.module, self.module])), default=None)

    def lines_of(self, text: Text, span: tuple[int, int]) -> tuple[int, int]:
        """The first and last line of part of a string, even inside triple quotes where possible."""
        nodes = list(text.literals(*span))
        first, last = min(n.lineno for n in nodes), max(n.end_lineno or n.lineno for n in nodes)
        node, start = text.place(span[0])
        if node is not None and len(nodes) == 1 and first < last:
            # Lines may be continued with a backslash, so look for the same occurrence in the source.
            wanted = text.value[slice(*span)].splitlines()
            nth = _literal_text(node)[:start].count(wanted[0]) + 1
            written = "\n".join(self.source.lines[first - 1:last])[node.col_offset:]
            pieces = written.split(wanted[0], nth)
            if len(pieces) > nth:  # otherwise it is written with escapes
                line = last - pieces[-1].count("\n")
                return line, min(line + len(wanted) - 1, last)
        return first, last


def _literal_text(node: ast.AST) -> str:
    value = getattr(node, "value", "")
    return value.decode("latin-1") if isinstance(value, bytes) else value if isinstance(value, str) else ""


# Known forms.


def _key_message(key: str) -> str:
    what = "Slack webhook address" if key.startswith("https") else "key"
    return f"This looks like a real {what}: {mask(key)}."


def _keys_in_lines(source: SourceFile) -> Iterator[_Secret]:
    for number, line in enumerate(source.lines, start=1):
        for match in SECRET_PATTERN.finditer(line):
            doubt = _doubt_about(match, source, number)
            if doubt is not None:
                key = match.group()
                yield _Secret(source, number, number, key, _key_message(key), doubt, known_form=True)


def _keys_in_strings(file: _File) -> Iterator[_Secret]:
    """Keys that are escaped or joined from parts, and private keys, which take several lines."""
    for text in file.strings:
        for match in SECRET_PATTERN.finditer(text.value):
            first, last = file.lines_of(text, match.span())
            doubt = _doubt_about(match, file.source, first)
            if doubt is not None:
                key = match.group()
                yield _Secret(file.source, first, last, key, _key_message(key), doubt or text.indirect, known_form=True)
        for match in PRIVATE_KEY_PATTERN.finditer(text.value):
            if _PRIVATE_KEY_BODY.search(match.group()):
                yield _Secret(file.source, *file.lines_of(text, match.span()), match.group(),
                              "This looks like a private key (hidden).", known_form=True)


def _doubt_about(match: re.Match[str], source: SourceFile, line: int) -> bool | None:
    """Whether a key is merely possible, or None if the text only starts like a key."""
    key = match.group()
    body = re.sub(r"^(?:[a-z0-9]+[-_]|AKIA|AIza)", "", key)
    webhook = key.startswith("https")
    # Webhooks only accept messages, and the web keys of Firebase are meant to be public.
    minor = webhook or key.startswith("AIza") and any(
        _FIREBASE_SETTING.search(nearby) for nearby in source.lines[max(line - 9, 0):line + 8]
    )
    if _MARKED_FAKE.search(key):
        return minor
    if _is_sequence(body, interleaved=True) or _is_slug(body) or _is_published(key):
        return None
    capitals = key.startswith("AKIA")  # these have no lower-case letters, and few digits
    if _PLACEHOLDER_IN_KEY.search(key):
        return None if capitals or not _is_mixed(body) else True
    if webhook:
        return True if _is_mixed(key.rpartition("/")[2]) else None
    whole = not re.match(r"[A-Za-z0-9]", match.string[match.end():match.end() + 1])
    if whole and _KEY_FORM.fullmatch(key) and (capitals or _is_mixed(body)):
        return minor
    longest = max(re.split(r"[-_]", body), key=len)
    if len(longest) >= 16 and re.search(r"\d", longest) and (capitals or _is_mixed(longest)):
        return True
    several_kinds = all(re.search(kind, body) for kind in ("[a-z]", "[A-Z]", r"\d"))
    return True if several_kinds and _average_chunk(body) < 2.5 else None


# Secrets that are recognised by their name.

# These return the value they are given, or fall back to it.
_WRAPPERS = {"SecretStr", "SecretBytes", "Secret", "Field", "str", "bytes"}
_LOOKUPS_WITH_DEFAULT = {"get", "getenv", "pop", "getattr", "config", "env"}


def _named_secrets(file: _File, modules: dict[str, list[_File]]) -> Iterator[_Secret]:
    for name, node, loose in file.named:
        for place, written, value, doubtful in _fixed_values(file, node, loose, modules):
            if secret_kind(name) == "authorization":  # "Basic ...", "Token ..." or the token alone
                value = re.sub(r"^\w+ ", "", value)
            if _may_be_secret(name, value, doubtful):
                text = f"'{secret_kind(name)}' is given a fixed value in the code ({len(value)} characters, hidden)."
                label = not _may_be_secret(name, _without_sign(value), doubtful)
                yield _Secret(place.source, written.lineno, written.end_lineno or written.lineno, value, text, label=label)


def _fixed_values(
    file: _File, node: ast.expr, loose: bool, modules: dict[str, list[_File]]
) -> Iterator[tuple[_File, ast.expr, str, bool]]:
    """The text an expression may stand for: a constant, a default, or one branch or item of it."""
    pending: list[tuple[_File, ast.expr, bool]] = [(file, node, loose)]
    seen: set[int] = set()
    while pending:
        file, node, loose = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, (ast.Name, ast.Attribute)):
            pending += [(place, value, loose) for place, value in file.definitions(node, modules)]
            continue
        text = file.strings.evaluate(node)
        if text.complete:
            yield file, node, text.value, loose
        elif isinstance(node, (ast.NamedExpr, ast.Await)):
            pending.append((file, node.value, loose))
        else:
            pending += [(file, part, True) for part in _alternatives(node)]


def _alternatives(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.IfExp):
        return [node.body, node.orelse]
    if isinstance(node, ast.BoolOp):
        return node.values
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return node.elts
    if isinstance(node, ast.Lambda):
        return [node.body]
    if isinstance(node, ast.Call):
        function = name_of(node.func)
        given = node.args[:1] if function in _WRAPPERS else node.args[1:] if function in _LOOKUPS_WITH_DEFAULT else []
        return [*given, *(k.value for k in node.keywords if k.arg in ("default", "default_factory"))]
    return []


def _without_sign(value: str) -> str:
    """The name in a label such as "OPENAI_API_KEY=" or "password:". Other text is returned as it is."""
    name = value[:-1] if value.endswith(("=", ":")) else ""
    is_name = _ENV_NAME.search(name) or re.fullmatch(r"[A-Z]+", name) or may_be_secret_name(name)
    return name if is_name else value


def _may_be_secret(name: str, value: str, loose: bool) -> bool:
    if len(value) < 6 or _is_blank(value) or _is_label(name, value):
        return False
    if not is_secret_name(name):
        return _looks_random(value)
    kind = secret_kind(name)
    if kind.startswith(("pass", "secret_key")):  # people do choose plain words for these
        return not (loose and _is_words(value))
    if kind.startswith("secret"):
        return not (_is_slug(value) or loose and _is_words(value))
    return not (_is_slug(value) or _is_sequence(value) or _is_words(re.sub(r"[-_]?1234?5?6?7?8?9?0?$", "", value)))


def _is_worth_hiding(name: str, value: str) -> bool:
    if is_secret_name(name) and re.search(r"\s", value):  # a password, or a sentence about one
        joined = re.sub(r"\s", "", value)
        return _looks_random(joined) and _is_mixed(joined)
    if is_secret_name(name) and len(value) >= 6 and is_distinctive(value):
        return not (_is_blank(value) or _is_label(name, value))
    return _looks_random(value)


def _is_blank(value: str) -> bool:
    """True for placeholders, references and other text that cannot be a secret."""
    if _ENV_NAME.search(value) or _NOT_A_VALUE.search(value) or _REFERENCE.search(value) or _is_published(value):
        return True
    if len(set(value.lower())) <= 2 and not re.search(r"\d", value):  # xxxxxx, ******
        return True
    if re.search(r"[/\\]", value) and _is_slug(value):  # a path
        return True
    chunks = {chunk.lower() for chunk in _CHUNK.findall(value)}
    return bool(re.fullmatch(r"[\w./:-]+", value)) and _average_chunk(value) >= 3 and (
        not chunks.isdisjoint(_BLANK_WORDS) or bool(re.match(r"(?i)your[a-z]+$", value)))


def _is_published(value: str) -> bool:
    return any(sample in value for sample in _PUBLISHED_SAMPLES)


def _is_label(name: str, value: str) -> bool:
    """True if the value only repeats the name, as in PASSWORD = "password"."""
    parts = words(value)
    if not parts or not value.isascii():
        return False
    return set(parts) <= {*words(name), *_LABEL_WORDS} or "".join(parts) == "".join(words(name))


# Bearer tokens, and passwords in addresses.


def _secrets_in_strings(file: _File) -> Iterator[_Secret]:
    for text in file.strings:
        for match in BEARER_PATTERN.finditer(text.value):
            token = match.group(1)
            if not (_is_blank(token) or _is_slug(token) or _is_sequence(token)):
                yield _Secret(file.source, *file.lines_of(text, match.span(1)), token,
                              f"A bearer token is written in the code ({len(token)} characters, hidden).")
        for match in URL_PASSWORD_PATTERN.finditer(text.value):
            user, password = match.groups()
            if re.search(r"[?#]", password):  # an @ after these is not the end of the password
                password = re.split(r"[?#]", password)[0].rpartition("@")[0]
            scheme = re.search(r"\w*$", text.value[max(match.start() - 40, 0):match.start()])
            if password.lower() != (scheme and scheme.group().lower()) and _is_address_password(user, password):
                span = match.start(2), match.start(2) + len(password)
                yield _Secret(file.source, *file.lines_of(text, span), password,
                              f"A password is written in an address in the code ({len(password)} characters, hidden).")


def _is_address_password(user: str, password: str) -> bool:
    if not password or re.search(r"[?#]", user) or re.match(r"\d{1,5}/", password):
        return False  # a port, and then an @ in a path or query
    return not (
        password.lower() == user.lower() or _is_blank(password) or _is_label(_ADDRESS_WORDS, password)
        or re.search(r"^[$<{]|^%[s(]", password)
    )


# What values look like.


def _average_chunk(value: str) -> float:
    """The average length of runs of one kind of character. Words have long ones, random text short ones."""
    chunks = _CHUNK.findall(value)
    return sum(map(len, chunks)) / len(chunks) if chunks else 0


def _is_mixed(text: str) -> bool:
    return _average_chunk(text) < 4 or len(re.findall(r"\d+", text)) >= 3


def _is_words(value: str) -> bool:
    """Words alone, such as "missing", "PasswordInput" or "openai-credentials"."""
    return (
        re.fullmatch(r"[^\W\d]+(?:[-./:]+[^\W\d]+)*", value) is not None and _average_chunk(value) >= 3
        and max(map(len, _CHUNK.findall(value))) <= 24
    )


def _is_slug(value: str) -> bool:
    """Words and plain numbers with separators, such as "faq/2024/openai-key" or "eu-west-1"."""
    parts = [part for part in re.split(r"[-_./\\:]+", value) if part]
    return (
        len(parts) > 1 and all(re.fullmatch(r"[^\W\d]+\d{0,3}|\d+", part) for part in parts)
        and re.search(r"[^\W\d_]{2}", value) is not None and _average_chunk(value) >= 2.5
        and all(len(part) < 12 or _average_chunk(part) >= 2.5 for part in parts)  # long and mixed is not a word
    )


def _is_sequence(text: str, least: int = 6, interleaved: bool = False) -> bool:
    """True if at least half of the text is repeated or runs in order, as in 1234567890abcdef.

    With interleaved, letters and digits are followed separately, so that a1b2c3d4e5f6 is seen too.
    """
    text = text.lower()
    if re.search(r"(.{3,12}?)\1\1", text):
        return True
    ordered = 0
    for characters in (re.findall(r"[a-z]", text), re.findall(r"\d", text)) if interleaved else (text,):
        steps = [1 if a + b == "90" else ord(b) - ord(a) for a, b in zip(characters, characters[1:])]
        for step, run in groupby(steps):
            length = len(list(run)) + 1
            if step in (-1, 0, 1) and length >= least:
                ordered += length
    return ordered * 2 >= len(text)


def _looks_random(value: str) -> bool:
    return (
        len(value) >= 12 and bool(re.search(r"\d", value) and re.search(r"[A-Za-z]", value))
        and not _is_slug(value) and not _is_sequence(value) and not _is_blank(value)
    )


def _is_random(value: str) -> bool:
    """Stricter still, for test folders, where most values are made up."""
    return (
        len(value) >= 16 and _looks_random(value) and _average_chunk(value) < 3.5
        and not _is_sequence(value, least=3, interleaved=True) and not _FIXTURE_WORDS.search(value)
    )


# -- 6. scattered prompts -------------------------------------------------------

_MIN_PROMPT = 30
_PROMPT_NAME = re.compile(r"(^|_)(prompt|instructions|system_message)s?($|_)", re.IGNORECASE)
_PROMPT_ARGS = {"system_prompt", "instructions", "prompt", "template"}
_ANTHROPIC_METHODS = set(ANTHROPIC_APIS[("messages",)])
_MESSAGE_CLASSES = {"SystemMessage", "HumanMessage", "SystemMessagePromptTemplate", "PromptTemplate", "ChatPromptTemplate"}
_ROLES = {"system", "user", "developer", "human"}
_PROMPT_FOLDERS = {"prompt", "prompts", "prompt_templates"}
_FILE_PATH = re.compile(r"[\w./\\:{}-]+", re.ASCII)  # ASCII, because some languages write prompts without spaces


def _prompts(module: Module) -> list[ast.AST]:
    """Fixed prompt text written in a module."""
    found: dict[int, ast.AST] = {}

    def consider(node: ast.AST | None) -> None:
        text = (literal_text(node) or "").strip()
        if node is not None and len(text) >= _MIN_PROMPT and not _FILE_PATH.fullmatch(text):
            found.setdefault(node.lineno, node)

    for node in module.nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(_PROMPT_NAME.search(name_of(t)) for t in targets):
                for value in node.value.values if isinstance(node.value, ast.Dict) else [node.value]:
                    consider(value)
        elif isinstance(node, ast.Dict):
            entries = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
            role = entries.get("role")
            if isinstance(role, ast.Constant) and role.value in _ROLES:
                consider(entries.get("content"))
        elif isinstance(node, ast.Tuple) and len(node.elts) == 2:
            if isinstance(node.elts[0], ast.Constant) and node.elts[0].value in _ROLES:
                consider(node.elts[1])
        elif isinstance(node, ast.Call):
            for key in node.keywords:
                # Anthropic's calls take the system prompt as an argument of its own.
                if key.arg in _PROMPT_ARGS or key.arg == "system" and attr_name(node) in _ANTHROPIC_METHODS:
                    consider(key.value)
            names = {attr_name(node)}
            if isinstance(node.func, ast.Attribute):
                names.add(name_of(node.func.value))
            if names & _MESSAGE_CLASSES:
                consider(keyword(node, "content") or (node.args[0] if node.args else None))
    return list(found.values())


def _imports_ai(module: Module) -> bool:
    return any(v.split(".")[0].startswith(("openai", "groq", "anthropic", "litellm", "langchain", "langgraph"))
               for v in module.imports.values())


def check_prompts(project: Project) -> list[Finding]:
    by_module = []
    for module in project.app_modules:
        *folders, name = module.rel.lower().split("/")
        if "prompt" in name or not _PROMPT_FOLDERS.isdisjoint(folders):
            continue  # already a dedicated place for prompts
        prompts = _prompts(module)
        if prompts and (_imports_ai(module) or any(c.module is module for c in project.calls)):
            by_module.append((module, prompts))
    if len(by_module) < 2:
        return []
    return [
        Finding(
            6, "low", module.rel, min(p.lineno for p in prompts),
            f"{len(prompts)} prompt{'s' if len(prompts) > 1 else ''} written directly in this file; "
            f"prompts are spread over {len(by_module)} files.",
            "Move prompts into one module, such as prompts.py, and import them from there.",
        )
        for module, prompts in by_module
    ]


# -- 7. repeated model names ----------------------------------------------------


_PROVIDER_PREFIX = re.compile(r"^(?:openai|azure_openai|groq|anthropic|google_genai|google_vertexai|mistralai):")


def _model_name(text: str) -> str:
    """Without the provider, as in openai:gpt-4o. The end of llama3:latest is part of the name."""
    return _PROVIDER_PREFIX.sub("", text)


def _is_model_name(text: str) -> bool:
    """False for a plain word such as "default", which is likely to mean something else elsewhere."""
    return bool(re.search(r"[^A-Za-z]", text))


# Joined to letters or digits, these are common in model names, as in gpt4o or llama3.
_MODEL_FAMILY = re.compile(r"gpt|llama|claude|gemini|gemma|mi[sx]tral|qwen|deepseek|phi\d|^o\d", re.IGNORECASE)
_SECRET_IN_NAME = re.compile(
    r"(?<![A-Za-z0-9])(?:sk|pk|gsk|hf|gh[oprsu]|glpat|xox[abeprs]|github_pat|lsv2)[-_]|(?:AKIA|AIza)[\w-]{8}"
    r"|passw|pwd|secret|token|bearer|credential|api[-_]?key",
    re.IGNORECASE,
)


def _shown_name(name: str) -> str:
    if _is_plain_model_name(name):
        return f"Model name '{name}'"
    return "The same model name (not shown, because it may hold a key)"


def _is_plain_model_name(name: str) -> bool:
    """Whether a value reads like a model or deployment name, and not like a key, password or address."""
    if not re.fullmatch(r"\w[\w.:/+-]{0,79}", name) or "://" in name or _SECRET_IN_NAME.search(name):
        return False
    name = re.sub(r"^(ft:.+):\w{6,10}$", r"\1", name)  # a fine-tuned model ends in a short code
    words_seen = _MODEL_FAMILY.search(name) or re.search(r"[A-Z]?[a-z]{3}|[A-Z]{3}", name)
    return bool(words_seen) and not any(map(_is_code, re.split(r"[\W_]+", name)))


def _is_code(part: str) -> bool:
    """Whether part of a name mixes letters and digits as a key does, unlike "8x7b" or "gpt4o"."""
    if len(part) >= 16 and re.search(r"\d", part) or re.fullmatch(r"\d{9,}", part):
        return True
    chunks = len(_CHUNK.findall(part))
    return len(part) >= 8 and not _MODEL_FAMILY.search(part) and (
        chunks >= 3 if re.search(r"\d", part) else chunks >= 4 and _average_chunk(part) < 3
    )


def _written_values(project: Project, module: Module, expr: ast.AST | None) -> set[str]:
    """The fixed text an expression may stand for, followed through constants, also in other files."""
    found: set[str] = set()
    pending = [(module, expr)]
    seen: set[ast.AST] = set()
    while pending:
        module, node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if isinstance(node, ast.Constant):
            found |= {node.value} if isinstance(node.value, str) else set()
        elif isinstance(node, (ast.IfExp, ast.BoolOp)):
            options = node.values if isinstance(node, ast.BoolOp) else [node.body, node.orelse]
            pending += [(module, option) for option in options]
        elif isinstance(node, ast.Call) and attr_name(node) in ("getenv", "get") and len(node.args) == 2:
            pending.append((module, node.args[1]))  # os.getenv("MODEL", "gpt-4o")
        elif isinstance(node, (ast.Name, ast.Attribute)):
            pending += _definitions(project, module, node)
    return found


def _definitions(project: Project, module: Module, name: ast.AST) -> list[tuple[Module, ast.AST]]:
    binding = module.binding(name)
    if binding is None:
        owner_name, _, attribute = (module.qualname(name) or "").rpartition(".")
        owner = project.find_module(owner_name, module) if owner_name else None
        binding = owner.binding_in(owner.tree, attribute) if owner is not None else None
    if binding is None:
        return []
    values = [value for value in binding.values if value not in binding.module.annotations]
    if isinstance(binding.scope, FUNCTIONS):
        values += [value for arg, value in named_values(binding.scope.args) if arg == binding.name]  # its default
    return [(binding.module, value) for value in values]


def check_model_names(project: Project) -> list[Finding]:
    names: set[str] = set()
    calls = [(c.module, c.node) for c in project.calls]
    made = [(t.module, t.origin) for t in project.constructors + project.agents]
    for module, call in calls + made + project.other_models:
        assert module is not None and call is not None
        given = [keyword(call, name) for name in ("model", "model_name", "model_id")]
        if attr_name(call) in ("init_chat_model", "create_agent") and call.args:
            given.append(call.args[0])
        for expr in given:
            names |= {_model_name(value) for value in _written_values(project, module, expr)}
    for ai_call in project.calls:
        if ai_call.kind == "litellm" and ai_call.args:  # completion("gpt-4o", messages)
            names |= {_model_name(value) for value in _written_values(project, ai_call.module, ai_call.args[0])}
    places: dict[str, dict[str, int]] = defaultdict(dict)
    for module in project.app_modules:
        for node in module.nodes:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                name = _model_name(node.value)
                if name in names:
                    line = places[name].get(module.rel, node.lineno)
                    places[name][module.rel] = min(line, node.lineno)
    findings = []
    for name, files in sorted(places.items()):
        if _is_model_name(name) and len(files) > 1:
            (first_file, line), *others = sorted(files.items())
            also = ", ".join(f"{f}:{n}" for f, n in others)
            findings.append(Finding(
                7, "low", first_file, line,
                f"{_shown_name(name)} is written in {len(files)} files (also {also}).",
                "Define it once in a settings module and import it.",
            ))
    return findings


# -- 9. personal data -----------------------------------------------------------

# Calls whose result no longer holds the text they were given.
_CLEANERS = re.compile(
    r"mask|redact|hash|anonymi|scrub|pseudonymi|^(bool|type|id)$|(^|_)(len|length|count|size|tokens|is|has|valid)($|_)",
    re.IGNORECASE,
)
_AI_TEXT = {
    "prompt", "prompts", "messages", "completion", "answer", "answers", "reply", "transcript", "conversation",
    "question", "questions", "user_input", "user_message", "user_query", "user_question", "output_text",
}
_MAYBE_AI_TEXT = {"query", "message", "text"}  # counted only if they are also sent to the AI
# The parts of an answer that hold its text. Others, such as `usage` and `id`, do not.
_TEXT_PARTS = {"choices", "message", "delta", "content", "text", "output", "output_parsed", "parsed", "messages"}
_TEXT_FUNCTIONS = {"str", "repr", "dumps", "format", "join", "pformat"}
_PLURAL = re.compile(r"(?<=[a-rt-z])s(?=_|$|[A-Z])")


def _personal(names: set[str]) -> str:
    """The kinds of personal data that names suggest. A name itself is never shown: it may be a
    dictionary key such as "email_asha@example.org"."""
    return ", ".join(sorted(set().union(*(personal_kinds(_PLURAL.sub("", name)) for name in names))))


class _DataNames:
    """Variable, attribute and key names whose values flow into expressions.

    Names are followed back through up to three assignments. What an assigned name brings in is
    worked out once for each number of steps left, because notebook-style code can assign the same
    name hundreds of times.
    """

    def __init__(self) -> None:
        self._assigned: dict[tuple[Binding, int], frozenset[str]] = {}

    def of(self, module: Module, nodes: list[ast.AST], depth: int = 3) -> set[str]:
        names: set[str] = set()
        pending = [(node, depth) for node in nodes]
        while pending:  # not recursive, because generated code can nest thousands of expressions
            node, depth = pending.pop()
            if isinstance(node, ast.Call):
                if _CLEANERS.search(attr_name(node)):
                    continue
                if isinstance(node.func, ast.Attribute):
                    pending.append((node.func.value, depth))
                    if node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant):
                        names.add(str(node.args[0].value))
                pending += [(n, depth) for n in (*node.args, *(k.value for k in node.keywords))]
            elif isinstance(node, ast.Name):
                names.add(node.id)
                binding = module.binding(node) if depth else None
                if binding is not None:
                    names |= self._of_binding(binding, depth - 1)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.Subscript):
                if isinstance(node.slice, ast.Constant):
                    names.add(str(node.slice.value))
                pending.append((node.value, 0))
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, str) and EMAIL_PATTERN.search(node.value):
                    names.add("email")
            else:
                pending += [(child, depth) for child in ast.iter_child_nodes(node)]
        return names

    def _of_binding(self, binding: Binding, depth: int) -> frozenset[str]:
        key = (binding, depth)
        if key not in self._assigned:
            self._assigned[key] = frozenset(self.of(binding.module, binding.values, depth))
        return self._assigned[key]


class _AIText:
    """Finds prompts, questions and answers in the values given to a log call."""

    def __init__(self, project: Project, sent: dict[Module, set[str]]) -> None:
        self._answers = {c.node for c in project.calls}
        self._sent = sent  # names whose values go to the AI
        self._held: dict[Binding, bool] = {}

    def in_any(self, module: Module, values: list[ast.expr]) -> bool:
        return self._search(module, list(values), set(), False)

    def _held_by(self, binding: Binding) -> bool:
        if binding not in self._held:
            values = [v for v in binding.values if v not in binding.module.annotations]
            self._held[binding] = self._search(binding.module, values, {binding}, True)
        return self._held[binding]

    def _search(self, module: Module, pending: list, followed: set[Binding], from_name: bool) -> bool:
        """`from_name` is set after following a name. A call then counts only if it keeps the text, as str() does."""
        named = _AI_TEXT | _MAYBE_AI_TEXT & self._sent.get(module, set())
        while pending:
            node = pending.pop()
            if node in self._answers:
                return True
            if isinstance(node, ast.Call):
                name = attr_name(node)
                if _CLEANERS.search(name):
                    continue
                if isinstance(node.func, ast.Attribute):
                    pending.append(node.func.value)
                if not from_name or name in _TEXT_FUNCTIONS:
                    pending += [*node.args, *(k.value for k in node.keywords)]
            elif isinstance(node, ast.Name):
                if node.id in named:
                    return True
                binding = module.binding(node)
                if binding is None or binding in followed:
                    continue
                followed.add(binding)
                if from_name:
                    pending += [v for v in binding.values if v not in module.annotations]
                elif self._held_by(binding):
                    return True
            elif isinstance(node, (ast.Attribute, ast.Subscript)):
                part = node.attr if isinstance(node, ast.Attribute) else getattr(node.slice, "value", None)
                if part in _AI_TEXT:
                    return True
                if not isinstance(part, str) or part in _TEXT_PARTS:  # not a string: messages[-1], prompt[:50]
                    pending.append(node.value)
            elif isinstance(node, ast.IfExp):
                pending += [node.body, node.orelse]
            elif not isinstance(node, (ast.Compare, ast.arg)):
                pending += ast.iter_child_nodes(node)
        return False


def check_personal_data(project: Project) -> list[Finding]:
    findings = []
    seen: set[tuple[str, int]] = set()
    data_names = _DataNames()
    sent: dict[Module, set[str]] = defaultdict(set)

    def add(module: Module, line: int, text: str, fix: str) -> None:
        if (module.rel, line) not in seen:
            seen.add((module.rel, line))
            findings.append(Finding(9, "medium", module.rel, line, text, fix, possible=True))

    for call in project.calls:
        inputs = [*call.args, *(k.value for k in call.node.keywords)]
        names = data_names.of(call.module, inputs)
        sent[call.module] |= names
        personal = _personal(names)
        if personal:
            add(call.module, call.node.lineno,
                f"Personal data may be sent to the AI provider ({personal}).",
                "Check whether the AI needs these details. Remove or mask them, and confirm the "
                "provider terms allow it.")
    ai_text = _AIText(project, sent)
    for module in project.app_modules:
        for node in module.nodes:
            logs = is_log_call(module, node)
            prints = isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"
            if not (logs or prints):
                continue
            assert isinstance(node, ast.Call)
            values = [*node.args, *(k.value for k in node.keywords)]
            personal = _personal(data_names.of(module, values, depth=0))
            if personal:
                add(module, node.lineno,
                    f"Personal data may be written to {'logs' if logs else 'console output'} ({personal}).",
                    "Log an internal reference instead of personal details.")
            elif logs and module in sent and ai_text.in_any(module, values):
                add(module, node.lineno,
                    "Prompt or answer text may be written to logs, including anything users typed.",
                    "Log the model, timing and token counts instead of the text.")
    return findings


# -- 10. answer tests -----------------------------------------------------------

_FAKES = re.compile(r"mock|monkeypatch|fake|stub|^vcr$|cassette", re.IGNORECASE)
_FAKE_LIBRARIES = {"responses", "respx", "vcr", "httpretty", "pytest_httpx"}
_HTTP_METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "request"}
# unittest and mock checks that do not look at what an answer says.
_WEAK_CHECKS = re.compile(r"assert(IsInstance|NotIsInstance|IsNone|IsNotNone)$|assert_(not_|any_|has_)?(called|awaited|call)")


def _functions_reaching_ai(project: Project) -> set[str]:
    reached = {
        f.name for c in project.calls if (f := c.module.function(c.node)) is not None
    }
    pending = list(reached)
    while pending:
        for module, call in project.callers.get(pending.pop(), []):
            function = module.function(call)
            if function is not None and function.name not in reached:
                reached.add(function.name)
                pending.append(function.name)
    return reached


def _may_be_ai_function(project: Project, module: Module, call: ast.Call) -> bool:
    """Whether a call in a test can be to the project's function of that name, not subprocess.run or client.get."""
    func = call.func
    root = func
    while isinstance(root, ast.Attribute):
        root = root.value
    dotted = module.qualname(func)
    if dotted and module.binding(root) is None:
        return _is_from_project(project, module, dotted.split("."))
    return isinstance(func, ast.Name) or attr_name(call) not in _HTTP_METHODS


def _is_from_project(project: Project, module: Module, parts: list[str]) -> bool:
    """Whether an imported name comes from a scanned file, also as `shop.app` when the folder `shop` is scanned."""
    around = module.source.path.parts[: -len(module.rel.split("/"))]
    for skip in range(len(parts)):
        if skip and tuple(parts[:skip]) != around[-skip:]:
            continue
        starts = {".".join(parts[skip:end]) for end in range(skip + 1, len(parts) + 1)}
        if any(f".{m.dotted}".endswith(f".{start}") for m in project.modules for start in starts):
            return True
    return False


def _checks_content(node: ast.AST) -> bool:
    """Whether this is a check that could look at what an answer says, not only that there is one."""
    if isinstance(node, ast.Call):
        return attr_name(node).startswith("assert") and not _WEAK_CHECKS.match(attr_name(node))
    if not isinstance(node, ast.Assert):
        return False
    parts = node.test.values if isinstance(node.test, ast.BoolOp) else [node.test]
    return not all(map(_is_weak, parts))


def _is_weak(test: ast.expr) -> bool:
    if isinstance(test, ast.Compare):
        return all(isinstance(c, ast.Constant) and c.value in (None, "", 0) for c in test.comparators)
    return isinstance(test, ast.Constant) or isinstance(test, ast.Call) and attr_name(test) == "isinstance"


def _uses_fakes(module: Module) -> bool:
    """Whether a test file replaces something with a fake. Text such as a question about fake news does not count."""
    imported = module.imports.values()
    return any(v.split(".")[0] in _FAKE_LIBRARIES or _FAKES.search(v) for v in imported) or any(
        _FAKES.search(getattr(n, "id", None) or getattr(n, "attr", None) or getattr(n, "arg", None) or "")
        for n in module.nodes if isinstance(n, (ast.Name, ast.Attribute, ast.arg))
    )


def _runs_evaluation(module: Module) -> bool:
    imported = set(module.imports.values())
    if any(map(is_eval_tool, imported)):
        return True
    return any(v.split(".")[0] == "langsmith" for v in imported) and any(  # Client().evaluate(...)
        isinstance(n, ast.Call) and attr_name(n) in ("evaluate", "aevaluate") for n in module.nodes
    )


def _tests_answers(project: Project, module: Module, ai_functions: set[str]) -> bool:
    """Whether a function in a test file calls an AI function, perhaps through a helper or fixture, and checks the result."""
    reaching, checking = set(), []
    for function in (n for n in module.nodes if isinstance(n, FUNCTIONS)):
        inside = list(ast.walk(function))
        calls = [n for n in inside if isinstance(n, ast.Call)]
        if any(attr_name(c) in ai_functions and _may_be_ai_function(project, module, c) for c in calls):
            reaching.add(function.name)
        if any(map(_checks_content, inside)):
            used = {attr_name(c) for c in calls} | {a.arg for a in ast.walk(function.args) if isinstance(a, ast.arg)}
            checking.append((function.name, used))
    return any(name in reaching or used & reaching for name, used in checking)


def check_answer_tests(project: Project, partial: bool = False) -> list[Finding]:
    if not project.calls or any(map(_runs_evaluation, project.modules)):
        return []
    tests = [m for m in project.modules if m.source.is_test]
    named = [m for m in project.modules if m.source.named_like_test or "evaluat" in m.rel.lower()]
    faking = {m.rel.rpartition("/")[0] for m in tests if m.rel.endswith("conftest.py") and _uses_fakes(m)}
    ai_functions = _functions_reaching_ai(project)
    unsure = False
    for module in tests:
        if _tests_answers(project, module, ai_functions):
            folder = module.rel.rpartition("/")[0]
            if not _uses_fakes(module) and not any(f == "" or f"{folder}/".startswith(f"{f}/") for f in faking):
                return []
            unsure = True
    first = min(project.calls, key=lambda c: (c.module.rel, c.node.lineno))
    if unsure:
        text = "Tests call the AI features but appear to use a fake AI, so answer quality may be untested."
    elif tests:
        text = "The project has tests, but none were seen checking what the AI answers."
    elif named:
        text = "Some files are named like tests or evaluations, but none were seen checking what the AI answers."
    elif partial:
        text = "No tests that check what the AI answers were seen, but some of the project was not scanned or not read."
    else:
        text = "The project has no tests that check what the AI answers."
    return [Finding(
        10, "medium", first.module.rel, first.node.lineno,
        f"{text} (Applies to the whole project; the first AI call is shown.)",
        "Start with 10 to 20 real questions and a check for each answer, and run them before every prompt or model change.",
        possible=bool(tests or named or partial),
    )]
