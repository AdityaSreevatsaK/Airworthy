"""Detecting secrets, and keeping them, personal data and control characters out of all output.

Two layers keep secrets, email addresses and similar text out of what is shown:

- `hide_in_source` masks source code before it is compared or shown. It works by position, so it
  covers secrets that are escaped, split over lines or joined from parts, and short passwords.
- `redact` masks finished text by known values and key formats. All output passes through it.

Neither is used for text that is written to a scanned project.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator
from functools import lru_cache

from .source import parse

HIDDEN = "****(hidden)"
# Stands for a part of a string that is only known when the program runs.
UNKNOWN = "\x00"

SECRET_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    # The digit is looked for within a limit, so that "sk-" repeated many times takes linear time.
    r"(?:sk|xox[abeprs]|glpat)-(?=[A-Za-z0-9_\-]{0,200}\d)[A-Za-z0-9_\-]{20,}"
    r"|(?:gsk|hf|gh[oprsu]|sk_live|sk_test)_[A-Za-z0-9]{20,}"
    # A digit and a long unbroken run, so that ordinary names with these prefixes do not match.
    r"|(?:github_pat|lsv2_[a-z]{2})_(?=[A-Za-z0-9_]{0,200}\d)[A-Za-z0-9]{16,}[A-Za-z0-9_]*"
    r"|https://hooks\.slack\.com/(?:services|workflows)/[A-Za-z0-9/]{16,}"
    r"|AIza[0-9A-Za-z_\-]{35}"
    r"|AKIA[0-9A-Z]{16}"
    r")"
)
# At least one digit, so that ordinary words after "bearer" do not match.
BEARER_PATTERN = re.compile(
    r"\bbearer\s+(?=[A-Za-z._~+/\-]*\d)([A-Za-z0-9._~+/\-]{16,}=*)(?![A-Za-z0-9._~+/={%$<\-\x00])", re.IGNORECASE
)
# The user name and password in an address such as postgres://user:password@host.
URL_PASSWORD_PATTERN = re.compile(
    r"://([^\s:/@'\"]{0,200}):(?!\{[^{}\s]*\}@|%s@)([^\s'\"\x00]{1,200})@"
)
# The value of ?api_key=... in an address.
_QUERY_SECRET = re.compile(
    r"[?&](?:api[_-]?key|key|token|access[_-]?token|auth|secret|client_secret|password|sig|signature)="
    r"(?=[^\s&'\"]{0,200}\d)([^\s&#'\"<>{}\x00]{12,})", re.IGNORECASE,
)
PRIVATE_KEY_PATTERN = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*-----|\Z)")
# The lookbehind makes long unbroken text, such as an embedded image, take linear time. The second
# check leaves out the "s@host" of a "%s@host" template.
EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])(?!(?<=%)s@)[\w.+-]+(?:'[\w.+-]+)?@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}"
)
_PHONE = re.compile(r"(?<![\w.])\+\d[\d ().-]{7,17}\d(?!\w)")
_CONTROL = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069\ud800-\udfff]"
)

_PROVIDER = (
    r"(?:openai|open_ai|azure|groq|anthropic|claude|gemini|google|mistral|cohere|together|deepseek|openrouter|"
    r"perplexity|huggingface|hugging_face|hf|replicate|langsmith|langchain|pinecone|tavily|serpapi|elevenlabs|"
    r"github|gitlab|slack|discord|telegram|stripe|twilio|sendgrid|aws)"
)
_SECRET_WORDS = r"((?:api_?key|secret|secret_key|passwd|password|access_token|auth_token)s?)"
_SECRET_NAME = re.compile(rf"(^|_){_SECRET_WORDS}(_?\d+)?$")  # also password2 and API_KEY_2
_SUFFIXED_NAME = re.compile(rf"(^|_){_SECRET_WORDS}(?=(_[a-z0-9]+){{1,2}}$)")  # API_KEY_PROD
_LIKELY_NAME = re.compile(rf"(^|_)({_PROVIDER}_(?:key|token)|authorization)$")
_MAYBE_SECRET_NAME = re.compile(
    r"(^|_)(keys?|tokens?|pass|pwd|pw|passphrase|credentials?|creds|auth|authorization|bearer|dsn|connection_string)$"
    r"|api_?key|secret|password|passwd|token"  # anywhere, as in API_KEY_PROD
)
# Text such as `password = hunter2` inside a comment or string.
_ASSIGNED = re.compile(
    r"(?<![A-Za-z])(?:api[_-]?key|secret(?:[_-]?key)?|passwd|password|pwd|passphrase|private[_-]?key"
    rf"|(?:access|auth|bearer|refresh)[_-]?token|{_PROVIDER}[_-](?:key|token))[\"']?"
    r"(?:(?:\s*:\s*\w+)?\s*={1,2}\s*(?:[\"']([^\"'\n\x00]+)|([^\s\"'\x00]+))"
    r"|\s*:\s*(?:[\"']([^\"'\n\x00]+)|(?=[^\s\"'\x00]*\d)([^\s\"'\x00]{4,})))",
    re.IGNORECASE,
)
_PERSONAL_WORDS = {
    "email", "phone", "mobile", "ssn", "aadhaar", "aadhar", "passport", "dob", "birthdate",
    "birthday", "surname", "salary", "patient", "postcode", "iban",
}
_PERSONAL_PAIRS = {
    "full name", "first name", "last name", "customer name", "user name", "home address",
    "street address", "postal address", "delivery address", "billing address", "account number",
    "card number", "birth date", "national id", "medical history",
}
_NOT_DATA = {
    "template", "count", "sent", "subject", "enabled", "valid", "type", "format", "prompt",
    "length", "hash", "masked", "redacted", "client", "service", "id", "field", "regex", "pattern",
}
# Words that may stand beside those in a key without saying whose data it is.
_IMPERSONAL_WORDS = {
    "customer", "user", "contact", "patient", "employee", "work", "home", "mobile", "primary", "number", "no",
    "address", "name", "date",
}


# -- finished text --------------------------------------------------------------


def mask(secret: str) -> str:
    # Only well-known prefixes: the start of an ordinary password must not be shown.
    prefix = re.match(r"(?:sk|gsk|hf|gh[oprsu]|glpat|xox[abeprs]|github_pat|lsv2|sk_live|sk_test)[-_]", secret)
    return f"{prefix.group() if prefix else ''}****(hidden, {len(secret)} characters)"


def redact(text: str, secrets: frozenset[str] = frozenset()) -> str:
    return _replace(text, _secret_ranges(text, secrets), mask)


def hide_phones(text: str) -> str:
    """For one line, such as a file name. In a diff, a "+" only marks an added line."""
    return _PHONE.sub(lambda match: mask(match.group()), text)


def printable(text: str) -> str:
    """Neutralise terminal escape sequences and direction overrides. Line breaks are kept."""
    return _CONTROL.sub("?", text)


def one_line(text: str) -> str:
    """For a value such as a file name, which could otherwise add lines that look like ours."""
    return printable(text).replace("\n", "?")


def _secret_ranges(text: str, secrets: frozenset[str], in_source: bool = False) -> list[tuple[int, int]]:
    patterns = [SECRET_PATTERN, BEARER_PATTERN, URL_PASSWORD_PATTERN, _QUERY_SECRET, EMAIL_PATTERN]
    if in_source:
        patterns += [_ASSIGNED, PRIVATE_KEY_PATTERN, _PHONE]  # too broad for finished text, which includes code
    ranges = [m.span(m.lastindex or 0) for p in patterns for m in p.finditer(text)]
    return [*ranges, *_known_ranges(text, secrets)]


_START = 4


@lru_cache(maxsize=4)
def _lengths_by_start(secrets: frozenset[str]) -> dict[str, set[int]]:
    lengths: dict[str, set[int]] = {}
    for secret in secrets:
        lengths.setdefault(secret[:_START], set()).add(len(secret))
    return lengths


def _known_ranges(text: str, secrets: frozenset[str]) -> Iterator[tuple[int, int]]:
    """Where known values stand. Looked up by their first characters, as there may be thousands."""
    lengths = _lengths_by_start(secrets)
    for size in {len(start) for start in lengths}:
        for begin in range(len(text) - size + 1):
            for length in lengths.get(text[begin:begin + size], ()):
                end = begin + length
                # A short value is hidden only as a whole word, not inside longer ones.
                if text[begin:end] in secrets and (length >= 12 or _is_whole_word(text, begin, end)):
                    yield begin, end


def _is_whole_word(text: str, begin: int, end: int) -> bool:
    return not re.match(r"[A-Za-z0-9]", text[begin - 1:begin]) and not re.match(r"[A-Za-z0-9]", text[end:end + 1])


def _replace(text: str, ranges: Iterable[tuple[int, int]], replacement) -> str:
    out, position = [], 0
    for start, end in _merged(ranges):
        out += [text[position:start], replacement(text[start:end])]
        position = end
    return "".join([*out, text[position:]])


def _merged(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start < merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        elif end > start:
            merged.append((start, end))
    return merged


# -- names and values -----------------------------------------------------------


def name_of(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return str(node.slice.value)
    return getattr(node, "id", "")


def words(name: str) -> list[str]:
    """The lower-case words of names such as `X-API-Key`, `api_key` and `apiKey`."""
    return re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower())


@lru_cache(maxsize=4096)
def _plain(name: str) -> str:
    return "" if re.search(r"\s", name) else "_".join(words(name))


def is_secret_name(name: str) -> bool:
    return bool(_SECRET_NAME.search(_plain(name)))


# After a secret's name, these say that the value only describes it or points to it.
_ABOUT_A_SECRET = {
    "arn", "field", "file", "format", "hash", "header", "id", "label", "length", "name", "path", "pattern", "prefix",
    "ref", "regex", "salt", "type", "uri", "url", "version",
}


def secret_kind(name: str) -> str:
    """The telling part of a name, such as "api_key", or nothing. The rest may hold somebody's name.

    Names such as OPENAI_KEY, API_KEY_PROD and Authorization have a kind as well, but hold a secret
    less reliably than those that `is_secret_name` accepts.
    """
    plain = _plain(name)
    match = _SECRET_NAME.search(plain) or _LIKELY_NAME.search(plain)
    if match is None and plain.rpartition("_")[2] not in _ABOUT_A_SECRET:
        match = _SUFFIXED_NAME.search(plain)
    return match.group(2) if match else ""


def may_be_secret_name(name: str) -> bool:
    return bool(_MAYBE_SECRET_NAME.search(_plain(name)))


def personal_kinds(name: str) -> set[str]:
    """The kinds of personal data a name suggests, in our words. Names may hold the data itself."""
    parts = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower().strip("_").split("_")
    if parts[-1] in _NOT_DATA or len(name) > 40:
        return set()
    return set(parts) & _PERSONAL_WORDS | {" ".join(p) for p in zip(parts, parts[1:])} & _PERSONAL_PAIRS


def is_distinctive(value: str) -> bool:
    """False for ordinary words such as "openai", which also appear where they are not secret."""
    return len(value) >= 16 or bool(re.search(r"\d|[^\w\s\-]|[a-z][A-Z]", value))


def named_values(tree: ast.AST) -> Iterator[tuple[str, ast.expr]]:
    """Pairs of (name, value) from assignments, arguments, defaults and dictionaries."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                    yield from ((name_of(t), v) for t, v in zip(target.elts, node.value.elts))
                else:
                    yield name_of(target), node.value
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            if node.value is not None:
                yield name_of(node.target), node.value
        elif isinstance(node, ast.keyword):
            yield node.arg or "", node.value
        elif isinstance(node, ast.arguments):
            positional = [*node.posonlyargs, *node.args]
            if node.defaults:
                yield from ((a.arg, d) for a, d in zip(positional[-len(node.defaults):], node.defaults))
            yield from ((a.arg, d) for a, d in zip(node.kwonlyargs, node.kw_defaults) if d is not None)
        elif isinstance(node, ast.Dict):
            yield from (
                (k.value, v) for k, v in zip(node.keys, node.values)
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            )


def loosely_named_values(tree: ast.Module) -> Iterator[tuple[str, ast.expr]]:
    """More places where a value sits beside its name. Findings need a closer look at the value."""
    for node in ast.walk(tree):
        if isinstance(node, ast.AugAssign):
            yield name_of(node.target), node.value
        elif isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            for left, right in zip(sides, sides[1:]):
                yield name_of(left), right
                yield name_of(right), left
        elif isinstance(node, ast.Match):
            yield from _matched_values(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and may_be_secret_name(node.name):
            yield from ((node.name, n.value) for n in ast.walk(node) if isinstance(n, ast.Return) and n.value)
        elif isinstance(node, (ast.Call, ast.Tuple)):  # setenv("API_KEY", "..."), ("password", "...")
            items = node.args if isinstance(node, ast.Call) else node.elts
            for first, second in zip(items, items[1:]):
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    yield first.value, second
            if isinstance(node, ast.Call):  # add_argument("-p", "--password", default="...")
                yield from (
                    (item.value, k.value) for k in node.keywords if k.arg == "default"
                    for item in items if isinstance(item, ast.Constant) and isinstance(item.value, str)
                )
            if isinstance(node, ast.Call) and name_of(node.func) in ("SecretStr", "SecretBytes"):
                yield from (("secret", a) for a in node.args)


def _matched_values(node: ast.Match) -> Iterator[tuple[str, ast.expr]]:
    """The values compared in a match statement, with every name they may be compared to."""
    names = {name_of(n) for n in ast.walk(node.subject)} - {""}
    for part in (p for case in node.cases for p in ast.walk(case.pattern)):
        if isinstance(part, ast.MatchValue):
            yield from ((name, part.value) for name in names)
        elif isinstance(part, ast.MatchMapping):
            keys = [str(getattr(k, "value", "")) for k in part.keys]
            yield from _values_under(zip(keys, part.patterns))
        elif isinstance(part, ast.MatchClass):
            yield from _values_under(zip(part.kwd_attrs, part.kwd_patterns))


def _values_under(pairs: Iterable[tuple[str, ast.pattern]]) -> Iterator[tuple[str, ast.expr]]:
    yield from ((name, n.value) for name, p in pairs for n in ast.walk(p) if isinstance(n, ast.MatchValue))


def _may_name_a_person(key: str) -> bool:
    """True for a key such as "email_asha", but not for "customer_email"."""
    kinds = personal_kinds(key)
    known = {word for kind in kinds for word in kind.split()} | _IMPERSONAL_WORDS
    return bool(kinds) and not set(words(key)) <= known


# -- string expressions ---------------------------------------------------------


class Text:
    """What a string expression evaluates to, and which literals each part comes from."""

    def __init__(self, pieces: list[tuple[str, ast.Constant | None]], indirect: bool):
        self.value = "".join(text for text, _ in pieces)
        self.known = "".join(text for text, node in pieces if node is not None)
        self.complete = all(node is not None for _, node in pieces)
        self.indirect = indirect  # uses constants defined elsewhere in the file
        self._pieces = pieces

    def literals(self, start: int, end: int, skip_unknown: bool = False) -> Iterator[ast.Constant]:
        """The literals that supply any of the characters from start to end."""
        position = 0
        for text, node in self._pieces:
            size = 0 if skip_unknown and node is None else len(text)
            if node is not None and position < end and position + size > start:
                yield node
            position += size

    def place(self, start: int) -> tuple[ast.Constant | None, int]:
        """The literal that supplies the character at start, and the position in that literal."""
        for text, node in self._pieces:
            if start < len(text):
                return node, start
            start -= len(text)
        return None, 0


_TEXT_METHODS = {"encode", "decode", "strip"}


class Strings:
    """The string expressions of a file, joined up as Python would join them."""

    def __init__(self, tree: ast.Module):
        self.tree = tree
        self.shared: dict[str, ast.Constant] = {}  # constants of other files, looked up by name alone
        times = Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        self.assigned: dict[str, ast.expr] = {  # names that are given a value once
            t.id: node.value for node in ast.walk(tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(t, ast.Name) and times[t.id] == 1
        }
        self.constants = {
            name: value for name, value in self.assigned.items()
            if isinstance(value, ast.Constant) and _literal(value) is not None and len(value.value) <= 500
        }

    def __iter__(self) -> Iterator[Text]:
        used: set[int] = set()  # parts of a larger expression, which mean little alone
        for node in ast.walk(self.tree):  # parents come before their children
            if id(node) not in used and isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call)):
                text = self.evaluate(node, used)
                if text.known:
                    yield text

    def evaluate(self, node: ast.AST, used: set[int] | None = None) -> Text:
        """Join a string expression. Uses no recursion, because long `+` chains nest deeply."""
        pieces: list[tuple[str, ast.Constant | None]] = []
        indirect = False
        pending: list = [node]
        while pending:
            item = pending.pop()
            if isinstance(item, tuple):
                pieces.append(item)
                continue
            literal = _literal(item)
            parts = _parts(item) if literal is None else None
            if literal is not None:
                pieces.append((literal, item))
            elif parts is not None:
                pending += reversed(parts)
            elif (constant := self._constant(item)) is not None:
                pieces.append((_literal(constant) or "", constant))
                indirect = True
                continue
            else:
                pieces.append((UNKNOWN, None))
                continue
            if used is not None:
                used.add(id(item))
        return Text(pieces, indirect)

    def _constant(self, node: ast.AST) -> ast.Constant | None:
        found = self.constants.get(node.id) if isinstance(node, ast.Name) else None
        return found or self.shared.get(name_of(node))


def shared_secret_parts(trees: Iterable[ast.Module]) -> set[str]:
    """Parts of secrets and personal data that are joined from constants in different files.

    `hide_in_source` sees one file at a time, so it has to be told about these. Parts shorter than
    six characters and ordinary words are left out, because they would be hidden everywhere.
    """
    files = [Strings(tree) for tree in trees]
    shared = {name: node for strings in files for name, node in strings.constants.items()}
    parts: set[str] = set()
    for strings in files:
        strings.shared = shared
        found = [(text, _secret_ranges(text.value, frozenset(), in_source=True)) for text in strings if text.indirect]
        named = (strings.evaluate(value) for name, value in named_values(strings.tree) if is_secret_name(name))
        found += [(text, [(0, len(text.value))]) for text in named if text.indirect]
        for text, ranges in found:
            parts.update(_literal(node) or "" for span in ranges for node in text.literals(*span))
    return {part for part in parts if len(part) >= 6 and is_distinctive(part)}


def _literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, bytes):
            return node.value.decode("latin-1")
    return None


def _parts(node: ast.AST) -> list | None:
    """The parts of an expression that joins strings: nodes, or (text, literal) pairs."""
    if isinstance(node, ast.JoinedStr):
        return list(node.values)
    if isinstance(node, ast.FormattedValue):
        return [node.value]
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            return [node.left, node.right]
        if isinstance(node.op, ast.Mod) and _literal(node.left) is not None:
            values = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
            return _filled(node.left, r"%s", values)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        owner, method = node.func.value, node.func.attr
        if method in _TEXT_METHODS:
            return [owner]
        text = _literal(owner)
        if text is not None and method == "format":
            return _filled(owner, r"\{\d*\}", node.args)
        if text is not None and method == "join" and len(node.args) == 1:
            if isinstance(node.args[0], (ast.List, ast.Tuple)):
                items = [part for item in node.args[0].elts for part in ((text, owner), item)]
                return items[1:]
    return None


def _filled(template: ast.expr, slot: str, values: list[ast.expr]) -> list:
    first, *rest = re.split(slot, _literal(template) or "")
    parts: list = [(first, template)]
    for index, text in enumerate(rest):
        parts += [values[index] if index < len(values) else (UNKNOWN, None), (text, template)]
    return parts


# -- source code ----------------------------------------------------------------


def hide_in_source(text: str, secrets: frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    """Mask secrets in valid Python code, for display only.

    Returns the masked code, which has the same number of lines, and the pieces that were hidden.
    Whole literals are hidden, and any doubt is settled by hiding more. Raises SyntaxError,
    tokenize.TokenError, ValueError, RecursionError or MemoryError if the code cannot be read; it
    must not be shown then.
    """
    tree = parse(text)
    lines = _Lines(text)
    literals = [lines.span(node) for node in _secret_literals(tree, secrets)]
    starts = {start for start, _ in literals}
    ranges = _merged([*literals, *_secret_comments(text, lines, secrets)])
    out, position = [], 0
    for start, end in ranges:
        out += [text[position:start], _cover(text[start:end], quoted=start in starts)]
        position = end
    return "".join([*out, text[position:]]), [text[start:end] for start, end in ranges]


def _cover(text: str, quoted: bool) -> str:
    first = f'"{HIDDEN}"' if quoted else HIDDEN
    return first + "".join(end + HIDDEN for end in re.findall(r"\r\n|\r|\n", text))


class _Lines:
    """Turns the positions used by ast and tokenize into offsets in the text."""

    def __init__(self, text: str):
        self.lines = re.split(r"\r\n|\r|\n", text)
        self.starts = [0, *(m.end() for m in re.finditer(r"\r\n|\r|\n", text))]

    def offset(self, line: int, column: int) -> int:
        return self.starts[line - 1] + column

    def span(self, node: ast.expr) -> tuple[int, int]:
        assert node.end_lineno is not None and node.end_col_offset is not None
        return self._at_byte(node.lineno, node.col_offset), self._at_byte(node.end_lineno, node.end_col_offset)

    def _at_byte(self, line: int, column: int) -> int:
        content = self.lines[line - 1]
        if not content.isascii():  # ast counts UTF-8 bytes
            column = len(content.encode("utf-8")[:column].decode("utf-8"))
        return self.offset(line, column)


def _secret_literals(tree: ast.Module, secrets: frozenset[str]) -> Iterator[ast.expr]:
    # Positions inside f-strings are unreliable before Python 3.12, so the whole f-string is hidden.
    outer: dict[int, ast.expr] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) and id(node) not in outer:
            outer.update((id(inner), node) for inner in ast.walk(node))
    strings = Strings(tree)
    for name, value in [*named_values(tree), *loosely_named_values(tree)]:
        if personal_kinds(name):
            text = strings.evaluate(value)
            yield from (outer.get(id(n), n) for n in text.literals(0, len(text.value)))
            if isinstance(value, ast.Constant) and type(value.value) is int:
                yield value
        certain = is_secret_name(name)
        if certain or may_be_secret_name(name):
            for literal in _literals_in(value, strings.constants):
                if literal.value and (certain or is_distinctive(_literal(literal) or "")):
                    yield outer.get(id(literal), literal)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _may_name_a_person(node.value):
            yield outer.get(id(node), node)
    for text in strings:
        for start, end in _secret_ranges(text.value, secrets, in_source=True):
            yield from (outer.get(id(n), n) for n in text.literals(start, end))
        if not text.complete:  # the unknown part may be empty, or a further piece of the secret
            for start, end in _secret_ranges(text.known, secrets, in_source=True):
                yield from (outer.get(id(n), n) for n in text.literals(start, end, skip_unknown=True))


# The first argument of these says where to look, and is not itself the secret.
_LOOKUPS = {"get", "getenv", "pop", "getattr", "input", "getpass", "get_secret", "get_password", "config", "env"}


def _literals_in(value: ast.expr, constants: dict[str, ast.expr]) -> Iterator[ast.Constant]:
    """Literals that may supply all or part of a value."""
    pending: list[ast.AST] = [value]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, bytes, int)) and not isinstance(node.value, bool):
                yield node
        elif isinstance(node, ast.Name):
            pending += [constants[node.id]] if node.id in constants else []
        elif isinstance(node, ast.Call):
            pending += node.args[1:] if name_of(node.func) in _LOOKUPS else node.args
            pending += [k.value for k in node.keywords if k.arg == "default"]  # Field(default="...")
            if isinstance(node.func, ast.Attribute) and not isinstance(node.func.value, ast.Name):
                pending.append(node.func.value)
        elif isinstance(node, ast.Dict):
            pending += node.values
        elif isinstance(node, ast.Lambda):
            pending.append(node.body)
        elif isinstance(node, ast.IfExp):
            pending += [node.body, node.orelse]
        elif isinstance(node, (
            ast.BinOp, ast.BoolOp, ast.JoinedStr, ast.FormattedValue, ast.List, ast.Tuple, ast.Set, ast.Starred,
            ast.NamedExpr, ast.Await,
        )):
            pending += ast.iter_child_nodes(node)


_ESCAPE_OR_CHARACTER = (
    r"|\\(?:x(?P<x>[0-9a-fA-F]{2})|u(?P<u>[0-9a-fA-F]{4})|U(?P<U>[0-9a-fA-F]{8})|N\{(?P<name>[^}\n]+)\}"
    r"|(?P<octal>[0-7]{1,3}))|[\s\S]"
)
_COMMENT_PART = re.compile(
    # The join between two parts of a string, perhaps on the next comment line.
    r"(?P<joint>[\"']\s*(?:[+\\]\s*)?(?:\n#+\s*)?(?:\+\s*)?[rRbBuUfF]{0,2}[\"']|\\\n#+\s*)"
    + _ESCAPE_OR_CHARACTER
)
# The same text with its lines run together, for a key that was simply broken in two.
_UNBROKEN_COMMENT_PART = re.compile(r"(?P<joint>[ \t]{0,20}\n#+[ \t]*)" + _ESCAPE_OR_CHARACTER)


def _secret_comments(text: str, lines: _Lines, secrets: frozenset[str]) -> Iterator[tuple[int, int]]:
    """Secrets in comments, including commented-out code that escapes or splits them."""
    unix = re.sub(r"\r\n|\r", "\n", text)  # tokenize does not accept every line ending
    blocks: list[list[tokenize.TokenInfo]] = []
    for token in tokenize.generate_tokens(io.StringIO(unix).readline):
        if token.type == tokenize.COMMENT:
            if blocks and blocks[-1][-1].start[0] == token.start[0] - 1:
                blocks[-1].append(token)
            else:
                blocks.append([token])
    for block in blocks:
        content = "\n".join(t.string for t in block)
        block_starts = [0]
        for token in block[:-1]:
            block_starts.append(block_starts[-1] + len(token.string) + 1)

        def offset(index: int) -> int:
            row = bisect_right(block_starts, index) - 1
            return lines.offset(*block[row].start) + index - block_starts[row]

        for part, in_source in ((_COMMENT_PART, True), (_UNBROKEN_COMMENT_PART, False)):
            characters: list[tuple[str, int, int]] = []
            for match in part.finditer(content):
                character = _character(match)
                if character:
                    characters.append((character, match.start(), match.end()))
            decoded = "".join(c for c, _, _ in characters)
            for start, end in _secret_ranges(decoded, secrets, in_source):
                if end > start:
                    yield offset(characters[start][1]), offset(characters[end - 1][2] - 1) + 1


def _character(match: re.Match[str]) -> str:
    """The one character that part of a comment stands for, or nothing for a join."""
    if match["joint"]:
        return ""
    try:
        if match["name"]:
            return unicodedata.lookup(match["name"])[:1]
        if match["octal"]:
            return chr(int(match["octal"], 8))
        code = match["x"] or match["u"] or match["U"]
        return chr(int(code, 16)) if code else match.group()
    except (KeyError, ValueError, OverflowError):
        return "?"
