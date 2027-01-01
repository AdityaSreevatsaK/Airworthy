"""Plans and writes automatic fixes. Nothing here writes without being asked to."""

from __future__ import annotations

import ast
import contextlib
import difflib
import os
import re
import stat
import tempfile
import time
import tokenize
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import libcst as cst
import libcst.matchers as m
from libcst.helpers import get_full_name_for_node
from libcst.metadata import MetadataWrapper, PositionProvider

from .analysis import FUNCTIONS, LOG_WRAPPERS, Module, Project
from .findings import Edit, Finding, FixKind
from .layout import HELPER_NAME, HelperPlace, place_helper
from .privacy import hide_in_source
from .scanner import ScanResult
from .source import SourceFile, check_compiles

KINDS: tuple[FixKind, ...] = ("timeout", "tokens", "logging")


class FixError(Exception):
    """A change could not be made safely. The file is left as it was."""


@dataclass
class FilePlan:
    source: SourceFile
    edits: dict[FixKind, list[Edit]] = field(default_factory=lambda: defaultdict(list))
    helper: HelperPlace | None = None


@dataclass
class Plan:
    files: list[FilePlan]
    helpers: list[Path]  # helper files that still need to be created
    manual: list[tuple[Finding, str]]


_TEMPLATE = resources.files("airworthy.templates") / f"{HELPER_NAME}.py"
_HELPER_MARK = "Copied into this app by Airworthy."  # in every version of the helper


def helper_text() -> str:
    return _TEMPLATE.read_text("utf-8")


def make_plan(result: ScanResult, kinds: tuple[FixKind, ...] = KINDS) -> Plan:
    project = Project(result.sources)
    modules = {module.rel: module for module in project.modules}
    plans: dict[str, FilePlan] = {}
    helpers: dict[Path, bool] = {}
    manual: list[tuple[Finding, str]] = []
    problems: dict[str, str] = {}  # why a file cannot be changed at all, or ""
    places: dict[str, tuple[HelperPlace | None, str]] = {}
    by_id: dict[int, FixKind] = {1: "timeout", 3: "tokens", 4: "logging"}
    for finding in sorted(result.findings, key=lambda f: (f.file, f.line)):
        if by_id.get(finding.rule_id) not in kinds:
            continue
        if finding.edit is None:
            manual.append((finding, finding.manual_reason))
            continue
        module = modules[finding.file]
        if finding.file not in problems:
            problems[finding.file] = _problem_with(module.source)
        if problems[finding.file]:
            manual.append((finding, problems[finding.file]))
            continue
        helper = None
        if finding.edit.kind == "logging":
            if finding.file not in places:
                places[finding.file] = _helper_for(project, module, result.root)
            helper, reason = places[finding.file]
            if helper is not None and finding.edit.start[0] <= helper.after_line:
                helper, reason = None, "the call comes before the app's own files can be imported"
            if helper is None:
                manual.append((finding, reason))
                continue
            helpers[helper.path] = helper.path.exists()
        plan = plans.setdefault(finding.file, FilePlan(module.source))
        plan.helper = helper or plan.helper
        if finding.edit not in plan.edits[finding.edit.kind]:
            plan.edits[finding.edit.kind].append(finding.edit)
    return Plan(list(plans.values()), [p for p, exists in helpers.items() if not exists], manual)


def _problem_with(source: SourceFile) -> str:
    """Why no change to this file could be safe, or "" if there is no such reason."""
    if not os.access(source.path, os.W_OK):
        return "the file is read-only"
    try:
        _parse_exactly(source)
    except FixError as exc:
        return str(exc)
    return ""


def _helper_for(project: Project, module: Module, root: Path) -> tuple[HelperPlace | None, str]:
    place = place_helper(project, module, root)
    if place is None:
        return None, "it is not clear which folder this file's imports resolve from"
    if place.path.exists() and _text_of(place.path) != helper_text():
        return None, _why_not_reused(place.path)
    taken = {name for (_, name) in module.bindings} | {
        n.name for n in ast.walk(module.tree) if isinstance(n, (*FUNCTIONS, ast.ClassDef))
    } | {
        name for name, origin in module.imports.items() if f"{HELPER_NAME}." not in origin
    }
    if taken & LOG_WRAPPERS:
        return None, "the names logged_call or logged_acall are already used in this file"
    return place, ""


def _text_of(path: Path) -> str:
    try:
        return path.read_text("utf-8")  # text mode, so line endings do not matter
    except (OSError, UnicodeDecodeError):
        return ""


def _why_not_reused(path: Path) -> str:
    if _HELPER_MARK not in _text_of(path):
        return f"a different file named {path.name} already exists"
    # Not "delete it": other files import it, and a new one is only offered where a call needs it.
    return (
        f"{path.name} was made by another version of Airworthy, or has been edited since. To update "
        f"it, copy {_TEMPLATE} over it, keeping any edits you need elsewhere, and run this again"
    )


# -- applying edits to text -----------------------------------------------------


def render(plan: FilePlan, kinds: set[FixKind]) -> str:
    """The file's text with the chosen kinds of edit applied to the scanned original."""
    chosen = [e for kind in KINDS if kind in kinds for e in plan.edits.get(kind, [])]
    if not chosen:
        return plan.source.text
    tree = _parse_exactly(plan.source)
    try:
        text = _apply(tree, chosen, plan.helper)
    except FixError:
        raise
    except Exception:
        # libcst can hide a RecursionError behind a KeyError. Whatever went wrong here, nothing
        # has been written, and the other files should still be offered.
        raise FixError("the change to this file could not be worked out") from None
    try:
        check_compiles(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise FixError("the changed file would not be valid Python") from exc
    return text


# libcst uses several stack frames per level. Python code raises RecursionError, but the
# native parser ends the whole process, so very deep files must be refused before parsing.
_MAX_DEPTH = 300
_TOO_DEEP = "the file has too many nested or joined parts in one place to change safely"


def _too_deep(tree: ast.AST | None) -> bool:
    level = [tree] if tree is not None else []
    for _ in range(_MAX_DEPTH):
        level = [child for node in level for child in ast.iter_child_nodes(node)]
        if not level:
            return False
    return True


def _check_encoding(source: SourceFile) -> None:
    """Some encodings have several byte sequences for one character, so decoding loses which."""
    try:
        exact = source.text.encode(source.encoding) == source.raw
    except UnicodeError:
        exact = False
    if not exact:
        raise FixError(f"its encoding, {source.encoding}, cannot be written back exactly")


def _parse_exactly(source: SourceFile) -> cst.Module:
    """Parse the file, or raise FixError unless unedited parts can be written back unchanged."""
    _check_encoding(source)
    if _too_deep(source.tree):
        raise FixError(_TOO_DEEP)
    try:
        tree = cst.parse_module(source.text)
        exact = tree.code == source.text
    except RecursionError as exc:
        raise FixError(_TOO_DEEP) from exc
    except cst.ParserSyntaxError as exc:
        raise FixError("the file uses syntax that the fixer cannot read") from exc
    if not exact:
        raise FixError("the file cannot be reproduced exactly, so it was left alone")
    return tree


def _apply(tree: cst.Module, chosen: list[Edit], helper: HelperPlace | None) -> str:
    wrapper = MetadataWrapper(tree)
    transformer = _CallEditor(chosen)
    changed = wrapper.visit(transformer)
    if transformer.applied != len(chosen):
        raise FixError("some calls could not be located again")
    names = sorted({e.wrapper for e in chosen if e.wrapper})
    if names:
        assert helper is not None
        positions = wrapper.resolve(PositionProvider)
        # Edits keep the number of statements, so an index in one tree is valid in the other.
        needed = sum(positions[s].start.line <= helper.after_line for s in wrapper.module.body)
        changed = _add_import(changed, helper, names, needed)
    return changed.code


def _add_import(tree: cst.Module, helper: HelperPlace, names: list[str], after: int) -> cst.Module:
    """Import the wrappers below the first `after` statements and the import block there."""
    body = list(tree.body)
    index = max(after, _header_length(body))
    while index < len(body) and _is_import_line(body[index]):
        index += 1
    present = {name for line in body[:index] for name in _names_imported(line, helper.import_from)}
    names = [name for name in names if name not in present]
    if not names:
        return tree
    if any(_uses(line, names) for line in body[:index]):
        raise FixError("the logging import would have to go below a call that needs it")
    code = f"from {{}} import {', '.join(names)}"
    if helper.fallback:
        indent = tree.default_indent
        code = f"try:\n{indent}{code}\nexcept ImportError:\n{indent}{code}"
    code = code.format(*filter(None, (helper.import_from, helper.fallback)))
    new = cst.parse_statement(code, config=tree.config_for_parsing)
    if index < len(body):
        following = body[index].leading_lines
        if not following or following[0].comment is not None:
            body[index] = body[index].with_changes(leading_lines=(cst.EmptyLine(), *following))
    body.insert(index, new)
    return tree.with_changes(body=body)


def _header_length(body: list[cst.BaseStatement]) -> int:
    """Lines that must stay first: the docstring and any __future__ import."""
    length = 0
    for index, line in enumerate(body):
        if not isinstance(line, cst.SimpleStatementLine):
            break
        if index == 0 and _is_text(line.body[0]) or any(map(_is_future_import, line.body)):
            length = index + 1
        elif not _is_import_line(line):
            break
    return length


def _is_import_line(line: cst.BaseStatement) -> bool:
    return isinstance(line, cst.SimpleStatementLine) and all(
        isinstance(s, (cst.Import, cst.ImportFrom)) for s in line.body
    )


def _names_imported(line: cst.BaseStatement, origin: str) -> set[str]:
    found = set()
    for statement in line.body if _is_import_line(line) else ():
        if (
            isinstance(statement, cst.ImportFrom)
            and not isinstance(statement.names, cst.ImportStar)
            and "." * len(statement.relative) + (get_full_name_for_node(statement.module) or "") == origin
        ):
            found |= {a.evaluated_name for a in statement.names if a.asname is None}
    return found


def _uses(line: cst.CSTNode, names: list[str]) -> bool:
    return bool(m.findall(line, m.Call(func=m.OneOf(*map(m.Name, names)))))


def _is_text(statement: cst.BaseSmallStatement) -> bool:
    return isinstance(statement, cst.Expr) and isinstance(
        statement.value, (cst.SimpleString, cst.ConcatenatedString)
    )


def _is_future_import(statement: cst.BaseSmallStatement) -> bool:
    return (
        isinstance(statement, cst.ImportFrom)
        and isinstance(statement.module, cst.Name)
        and statement.module.value == "__future__"
    )


class _CallEditor(cst.CSTTransformer):
    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, edits: list[Edit]):
        super().__init__()
        self.edits: dict[tuple, list[Edit]] = defaultdict(list)
        for edit in edits:
            self.edits[(edit.start, edit.end)].append(edit)
        self.applied = 0

    def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.Call:
        place = self.get_metadata(PositionProvider, original_node)
        key = ((place.start.line, place.start.column), (place.end.line, place.end.column))
        for edit in self.edits.get(key, []):
            updated_node = _wrap(updated_node, edit.wrapper) if edit.wrapper else _set_argument(updated_node, edit)
            self.applied += 1
        return updated_node


def _set_argument(call: cst.Call, edit: Edit) -> cst.Call:
    value = cst.parse_expression(edit.value)
    for index, arg in enumerate(call.args):
        if arg.keyword is not None and arg.keyword.value in edit.replaces:
            args = list(call.args)
            args[index] = arg.with_changes(value=value)
            return call.with_changes(args=args)
    new = cst.Arg(
        value=value, keyword=cst.Name(edit.keyword),
        equal=cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace("")),
    )
    if not call.args:
        return call.with_changes(args=[new])
    *before, last = call.args
    has_comma = isinstance(last.comma, cst.Comma)
    closing = last.comma.whitespace_after if has_comma else last.whitespace_after_arg
    line_start = _argument_indent(call)
    if line_start is None or not isinstance(closing, cst.ParenthesizedWhitespace):
        last = last.with_changes(comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")))
        return call.with_changes(args=[*before, last, new])
    # One argument per line. A comment after the last argument stays with that argument.
    between = closing.with_changes(indent=line_start.indent, last_line=line_start.last_line)
    ending = cst.ParenthesizedWhitespace(indent=closing.indent, last_line=closing.last_line)
    last = last.with_changes(
        comma=cst.Comma(whitespace_after=between),
        whitespace_after_arg=cst.SimpleWhitespace(""),
    )
    if has_comma:
        new = new.with_changes(comma=cst.Comma(whitespace_after=ending))
    else:
        new = new.with_changes(whitespace_after_arg=ending)
    return call.with_changes(args=[*before, last, new])


def _argument_indent(call: cst.Call) -> cst.ParenthesizedWhitespace | None:
    """The line break that starts an argument line, if arguments are on their own lines."""
    if isinstance(call.whitespace_before_args, cst.ParenthesizedWhitespace):
        return call.whitespace_before_args
    for arg in call.args[:-1]:
        if isinstance(arg.comma, cst.Comma) and isinstance(arg.comma.whitespace_after, cst.ParenthesizedWhitespace):
            return arg.comma.whitespace_after
    return None


def _wrap(call: cst.Call, wrapper: str) -> cst.Call:
    """Turn `client.create(a, b)` into `logged_call(client.create, a, b)`."""
    first = cst.Arg(value=call.func)
    if call.args:
        before = call.whitespace_before_args
        gap: cst.BaseParenthesizableWhitespace = cst.SimpleWhitespace(" ")
        if isinstance(before, cst.ParenthesizedWhitespace):
            gap = cst.ParenthesizedWhitespace(indent=before.indent, last_line=before.last_line)
        first = first.with_changes(comma=cst.Comma(whitespace_after=gap))
    return call.with_changes(func=cst.Name(wrapper), args=[first, *call.args])


def diff(before: str, after: str, name: str) -> str:
    lines = difflib.unified_diff(
        _lines(before), _lines(after), f"{name} (now)", f"{name} (proposed)", lineterm="", n=2
    )
    return "\n".join(lines)


def _lines(text: str) -> list[str]:
    return re.split(r"\r\n|\r|\n", text) if text else []


def safe_diff(result: ScanResult, before: str, after: str, name: str) -> str:
    """The only way to show scanned code. Secrets and personal data are masked before the two texts are compared.

    Masking a finished diff is not enough: it holds the source spelling, with escapes and line
    breaks, and perhaps only part of a secret. The name must be safe to show already.
    """
    try:
        shown_before, hidden_before = hide_in_source(before, result.secrets)
        shown_after, hidden_after = hide_in_source(after, result.secrets)
    except (SyntaxError, tokenize.TokenError, ValueError, RecursionError, MemoryError) as exc:
        raise FixError("the change could not be shown without the risk of showing a secret") from exc
    if hidden_before != hidden_after:
        raise FixError("part of the change is inside hidden text that may hold a secret, so make it by hand")
    return result.clean(diff(shown_before, shown_after, name))


# -- what would be offered ------------------------------------------------------


@dataclass(frozen=True)
class Offers:
    """Which findings `airworthy fix` would offer to change, and why it would not offer the others."""

    easy: frozenset[Finding] = frozenset()
    reasons: dict[Finding, str] = field(default_factory=dict)


def find_offers(result: ScanResult) -> Offers:
    """Works the changes out as `airworthy fix` does, and writes nothing."""
    if not any(f.edit for f in result.findings):
        return Offers()
    try:
        return _offers(result, make_plan(result))
    except Exception:
        # The report must still be made, and it must not promise a change that could not be worked out.
        return Offers()


def _offers(result: ScanResult, plan: Plan) -> Offers:
    refused: dict[tuple[str, FixKind], str] = {}
    for file in plan.files:
        for kind in file.edits:
            try:
                safe_diff(result, file.source.text, render(file, {kind}), "")
            except FixError as exc:
                refused[file.source.rel, kind] = str(exc)
    reasons = {finding: _shareable(reason) for finding, reason in plan.manual}
    easy = set()
    for finding in result.findings:
        if finding.edit is None or finding in reasons:
            continue
        reason = refused.get((finding.file, finding.edit.kind), "")
        if reason:
            reasons[finding] = reason
        else:
            easy.add(finding)
    return Offers(frozenset(easy), reasons)


def _shareable(reason: str) -> str:
    """A report may be passed on, so it must not show where Airworthy is installed."""
    return reason.replace(str(_TEMPLATE), f"the {HELPER_NAME}.py that comes with Airworthy")


# -- writing --------------------------------------------------------------------


# Windows refuses to replace or delete a file while another program has it open. Antivirus and
# search indexing do that for a moment after a file is written. About 0.6 seconds in total.
_RETRY_DELAYS = (0.02, 0.04, 0.08, 0.16, 0.3)


def _when_free(action: Callable[[], None]) -> None:
    """Run the action, trying again for a short time while the system refuses access."""
    for delay in _RETRY_DELAYS:
        try:
            return action()
        except PermissionError:
            time.sleep(delay)
    return action()


def write_change(source: SourceFile, expected: bytes, text: str) -> bytes:
    """Replace a file if it still holds the expected bytes. Returns what was written."""
    _check_encoding(source)
    data = text.encode(source.encoding)

    def replace() -> None:
        # Checked before every attempt, because the file can change during the wait.
        if source.path.read_bytes() != expected:
            raise FixError("the file changed since it was scanned; scan again")
        if not os.access(source.path, os.W_OK):
            raise FixError("the file is read-only")
        os.replace(temporary, source.path)

    handle, temporary = tempfile.mkstemp(dir=source.path.parent, prefix=".airworthy-", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.chmod(temporary, source.path.stat().st_mode)
        _when_free(replace)
    except BaseException:
        # It is a full copy of the source. Windows does not delete read-only files.
        with contextlib.suppress(OSError):
            os.chmod(temporary, stat.S_IREAD | stat.S_IWRITE)
        _when_free(lambda: Path(temporary).unlink(missing_ok=True))
        raise
    return data


def create_helper(path: Path) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as out:  # "x" never overwrites
        out.write(helper_text())
