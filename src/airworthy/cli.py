"""Command line: `airworthy scan PATH` and `airworthy fix PATH`."""

from __future__ import annotations

import argparse
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

from . import __version__, report_html, report_pdf, report_text
from .call_rules import FixOptions
from .fixer import KINDS, FixError, Plan, create_helper, diff, helper_text, make_plan, render, write_change
from .privacy import hide_in_source, one_line, redact
from .report_text import clean_line
from .scanner import ScanResult, scan
from .source import is_python_name

EXPLANATIONS = {
    "timeout": (
        "Add a time limit to each AI client. By default, the libraries retry twice, so the longest wait is "
        "about three times this limit. Reasoning models and long answers may need more time."
    ),
    "tokens": (
        "Limit the length of AI answers. Check the number: too tight a limit cuts answers off, and "
        "reasoning models can use the whole limit thinking and return an empty answer."
    ),
    "logging": (
        "Record model, time taken, tokens and errors for each AI call. Prompt and answer text is "
        "not recorded."
    ),
}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")  # legacy consoles cannot show every character
    args = _parser().parse_args(argv)
    if not args.path.exists():
        return _fail(f"path not found: {args.path}")
    if args.path.is_file() and not is_python_name(args.path.name):
        return _fail("PATH must be a folder or a Python file")
    try:
        return _scan(args) if args.command == "scan" else _fix(args)
    except KeyboardInterrupt:
        print("\nStopped. Changes you had already accepted are kept.")
        return 130


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airworthy",
        description="Check a Python GenAI app for missing production safeguards. Works offline and never runs the code.",
    )
    parser.add_argument("--version", action="version", version=f"airworthy {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    scan_cmd = commands.add_parser("scan", help="grade a project and write an HTML report")
    scan_cmd.add_argument("path", type=Path)
    scan_cmd.add_argument(
        "-o", "--output", type=Path,
        help="where to write the HTML report (default: airworthy-report.html in the current folder, or no HTML "
        "report if only --pdf is given)",
    )
    scan_cmd.add_argument(
        "--pdf", type=Path, metavar="FILE",
        help="save the report as a PDF, using an installed Microsoft Edge, Chrome or Chromium",
    )
    fix_cmd = commands.add_parser("fix", help="propose fixes and apply the ones you accept")
    fix_cmd.add_argument("path", type=Path)
    fix_cmd.add_argument("--only", choices=KINDS, action="append", help="limit to one kind of fix (repeatable)")
    fix_cmd.add_argument("--timeout", type=_positive(float), metavar="SECONDS", help="time limit to propose")
    fix_cmd.add_argument("--max-tokens", type=_positive(int), metavar="N", help="answer length limit to propose")
    return parser


def _positive(kind):
    def convert(text: str):
        value = kind(text)
        if not 0 < value < 10_000_000:
            raise argparse.ArgumentTypeError("must be a positive number")
        return value

    return convert


def _fail(message: str) -> int:
    print(one_line(redact(f"airworthy: {message}")), file=sys.stderr)
    return 2


def _scan(args: argparse.Namespace) -> int:
    result = scan(args.path)
    print(report_text.render(result))
    html = report_html.render(result)
    if args.output or not args.pdf:
        code = _write_html(result, html, args.output or Path("airworthy-report.html"))
        if code:
            return code
    return _write_pdf(result, html, args.pdf) if args.pdf else 0


def _write_html(result: ScanResult, html: str, output: Path) -> int:
    try:
        if output.exists() and report_html.MARKER not in output.read_text("utf-8", errors="replace"):
            return _fail(f"{output} exists and is not an Airworthy report, so it was not replaced. Use --output.")
        output.write_text(html, encoding="utf-8")
    except OSError as exc:
        return _fail(f"could not write the report to {output} ({type(exc).__name__})")
    print(clean_line(result, f"HTML report: {output.resolve()}"))
    return 0


def _write_pdf(result: ScanResult, html: str, output: Path) -> int:
    try:
        report_pdf.write(html, output)
    except FileExistsError:
        return _fail(f"{output} exists and is not an unchanged Airworthy PDF, so it was not replaced. Choose another file.")
    except report_pdf.PdfError as exc:
        return _fail(
            f"no PDF was saved: {exc}. Instead, save the HTML report with --output, open it in a browser and print "
            "it to PDF."
        )
    except OSError as exc:
        return _fail(f"could not write the PDF to {output} ({type(exc).__name__})")
    print(clean_line(result, f"PDF report: {output.resolve()}"))
    return 0


# -- fix ------------------------------------------------------------------------


@dataclass
class Tally:
    applied: int = 0
    declined: int = 0
    failed: int = 0


class _NoAnswer(Exception):
    """Input ended. Silence is never treated as consent."""


def _ask(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        print()
        raise _NoAnswer from None


def _fix(args: argparse.Namespace) -> int:
    result = scan(args.path, FixOptions(args.timeout, args.max_tokens))
    print(f"\n{report_text.grade_line(result)}")
    kinds = tuple(k for k in KINDS if not args.only or k in args.only)
    plan = make_plan(result, kinds)
    tally = Tally()
    if plan.files:
        print("Nothing is changed unless you answer y. The default is no.")
    try:
        _review(result, plan, tally)
    except _NoAnswer:
        print("No answer was given, so nothing more was changed.")
    else:
        print(f"\nAccepted: {tally.applied}. Declined: {tally.declined}. Could not be applied: {tally.failed}.")
    if plan.manual:
        print("\nLeft for you to change by hand:")
        for finding, reason in plan.manual:
            print(clean_line(result, f"  {finding.file}:{finding.line}  {finding.rule.title}: {reason or finding.fix}"))
    hidden = [u for u in result.unchecked if report_text.KIND_BY_RULE.get(u.rule_id) in kinds]
    if hidden:
        print("\nCould not be checked, so look at these yourself:")
        for place, text in report_text.unchecked_places(hidden):
            print(clean_line(result, f"  {place}  {text}"))
    if tally.applied:
        again = f"airworthy scan \"{args.path}\""
        print("\n" + clean_line(result, f"Review the changes and run your tests, then scan again: {again}"))
    return 1 if tally.failed else 0


def _safe_diff(result: ScanResult, before: str, after: str, name: str) -> str:
    """The only way to show scanned code. Secrets and personal data are masked before the two texts are compared.

    Masking a finished diff is not enough: it holds the source spelling, with escapes and line
    breaks, and perhaps only part of a secret.
    """
    try:
        shown_before, hidden_before = hide_in_source(before, result.secrets)
        shown_after, hidden_after = hide_in_source(after, result.secrets)
    except (SyntaxError, tokenize.TokenError, ValueError, RecursionError, MemoryError) as exc:
        raise FixError("the change could not be shown without the risk of showing a secret") from exc
    if hidden_before != hidden_after:
        raise FixError("part of the change is inside hidden text that may hold a secret, so make it by hand")
    return result.clean(diff(shown_before, shown_after, clean_line(result, name)))


def _review(result: ScanResult, plan: Plan, tally: Tally) -> None:
    refused_helpers: set[Path] = set()
    for path in plan.helpers:
        inside = path.is_relative_to(result.root)
        name = clean_line(result, path.relative_to(result.root).as_posix() if inside else str(path))
        print(f"\n--- New file: {name}")
        print("A small logging helper, standard library only. The logging changes below need it.\n")
        print(diff("", helper_text(), name))
        if not _ask(f"\nCreate {name}?"):
            refused_helpers.add(path)
            tally.declined += 1
            continue
        try:
            create_helper(path)
            tally.applied += 1
        except OSError as exc:
            print(f"Not created: {type(exc).__name__}")
            refused_helpers.add(path)
            tally.failed += 1
    for file in plan.files:
        accepted: set = set()
        text, on_disk = file.source.text, file.source.raw
        for kind in KINDS:
            if not file.edits.get(kind):
                continue
            if kind == "logging" and file.helper and file.helper.path in refused_helpers:
                print(f"\nSkipped logging in {clean_line(result, file.source.rel)}: the helper file was not created.")
                continue
            print(f"\n--- {clean_line(result, file.source.rel)}: {kind}\n{EXPLANATIONS[kind]}\n")
            try:
                proposed = render(file, accepted | {kind})
                print(_safe_diff(result, text, proposed, file.source.rel))
                if not _ask(f"\nApply this {kind} change?"):
                    tally.declined += 1
                    continue
                on_disk = write_change(file.source, on_disk, proposed)
            except (FixError, OSError) as exc:
                reason = exc if isinstance(exc, FixError) else type(exc).__name__
                print(f"Not changed: {reason}")
                tally.failed += 1
                continue
            text = proposed
            accepted.add(kind)
            tally.applied += 1
