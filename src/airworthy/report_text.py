"""Terminal output. Plain ASCII layout, so it works in legacy Windows consoles."""

from __future__ import annotations

import textwrap
from itertools import groupby

from .findings import RULES, Finding, Unchecked
from .fixer import Offers, find_offers
from .privacy import hide_phones, one_line
from .scanner import ScanResult

WIDTH = 96
KIND_BY_RULE = {1: "timeout", 3: "tokens", 4: "logging"}
_SETTING = {1: "timeout", 2: "error handling", 3: "answer length limit", 4: "logging", 8: "agent step limit"}


def clean_line(result: ScanResult, text: str) -> str:
    """Make a value from scanned code safe to show on one line. Use for all but multi-line text."""
    return one_line(hide_phones(result.clean(text)))


def _wrap(text: str, indent: str, first: str | None = None) -> str:
    return textwrap.fill(
        text, WIDTH, initial_indent=indent if first is None else first,
        subsequent_indent=indent, break_long_words=False, break_on_hyphens=False,
    )


def count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def grade_line(result: ScanResult) -> str:
    grade = result.grade
    if grade.score is None:
        return f"Grade: {grade.letter}"
    return f"Grade: {grade.letter}  ({grade.score} out of 100)"


def by_rule(findings: list[Finding]) -> list[tuple[int, list[Finding]]]:
    ordered = sorted(findings, key=lambda f: f.rule_id)
    groups = [(rule_id, list(group)) for rule_id, group in groupby(ordered, key=lambda f: f.rule_id)]
    return sorted(groups, key=lambda pair: min(f.sort_key for f in pair[1]))


def coverage_notes(result: ScanResult) -> list[str]:
    notes = list(result.grade.notes)
    untraced = untraced_files(result)
    if untraced:
        notes.append("These files import a supported AI library, but no AI call in them could be followed: " + _some(untraced))
    if result.tests_with_calls:
        notes.append("These files look like tests, so the AI calls in them were not checked: " + _some(result.tests_with_calls))
    if result.links:
        notes.append("Links to other files or folders are not followed: " + _some(result.links))
    return notes


def untraced_files(result: ScanResult) -> list[str]:
    named = {u.file for u in result.unchecked}  # already named, with the reason
    return [file for file in result.untraced if file not in named]


def _some(names: list[str]) -> str:
    return ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "") + "."


def files_checked(result: ScanResult) -> str:
    tests = sum(s.is_test for s in result.files)
    treated = f" ({tests} treated as {'a test' if tests == 1 else 'tests'} and checked only for secrets)" if tests else ""
    return count(len(result.files), "Python file") + treated


def unchecked_places(unchecked: list[Unchecked]) -> list[tuple[str, str]]:
    """One (place, explanation) pair for each line, however many settings it hides."""
    places: dict[tuple[str, int, str], list[str]] = {}
    for item in unchecked:
        setting = _SETTING.get(item.rule_id, "AI call")
        places.setdefault((item.file, item.line, item.reason), []).append(setting)
    return [
        (f"{file}:{line}", f"{listed(list(dict.fromkeys(names)))}: {reason}")
        for (file, line, reason), names in places.items()
    ]


def listed(names: list[str]) -> str:
    return " and ".join(filter(None, (", ".join(names[:-1]), names[-1])))


def render(result: ScanResult, offers: Offers | None = None) -> str:
    offers = offers or find_offers(result)

    def wrap(text: str, indent: str, first: str | None = None) -> str:
        return _wrap(clean_line(result, text), indent, first)  # before a line break can split a secret

    out = [
        "", "AIRWORTHY  production readiness scan", "=" * WIDTH,
        clean_line(result, f"Project: {result.root.name}"),
        f"Checked: {files_checked(result)}, {count(result.ai_calls, 'AI call')}",
        "", grade_line(result), wrap(result.grade.verdict, ""),
    ]
    out += [wrap(note, "    ", "  - ") for note in coverage_notes(result)]
    out += [clean_line(result, f"  - Not read: {s.rel}: {s.error}") for s in result.unread]
    if result.skipped_dirs:
        out.append(wrap(f"Folders skipped: {', '.join(result.skipped_dirs)}.", "    ", "  - "))
    if result.findings:
        possible = sum(f.possible for f in result.findings)
        out += ["", f"{count(len(result.findings), 'finding')}, most serious first ({possible} marked possible)"]
    for rule_id, group in by_rule(result.findings):
        rule = RULES[rule_id]
        out += ["", "-" * WIDTH, f"{rule.title}  [rule {rule_id}, {len(group)} found]", wrap(rule.why, "  ")]
        previous_fix = ""
        for finding in group:
            label = finding.level.name.upper() + (", possible" if finding.possible else "")
            place = clean_line(result, f"  {finding.file}:{finding.line}  [{label}]")
            out += ["", place, wrap(finding.message, "    ")]
            fix = "as above." if finding.fix == previous_fix else finding.fix
            out.append(wrap(fix, "         ", "    Fix: "))
            previous_fix = finding.fix
    if result.unchecked:
        out += [
            "", "-" * WIDTH, "Could not be checked",
            wrap("These are out of sight, so they are neither gaps nor passes. Check them yourself.", "  "),
            "",
        ]
        out += [wrap(f"{place}  {text}", "    ", "  ") for place, text in unchecked_places(result.unchecked)]
    out += ["", "=" * WIDTH]
    if offers.easy:
        kinds = sorted({KIND_BY_RULE[f.rule_id] for f in offers.easy})
        out.append(f"Some of these can be fixed for you, with your approval ({', '.join(kinds)}): airworthy fix PATH")
    return result.clean("\n".join(out))
