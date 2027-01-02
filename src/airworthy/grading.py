"""Turns findings into a score and a grade. The formula is documented in the README."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .findings import LEVELS, Finding

POINTS = {"critical": 20.0, "high": 10.0, "medium": 5.0, "low": 2.0}
POSSIBLE_FACTOR = 0.5
RULE_CAP_FACTOR = 2  # one rule can cost at most twice its most serious finding
BANDS = ((95, "A"), (80, "B"), (65, "C"), (40, "D"), (0, "F"))
SECRET_CEILING = 64  # top of D
UNREAD_CEILING = 79  # top of C
SERIOUS_CEILING = UNCHECKED_CEILING = 94  # top of B
SERIOUS = ("critical", "high")  # severities that rule out an A, even if only possible
SERIOUS_LEVELS = " or ".join(level.name for level in LEVELS if level.severity in SERIOUS)
VERDICTS = {
    "A": "No significant gaps were found in the areas checked.",
    "B": "Mostly in good shape, with some gaps to close.",
    "C": "Usable with care. Close the main gaps before a wider release.",
    "D": "Significant risks. Not ready for production use.",
    "F": "Not ready for production. Several basic safeguards are missing.",
}
MINOR_GAPS = "No major gaps were found in the areas checked, but there are smaller findings to look at."
NOT_CLEAN = "No significant gaps were found, but some settings could not be checked, so this is not a clean result."
INCOMPLETE = "Not a full result, because some of the code could not be read. Few or no gaps were found in the rest."
NOT_GRADED = "Not graded"


@dataclass(frozen=True)
class Grade:
    letter: str  # A-F, or NOT_GRADED
    score: int | None
    verdict: str
    notes: tuple[str, ...]
    deductions: dict[int, float]


def grade(
    findings: list[Finding], ai_calls: int, unread_files: int, unchecked: int = 0, nothing_read: bool = False
) -> Grade:
    by_rule: dict[int, list[Finding]] = defaultdict(list)
    for finding in findings:
        by_rule[finding.rule_id].append(finding)
    deductions = {}
    for rule_id, group in by_rule.items():
        costs = [POINTS[f.severity] * (POSSIBLE_FACTOR if f.possible else 1) for f in group]
        deductions[rule_id] = min(sum(costs), RULE_CAP_FACTOR * max(costs))
    score = unlimited = max(0, round(100 - sum(deductions.values())))
    incomplete = (
        "Incomplete: 1 file or folder could not be read, so problems in it are not counted." if unread_files == 1
        else f"Incomplete: {unread_files} files or folders could not be read, so problems in them are not counted."
    )
    if ai_calls == 0:
        found = "The code uses AI, but no call could be checked" if unchecked else "No supported AI calls were found"
        if unread_files and not unchecked:
            found = "The code could not be read" if nothing_read else f"{found} in the code that could be read"
        return Grade(
            NOT_GRADED, None, f"{found}, so there is nothing to grade. This is not a pass.",
            (incomplete,) if unread_files else (), deductions,
        )
    if score > SERIOUS_CEILING and any(f.severity in SERIOUS for f in findings):
        score = SERIOUS_CEILING
    clean = score > UNCHECKED_CEILING
    if unchecked:
        score = min(score, UNCHECKED_CEILING)
    held_back = bool(unread_files) and score > UNREAD_CEILING
    if held_back:
        score = UNREAD_CEILING
    secret = any(f.rule_id == 5 and not f.possible for f in findings)
    if secret:
        score = min(score, SECRET_CEILING)
    letter = next(name for floor, name in BANDS if score >= floor)
    verdict = VERDICTS[letter]
    if letter == "A" and findings:
        verdict = MINOR_GAPS
    elif letter == "B" and unchecked and clean:
        verdict = NOT_CLEAN
    elif letter == "C" and held_back:
        verdict = INCOMPLETE

    def set_the_score(ceiling: int) -> bool:
        return unlimited > ceiling == score

    notes = []
    if unread_files:
        notes.append(f"{incomplete} " + (
            "The grade cannot be higher than C." if set_the_score(UNREAD_CEILING) else
            "This costs no points today, but even with every gap fixed, the grade stays at C or lower until all the "
            "code can be read."
        ))
    if unlimited > SERIOUS_CEILING and any(f.severity in SERIOUS for f in findings):
        notes.append(f"A finding rated {SERIOUS_LEVELS}, even a possible one, means the grade cannot be higher than B.")
    if unchecked:
        notes.append(_unchecked_note(unchecked, set_the_score(UNCHECKED_CEILING)))
    if secret:
        notes.append(
            "A key is written in the code, so the grade cannot be higher than D until it is removed."
            if set_the_score(SECRET_CEILING) else
            "A key is written in the code. Whatever else is fixed, the grade cannot rise above D until it is removed."
        )
    return Grade(letter, score, verdict, tuple(notes), deductions)


def _unchecked_note(number: int, set_the_score: bool) -> str:
    one = number == 1
    what = f"{number} setting{'' if one else 's'} or safeguard{'' if one else 's'} could not be checked"
    if set_the_score:
        return (
            f"{what} and {'is' if one else 'are'} listed in this report. "
            f"{'It is not counted as a gap' if one else 'They are not counted as gaps'}, but the grade cannot be higher than B."
        )
    it = "it is" if one else "they are"
    return (
        f"{what}. {'It costs' if one else 'They cost'} no points today. Even with every gap fixed, the grade stays at B "
        f"or lower while {it} out of sight, so a developer should check {'it' if one else 'them'} "
        '(see "Could not be checked").'
    )
