"""One-page HTML report for a non-technical reader. Self-contained, no scripts."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from html import escape

from . import __version__
from .findings import LEVELS, RULES, Finding, Level, Rule
from .fixer import Offers, find_offers
from .grading import (
    BANDS,
    INCOMPLETE,
    MINOR_GAPS,
    NOT_CLEAN,
    POINTS,
    POSSIBLE_FACTOR,
    RULE_CAP_FACTOR,
    SECRET_CEILING,
    SERIOUS,
    SERIOUS_CEILING,
    SERIOUS_LEVELS,
    UNCHECKED_CEILING,
    UNREAD_CEILING,
    VERDICTS,
)
from .report_style import CSS
from .report_text import by_rule, clean_line, count, coverage_notes, files_checked, listed, unchecked_places, untraced_files
from .scanner import ScanResult

MARKER = '<meta name="generator" content="Airworthy">'

Clean = Callable[[object], str]  # makes a value from scanned code safe to show, and escapes it
Groups = list[tuple[int, list[Finding]]]

_ANSWERS = {  # to "Is this app ready for production?"
    "A": "No significant gaps found",
    "B": "Nearly",
    "C": "Not for a wide release",
    "D": "No, not yet",
    "F": "No, not yet",
}
_NOT_A_GUARANTEE = "This is a reading of the code, not a guarantee."
_BELOW_THE_ANSWER = {  # instead of a verdict that would say the answer again
    VERDICTS["A"]: f"All ten checks passed. {_NOT_A_GUARANTEE}",  # an A without findings has nothing unread or unchecked
    MINOR_GAPS: f"There are smaller findings to look at. {_NOT_A_GUARANTEE}",
    VERDICTS["D"]: "There are significant risks.",
    VERDICTS["F"]: "Several basic safeguards are missing.",
}
_CHIPS = {  # a symbol and a word each, so that no status depends on colour
    "pass": ("&#10003;", "Pass"),
    "gap": ("&#10005;", "Gap"),
    "possible": ("?", "Possible"),
    "unknown": ("&ndash;", "Not checked"),
}


def render(result: ScanResult, offers: Offers | None = None) -> str:
    offers = offers or find_offers(result)

    def e(value: object) -> str:
        return escape(clean_line(result, str(value)), quote=True)

    groups = by_rule(result.findings)
    ranked = sorted(groups, key=lambda g: -result.grade.deductions.get(g[0], 0))
    steps = _to_do(result, ranked, offers, e)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">{MARKER}
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Production readiness: {e(result.root.name)}</title><style>{CSS}</style></head><body><main>
<header class="top"><h1><span>Production readiness report:</span> {e(result.root.name)}</h1>
<p class="soft">{datetime.now():%d %B %Y, %H:%M} &middot; Airworthy {__version__}</p></header>
{_hero(result, steps, e)}
{_notes(result, e)}
{_steps(result, steps, offers, e)}
{_checks(result)}
{_breakdown(result)}
{_details(ranked, offers, result.grade.score is not None, e)}
{_unchecked(result, e)}
{_method(result, e)}
</main></body></html>
"""


def _breakable(escaped_path: str) -> str:
    """Let a long path wrap between names or words, not in the middle of one. Takes escaped text."""
    return escaped_path.replace("/", "/<wbr>").replace("_", "_<wbr>")


def _chip(status: str, number: int = 0) -> str:
    symbol, word = _CHIPS[status]
    return f'<span class="chip {status}"><span aria-hidden="true">{symbol}</span> {word}{f" &times;{number}" if number > 1 else ""}</span>'


def _title(group: list[Finding]) -> str:
    """What one check found, without making a possible gap sound certain."""
    title = group[0].rule.title
    certain = not all(f.possible for f in group) or title.startswith("Possible")
    return title if certain else f"Possible: {title[0].lower() + title[1:] if title[1].islower() else title}"


def _band(score: float) -> str:
    return next(name for floor, name in BANDS if score >= floor)


# -- the answer and the score ---------------------------------------------------


def _hero(result: ScanResult, steps: list[Step], e: Clean) -> str:
    grade = result.grade
    unsure = grade.verdict in (NOT_CLEAN, INCOMPLETE)
    if grade.score is None:
        answer = "Cannot say"
        score = f'<div class="score none"><div class="number">{e(grade.letter)}</div><div class="of">No score</div></div>'
    else:
        answer = "Cannot be sure yet" if unsure else _ANSWERS[grade.letter]
        score = (
            f'<div class="score"><div class="number">{grade.score}</div><div class="of">out of 100</div>'
            f'<div class="grade band-{grade.letter}">Grade {grade.letter}</div></div>'
        )
    if steps:
        first = steps[0].text
    elif grade.score is None:
        first = "Check that this is the right folder. Only Python code is read."
    else:
        first = "Read what this scan does not cover, at the end of this report."
    what = "The scan" if grade.letter == "A" else "This is an automatic reading of the code. It"
    return f"""<section class="hero"><div class="hero-row"><div class="answer">
<p class="ask">Is this app ready for production?</p><h2>{answer}</h2>
<p>{e(_BELOW_THE_ANSWER.get(grade.verdict, grade.verdict))}</p>{_reasons(result, unsure)}</div>{score}</div>
<p class="first"><strong>Do this first</strong> {first}</p>{_scale(result)}</section>
<p class="soft under">{count(result.ai_calls, 'AI call')} checked in {files_checked(result)}.
{what} does not run the app or judge the quality of its answers.</p>"""


def _reasons(result: ScanResult, unsure: bool) -> str:
    found = dict(by_rule(result.findings))
    lost = []
    for rule_id, reason, points in score_steps(result):
        if rule_id:
            rule = RULES[rule_id]
            reason = rule.maybe if all(f.possible for f in found[rule_id]) else rule.gap
        elif unsure:
            continue  # the sentence above has just said what limits the score
        else:
            reason = f"the score is {reason[0].lower()}{reason[1:]}".replace(",", "")
        if points <= -1:
            lost.append((points, reason))
    if not lost:
        return ""
    worst = sorted(lost, key=lambda step: step[0])[:3]
    text = ", ".join(f"{reason} ({_loss(-points)})" for points, reason in worst)
    return f'<p class="why"><strong>Main reason{"" if len(worst) == 1 else "s"}:</strong> {text[0].upper()}{text[1:]}.</p>'


def _scale(result: ScanResult) -> str:
    score = result.grade.score
    if score is None:
        return ""
    bands, top, next_up = [], 100, ""
    for floor, letter in BANDS:
        here = floor <= score and not next_up and not any("here" in b for b in bands)
        if here and bands:
            above_floor, above = BANDS[len(bands) - 1]
            blocked = _limits(result, above_floor - 1)
            next_up = f"Grade {above} starts at {above_floor}" + (
                f". It is out of reach while {blocked}." if blocked else f", which is {_points(above_floor - score)} more."
            )
        bands.append(
            f'<div{" class=here" if here else ""} style="width:{top - floor}%">'
            f'<span class="band-{letter}">{letter}</span><small>{floor}</small></div>'
        )
        top = floor
    return (
        f'<div class="scale"><div role="img" aria-label="Scale from 0 to 100. The score of {score} is in band {_band(score)}.">'
        f'<div class="marker"><b style="left:{score}%;--shift:{_shift(score)}%">{score}</b></div>'
        f'<div class="bands">{"".join(reversed(bands))}</div></div>{f"<p>{next_up}</p>" if next_up else ""}</div>'
    )


def _shift(score: int) -> int:
    """How much of the marker lies left of the score, in percent. Near an end, it moves to stay on the scale."""
    return 50 if 8 <= score <= 92 else score


def _points(number: float) -> str:
    return f"{number:g} point{'' if number == 1 else 's'}"


def _loss(number: float) -> str:
    return f"&minus;{number:g}"


def _notes(result: ScanResult, e: Clean) -> str:
    notes = coverage_notes(result)
    if not result.unread:
        return "".join(f'<p class="note">{e(note)}</p>' for note in notes)
    files = "".join(f"<li><code>{_breakable(e(s.rel))}</code>: {e(s.error)}</li>" for s in result.unread)
    incomplete, *others = notes  # the grade puts the note about unread code first
    rest = "".join(f"<p>{e(note)}</p>" for note in others)
    return (
        f'<section class="note"><h2>Incomplete scan</h2><p>{e(incomplete.removeprefix("Incomplete: "))}</p>'
        f"<ul>{files}</ul>{rest}</section>"
    )


# -- what to do -----------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """One thing to do. The texts are HTML."""

    text: str
    chips: str
    cost: float = 0


def _to_do(result: ScanResult, ranked: Groups, offers: Offers, e: Clean) -> list[Step]:
    """Everything to do, in order. The first is also the "Do this first" at the top of the report."""
    developer = '<span class="chip">Needs a developer</span>'
    cost = result.grade.deductions if result.grade.score is not None else {}
    steps = [Step(_action(rule_id, group), _who(group, offers), cost.get(rule_id, 0)) for rule_id, group in ranked]
    if result.unchecked:
        places = len(unchecked_places(result.unchecked))
        which = "the place" if places == 1 else f"the {places} places"
        check = Step(f"Ask a developer to check {which} listed under &ldquo;Could not be checked&rdquo;.", developer)
        # If this alone rules out an A, it matters more than the small findings.
        steps.insert(0 if result.grade.verdict == NOT_CLEAN else len(steps), check)
    if untraced_files(result):
        steps.append(Step("Ask a developer to check the files in which no AI call could be followed.", developer))
    if result.unread:
        names = [f"<code>{_breakable(e(s.rel))}</code>" for s in result.unread]
        more = [f"{len(names) - 3} more"] if len(names) > 3 else []
        steps.insert(0, Step(f"Ask a developer to make {listed(names[:3] + more)} readable, then scan again.", developer))
    return steps


def _action(rule_id: int, group: list[Finding]) -> str:
    rule = RULES[rule_id]
    if not all(f.possible for f in group):
        return escape(rule.action)
    places = f" ({len(group)} places)" if len(group) > 1 else ""
    return escape(f"Ask a developer to confirm {rule.doubt}{places}. If it is real, {rule.action[0].lower()}{rule.action[1:]}")


def _steps(result: ScanResult, steps: list[Step], offers: Offers, e: Clean) -> str:
    if not steps:
        return ""
    priced = any(step.cost for step in steps)
    unseen = "What the scan could not see comes first. " if result.unread or result.grade.verdict == NOT_CLEAN else ""
    lead = ""
    if priced:
        lead = (
            f"{unseen}The checks are in order of the points they cost today, shown on the right. "
            "Fixing one can bring back fewer points, for example while a limit on the grade applies."
        )
    elif result.findings:
        lead = f"{unseen}The most serious findings come before the others."
    rows = "".join(
        f'<li><p class="do">{step.text}</p><div class="chips">{step.chips}</div>'
        + (f'<span class="cost">{_loss(step.cost) if step.cost else ""}</span>' if priced else "")
        + "</li>"
        for step in steps
    )
    return (
        f'<h2>What to do, in order</h2>{f"<p class=lead>{lead}</p>" if lead else ""}'
        f'<ol class="card steps{" priced" if priced else ""}">{rows}</ol>{_command(result, offers, e)}'
    )


def _who(group: list[Finding], offers: Offers) -> str:
    easy = sum(f in offers.easy for f in group)
    others = len(group) - easy
    text = f'<span class="chip easy">{easy} easy {"fix" if easy == 1 else "fixes"}</span>' if easy else ""
    return text + (f'<span class="chip">{count(others, "place")}, need{"s" if others == 1 else ""} a developer</span>' if others else "")


# Characters that mean the same inside double quotes in cmd, PowerShell and sh.
_SAFE_TO_QUOTE = re.compile(r"[\w ./:()&+,@=#~\[\]{};'-]+")


def _shown_path(result: ScanResult) -> tuple[str, str]:
    """The path for the fix command, and where to run it. It never shows folders outside the project's own."""
    target = result.target
    if target is None:
        return "", ""
    path = target.as_posix()  # forward slashes work in every shell
    # On Windows, a path can start at a drive or its root and still not be absolute.
    if not (target.anchor or path.startswith("~") or ".." in target.parts):
        return path, "Run this in the folder where you ran the scan:"
    name = result.root.name if target.name in ("", "..") else target.name
    # A shell would put a user's folder in place of a name such as ~asha.
    return "" if name.startswith("~") else name, "Run this in the folder that contains the project:"


def _command(result: ScanResult, offers: Offers, e: Clean) -> str:
    easy = sum(f in offers.easy for f in result.findings)
    if not easy:
        return ""
    path, where = _shown_path(result)
    if path.startswith("-"):
        path = f"./{path}"  # not an option
    if _SAFE_TO_QUOTE.fullmatch(path) and clean_line(result, path) == path:
        command = f'airworthy fix "{path}"' if re.search(r"[^\w./:-]", path) else f"airworthy fix {path}"
    else:  # a path with something hidden, or that a shell could misread, would not work as shown
        command, where = "airworthy fix PATH", "Run this, with the path that you scanned instead of PATH:"
    return (
        f'<div class="card command"><h3>Shortcut: let Airworthy propose the easy fixes</h3>'
        f"<p>It can propose a change for {easy} of the {count(len(result.findings), 'finding')}. "
        f"Commit or back up the project first. {where}</p><pre><code>{e(command)}</code></pre>"
        '<p class="soft">It shows each change and asks yes or no. Nothing is changed unless you answer y. '
        "What it cannot change safely is left to a developer. Run the project's tests afterwards.</p></div>"
    )


# -- the points -----------------------------------------------------------------


def score_steps(result: ScanResult) -> list[tuple[int | None, str, float]]:
    """Every step from 100 to the score, as (rule or None, reason, points). They add up to the score exactly."""
    grade = result.grade
    if grade.score is None:
        return []
    lost = grade.deductions
    ranked = sorted(by_rule(result.findings), key=lambda g: -lost[g[0]])
    steps: list[tuple[int | None, str, float]] = [(rule_id, _title(group), -lost[rule_id]) for rule_id, group in ranked]
    exact = 100 - sum(lost.values())
    whole = max(0, round(exact))
    if exact < 0:
        steps.append((None, "The score cannot go below 0", -exact))
    elif whole != exact:
        steps.append((None, f"Rounded {'up' if whole > exact else 'down'} to a whole number", whole - exact))
    if grade.score != whole:
        steps.append((None, f"Limited to {grade.score}, because {_limits(result, grade.score)}", grade.score - whole))
    return steps


def _limits(result: ScanResult, highest: int) -> str:
    """Why the score cannot be higher than `highest`, or "" if nothing limits it so far."""
    limits = (
        (SECRET_CEILING, any(f.rule_id == 5 and not f.possible for f in result.findings), "a key is written in the code"),
        (UNREAD_CEILING, result.unread, "some of the code could not be read"),
        (SERIOUS_CEILING, any(f.severity in SERIOUS for f in result.findings),
         f"there is a finding rated {SERIOUS_LEVELS}, even if only a possible one"),
        (UNCHECKED_CEILING, result.unchecked, "some settings or safeguards could not be checked"),
    )
    return " and ".join(why for ceiling, applies, why in limits if applies and ceiling <= highest)


def _breakdown(result: ScanResult) -> str:
    score = result.grade.score
    if score is None:
        return ""
    steps = score_steps(result)
    if not steps:
        return '<h2>No points were lost</h2><p class="lead">Every app starts at 100, and no check cost this one any points.</p>'
    limited = any(rule_id is None and reason.startswith("Limited") for rule_id, reason, _ in steps)
    costs = {rule_id: _cost(group) for rule_id, group in by_rule(result.findings)}
    rows, left = [], 100.0
    for rule_id, reason, points in steps:
        after = left + points
        low, high = sorted(min(100.0, max(0.0, value)) for value in (left, after))
        kind = "" if rule_id else " class=held"
        detail = f"<small>{costs[rule_id]}</small>" if rule_id else ""
        rows.append(
            f'<tr><th scope="row">{escape(reason)}{detail}</th><td class="track"><span class="bar">'
            f'<i{kind} style="left:{low:g}%;width:{high - low:g}%"></i></span></td>'
            f'<td class="points">{"+" if points > 0 else "&minus;"}{abs(points):g}</td></tr>'
        )
        left = after
    limit = " Here, a limit then holds the score down." if limited else ""
    full = '<td class="track"><span class="bar"><i class="kept" style="left:0;width:{}%"></i></span></td>'
    return f"""<h2>How 100 became {score}</h2>
<p class="lead">Every app starts at 100 and loses points for each check with a gap or a possible gap.{limit}</p>
<table class="card sum"><tr><th scope="row">Start</th>{full.format(100)}<td class="points">100</td></tr>{"".join(rows)}
<tr class="total"><th scope="row">Score</th>{full.format(score)}<td class="points">{score}</td></tr></table>"""


def _cost(group: list[Finding]) -> str:
    """How the findings of one check add up, such as "1 Serious at 10, 3 possible Serious at 5; this check can cost at most 20"."""
    kinds = Counter((f.level, f.possible) for f in group)
    costs = {kind: POINTS[kind[0].severity] * (POSSIBLE_FACTOR if kind[1] else 1) for kind in kinds}
    text = ", ".join(
        f"{number} {'possible ' if kind[1] else ''}{kind[0].name} at {costs[kind]:g}" for kind, number in kinds.items()
    )
    most = RULE_CAP_FACTOR * max(costs.values())
    capped = sum(costs[kind] * number for kind, number in kinds.items()) > most
    return f"{text}; this check can cost at most {most:g}" if capped else text


# -- the ten checks -------------------------------------------------------------


def _checks(result: ScanResult) -> str:
    totals: Counter[str] = Counter()
    seen: set[str] = set()
    rows = []
    for rule in RULES.values():
        statuses, detail = _status(result, rule)
        totals[next(iter(statuses))] += 1
        seen |= statuses.keys()
        chips = "".join(_chip(status, number) for status, number in statuses.items())
        text = f'<p class="soft">{detail}</p>' if detail else ""
        rows.append(f'<li><h3>{escape(rule.question)}</h3><div class="chips">{chips}</div>{text}</li>')
    half = " It costs half the points." if result.grade.score is not None else ""
    key = "".join(
        f"<p>{_chip(status)}{text}{half if status == 'possible' else ''}</p>" for status, text in _KEY.items() if status in seen
    )
    return f"""<h2>The ten checks</h2><p class="lead">{_tally(totals)}{_out_of_sight(result)}</p>
<div class="key">{key}</div><ul class="card checks">{"".join(rows)}</ul>"""


def _tally(totals: Counter[str]) -> str:
    """The main result of each check, in a sentence."""
    if totals["pass"] == len(RULES):
        return "All ten pass."
    words = {
        "pass": ("passes", "pass"),
        "gap": ("has a gap", "have a gap"),
        "possible": ("has a possible gap", "have a possible gap"),
        "unknown": ("could not be fully checked", "could not be fully checked"),
    }
    return listed([f"{totals[s]} {one if totals[s] == 1 else more}" for s, (one, more) in words.items() if totals[s]]) + "."


def _out_of_sight(result: ScanResult) -> str:
    """What holds for many checks, said once instead of in every row."""
    text = "" if result.ai_calls else " Most checks need an AI call that can be followed, and there was none."
    if result.unread:
        text += (
            f" {count(len(result.unread), 'file')} or folder{'' if len(result.unread) == 1 else 's'} could not be read, so no "
            "check is a full pass. Where a row names no gap, none was found in the code that could be read."
        )
    return text


_KEY = {
    "pass": "Nothing was found in the code checked.",
    "gap": "A safeguard is missing.",
    "possible": "The code alone does not settle it, so a person needs to confirm it.",
    "unknown": "Could not be seen, so neither a gap nor a pass.",
}


def _status(result: ScanResult, rule: Rule) -> tuple[dict[str, int], str]:
    """The statuses of one check with their numbers, the main one first, and a sentence that explains them."""
    found = [f for f in result.findings if f.rule_id == rule.id]
    hidden = sum(u.rule_id == rule.id for u in result.unchecked)
    possible = sum(f.possible for f in found)
    statuses = {"gap": len(found) - possible, "possible": possible, "unknown": hidden}
    statuses = {status: number for status, number in statuses.items() if number}
    parts = [f'{escape(_title(found))}. <a class="jump" href="#check-{rule.id}">See where.</a>'] if found else []
    if hidden:
        parts.append(f"{count(hidden, 'place')} could not be checked.")
    if result.unread or (not result.ai_calls and rule.id != 5 and not found):
        statuses.setdefault("unknown", 0)  # _out_of_sight says why
    elif not found:
        parts.append("Nothing was found in the rest." if hidden else escape(rule.passed))
    return statuses or {"pass": 0}, " ".join(parts)


# -- the details ----------------------------------------------------------------


def _details(ranked: Groups, offers: Offers, graded: bool, e: Clean) -> str:
    if not ranked:
        return ""
    cards = "".join(_finding_card(rule_id, group, offers, e) for rule_id, group in ranked)
    found = [f for _, group in ranked for f in group]
    easy = any(f in offers.easy for f in found)
    who = "&ldquo;Easy fix&rdquo; means that Airworthy can propose the change. Everything else needs a developer." if easy else ""
    levels = "".join(
        f"<p>{_level_chip(level)}{escape(level.meaning)}{f' {POINTS[level.severity]:g}&nbsp;points.' if graded else ''}</p>"
        for level in LEVELS if any(f.level is level for f in found)
    )
    return f"""<h2>Findings in detail</h2><p class="lead">For the team that makes the changes. {who}
Each finding has a level, which says what is at stake, not how certain the finding is.</p><div class="key">{levels}</div>{cards}"""


def _level_chip(level: Level) -> str:
    return f'<span class="chip level-{level.name.lower()}">{level.name}</span>'


def _merged(items: Iterable, key: Callable) -> dict:
    groups: dict = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return groups


def _finding_card(rule_id: int, group: list[Finding], offers: Offers, e: Clean) -> str:
    rule = RULES[rule_id]
    possible = sum(f.possible for f in group)
    chips = (_chip("gap", len(group) - possible) if possible < len(group) else "") + (_chip("possible", possible) if possible else "")
    shared = len({f.fix for f in group}) == 1
    fix_once = f"<p><strong>Fix:</strong> {e(group[0].fix)}</p>" if shared else ""
    body = ""
    for message, same_message in _merged(group, lambda f: f.message).items():
        body += f'<p class="what">{e(message)}</p>'
        for fix, places in _merged(same_message, lambda f: f.fix).items():
            if not shared:
                body += f'<p class="how"><strong>Fix:</strong> {e(fix)}</p>'
            body += f'<ul class="places">{"".join(_place(f, offers, e) for f in places)}</ul>'
    return f"""<section class="card finding" id="check-{rule_id}"><div class="head"><h3>{escape(rule.question)}</h3>
<div class="chips">{chips}</div></div><p class="answered">{escape(_title(group))}</p>
<p><strong>Why it matters:</strong> {escape(rule.why)}</p>{fix_once}{body}</section>"""


def _place(finding: Finding, offers: Offers, e: Clean) -> str:
    possible = _chip("possible") if finding.possible else ""
    if finding in offers.easy:
        who, reason = '<span class="chip easy">Easy fix</span>', ""
    else:
        who = '<span class="chip">Needs a developer</span>'
        why = offers.reasons.get(finding) or finding.manual_reason
        reason = f'<p class="soft">Not automatic: {e(why)}.</p>' if why else ""
    return (
        f"<li><code>{_breakable(e(finding.file))}:{finding.line}</code><div class=\"chips\">"
        f'{_level_chip(finding.level)}{possible}{who}</div>{reason}</li>'
    )


def _unchecked(result: ScanResult, e: Clean) -> str:
    if not result.unchecked:
        return ""
    body = ""
    for text, places in _merged(unchecked_places(result.unchecked), lambda pair: pair[1]).items():
        rows = "".join(f"<li><code>{_breakable(e(place))}</code></li>" for place, _ in places)
        shown = e(text)
        body += f'<p class="what">{shown[:1].upper()}{shown[1:]}.</p><ul class="places">{rows}</ul>'
    return f"""<h2>Could not be checked</h2><section class="card finding"><p>{_chip("unknown")}
These are out of sight, so they are neither gaps nor passes. A developer should check them.</p>{body}</section>"""


def _method(result: ScanResult, e: Clean) -> str:
    skipped = f"<p>Folders skipped: {e(', '.join(result.skipped_dirs))}.</p>" if result.skipped_dirs else ""
    graded = result.grade.score is not None
    return f"""<h2>{"How the grade works, and what it does not cover" if graded else "What this report does not cover"}</h2>
<div class="soft small">{_formula() if graded else ""}
<p>Only Python files are read, and only supported AI libraries are checked. A good grade means that these ten gaps were
not found. It does not show that the app is secure, accurate or compliant.</p>{skipped}</div>"""


def _formula() -> str:
    points = ", ".join(
        f"{' and '.join(level.name for level in LEVELS if level.severity == severity)} {cost:g}"
        for severity, cost in POINTS.items()
    )
    bands = ", ".join(f"{letter}: {floor} or more" for floor, letter in BANDS[:-1])
    return f"""
<p>Every app starts at 100 and loses points for each finding: {points}. A possible finding counts half. One check can
cost at most {RULE_CAP_FACTOR:g} times its most expensive finding. {bands}, {BANDS[-1][1]}: below {BANDS[-2][0]}.</p>
<p>A key found in the code limits the grade to {_band(SECRET_CEILING)}, and any other finding rated {SERIOUS_LEVELS}, even a
possible one, to {_band(SERIOUS_CEILING)}. Anything that could not be checked costs nothing, but limits it to
{_band(UNCHECKED_CEILING)}. Code that could not be read limits it to {_band(UNREAD_CEILING)}.</p>"""
