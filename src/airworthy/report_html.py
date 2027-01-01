"""One-page HTML report for a non-technical reader. Self-contained, no scripts."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime
from html import escape

from . import __version__
from .findings import LEVELS, RULES, Finding, Level, Rule
from .fixer import Offers, find_offers
from .grading import (
    BANDS,
    INCOMPLETE,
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
)
from .report_style import CSS
from .report_text import by_rule, clean_line, count, coverage_notes, files_checked, unchecked_places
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
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">{MARKER}
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Production readiness: {e(result.root.name)}</title><style>{CSS}</style></head><body><main>
<header class="top"><h1><span>Production readiness report:</span> {e(result.root.name)}</h1>
<p class="soft">{datetime.now():%d %B %Y, %H:%M} &middot; Airworthy {__version__}</p></header>
{_hero(result, ranked, e)}
{_notes(result, e)}
{_steps(result, ranked, offers, e)}
{_breakdown(result)}
{_checks(result)}
{_details(ranked, offers, e)}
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


def _hero(result: ScanResult, ranked: Groups, e: Clean) -> str:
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
    lost = sorted(((-points, reason) for _, reason, points in score_steps(result)), reverse=True, key=lambda step: step[0])
    costly = [f"{reason} ({_points(points)})" for points, reason in lost[:3] if points >= 1]
    why = f'<p class="why"><strong>Main reasons:</strong> {escape("; ".join(costly))}.</p>' if costly else ""
    if unsure:
        first = "Ask a developer to look at what could not be read or checked. It is listed below."
    elif ranked:
        first = escape(RULES[ranked[0][0]].action)
        if all(f.possible for f in ranked[0][1]):
            first = f"Ask a developer to confirm this possible gap. If it is real: {first}"
    elif result.unread or result.unchecked or result.untraced:
        first = "Ask a developer to look at what could not be checked. It is listed below."
    elif grade.score is None:
        first = "Check that this is the right folder. Only Python code is read."
    else:
        first = "Read what this scan does not cover, at the end of this report."
    return f"""<section class="hero"><div class="hero-row"><div class="answer">
<p class="ask">Is this app ready for production?</p><h2>{answer}</h2><p>{e(grade.verdict)}</p>{why}
<p class="why"><strong>Do this first:</strong> {first}</p></div>{score}</div>{_scale(result)}</section>
<p class="soft" style="margin-top:12px">{count(result.ai_calls, 'AI call')} checked in {files_checked(result)}.
This is an automatic reading of the code. It does not run the app or judge the quality of its answers.</p>"""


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
        f'<div class="marker"><b style="left:{score}%">{score}</b></div>'
        f'<div class="bands">{"".join(reversed(bands))}</div></div>{f"<p>{next_up}</p>" if next_up else ""}</div>'
    )


def _points(number: float) -> str:
    return f"{number:g} point{'' if number == 1 else 's'}"


def _notes(result: ScanResult, e: Clean) -> str:
    notes = "".join(f'<p class="note">{e(n)}</p>' for n in coverage_notes(result))
    unread = "".join(f"<li><code>{_breakable(e(s.rel))}</code>: {e(s.error)}</li>" for s in result.unread)
    return notes + (f'<div class="note"><p>Not read:</p><ul>{unread}</ul></div>' if unread else "")


# -- what to do -----------------------------------------------------------------


def _steps(result: ScanResult, ranked: Groups, offers: Offers, e: Clean) -> str:
    if not ranked:
        return ""
    unsure = '<p class="soft">Possible only, so ask a person to confirm it first.</p>'
    steps = "".join(
        f'<li><div><p class="do">{escape(RULES[rule_id].action)}</p>'
        f'{unsure if all(f.possible for f in group) else ""}</div><div class="chips">{_who(group, offers)}</div></li>'
        for rule_id, group in ranked
    )
    order = "The checks that cost the most points come first." if result.grade.score is not None else "The most serious come first."
    return f'<h2>What to do, in order</h2><p class="lead">{order}</p><ol class="card steps">{steps}</ol>{_command(result, offers, e)}'


def _who(group: list[Finding], offers: Offers) -> str:
    easy = sum(f in offers.easy for f in group)
    text = f'<span class="chip easy">{easy} easy {"fix" if easy == 1 else "fixes"}</span>' if easy else ""
    return text + (f'<span class="chip">{len(group) - easy} for a developer</span>' if easy < len(group) else "")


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
        return path, "Run it in the folder where you ran the scan."
    name = result.root.name if target.name in ("", "..") else target.name
    # A shell would put a user's folder in place of a name such as ~asha.
    return "" if name.startswith("~") else name, "Run it from the folder that contains it."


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
        command, where = "airworthy fix PATH", "Replace PATH with the path that you scanned."
    return (
        f'<div class="card command"><h3>Start with the easy fixes</h3><p>Airworthy can propose a change for '
        f"{easy} of the {count(len(result.findings), 'finding')}:</p><pre><code>{e(command)}</code></pre>"
        f'<p class="soft">It shows each change and asks yes or no. Nothing is changed unless you answer y. {where} '
        "If a change cannot be made safely, it is left to a developer. "
        "Commit or back up the project first, and run its tests afterwards.</p></div>"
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
        steps.append((None, "Rounded to a whole number", whole - exact))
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
    costs = {rule_id: _cost(group) for rule_id, group in by_rule(result.findings)}
    rows, left = [], 100.0
    for rule_id, reason, points in score_steps(result):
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
    if not rows:
        rows.append('<tr><th scope="row">Points lost</th><td class="track"></td><td class="points">0</td></tr>')
    heading = f"How 100 became {score}" if score < 100 else "No points were lost"
    full = '<td class="track"><span class="bar"><i class="kept" style="left:0;width:{}%"></i></span></td>'
    return f"""<h2>{heading}</h2>
<p class="lead">Every app starts at 100 and loses points for each check with a gap.</p>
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
    rows = []
    for rule in RULES.values():
        statuses, detail = _status(result, rule)
        totals[next(iter(statuses))] += 1
        chips = "".join(_chip(status, number) for status, number in statuses.items())
        rows.append(f'<li><h3>{escape(rule.question)}</h3><div class="chips">{chips}</div><p class="soft">{detail}</p></li>')
    tally = ", ".join(f"{_CHIPS[s][1]} {totals[s]}" for s in _CHIPS if totals[s])
    return f"""<h2>The ten checks</h2><p class="lead">By main result: {tally}.</p>{_KEY}
<ul class="card checks">{"".join(rows)}</ul>"""


_KEY = f"""<div class="key"><p>{_chip("pass")}Nothing was found in the code checked.</p>
<p>{_chip("gap")}A safeguard is missing.</p>
<p>{_chip("possible")}May be a gap. A person needs to confirm; counts half.</p>
<p>{_chip("unknown")}Could not be seen, so neither a gap nor a pass.</p></div>"""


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
    if not result.ai_calls and rule.id != 5 and not found:
        statuses.setdefault("unknown", 0)
        parts = parts or ["There was no AI call that could be checked."]
    elif result.unread:
        statuses.setdefault("unknown", 0)
        unread = f"{count(len(result.unread), 'file')} or folder{'' if len(result.unread) == 1 else 's'} could not be read."
        parts.append(unread if found else f"Nothing was found in the code that could be read, but {unread}")
    elif not found:
        parts.append("Nothing was found in the rest." if hidden else escape(rule.passed))
    return statuses or {"pass": 0}, " ".join(parts)


# -- the details ----------------------------------------------------------------


def _details(ranked: Groups, offers: Offers, e: Clean) -> str:
    if not ranked:
        return ""
    cards = "".join(_finding_card(rule_id, group, offers, e) for rule_id, group in ranked)
    return f"""<h2>Findings in detail</h2><p class="lead">For the team that makes the changes.
&ldquo;Easy fix&rdquo; means that Airworthy can propose the change. Everything else needs a developer.</p>{_levels()}{cards}"""


def _levels() -> str:
    rows = "".join(
        f"<p>{_level_chip(level)}{escape(level.meaning)} {POINTS[level.severity]:g}&nbsp;points.</p>" for level in LEVELS
    )
    return f"""<p class="lead">Each finding has a level, which says what is at stake. It does not say how certain the
finding is: one marked &ldquo;Possible&rdquo; still needs a person to confirm it, and costs half.</p><div class="key">{rows}</div>"""


def _level_chip(level: Level) -> str:
    return f'<span class="chip sev-{level.severity}">{level.name}</span>'


def _merged(items: Iterable, key: Callable) -> dict:
    groups: dict = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return groups


def _finding_card(rule_id: int, group: list[Finding], offers: Offers, e: Clean) -> str:
    rule = RULES[rule_id]
    possible = sum(f.possible for f in group)
    chips = (_chip("gap", len(group) - possible) if possible < len(group) else "") + (_chip("possible", possible) if possible else "")
    unsure = (
        '<p class="soft"><strong>Possible</strong> means that the code alone does not settle it. '
        "It needs a person to confirm, and counts half.</p>" if possible else ""
    )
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
<p><strong>Why it matters:</strong> {escape(rule.why)}</p>{fix_once}{unsure}{body}</section>"""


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
    points = ", ".join(
        f"{' and '.join(level.name for level in LEVELS if level.severity == severity)} {cost:g}"
        for severity, cost in POINTS.items()
    )
    bands = ", ".join(f"{letter}: {floor} or more" for floor, letter in BANDS[:-1])
    return f"""<h2>How the grade works, and what it does not cover</h2><div class="soft small">
<p>Every app starts at 100 and loses points for each finding: {points}. A possible finding counts half. One check can
cost at most {RULE_CAP_FACTOR:g} times its most expensive finding. {bands}, {BANDS[-1][1]}: below {BANDS[-2][0]}.</p>
<p>A key found in the code limits the grade to {_band(SECRET_CEILING)}, and any other finding rated {SERIOUS_LEVELS}, even a
possible one, to {_band(SERIOUS_CEILING)}. Anything that could not be checked costs nothing, but limits it to
{_band(UNCHECKED_CEILING)}. Code that could not be read limits it to {_band(UNREAD_CEILING)}.</p>
<p>Only Python files are read, and only supported AI libraries are checked. A good grade means that these ten gaps were
not found. It does not show that the app is secure, accurate or compliant.</p>{skipped}</div>
{'' if result.findings else _levels()}"""
