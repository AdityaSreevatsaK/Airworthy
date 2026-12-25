"""One-page HTML report for a non-technical reader. Self-contained, no scripts."""

from __future__ import annotations

from datetime import datetime
from html import escape

from . import __version__
from .findings import RULES, Finding
from .report_text import by_rule, clean_line, count, coverage_notes, files_checked, unchecked_places
from .scanner import ScanResult

MARKER = '<meta name="generator" content="Airworthy">'

_CSS = """
:root{--ink:#1c2733;--soft:#5a6875;--line:#dde3e9;--bg:#f4f6f8;--card:#fff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Segoe UI",system-ui,sans-serif;
overflow-wrap:break-word}
main{max-width:940px;margin:0 auto;padding:32px 20px 56px}
h1{font-size:1.05rem;margin:0;color:var(--soft);font-weight:600}
h2{font-size:1.2rem;margin:36px 0 12px}
h3{font-size:1rem;margin:0 0 4px}
p{margin:0 0 8px}
.soft{color:var(--soft);font-size:.92rem}
.hero{display:flex;gap:24px;align-items:center;background:var(--card);border:1px solid var(--line);
border-radius:12px;padding:24px;margin-top:14px}
.badge{flex:none;min-width:104px;height:104px;padding:0 12px;border-radius:12px;color:#fff;display:flex;
align-items:center;justify-content:center;font-size:3.6rem;font-weight:700;background:#667}
.badge.none{font-size:1.05rem;text-align:center;width:104px}
.A,.B{background:#1b7f4b}.C{background:#a86400}.D{background:#c2470c}.F{background:#b3261e}
.verdict{font-size:1.25rem;font-weight:600}
.note{background:#fff6e0;border-left:4px solid #a86400;padding:10px 14px;margin:10px 0;border-radius:4px}
ol.risks{list-style:none;padding:0;margin:0;display:grid;gap:12px}
ol.risks li{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.next{margin:8px 0 0}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);font-size:.92rem}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--soft);font-weight:600}
code{font-family:Consolas,monospace;font-size:.88rem;overflow-wrap:anywhere}
.places th:first-child{width:32%}
.places td:last-child{overflow-wrap:anywhere}
.tag{display:inline-block;padding:1px 8px;border-radius:99px;font-size:.78rem;font-weight:600;color:#fff;white-space:nowrap}
.critical,.high{background:#b3261e}.medium{background:#a86400}.low{background:#5a6875}
.ok{color:#1b7f4b;font-weight:600}.bad{color:#b3261e;font-weight:600}
@media(max-width:600px){.hero{flex-direction:column;align-items:flex-start}
.places,.places tbody,.places tr,.places td{display:block}.places tr:first-child{display:none}
.places tr{padding:10px;border-bottom:1px solid var(--line)}.places td{padding:2px 0;border:0}}
@media print{body{background:#fff}main{padding:0}}
"""


def render(result: ScanResult) -> str:
    def e(value: object) -> str:
        return escape(clean_line(result, str(value)), quote=True)

    grade = result.grade
    groups = by_rule(result.findings)
    ranked = sorted(groups, key=lambda g: -grade.deductions.get(g[0], 0))
    graded = grade.score is not None
    badge = f'<div class="badge {grade.letter}">{grade.letter}</div>' if graded else '<div class="badge none">Not graded</div>'
    score = f"Score {grade.score} out of 100. " if graded else ""
    notes = "".join(f'<p class="note">{e(n)}</p>' for n in coverage_notes(result))
    unread = "".join(f"<li><code>{_breakable(e(s.rel))}</code>: {e(s.error)}</li>" for s in result.unread)
    skipped = f"<p class=soft>Folders skipped: {e(', '.join(result.skipped_dirs))}.</p>" if result.skipped_dirs else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">{MARKER}
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Production readiness: {e(result.root.name)}</title><style>{_CSS}</style></head><body><main>
<h1>Production readiness report: {e(result.root.name)}</h1>
<p class="soft">{datetime.now():%d %B %Y, %H:%M} &middot; Airworthy {__version__}</p>
<section class="hero">{badge}<div><p class="verdict">{e(grade.verdict)}</p>
<p>{score}{count(result.ai_calls, 'AI call')} checked in {files_checked(result)}; {count(len(result.findings), 'finding')}.</p>
<p class="soft">This is an automatic reading of the code against ten safeguards. It does not run the app
or judge the quality of its answers.</p></div></section>
{notes}{f'<ul>{unread}</ul>' if unread else ''}
{_top_risks(ranked[:3])}
{_next_steps(ranked)}
<h2>The ten checks</h2>
<table><tr><th>Check</th><th>Result</th><th>Points lost</th></tr>{_checks(result)}</table>
<h2>Technical details</h2>
{_details(groups, e) or '<p>No findings.</p>'}
{_unchecked(result, e)}
{skipped}
<h2>How the grade works</h2>
<p class="soft">Every project starts at 100 and loses points for each finding: critical 20, high 10, medium 5, low 2.
Findings marked "possible" need a person to confirm them and count half. One check can cost at most twice its most
serious finding. A: 95 or more, B: 80, C: 65, D: 40, F: below 40. A key found in the code limits the grade to D,
and any other high or critical finding, even a possible one, to B.
Anything that could not be checked costs nothing, but limits it to B.</p>
</main></body></html>
"""


def _breakable(escaped_path: str) -> str:
    """Let a long path wrap between names or words, not in the middle of one. Takes escaped text."""
    return escaped_path.replace("/", "/<wbr>").replace("_", "_<wbr>")


def _top_risks(groups: list[tuple[int, list[Finding]]]) -> str:
    if not groups:
        return ""
    items = []
    for rule_id, group in groups:
        rule = RULES[rule_id]
        unsure = " Needs confirming by the team." if all(f.possible for f in group) else ""
        items.append(
            f"<li><h3>{escape(rule.title)}</h3><p>{escape(rule.why)}</p>"
            f'<p class="soft">Found in {count(len(group), "place")}.{unsure}</p></li>'
        )
    return f'<h2>Biggest risks</h2><ol class="risks">{"".join(items)}</ol>'


def _next_steps(groups: list[tuple[int, list[Finding]]]) -> str:
    if not groups:
        return ""
    steps = "".join(f"<li>{escape(RULES[rule_id].action)}</li>" for rule_id, _ in groups)
    automatic = any(f.edit for _, group in groups for f in group)
    hint = (
        '<p class="soft">Airworthy can propose the changes for time limits, answer length limits and logging. '
        "A developer reviews and accepts each one.</p>" if automatic else ""
    )
    return f'<h2>What to do next</h2><ol class="next">{steps}</ol>{hint}'


def _checks(result: ScanResult) -> str:
    rows = []
    for rule in RULES.values():
        found = [f for f in result.findings if f.rule_id == rule.id]
        if found:
            status = f'<span class="bad">{count(len(found), "finding")}</span>'
        elif result.unread and (result.ai_calls or rule.id == 5):
            status = "Nothing found in the code that could be read"
        elif result.ai_calls or rule.id == 5:
            status = '<span class="ok">Nothing found</span>'
        else:
            status = "Not checked"
        hidden = sum(u.rule_id == rule.id for u in result.unchecked)
        if hidden:
            status = (f"{status}, " if found else "") + f"{hidden} could not be checked"
        rows.append(
            f"<tr><td>{escape(rule.title)}</td><td>{status}</td>"
            f"<td>{result.grade.deductions.get(rule.id, 0):g}</td></tr>"
        )
    return "".join(rows)


def _unchecked(result: ScanResult, e) -> str:
    if not result.unchecked:
        return ""
    rows = "".join(
        f"<tr><td><code>{_breakable(e(place))}</code></td><td>{e(text)}</td></tr>"
        for place, text in unchecked_places(result.unchecked)
    )
    return (
        "<h2>Could not be checked</h2><p>These are out of sight, so they are neither gaps nor passes. "
        "A developer should check them.</p>"
        f'<table class="places"><tr><th>Where</th><th>What, and why</th></tr>{rows}</table>'
    )


def _details(groups, e) -> str:
    rows = []
    for _, group in groups:
        for f in group:
            unsure = "<br>possible" if f.possible else ""
            rows.append(
                f"<tr><td><code>{_breakable(e(f.file))}:{f.line}</code></td>"
                f'<td><span class="tag {f.severity}">{f.severity}</span>{unsure}</td>'
                f"<td><strong>{escape(f.rule.title)}</strong><br>{e(f.message)}<br>"
                f'<span class="soft">Why it matters: {escape(f.rule.why)}</span><br>Fix: {e(f.fix)}</td></tr>'
            )
    if not rows:
        return ""
    return f'<table class="places"><tr><th>Where</th><th>Severity</th><th>Finding</th></tr>{"".join(rows)}</table>'
