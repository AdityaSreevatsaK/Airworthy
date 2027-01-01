"""The HTML report must add up, and must not make a doubtful result look certain."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from airworthy.findings import RULES, Edit, Finding, Unchecked
from airworthy.grading import grade
from airworthy.report_html import render, score_steps
from airworthy.scanner import ScanResult

SECRET = Finding(5, "critical", "a.py", 1, "key", "remove it")
HIDDEN = Unchecked(1, "a.py", 2, "out of sight")


def report(findings=(), unchecked=(), unread=0, target="app"):
    findings, unchecked = list(findings), list(unchecked)
    sources = [SimpleNamespace(rel="b.py", error="not valid", is_test=False, is_folder=False)] * unread
    result = grade(findings, 1, unread, len(unchecked))
    return ScanResult(Path("app"), sources, findings, result, 1, frozenset(), [], [], unchecked, target=Path(target))


def check(result, rule_id):
    """The row of one of the ten checks."""
    rows = render(result).split('<ul class="card checks">')[1].split("</ul>")[0].split("</li>")
    return next(row for row in rows if RULES[rule_id].question in row)


def many(rule_id, severity, number=3):
    return [Finding(rule_id, severity, "a.py", line, "m", "f") for line in range(number)]


@pytest.mark.parametrize("result, score, last", [
    (report(), 100, None),
    (report([SECRET]), 64, "Limited to 64, because a key is written in the code"),
    (report([SECRET], [HIDDEN], unread=1), 64, "Limited to 64, because a key is written in the code"),
    (report(unread=1), 79, "Limited to 79, because some of the code could not be read"),
    (report(unchecked=[HIDDEN]), 94, "Limited to 94, because some settings or safeguards could not be checked"),
    (report([Finding(9, "medium", "a.py", 1, "m", "f", possible=True)]), 98, "Rounded to a whole number"),
    (report([SECRET, SECRET, *many(1, "high"), *many(2, "high"), *many(8, "high"), *many(3, "medium")]), 0,
     "The score cannot go below 0"),
])
def test_the_points_add_up_and_a_limit_has_its_own_line(result, score, last):
    steps = score_steps(result)
    assert result.grade.score == score == 100 + sum(points for _, _, points in steps)
    assert (steps[-1][1] if steps else None) == last
    assert last is None or last in render(result)


def test_only_a_fully_checked_rule_without_findings_is_a_pass():
    possible = Finding(2, "high", "a.py", 1, "m", "f", possible=True)
    assert "Pass" in check(report(), 1)
    assert "Not checked" in check(report(unchecked=[HIDDEN]), 1) and "Pass" not in check(report(unchecked=[HIDDEN]), 1)
    assert "Not checked" in check(report(unread=1), 6) and "Pass" not in check(report(unread=1), 6)
    assert "Possible" in check(report([possible]), 2) and "Gap" not in check(report([possible]), 2)
    mixed = check(report([possible, *many(2, "high", 2)], [Unchecked(2, "a.py", 3, "r")]), 2)
    assert all(part in mixed for part in ("Gap &times;2", "Possible", "Not checked"))


@pytest.mark.parametrize("target, command", [
    ("app", "airworthy fix app<"),
    ("my app/<b>&'x", "airworthy fix PATH<"),
    ("R&D's app", "airworthy fix &quot;R&amp;D&#x27;s app&quot;<"),
    ("$(run) app", "airworthy fix PATH<"),  # a shell would run this, also inside double quotes
    ("asha@example.org", "airworthy fix PATH<"),  # shown with the address hidden, it would not work
    ("-x", "airworthy fix ./-x<"),
])
def test_the_fix_command_is_shown_only_as_it_can_be_run(target, command):
    easy = Finding(1, "high", "a.py", 1, "m", "f", edit=Edit("timeout", (1, 0), (1, 5)))
    html = render(report([easy], target=target))
    assert f"<code>{command}" in html and "asha" not in html and "<b>&" not in html
    assert "airworthy fix" not in render(report(many(1, "high"), target=target))
