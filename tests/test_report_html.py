"""The HTML report must add up, and must not make a doubtful result look certain."""

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from airworthy.findings import LEVELS, RULES, Edit, Finding, Unchecked
from airworthy.fixer import Offers, make_plan
from airworthy.grading import grade
from airworthy.report_html import render, score_steps
from airworthy.scanner import ScanResult, scan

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
    (report([Finding(9, "medium", "a.py", 1, "m", "f", possible=True)]), 98, "Rounded up to a whole number"),
    (report([SECRET, SECRET, *many(1, "high"), *many(2, "high"), *many(8, "high"), *many(3, "medium")]), 0,
     "The score cannot go below 0"),
])
def test_the_points_add_up_and_a_limit_has_its_own_line(result, score, last):
    steps = score_steps(result)
    assert result.grade.score == score == 100 + sum(points for _, _, points in steps)
    assert (steps[-1][1] if steps else None) == last
    assert last is None or last in render(result)


@pytest.mark.parametrize("result, sets_the_score, leaves_it", [
    (report([SECRET]), "cannot be higher than D", "cannot rise above D"),
    (report(unchecked=[HIDDEN]), "cannot be higher than B", "stays at B or lower"),
    (report(unread=1), "cannot be higher than C", "stays at C or lower"),
])
def test_a_limit_is_called_the_cause_only_if_it_set_the_score(result, sets_the_score, leaves_it):
    assert sets_the_score in render(result) and leaves_it not in render(result)
    lower = many(1, "high") + many(2, "high") + many(8, "high")  # 40 points or less are left
    below = report([*result.findings, *lower], result.unchecked, len(result.unread))
    assert leaves_it in render(below) and sets_the_score not in render(below)


@pytest.mark.parametrize("result, first", [
    (report([SECRET, *many(3, "medium")]), "Cancel the exposed key"),
    (report([Finding(1, "high", "a.py", line, "m", "f", possible=True) for line in range(9)], [HIDDEN]),
     "Ask a developer to confirm the possible missing time limit (9 places). If it is real, set a time limit"),
    (report([SECRET], [HIDDEN], unread=1), "Ask a developer to make <code>b.py</code> readable"),
    (report(many(6, "low", 1), [HIDDEN]), "Ask a developer to check the place listed under"),
])
def test_do_this_first_is_the_first_step(result, first):
    html = render(result)
    shown = html.split("Do this first</strong> ")[1].split("</p>")[0]
    assert shown.startswith(first) and html.split('<p class="do">')[1].split("</p>")[0] == shown


def test_all_ten_checks_passed_is_said_only_if_they_did():
    claim = "All ten checks passed"
    assert claim in render(report()) and render(report()).count('class="chip pass"') == 11  # with the one in the key
    small = report(many(6, "low", 1))
    assert small.grade.letter == "A"
    assert not any(claim in render(r) for r in (small, report(unchecked=[HIDDEN]), report(unread=1)))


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
    pytest.param("C:/Users/asha/app", "airworthy fix app<", marks=pytest.mark.skipif(os.name != "nt", reason="a Windows path")),
    ("/home/asha/app/main.py", "airworthy fix main.py<"),
    ("~/asha/app", "airworthy fix app<"),
    ("~asha", "airworthy fix PATH<"),
    ("../asha/app", "airworthy fix app<"),
    ("asha/..", "airworthy fix app<"),  # the name of the folder that was scanned
])
def test_the_fix_command_is_shown_only_as_it_can_be_run(target, command):
    easy = Finding(1, "high", "a.py", 1, "m", "f", edit=Edit("timeout", (1, 0), (1, 5)))
    html = render(report([easy], target=target), Offers(frozenset([easy])))
    assert f"<code>{command}" in html and "asha" not in html and "<b>&" not in html
    assert "airworthy fix" not in render(report(many(1, "high"), target=target))


def test_every_severity_a_rule_can_give_has_its_level_and_keeps_its_points():
    expected = {
        "Urgent": ("critical", {5}, 20), "Serious": ("high", {1, 2, 8}, 10),
        "Significant": ("medium", {1, 2, 3, 8, 9}, 5), "Moderate": ("medium", {4, 10}, 5),
        "Minor": ("low", {1, 8}, 2), "Housekeeping": ("low", {6, 7}, 2),
    }
    assert [level.name for level in LEVELS] == list(expected)
    for name, (severity, rule_ids, points) in expected.items():
        for rule_id in rule_ids:
            result = report(many(rule_id, severity, 1))
            assert result.findings[0].level.name == name and result.grade.deductions == {rule_id: points}
            assert f">{name}</span>" in render(result).split('id="check-')[1]


def test_an_easy_fix_is_one_that_the_fix_command_would_offer(tmp_path):
    bot = "from openai import OpenAI\nclient = OpenAI()\ndef ask(): return client.responses.create(model='m', input='x')\n"
    (tmp_path / "locked.py").write_text(bot, "utf-8")
    (tmp_path / "open.py").write_text(bot, "utf-8")
    (tmp_path / "airworthy_log.py").write_text('"""Copied into this app by Airworthy."""\n', "utf-8")
    (tmp_path / "locked.py").chmod(stat.S_IREAD)
    try:
        result = scan(tmp_path)
        before = {path: path.read_bytes() for path in tmp_path.iterdir()}
        html, plan = render(result), make_plan(result)
        assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
    finally:
        (tmp_path / "locked.py").chmod(stat.S_IREAD | stat.S_IWRITE)
    assert sum(f.edit is not None for f in result.findings) == 6
    assert html.count(">Easy fix</span>") == sum(len(edits) for file in plan.files for edits in file.edits.values()) == 2
    assert html.count("Not automatic: the file is read-only.") == 3
    # The reason that `fix` prints says where Airworthy is installed. A report may be passed on.
    assert "made by another version of Airworthy" in html and "templates" not in html


def test_nothing_is_called_an_easy_fix_if_no_plan_can_be_made():
    html = render(report([Finding(1, "high", "a.py", 1, "m", "f", edit=Edit("timeout", (1, 0), (1, 5)))]))
    assert "Needs a developer</span>" in html and ">Easy fix</span>" not in html and "airworthy fix" not in html
