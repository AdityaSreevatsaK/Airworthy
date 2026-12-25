"""Checks real answers against known facts. Needs a key, so run it on purpose."""

import pytest

from assistant import answer

GOLDEN = [
    ("What time do you open on Monday?", "9"),
    ("Are you open on Sunday?", "closed"),
]


@pytest.mark.parametrize("question, expected", GOLDEN)
def test_answer_contains_the_fact(question, expected):
    assert expected in answer(question).lower()
