"""The rule catalogue and the finding type shared by rules, grading and reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Severity = Literal["critical", "high", "medium", "low"]
FixKind = Literal["timeout", "tokens", "logging"]
SEVERITY_ORDER: dict[str, int] = {"critical": 0, "high": 1, "medium": 2, "low": 3}


@dataclass(frozen=True)
class Rule:
    id: int
    title: str
    why: str  # plain language, for a reader who does not write code
    action: str  # the next step, as a delivery head would hand it to the team
    question: str  # the check as a question, to which "yes" is the good answer
    passed: str  # said if nothing was found. It must not claim more than that
    gap: str  # the finding as a main reason for the score
    maybe: str  # the same, if every finding is only possible
    doubt: str  # what a person is asked to confirm, if every finding is only possible


RULES: dict[int, Rule] = {
    r.id: r
    for r in (
        Rule(
            1, "No explicit timeout",
            "When the AI provider is slow, users wait and the app can seize up, "
            "because nobody has decided how long is too long.",
            "Set a time limit on every AI call.",
            "Does every AI call have a time limit?",
            "No AI call without a time limit was found.",
            "some AI calls have no time limit set",
            "some AI calls may have no time limit set",
            "the possible missing time limit",
        ),
        Rule(
            2, "Failed AI calls not handled",
            "AI providers have outages and rate limits. Without a plan for the final failure, "
            "a provider problem becomes a crash or an error page for the user.",
            "Catch AI failures and show the user a sensible fallback.",
            "Is every failed AI call handled?",
            "No AI call with unhandled failures was found.",
            "some failed AI calls are not handled",
            "some failed AI calls may not be handled",
            "the failed AI calls that may not be handled",
        ),
        Rule(
            3, "No limit on answer length",
            "Providers charge by the token. Without a limit, one runaway answer can be slow and "
            "costly, and costs are hard to predict.",
            "Set an output token limit on every AI call.",
            "Is the length of every AI answer limited?",
            "No AI call that needs an answer length limit was found without one.",
            "some AI answers have no length limit set",
            "some AI answers may have no length limit set",
            "the possible missing limit on answer length",
        ),
        Rule(
            4, "AI call not logged",
            "When something goes wrong or costs rise, the team has no record of which calls were "
            "made, how long they took or what they used.",
            "Record model, time taken, tokens and errors for every AI call.",
            "Is every AI call logged?",
            "No AI call without logging was found.",
            "some AI calls are not logged",
            "some AI calls may not be logged",
            "the possible missing logging",
        ),
        Rule(
            5, "Secret written in code",
            "Anyone who can see the code can use the key, run up charges or reach data. "
            "It also stays in version history after it is deleted.",
            "Cancel the exposed key, issue a new one and load it from a secret store.",
            "Is the code free of keys and passwords?",
            "No key or password was found in the code.",
            "a key or password is written in the code",
            "a key or password may be written in the code",
            "the possible key or password in the code",
        ),
        Rule(
            6, "Prompts scattered through the code",
            "Prompts decide how the AI behaves. Spread across files, they are hard to review, "
            "compare and change safely.",
            "Move prompts into one reviewed place.",
            "Are the prompts kept in one place?",
            "No prompts scattered through the code were found.",
            "prompts are scattered through the code",
            "prompts may be scattered through the code",
            "the possible scattered prompts",
        ),
        Rule(
            7, "Model name repeated across files",
            "Providers retire models regularly. If the name is repeated, an upgrade can miss a "
            "file and leave part of the app on the old model.",
            "Keep model names in one settings file.",
            "Is each model name written in only one file?",
            "No model name repeated across files was found.",
            "a model name is repeated across files",
            "a model name may be repeated across files",
            "the possible repeated model name",
        ),
        Rule(
            8, "Agent loop with no step limit",
            "An agent that gets stuck keeps calling the AI, spending money and time until "
            "something else stops it.",
            "Give every agent a small maximum number of steps.",
            "Does every AI agent have a step limit?",
            "No AI agent without a step limit was found. An app without an agent needs none.",
            "an AI agent runs without a step limit of its own",
            "an AI agent may run without a step limit of its own",
            "the possible missing step limit",
        ),
        Rule(
            9, "Possible personal data in prompts or logs",
            "Personal details may be sent to an outside provider or kept in logs, which can "
            "breach privacy commitments.",
            "Remove or mask the personal data that is not needed.",
            "Is personal data kept out of prompts and logs?",
            "No sign of personal data in prompts or logs was found.",
            "personal data is in prompts or logs",
            "personal data may be in prompts or logs",
            "the possible personal data in prompts or logs",
        ),
        Rule(
            10, "No tests of answer quality",
            "Without checks on the answers, a change of prompt or model can make them worse "
            "and nobody notices until a user complains.",
            "Add a small set of example questions with checks on the answers.",
            "Do tests check the quality of the answers?",
            "A test or evaluation that checks AI answers was found.",
            "answer quality is not tested",
            "answer quality may not be tested",
            "the possible lack of answer tests",
        ),
    )
}


@dataclass(frozen=True)
class Level:
    """How a severity is named and explained to readers. It changes no points: those go by severity."""

    name: str
    severity: Severity
    meaning: str  # must not claim certainty, because a finding can be "possible"
    rules: frozenset[int] = frozenset(RULES)


LEVELS: tuple[Level, ...] = (
    Level("Urgent", "critical", "A key or password appears to be in the code; deal with it today."),
    Level("Serious", "high", "The app can hang, crash or run on without a stop."),
    Level(
        "Significant", "medium", "Long waits, large bills or exposed personal details are plausible.",
        frozenset({1, 2, 3, 8, 9}),
    ),
    Level(
        "Moderate", "medium", "The app may work, but the team could not see or measure a problem.", frozenset({4, 10}),
    ),
    Level("Minor", "low", "A limit exists, but it is not the one you chose.", frozenset({1, 8})),
    Level("Housekeeping", "low", "Nothing is failing; this makes later changes safer.", frozenset({6, 7})),
)
_LEVEL_OF = {(level.severity, rule_id): level for level in LEVELS for rule_id in level.rules}


@dataclass(frozen=True)
class Edit:
    """An automatic change to one call. Positions are (line, character column)."""

    kind: FixKind
    start: tuple[int, int]
    end: tuple[int, int]
    keyword: str = ""
    value: str = ""
    replaces: tuple[str, ...] = ()  # existing arguments this one supersedes
    wrapper: str = ""


@dataclass(frozen=True)
class Unchecked:
    """A setting that is out of sight. Not a gap, but not a clean result either."""

    rule_id: int
    file: str
    line: int
    reason: str


@dataclass(frozen=True)
class Finding:
    rule_id: int
    severity: Severity
    file: str
    line: int
    message: str
    fix: str
    possible: bool = False
    edit: Edit | None = None
    manual_reason: str = ""  # why a fixable kind of problem is not changed automatically

    @property
    def rule(self) -> Rule:
        return RULES[self.rule_id]

    @property
    def level(self) -> Level:
        return _LEVEL_OF[self.severity, self.rule_id]

    @property
    def sort_key(self) -> tuple:
        return (SEVERITY_ORDER[self.severity], self.possible, self.rule_id, self.file, self.line)
