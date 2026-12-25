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


RULES: dict[int, Rule] = {
    r.id: r
    for r in (
        Rule(
            1, "No explicit timeout",
            "When the AI provider is slow, users wait and the app can seize up, "
            "because nobody has decided how long is too long.",
            "Set a time limit on every AI client.",
        ),
        Rule(
            2, "Failed AI calls not handled",
            "AI providers have outages and rate limits. Without a plan for the final failure, "
            "a provider problem becomes a crash or an error page for the user.",
            "Catch AI failures and show the user a sensible fallback.",
        ),
        Rule(
            3, "No limit on answer length",
            "Providers charge by the token. Without a limit, one runaway answer can be slow and "
            "costly, and costs are hard to predict.",
            "Set an output token limit on every AI call.",
        ),
        Rule(
            4, "AI call not logged",
            "When something goes wrong or costs rise, the team has no record of which calls were "
            "made, how long they took or what they used.",
            "Record model, time taken, tokens and errors for every AI call.",
        ),
        Rule(
            5, "Secret written in code",
            "Anyone who can see the code can use the key, run up charges or reach data. "
            "It also stays in version history after it is deleted.",
            "Cancel the exposed key, issue a new one and load it from a secret store.",
        ),
        Rule(
            6, "Prompts scattered through the code",
            "Prompts decide how the AI behaves. Spread across files, they are hard to review, "
            "compare and change safely.",
            "Move prompts into one reviewed place.",
        ),
        Rule(
            7, "Model name repeated across files",
            "Providers retire models regularly. If the name is repeated, an upgrade can miss a "
            "file and leave part of the app on the old model.",
            "Keep model names in one settings file.",
        ),
        Rule(
            8, "Agent loop with no step limit",
            "An agent that gets stuck keeps calling the AI, spending money and time until "
            "something else stops it.",
            "Give every agent a small maximum number of steps.",
        ),
        Rule(
            9, "Possible personal data in prompts or logs",
            "Personal details may be sent to an outside provider or kept in logs, which can "
            "breach privacy commitments.",
            "Confirm what personal data is used, then remove or mask what is not needed.",
        ),
        Rule(
            10, "No tests of answer quality",
            "Without checks on the answers, a change of prompt or model can make them worse "
            "and nobody notices until a user complains.",
            "Add a small set of example questions with checks on the answers.",
        ),
    )
}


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
    def sort_key(self) -> tuple:
        return (SEVERITY_ORDER[self.severity], self.possible, self.rule_id, self.file, self.line)
