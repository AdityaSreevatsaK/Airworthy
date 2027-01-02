"""Runs every rule over a project and collects the result."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .analysis import Project
from .call_rules import FixOptions, check_calls
from .findings import Finding, Unchecked
from .grading import Grade, grade
from .http_calls import find_http_calls
from .litellm_rules import check_litellm
from .other_libraries import find_other_libraries
from .privacy import printable, redact
from .project_rules import check_project, check_secrets
from .source import Listing, SourceFile, find_python_files, is_part_of_a_project, load


@dataclass
class ScanResult:
    root: Path
    sources: list[SourceFile]
    findings: list[Finding]
    grade: Grade
    ai_calls: int
    secrets: frozenset[str]
    skipped_dirs: list[str]
    untraced: list[str]  # files that use a supported library but show no AI call that could be followed
    unchecked: list[Unchecked]  # what is out of sight, so neither a gap nor a pass
    links: list[str] = field(default_factory=list)  # links to files and folders, which are not followed
    tests_with_calls: list[str] = field(default_factory=list)  # test files whose AI calls were not checked
    target: Path | None = None  # the path as it was given to the scan, which may be a single file

    @property
    def unread(self) -> list[SourceFile]:
        return [s for s in self.sources if s.error]

    @property
    def files(self) -> list[SourceFile]:
        """The Python files, without the entries for folders that could not be opened."""
        return [s for s in self.sources if not s.is_folder]

    def clean(self, text: str) -> str:
        """Make text from scanned code safe to show. Use for all output."""
        return printable(redact(text, self.secrets))


def _check(
    sources: list[SourceFile], options: FixOptions, partial: bool = False
) -> tuple[Project, list[Finding], frozenset[str], list[Unchecked]]:
    project = Project(sources)
    partial = partial or any(s.is_folder or s.named_like_test for s in sources if s.error)
    secret_findings, secrets = check_secrets(sources)
    call_findings, unchecked = check_calls(project, options)
    litellm_findings, unknown = check_litellm(project, options)
    call_findings += litellm_findings
    unchecked += unknown
    unchecked += [Unchecked(rule, u.module.rel, u.node.lineno, u.reason) for u in project.unfollowed for rule in u.rules]
    unchecked += find_other_libraries(project, {c.node for c in project.calls if c.kind == "litellm"})
    unchecked += find_http_calls(project)
    return project, [*call_findings, *secret_findings, *check_project(project, partial)], secrets, unchecked


def _set_aside_uncheckable(sources: list[SourceFile], options: FixOptions) -> None:
    """Last resort: mark the files that stop the rules as unread, so that the others are still checked."""
    for source in sources:
        if source.tree is None:
            continue
        try:
            _check([source], options)
        except (RecursionError, MemoryError):
            source.tree = None
            source.error = "could not be checked (its code is too long or too deeply nested)"


def scan(path: Path, options: FixOptions = FixOptions()) -> ScanResult:
    target, path = path, path.resolve()
    if path.is_file():
        root, listing, partial = path.parent, Listing([path]), True
    else:
        root, listing, partial = path, find_python_files(path), is_part_of_a_project(path)
    sources = [load(f, root, alone=path.is_file()) for f in listing.files] + listing.unopened
    try:
        project, findings, secrets, unchecked = _check(sources, options, partial)
    except (RecursionError, MemoryError):
        _set_aside_uncheckable(sources, options)
        project, findings, secrets, unchecked = _check(sources, options, partial)
    findings.sort(key=lambda f: f.sort_key)
    unchecked = sorted(set(unchecked), key=lambda u: (u.file, u.line, u.rule_id, u.reason))
    unread = sum(1 for s in sources if s.error)
    return ScanResult(
        root, sources, findings,
        grade(findings, len(project.calls), unread, len(unchecked), nothing_read=unread == len(sources)),
        len(project.calls), secrets, listing.skipped, project.untraced, unchecked,
        listing.links, project.tests_with_ai_calls, target,
    )
