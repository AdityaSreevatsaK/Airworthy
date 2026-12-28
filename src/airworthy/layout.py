"""Decides where the logging helper must live for a file's import to resolve.

Nothing records how an app is started, so the only trustworthy evidence is an import that
the app already depends on. An import that must work for the file to load at all shows
which folder is on the import path. Where nothing shows that, the helper goes beside the
file and is imported in a way that works both for a script and for a package.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

from .analysis import SUPPORTED_PACKAGES, Module, Project
from .source import PYTHON_SUFFIXES

HELPER_NAME = "airworthy_log"
_HELPER_FILE = f"{HELPER_NAME}.py"
# A project file with one of these names is not what `import logging` or `import openai` finds.
_LIBRARIES = sys.stdlib_module_names | SUPPORTED_PACKAGES


@dataclass(frozen=True)
class HelperPlace:
    path: Path
    import_from: str
    fallback: str = ""  # a second place to import from, when the first may not resolve
    after_line: int = 0  # the import only resolves below this line of the file


def place_helper(project: Project, module: Module, root: Path) -> HelperPlace | None:
    """Return where to put the helper for this file, or None when it is not clear."""
    folder = module.source.path.parent
    if module.source.path.suffix not in PYTHON_SUFFIXES:  # only Windows can import bot.PY, so imports prove little
        runs = folder == root or _is_script(module)
        return _beside(folder) if runs and not _relative_level(module) else None
    packaged = _is_package(folder)
    own, conditional = _own_roots(project, module, root)
    used = _roots_used_by_others(project, module, root)
    if len(own.keys() | used) > 1:
        return None  # loaded in more than one way, or a file shares a library's name
    if packaged and folder in own.keys() | used:
        return _beside(folder)  # a stray __init__.py, or a file that shares a library's name
    for base, line in own.items():
        return _below(base, folder, root, after_line=line)
    level = _relative_level(module)
    usual = used or ({_top_package(folder).parent} if packaged else set())
    if usual and not level and (_is_script(module) or conditional - usual):
        return _beside(folder)  # may be run directly as well as imported
    for base in used:
        return _below(base, folder, root)
    top = _top_package(folder)
    if packaged and top != root and top.is_relative_to(root):
        return _below(top.parent, folder, root)
    if level:  # the scanned folder may be a package or only hold a stray __init__.py
        home = folder
        while level > 1 and home != root:
            home, level = home.parent, level - 1
        steps = len(folder.parts) - len(home.parts) + 1
        return HelperPlace(home / _HELPER_FILE, "." * steps + HELPER_NAME)
    if packaged or folder == root or _is_script(module):
        return _beside(folder)
    return None


def _below(base: Path, folder: Path, root: Path, after_line: int = 0) -> HelperPlace:
    """The helper's place when `base` is known to be on the import path."""
    home = base
    if not base.is_relative_to(root):
        home = root  # never write outside the scanned folder
    elif folder != base:
        top = base / folder.relative_to(base).parts[0]
        home = top if _is_package(top) else base
    name = ".".join([*home.relative_to(base).parts, HELPER_NAME])
    return HelperPlace(home / _HELPER_FILE, name, after_line=after_line)


def _beside(folder: Path) -> HelperPlace:
    """The helper's place when the file may be a script, part of a package, or both."""
    # A folder such as `my-app` cannot be a package, so one import is enough.
    fallback = f".{HELPER_NAME}" if folder.name.isidentifier() else ""
    return HelperPlace(folder / _HELPER_FILE, HELPER_NAME, fallback)


def _is_package(folder: Path) -> bool:
    return _module_file(folder, "__init__") is not None


def _top_package(folder: Path) -> Path:
    while _is_package(folder.parent):
        folder = folder.parent
    return folder


# -- evidence -------------------------------------------------------------------


def _own_roots(project: Project, module: Module, root: Path) -> tuple[dict[Path, int], set[Path]]:
    """Folders this file's imports need on the path, with the line that shows each one.

    The second result comes from imports inside functions, `try` or `if`, which may never
    run or may be expected to fail, so they raise doubt but settle nothing.
    """
    certain: dict[Path, int] = {}
    conditional: set[Path] = set()
    for node in ast.walk(module.tree):
        for name in _absolute_names(node):
            found = _roots_for(project, module, name, root)
            if module.parents.get(node) is module.tree:
                for base in found:
                    certain.setdefault(base, node.end_lineno)
            else:
                conditional |= found
    return certain, conditional


def _roots_used_by_others(project: Project, module: Module, root: Path) -> set[Path]:
    """Folders on the path when the rest of the project imports this file or its package."""
    path, roots = module.source.path, set()
    near = {*path.parts, path.stem}
    for user in project.modules:
        if user is module:
            continue
        for name in {n for node in ast.walk(user.tree) for n in _absolute_names(node)}:
            first = name.split(".")[0]
            if first not in near:
                continue
            found = _roots_for(project, user, name, root)
            roots |= {
                base for base in found
                if _file_for(base, name) == path
                or _is_package(base / first) and path.is_relative_to(base / first)
            }
            # Tests often import from a source folder that is not above them.
            parts = tuple(name.split("."))
            if not found and first not in _LIBRARIES and path.with_suffix("").parts[-len(parts):] == parts:
                roots.add(path.parents[len(parts) - 1])
    return roots


def _roots_for(project: Project, user: Module, name: str, root: Path) -> set[Path]:
    """Folders at or above the importing file from which this name finds a project file."""
    first, _, rest = name.partition(".")
    if first in _LIBRARIES or first.startswith("langchain"):
        return set()
    folder, roots = user.source.path.parent, set()
    for base in (folder, *folder.parents):
        inside = base.is_relative_to(root)
        if not inside and folder.relative_to(base).parts[0] != first:
            continue  # above the scanned folder, only names that lead back into it count
        target = _file_for(base, name)
        if target and (rest or not _wraps_library(project, target, first)):
            roots.add(base)
    return roots


def _file_for(base: Path, name: str) -> Path | None:
    path = base.joinpath(*name.split("."))
    return _module_file(path, "__init__") or _module_file(path.parent, path.name)


def _module_file(folder: Path, name: str) -> Path | None:
    """The file that an import finds. On Windows this includes bot.pyw, and bot.PY because case is ignored."""
    for suffix in PYTHON_SUFFIXES:
        target = folder / f"{name}{suffix}"
        if target.is_file():
            return target
    return None


def _wraps_library(project: Project, path: Path, name: str) -> bool:
    """Whether redis.py itself imports redis, so that the name must mean the library."""
    return path.stem != "__init__" and any(
        imported.split(".")[0] == name
        for m in project.modules if m.source.path == path
        for node in ast.walk(m.tree) for imported in _absolute_names(node)
    )


def _absolute_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom) and not node.level and node.module:
        return [node.module, *(f"{node.module}.{a.name}" for a in node.names if a.name != "*")]
    return []


def _relative_level(module: Module) -> int:
    """How far up the file's own relative imports reach. They only work inside a package."""
    return max((n.level for n in module.tree.body if isinstance(n, ast.ImportFrom)), default=0)


def _is_script(module: Module) -> bool:
    return any(
        isinstance(n, ast.If)
        and any(isinstance(x, ast.Name) and x.id == "__name__" for x in ast.walk(n.test))
        for n in module.tree.body
    )
