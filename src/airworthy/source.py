"""Finding and reading source files. Files are parsed, never imported or run."""

from __future__ import annotations

import ast
import io
import os
import re
import tokenize
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

PYTHON_SUFFIXES = (".py", ".pyw")  # .pyw is for Windows apps without a console
SKIPPED_DIRS = {
    "venv", "node_modules", "__pycache__", "site-packages",
    "build", "dist", "__pypackages__",
}
MAX_BYTES = 2_000_000
TEST_DIRS = {"test", "tests"}
# Names used for tests, but also by apps: app/evaluation/grader.py, test_drive_booking.py.
_MAYBE_TEST_DIRS = {"eval", "evals", "evaluation", "evaluations"}
_MAYBE_TEST_FILE = re.compile(r"^(test_.*|.*_test|tests|evals?_.*|.*_evals?|evals?)\.pyw?$")
EVAL_LIBRARIES = {
    "deepeval", "ragas", "openevals", "agentevals", "autoevals", "inspect_ai", "trulens", "trulens_eval", "promptfoo",
}
# Evaluation tools inside packages that apps also use for other things.
_EVAL_TOOLS = re.compile(r"(langsmith\.(a?evaluate\w*|evaluation|testing|test|unit|expect)|langchain\.evaluation)(\.|$)")
# What a folder that holds a whole project usually has.
_PROJECT_MARKS = ("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", ".git", "tests", "test", "evals")


def is_python_name(name: str) -> bool:
    """Whether a file name is that of Python code, in capitals or not."""
    return name.lower().endswith(PYTHON_SUFFIXES)


def module_name(rel: str) -> str:
    """The dotted name of a Python file: `shop.app` for shop/app.py and shop/app.pyw."""
    return rel.rpartition(".")[0].replace("/", ".")


@dataclass
class SourceFile:
    path: Path
    rel: str
    raw: bytes = b""
    text: str = ""
    encoding: str = "utf-8"
    tree: ast.Module | None = None
    error: str | None = None
    alone: bool = False  # the user named this file, so it is checked whatever it is called
    is_folder: bool = False  # stands for a folder that could not be opened

    @cached_property
    def lines(self) -> list[str]:
        return re.split(r"\r\n|\r|\n", self.text)

    @property
    def is_test(self) -> bool:
        return self._surely_test or self.named_like_test and self._tests_something

    @property
    def named_like_test(self) -> bool:
        *folders, name = self.rel.lower().split("/")
        return self._surely_test or not self.alone and (
            not _MAYBE_TEST_DIRS.isdisjoint(folders) or bool(_MAYBE_TEST_FILE.match(name))
        )

    @property
    def _surely_test(self) -> bool:
        *folders, name = self.rel.lower().split("/")
        return not self.alone and (not TEST_DIRS.isdisjoint(folders) or name == "conftest.py")

    @cached_property
    def _tests_something(self) -> bool:
        return self.tree is not None and any(
            isinstance(node, ast.Assert)
            or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
            or any(n.split(".")[0] in ("pytest", "unittest") or is_eval_tool(n) for n in _imported(node))
            for node in ast.walk(self.tree)
        )


def _imported(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and not node.level:
        return [f"{node.module}.{alias.name}" for alias in node.names]
    return []


def is_eval_tool(dotted: str) -> bool:
    """Whether an imported name belongs to a library that checks the quality of answers."""
    return dotted.split(".")[0] in EVAL_LIBRARIES or bool(_EVAL_TOOLS.match(dotted))


@dataclass
class Listing:
    """What a folder holds, and what in it was passed over."""

    files: list[Path] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # folders such as .venv and build
    links: list[str] = field(default_factory=list)
    unopened: list[SourceFile] = field(default_factory=list)


def find_python_files(root: Path) -> Listing:
    """List the Python files under root. Links are not followed, so nothing outside root is read.

    What a link inside root points to is found in its own place. Windows junctions are recognised
    by where they lead, because os.walk and is_symlink treat them as ordinary folders.
    """
    found = Listing()

    def relative(path: str) -> str:
        return Path(path).relative_to(root).as_posix()

    def unopened(error: OSError) -> None:
        reason = f"folder could not be opened ({type(error).__name__})"
        path = Path(error.filename or root)
        found.unopened.append(SourceFile(path, relative(str(path)), error=reason, is_folder=True))

    for folder, subfolders, names in os.walk(root, onerror=unopened):
        real_folder = os.path.realpath(folder)
        keep = []
        for sub in sorted(subfolders):
            path = os.path.join(folder, sub)
            if sub == "__pycache__":
                continue
            if sub in SKIPPED_DIRS or sub.startswith(".") or os.path.exists(os.path.join(path, "pyvenv.cfg")):
                found.skipped.append(relative(path))
            elif os.path.islink(path) or not _same_path(os.path.realpath(path), os.path.join(real_folder, sub)):
                found.links.append(relative(path))
            else:
                keep.append(sub)
        subfolders[:] = keep
        for name in sorted(names):
            path = os.path.join(folder, name)
            if is_python_name(name):
                if os.path.islink(path):
                    found.links.append(relative(path))
                else:
                    found.files.append(Path(path))
    return found


def _same_path(one: str, other: str) -> bool:
    return os.path.normcase(one) == os.path.normcase(other)


def is_part_of_a_project(root: Path) -> bool:
    """Whether a folder looks like one part of a project, whose tests may be beside it."""
    def marked(folder: Path) -> bool:
        return any(os.path.exists(folder / mark) for mark in _PROJECT_MARKS)

    if marked(root):
        return False
    outer = root.parent
    while outer != outer.parent and (outer.name == "src" or os.path.exists(outer / "__init__.py")):
        outer = outer.parent
    return marked(outer)


def load(path: Path, root: Path, alone: bool = False) -> SourceFile:
    source = SourceFile(path=path, rel=path.relative_to(root).as_posix(), alone=alone)
    try:
        source.raw = path.read_bytes()
        if len(source.raw) > MAX_BYTES:
            source.error = "file is larger than 2 MB"
            return source
        # Reports "utf-8-sig" for files with a byte order mark, so re-encoding restores it.
        source.encoding = tokenize.detect_encoding(io.BytesIO(source.raw).readline)[0]
        source.text = source.raw.decode(source.encoding)
        source.tree = parse(source.text)
    except SyntaxError as exc:
        source.error = f"not valid Python for this version (line {exc.lineno or '?'})"
    except (RecursionError, MemoryError):
        source.error = "could not be read (its code is too long or too deeply nested to check)"
    except LookupError:  # such as `# coding: base64`
        source.error = "could not be read (it names an encoding that is not for text)"
    except (OSError, ValueError) as exc:
        source.error = f"could not be read ({type(exc).__name__})"
    return source


def parse(text: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # invalid escapes in scanned code are not our output
        return ast.parse(text)


def check_compiles(text: str) -> None:
    """Raise if Python would refuse the text. The code is compiled but never run.

    Parsing alone misses errors such as a __future__ import that is not first.
    dont_inherit stops this module's own __future__ import from applying to the text.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compile(text, "<changed file>", "exec", dont_inherit=True)
