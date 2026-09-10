"""Corpus resolution shared by every benchmark driver.

This exists because the same ``_collect`` was copied into three drivers
and then had to be fixed three times. Manifest support was added to
``roundtrip.py``, then to ``embedding.py``, and ``rodtrip.py`` silently
processed one structure and reported a single deconstruction failure --
which reads like a corpus problem rather than a driver one. One
implementation, imported everywhere.

A corpus spec may be:

- a directory                -> its ``*.cif`` files, sorted
- a glob                     -> matching files, sorted
- a ``.txt`` manifest        -> one CIF path per line
- a single CIF               -> itself

The manifest form is not a convenience. CoRE MOF 2025 ships several
solvent-removal variants of most materials, so the analysable unit has
to be chosen upstream and handed to the driver as an explicit list;
globbing a directory would count most materials twice.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def collect(spec: str) -> list[Path]:
    """Resolve a corpus spec to a sorted list of structure paths."""
    path = Path(spec)
    if path.is_dir():
        return sorted(path.glob("*.cif"))
    if path.suffix.lower() == ".txt" and path.exists():
        return sorted(
            Path(line.strip())
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if any(char in spec for char in "*?["):
        return sorted(Path(spec).parent.glob(path.name))
    return [path]


def read_names(path: str | Path) -> set[str]:
    """Structure names listed one per line (blank and ``#`` lines skipped)."""
    return {
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def restrict(corpus: list[Path], names_file: str | Path) -> list[Path]:
    """Keep only the structures a ``--names`` file lists.

    A name matches a path's file name (the census record key, e.g.
    ``ABC_ASR_pacman.cif``) or its stem, so a list copied from a
    results file and one written by hand both work. Order is the
    corpus's own (sorted), not the file's.
    """
    names = read_names(names_file)
    return [path for path in corpus if path.name in names or path.stem in names]


def code_version() -> str | None:
    """The commit the driver is running under, for the output header.

    The paper's availability section had to bracket every experiment by
    its output file's timestamp because no driver recorded what code it
    ran; a run on a dirty tree is marked so the pin is honest about it.
    """
    repo = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "describe", "--tags", "--always"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty else "")
