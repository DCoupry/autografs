"""Rod round-trip driver: deconstruct -> rebuild on the rod path -> verify.

The finite round-trip driver (``roundtrip.py``) reports any structure
containing a 1-periodic building unit as ``rod`` and stops, because a rod
cannot be placed by the slot-type mappings it enumerates. That leaves the
rod claim resting on library nets and synthetic fixtures. This driver
closes the gap: for every structure whose deconstruction yields at least
one rod, it harvests the rod, chooses lateral SBUs from the same
structure's finite fragments, and attempts ``build_rod`` on each
identified net, gated by exact net verification.

Outcomes, most informative first:

- ``closed``          built on the rod path and passed verify_net
- ``verify_failed``   built, but the realised quotient graph is not the
                      blueprint's - a different net, which is exactly
                      what the gate exists to catch
- ``build_failed``    every net/linker combination was gated (closure,
                      contact or alignment)
- ``no_run``          the identified net carries no axial or helical slot
                      run a rod can occupy
- ``rod_incompatible`` the quotient graph matched nets, but the rod
                      compatibility filter (#214) removed every one:
                      no channel of any matched net can host the
                      harvested rod's screw
- ``no_net``          rods present but no library net matched, so there
                      is no blueprint to build on. This is the dominant
                      bucket and it is a *identification* limit, not a
                      building one
- ``no_rod``          no 1-periodic unit after all (the input list is a
                      prefilter, so this should be rare)
- ``deconstruction_failed`` / ``driver_error``

``--no-rod-filter`` switches the #214 filter off (``deconstruct(...,
filter_rod_nets=False)``): every matched net goes to the builder, and
the pre-filter taxonomy (``no_run`` / ``build_failed`` / ``verify_failed``
instead of ``rod_incompatible``) measures what the filter removes. A
measurement arm, not a way to build.

Every record keeps both the pre-filter nets (``topological_net``,
``Deconstruction.topological_candidates``) and the post-filter ones
(``net``), plus the nets the filter removed (``filter_removed``); the
summary's ``rod_filter_counts`` is computed from those within the one
run, so the rod-incompatible count needs no difference between two runs
made with different code (round-6 review, B6).

Opt-in options (defaults reproduce the earlier driver exactly):

- ``--names FILE``         restrict to the listed structures (names, stems
                           or full paths, one per line)
- ``--no-contact-gate``    ``min_distance=0``: the self-template arm's
                           gates, so the library rod path can be compared
                           with it on the same structures (B7)
- ``--save-dir DIR``       save every closed rebuild to
                           ``DIR/rod-library/<structure name>.json``
- ``--diagonal-helices``   also accept helical runs along lattice
                           diagonals in the rod filter and run detection
                           (``helical_runs(..., diagonals=True)``); such a
                           run is compatible but its build is refused
                           explicitly, recorded as ``build_failed`` with the
                           net in ``diagonal_helical_nets``

The output JSON records ``git describe --always --dirty`` and the full
argument list.

Deterministic, resumable, and parallel in the same way as roundtrip.py.

Usage:
    python scripts/benchmarks/rodtrip.py corpus_dir -o rodtrip.json
    python scripts/benchmarks/rodtrip.py corpus_dir --only rods.txt --n-jobs 12
    python scripts/benchmarks/rodtrip.py rods.txt --no-rod-filter -o prefilter.json
    python scripts/benchmarks/rodtrip.py rods.txt --names single-rod.txt \\
        --no-contact-gate --max-rmsd 0.5 --save-dir runs/rodtrip
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PureWindowsPath

from _corpus import code_version
from _corpus import collect as _collect

import autografs.rod_build
from autografs import Autografs
from autografs.deconstruct import deconstruct
from autografs.exceptions import AutografsError
from autografs.net import HelicalRun, axial_runs, helical_runs
from autografs.rod_build import build_rod_framework
from autografs.rods import rod_fragment

# lateral SBU combinations tried per net before giving up
MAX_LINKERS_PER_NET = 4


def _lateral_candidates(result) -> list:
    """Finite fragments that could sit on the blueprint's lateral slots.

    Ordered by descending connectivity: a polytopic unit is a more
    informative first guess than a ditopic one, and the budget is small.
    """
    fragments = [
        fragment
        for fragment in result.fragments.values()
        if len(fragment.atoms.indices_from_symbol("X")) >= 2
    ]
    return sorted(
        fragments,
        key=lambda f: -len(f.atoms.indices_from_symbol("X")),
    )[:MAX_LINKERS_PER_NET]


def _is_diagonal_helical(run) -> bool:
    """A helical run along a lattice diagonal.

    ``build_rod`` never selects one on its own but builds one passed as
    ``run=``, which is how this driver hands it over.
    """
    return isinstance(run, HelicalRun) and sum(1 for v in run.direction if v) > 1


def rodtrip_one(
    mofgen: Autografs,
    source,
    max_rmsd: float,
    filter_rod_nets: bool = True,
    min_distance: float | None = 1.0,
    save_dir: Path | None = None,
    diagonal_helices: bool = False,
) -> dict:
    """Deconstruct one structure and attempt the verified rod rebuild.

    ``min_distance`` defaults to ``build_rod``'s own 1.0; 0 is the
    self-template arm's (ungated) contact. ``save_dir`` saves a closed
    rebuild. ``diagonal_helices`` also counts diagonal helical runs as
    runs; the caller sets the matching filter default (see ``_init_worker``).
    """
    record: dict = {"outcome": None, "net": None, "error": None}
    t0 = time.perf_counter()
    try:
        result = deconstruct(
            source, topologies=mofgen.topologies, filter_rod_nets=filter_rod_nets
        )
    except (AutografsError, ValueError, KeyError, IndexError) as exc:
        record["outcome"] = "deconstruction_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - t0
        return record

    record["n_rods"] = len(result.rod_units)
    record["n_fragments"] = len(result.fragments)
    record["net"] = result.net_candidates or None
    record["topological_net"] = result.topological_candidates or None
    # what the rod filter removed, within this run (B6): no cross-run diff
    record["filter_removed"] = (
        sorted(set(result.topological_candidates) - set(result.net_candidates)) or None
    )
    record["poe_merged"] = result.poe_merged
    if not result.rod_units:
        record["outcome"] = "no_rod"
        record["seconds"] = time.perf_counter() - t0
        return record
    if not result.net_candidates:
        # two different failures: the quotient graph matched nothing at
        # all, or it matched nets whose every run the harvested rod
        # cannot occupy and the #215 filter emptied the list. Pooling
        # them as "no_net" over-claimed the identification miss.
        record["outcome"] = (
            "rod_incompatible" if result.topological_candidates else "no_net"
        )
        record["seconds"] = time.perf_counter() - t0
        return record

    try:
        rod = rod_fragment(result.structure, result.rod_units[0])
        record["screw_order"] = rod.repeat.screw_order
        record["repeat"] = round(float(rod.repeat.repeat_length), 4)
        record["screw_angle"] = round(float(rod.repeat.screw_angle), 3)
    except (AutografsError, ValueError, IndexError) as exc:
        record["outcome"] = "build_failed"
        record["error"] = f"rod_fragment: {type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - t0
        return record

    laterals = _lateral_candidates(result)
    saw_run = False
    saw_build = False
    for net in result.net_candidates:
        topology = mofgen.topologies[net]
        try:
            runs = list(axial_runs(topology)) + list(
                helical_runs(topology, diagonals=diagonal_helices)
            )
        except (AutografsError, ValueError):
            runs = []
        if not runs:
            continue
        saw_run = True
        # a net whose only runs are diagonal helices: the builder never
        # selects such a run itself, so hand it over explicitly and let the
        # ordinary gates decide the outcome
        diagonal_run = runs[0] if all(_is_diagonal_helical(r) for r in runs) else None
        if diagonal_run is not None:
            record.setdefault("diagonal_helical_nets", []).append(net)
        for linker in laterals or [None]:
            try:
                if diagonal_run is not None:
                    framework = build_rod_framework(
                        topology,
                        rod,
                        linker,
                        run=diagonal_run,
                        max_rmsd=max_rmsd,
                        min_distance=min_distance,
                        verify_net=True,
                    )
                else:
                    framework = mofgen.build_rod(
                        topology,
                        rod,
                        linkers=linker,
                        max_rmsd=max_rmsd,
                        min_distance=min_distance,
                        verify_net=True,
                    )
            except AutografsError as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                continue
            except Exception as exc:  # noqa: BLE001 - a build bug is data
                record["error"] = f"{type(exc).__name__}: {exc}"
                continue
            saw_build = True
            record["outcome"] = "closed"
            record["rebuilt_net"] = net
            record["min_contact"] = framework.min_contact()
            record["formula"] = framework.structure.composition.reduced_formula
            record["experimental_formula"] = (
                result.structure.composition.reduced_formula
            )
            if save_dir is not None:
                target = (
                    Path(save_dir) / "rod-library" / f"{Path(str(source)).name}.json"
                )
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    record["saved"] = str(framework.save(target))
                except Exception as exc:  # noqa: BLE001 - keep the closed record
                    record["save_error"] = f"{type(exc).__name__}: {exc}"
            record["seconds"] = time.perf_counter() - t0
            return record

    if saw_build:
        record["outcome"] = "verify_failed"
    elif saw_run:
        record["outcome"] = "build_failed"
    else:
        record["outcome"] = "no_run"
    record["seconds"] = time.perf_counter() - t0
    return record


_WORKER: dict = {}


def _init_worker(
    topofile: str | None,
    max_rmsd: float,
    filter_rod_nets: bool = True,
    min_distance: float | None = 1.0,
    save_dir: str | None = None,
    diagonal_helices: bool = False,
) -> None:
    _WORKER["mofgen"] = Autografs(topofile=topofile)
    _WORKER["max_rmsd"] = max_rmsd
    _WORKER["filter_rod_nets"] = filter_rod_nets
    _WORKER["min_distance"] = min_distance
    _WORKER["save_dir"] = Path(save_dir) if save_dir else None
    _WORKER["diagonal_helices"] = diagonal_helices
    # deconstruct's rod filter calls rod_fits_topology without the
    # keyword, so the switch is its module default, set per process
    autografs.rod_build.DIAGONAL_HELICAL_COMPATIBILITY = diagonal_helices


def _run_worker(path: str) -> tuple[str, dict]:
    name = Path(path).name
    try:
        record = rodtrip_one(
            _WORKER["mofgen"],
            path,
            _WORKER["max_rmsd"],
            filter_rod_nets=_WORKER["filter_rod_nets"],
            min_distance=_WORKER["min_distance"],
            save_dir=_WORKER["save_dir"],
            diagonal_helices=_WORKER["diagonal_helices"],
        )
    except Exception as exc:  # noqa: BLE001 - never lose a sweep to one CIF
        record = {"outcome": "driver_error", "error": f"{type(exc).__name__}: {exc}"}
    return name, record


def _load_checkpoint(path: Path) -> dict:
    records: dict = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        records[entry["name"]] = entry["record"]
    return records


def _git_describe() -> str | None:
    """``git describe --always --dirty`` of the repository, for the header."""
    repo = Path(__file__).resolve().parents[2]
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _read_names(path: str | Path) -> set[str]:
    """Structure names from a ``--names`` file.

    Lines may be bare names, stems or full paths (Windows or POSIX); each
    contributes its file name. Blank lines and ``#`` comments are skipped.
    """
    names = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            names.add(PureWindowsPath(entry).name)
    return names


def _select_names(corpus: list[Path], names: set[str]) -> list[Path]:
    """The corpus entries whose file name or stem is listed."""
    return [p for p in corpus if p.name in names or p.stem in names]


def _filter_counts(records: dict) -> dict:
    """The rod filter's effect measured within one run (round-6 B6).

    Read from each record's own pre-filter (``topological_net``) and
    post-filter (``net``) lists, so resumed records from before
    ``filter_removed`` existed count the same way.
    """
    with_rods = [r for r in records.values() if r.get("n_rods")]
    pre = [r for r in with_rods if r.get("topological_net")]
    removed = [
        set(r.get("topological_net") or []) - set(r.get("net") or []) for r in pre
    ]
    return {
        "n_with_rods": len(with_rods),
        "n_prefilter_assigned": len(pre),
        "n_postfilter_assigned": sum(1 for r in with_rods if r.get("net")),
        "n_rod_incompatible": sum(1 for r in pre if not r.get("net")),
        "n_partially_filtered": sum(
            1 for r, gone in zip(pre, removed, strict=True) if gone and r.get("net")
        ),
        "n_nets_removed": sum(len(gone) for gone in removed),
    }


def run(
    corpus: list[Path],
    max_rmsd: float = 0.35,
    topofile: str | None = None,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    filter_rod_nets: bool = True,
    min_distance: float | None = 1.0,
    save_dir: Path | None = None,
    diagonal_helices: bool = False,
    header: dict | None = None,
) -> dict:
    records = _load_checkpoint(checkpoint) if checkpoint is not None else {}
    if records:
        print(f"  resuming: {len(records)} done")
    pending = [p for p in sorted(corpus) if p.name not in records]
    handle = checkpoint.open("a", encoding="utf-8") if checkpoint else None
    worker_args = (
        topofile,
        max_rmsd,
        filter_rod_nets,
        min_distance,
        str(save_dir) if save_dir is not None else None,
        diagonal_helices,
    )
    try:
        if n_jobs > 1 and pending:
            executor = ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_worker,
                initargs=worker_args,
            )
            with executor:
                stream = executor.map(
                    _run_worker, [str(p) for p in pending], chunksize=1
                )
                for index, (name, record) in enumerate(stream, 1):
                    records[name] = record
                    _report(index, len(pending), name, record, handle)
        elif pending:
            _init_worker(*worker_args)
            for index, path in enumerate(pending, 1):
                name, record = _run_worker(str(path))
                records[name] = record
                _report(index, len(pending), name, record, handle)
    finally:
        if handle is not None:
            handle.close()
    outcomes = Counter(r["outcome"] for r in records.values())
    return {
        "benchmark": "rodtrip",
        "code": code_version(),
        "max_rmsd": max_rmsd,
        "rod_filter": filter_rod_nets,
        "min_distance": min_distance,
        "diagonal_helices": diagonal_helices,
        "save_dir": str(save_dir) if save_dir is not None else None,
        "header": header,
        "n_structures": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "rod_filter_counts": _filter_counts(records),
        "structures": dict(sorted(records.items())),
    }


def _report(index: int, total: int, name: str, record: dict, handle) -> None:
    print(f"  [{index}/{total}] {name:<44} {record['outcome']}", flush=True)
    if handle is not None:
        handle.write(json.dumps({"name": name, "record": record}) + "\n")
        handle.flush()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", help="directory, glob, or single CIF")
    parser.add_argument("-o", "--output", default="rodtrip.json")
    parser.add_argument(
        "--only",
        default=None,
        help="text file of filenames to restrict to (one per line); "
        "use a prior rod scan so the sweep does not re-deconstruct "
        "structures already known to be rod-free",
    )
    parser.add_argument("--max-rmsd", type=float, default=0.35)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--topofile", default=None)
    parser.add_argument(
        "--no-rod-filter",
        action="store_true",
        help="identify without the #214 rod-compatibility filter: the "
        "pre-filter measurement arm (every matched net goes to the builder)",
    )
    parser.add_argument(
        "--names",
        default=None,
        help="file of structure names to restrict to (names, stems or full "
        "paths, one per line)",
    )
    parser.add_argument(
        "--no-contact-gate",
        action="store_true",
        help="build with min_distance=0, the self-template arm's contact gate "
        "(off), instead of build_rod's default 1.0",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="save closed rebuilds to DIR/rod-library/<structure name>.json",
    )
    parser.add_argument(
        "--diagonal-helices",
        action="store_true",
        help="accept helical runs along lattice diagonals in the rod filter "
        "and run detection (compatibility only: their builds are refused)",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    header = {
        "git_describe": _git_describe(),
        "argv": sys.argv,
        "arguments": vars(args),
    }
    print(f"rodtrip {header['git_describe']} {vars(args)}", flush=True)

    corpus = _collect(args.corpus)
    if args.only:
        wanted = {
            line.strip()
            for line in Path(args.only).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        corpus = [p for p in corpus if p.name in wanted]
    if args.names:
        corpus = _select_names(corpus, _read_names(args.names))
    if args.limit is not None:
        corpus = corpus[: args.limit]
    if not corpus:
        raise SystemExit(f"no structures matched {args.corpus!r}")
    n_jobs = os.cpu_count() or 1 if args.n_jobs == -1 else args.n_jobs
    payload = run(
        corpus,
        max_rmsd=args.max_rmsd,
        topofile=args.topofile,
        n_jobs=n_jobs,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        filter_rod_nets=not args.no_rod_filter,
        min_distance=0.0 if args.no_contact_gate else 1.0,
        save_dir=Path(args.save_dir) if args.save_dir else None,
        diagonal_helices=args.diagonal_helices,
        header=header,
    )
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{payload['n_structures']} structures -> {args.output}")
    for outcome, count in payload["outcomes"].items():
        print(f"  {outcome:<24} {count}")


if __name__ == "__main__":
    main()
