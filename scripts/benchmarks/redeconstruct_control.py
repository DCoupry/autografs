"""Re-deconstruction control on saved closures (round-7 item I12).

A closure is scored from the builder's side: the rebuild passed
``verify_net`` against its blueprint and reproduced the reduced
formula. Both checks read provenance the builder itself recorded
(per-atom slot ids, the fragments it placed). This control asks whether
the *structure* carries the claim on its own. Every saved framework is
written as a P1 CIF - coordinates and nothing else, no bond graph - and
read back through the census's own perception (``Autografs.deconstruct``:
bonds from geometry, guest removal, clustering, identification). Then

- the re-identified net is compared with the blueprint net (library
  arms) and with the original structure's candidates (every arm);
- the re-perceived unit multiset, re-expressed in the original
  deconstruction's fragment vocabulary by the harvest identity test
  (``fingerprint.from_deconstruction(..., library=original.fragments)``),
  is compared with the original's and with the build's own provenance
  (``fingerprint.from_framework``).

**Convention.** The census deconstructs with the standard units and
retries with parallel bridges fused only on ``no_mapping``. Which of the
two built a saved framework is read off its provenance: when the
standard original units do not reproduce the build's block multiset
and the fused ones do, both the original and the re-perception use the
fused convention (recorded as ``convention``).

Outcomes: ``consistent`` | ``differs`` (``reasons``, the first one
also as ``reason``) | ``deconstruction_failed`` | ``driver_error``.
Reasons, in priority order:

- ``guests_released``      the perceived structure has a 0-periodic
                           component: an atom group the build placed is
                           not bonded to the framework by geometry
- ``rod_status_changed``   a rod appears or disappears
- ``fold_changed``         a different number of periodic components
- ``unidentified``         no net, where the reference had one
- ``net_differs``          identified, but not as the reference net
- ``units_unmatched``      a re-perceived block matches no original
                           fragment (cut elsewhere, or distorted past the
                           identity tolerance)
- ``unit_multiset_differs`` every block matches, in other proportions

Usage:
    python scripts/benchmarks/redeconstruct_control.py manifest.txt \\
        --built-dir saved --arm fixed --n-jobs 30 \\
        --checkpoint redecon-fixed.jsonl -o redecon-fixed.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _corpus import code_version  # noqa: E402
from embedding import (  # noqa: E402
    bond_residuals,
    execute,
    quotient_fold,
    read_names,
    saved_frameworks,
    select_names,
    source_index,
    structure_key,
)

from autografs import Autografs  # noqa: E402
from autografs.exceptions import AutografsError  # noqa: E402
from autografs.fingerprint import from_deconstruction, from_framework  # noqa: E402
from autografs.framework import Framework  # noqa: E402
from autografs.net import framework_quotient_edges  # noqa: E402

# the census's own catch list for a deconstruction that fails as data
DECONSTRUCTION_ERRORS = (AutografsError, ValueError, KeyError, IndexError)

REASONS = (
    "guests_released",
    "rod_status_changed",
    "fold_changed",
    "unidentified",
    "net_differs",
    "units_unmatched",
    "unit_multiset_differs",
)

FLAGS = (
    "blueprint_net_match",
    "original_net_match",
    "net_exact",
    "fold_match",
    "rod_match",
    "formula_match",
    "blocks_built_eq_original",
    "blocks_re_eq_original",
    "blocks_re_eq_built",
)


def _describe(result) -> dict:
    """What one deconstruction perceived, for the record."""
    return {
        "net_candidates": list(result.net_candidates),
        "topological_candidates": list(result.topological_candidates),
        "tier": result.subframework_nets[0].tier if result.subframework_nets else None,
        "fold": result.n_periodic_components,
        "n_units": len(result.units),
        "unit_kinds": dict(sorted(Counter(unit.kind for unit in result.units).items())),
        "n_rods": len(result.rod_units),
        "guests": list(result.guest_formulas),
        "poe_merged": result.poe_merged,
        "fused_bridges": result.fused_bridges,
        "n_quotient_edges": int(sum(result.quotient_edges.values())),
        "formula": result.structure.composition.reduced_formula,
    }


def _blocks(fingerprint) -> list[list]:
    return [[name, count] for name, count in fingerprint.blocks]


def _original(mofgen: Autografs, source: Path, built_blocks) -> tuple:
    """(original deconstruction, convention) - see the module docstring."""
    original = mofgen.deconstruct(source)
    if (
        built_blocks is None
        or original.rod_units
        or from_deconstruction(original).blocks == built_blocks
    ):
        return original, "standard"
    try:
        fused = mofgen.deconstruct(source, fuse_parallel_bridges=True)
    except DECONSTRUCTION_ERRORS:
        return original, "standard"
    if (
        fused.fused_bridges
        and not fused.rod_units
        and from_deconstruction(fused).blocks == built_blocks
    ):
        return fused, "fused"
    return original, "standard"


def redeconstruct_one(
    mofgen: Autografs,
    name: str,
    saved: Path,
    source: Path | None,
    cif_dir: Path | None = None,
) -> dict:
    """Write one saved framework as P1 CIF, re-perceive, compare."""
    record: dict = {"outcome": None, "reason": None, "reasons": [], "error": None}
    t0 = time.perf_counter()
    framework = Framework.load(saved)
    blueprint = framework.name
    in_library = blueprint in mofgen.topologies
    record["blueprint"] = blueprint
    record["blueprint_in_library"] = in_library
    record["is_rod"] = framework.is_rod
    record["n_atoms"] = framework.graph.number_of_nodes()
    record["empty_slots"] = sorted(framework.graph.graph.get("empty_slots", ()))
    # the closure residual beside the re-perception: a stretched
    # inter-unit bond is the expected way a closure stops reading back
    # (measured on the smoke self-template builds: worst bonds of 1.0 and
    # 1.6 A re-perceived as molecular crystals, 2.2 A released a linker)
    record["bond_residual"] = bond_residuals(framework)
    built_blocks = None if framework.is_rod else from_framework(framework).blocks
    if built_blocks is not None:
        record["blocks_built"] = [[n, c] for n, c in built_blocks]
    fold_built = quotient_fold(framework_quotient_edges(framework))
    record["fold_built"] = fold_built

    original = None
    convention = "standard"
    if source is None:
        record["original_error"] = "no_source"
    else:
        try:
            original, convention = _original(mofgen, source, built_blocks)
        except DECONSTRUCTION_ERRORS as exc:
            record["original_error"] = f"{type(exc).__name__}: {exc}"
    record["convention"] = convention
    if original is not None:
        record["original"] = _describe(original)

    with tempfile.TemporaryDirectory() as scratch:
        directory = cif_dir if cif_dir is not None else Path(scratch)
        directory.mkdir(parents=True, exist_ok=True)
        cif = directory / f"{structure_key(name)}.cif"
        framework.write_cif(cif)  # P1: symprec=None
        try:
            again = mofgen.deconstruct(cif, fuse_parallel_bridges=convention == "fused")
        except DECONSTRUCTION_ERRORS as exc:
            record["outcome"] = "deconstruction_failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["seconds"] = time.perf_counter() - t0
            return record
    if cif_dir is not None:
        record["cif"] = str(cif)
    record["redeconstructed"] = _describe(again)

    nets = set(again.net_candidates)
    reference_nets = set(original.net_candidates) if original is not None else set()
    record["blueprint_net_match"] = (blueprint in nets) if in_library else None
    record["original_net_match"] = (
        bool(nets & reference_nets) if reference_nets else None
    )
    record["net_exact"] = (nets == reference_nets) if reference_nets else None
    record["fold_match"] = again.n_periodic_components == fold_built
    record["rod_match"] = bool(again.rod_units) == framework.is_rod
    record["formula_match"] = (
        again.structure.composition.reduced_formula
        == framework.structure.composition.reduced_formula
    )

    comparable = (
        built_blocks is not None
        and not again.rod_units
        and original is not None
        and not original.rod_units
    )
    if comparable:
        own = from_deconstruction(original)
        perceived = from_deconstruction(again, library=original.fragments)
        record["blocks_original"] = _blocks(own)
        record["blocks_redeconstructed"] = _blocks(perceived)
        record["units_unmatched"] = sorted(
            name for name, _ in perceived.blocks if name.startswith("unmatched:")
        )
        record["blocks_built_eq_original"] = built_blocks == own.blocks
        record["blocks_re_eq_original"] = perceived.blocks == own.blocks
        record["blocks_re_eq_built"] = perceived.blocks == built_blocks
    else:
        for flag in (
            "blocks_built_eq_original",
            "blocks_re_eq_original",
            "blocks_re_eq_built",
        ):
            record[flag] = None

    reasons: list[str] = []
    if again.guest_formulas:
        reasons.append("guests_released")
    if not record["rod_match"]:
        reasons.append("rod_status_changed")
    if not record["fold_match"]:
        reasons.append("fold_changed")
    reference_named = in_library or bool(reference_nets)
    if reference_named and not nets:
        reasons.append("unidentified")
    elif reference_named:
        primary = (
            record["blueprint_net_match"]
            if in_library
            else record["original_net_match"]
        )
        if primary is False:
            reasons.append("net_differs")
    if record.get("units_unmatched"):
        reasons.append("units_unmatched")
    elif record["blocks_re_eq_original"] is False:
        reasons.append("unit_multiset_differs")
    record["reasons"] = reasons
    record["reason"] = reasons[0] if reasons else None
    record["outcome"] = "differs" if reasons else "consistent"
    record["seconds"] = time.perf_counter() - t0
    return record


_WORKER: dict = {}


def _init_worker(
    topofile: str | None, options: dict, mofgen: Autografs | None = None
) -> None:
    _WORKER["mofgen"] = mofgen if mofgen is not None else Autografs(topofile=topofile)
    _WORKER.update(options)


def _worker(task: tuple[str, str, str | None]) -> tuple[str, dict]:
    name, saved, source = task
    try:
        record = redeconstruct_one(
            _WORKER["mofgen"],
            name,
            Path(saved),
            Path(source) if source else None,
            Path(_WORKER["cif_dir"]) if _WORKER.get("cif_dir") else None,
        )
    except Exception as exc:  # noqa: BLE001 - one bad file must not kill a sweep
        record = {"outcome": "driver_error", "error": f"{type(exc).__name__}: {exc}"}
    return name, record


def summarize(records: dict) -> dict:
    """Outcome and reason counts, every match flag, tier transitions."""
    rows = list(records.values())
    flags = {}
    for flag in FLAGS:
        counts = Counter(str(row.get(flag)) for row in rows if "reasons" in row)
        flags[flag] = dict(sorted(counts.items()))
    transitions = Counter(
        f"{row['original']['tier']}->{row['redeconstructed']['tier']}"
        for row in rows
        if row.get("original") and row.get("redeconstructed")
    )
    return {
        "outcomes": dict(sorted(Counter(row.get("outcome") for row in rows).items())),
        "first_reason": dict(
            sorted(Counter(row["reason"] for row in rows if row.get("reason")).items())
        ),
        "any_reason": {
            reason: sum(reason in row.get("reasons", ()) for row in rows)
            for reason in REASONS
        },
        "flags": flags,
        "tier_transitions": dict(sorted(transitions.items())),
        "conventions": dict(
            sorted(Counter(row.get("convention") for row in rows).items())
        ),
    }


def run(
    built_dir: str | Path,
    arm: str,
    corpus: str | None,
    *,
    topofile: str | None = None,
    mofgen: Autografs | None = None,
    names: set[str] | None = None,
    limit: int | None = None,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    cif_dir: Path | None = None,
    header: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Re-deconstruct every saved framework of one arm; the payload."""
    saved = saved_frameworks(built_dir, arm)
    chosen = select_names(list(saved), names, limit)
    sources = source_index(corpus)
    tasks = [
        (
            name,
            str(saved[name]),
            str(sources[structure_key(name)])
            if structure_key(name) in sources
            else None,
        )
        for name in chosen
    ]
    records = execute(
        tasks,
        _worker,
        _init_worker,
        (topofile, {"cif_dir": str(cif_dir) if cif_dir else None}),
        n_jobs=n_jobs,
        checkpoint=checkpoint,
        header=header,
        mofgen=mofgen,
        verbose=verbose,
    )
    records = {name: records[name] for name in chosen if name in records}
    return {
        "benchmark": "redeconstruct_control",
        "code": code_version(),
        "built_dir": str(built_dir),
        "arm": arm,
        "n_structures": len(records),
        "summary": summarize(records),
        "structures": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "corpus", help="directory, glob, manifest or CIF: where the originals are"
    )
    parser.add_argument("--built-dir", required=True, help="save directory root")
    parser.add_argument("--arm", required=True, help="arm subdirectory (fixed, ...)")
    parser.add_argument("-o", "--output", default="redeconstruct_control.json")
    parser.add_argument(
        "--cif-dir",
        default=None,
        help="keep the written P1 CIFs here (default: a temporary directory)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--names", default=None, help="file of structure names")
    parser.add_argument("--n-jobs", type=int, default=1, help="-1 uses all cores")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="JSONL file of finished structures; resumes from it if present",
    )
    parser.add_argument("--topofile", default=None, help="topology library override")
    args = parser.parse_args()
    n_jobs = (os.cpu_count() or 1) if args.n_jobs == -1 else args.n_jobs
    header = {"code": code_version(), "arguments": vars(args)}
    payload = run(
        args.built_dir,
        args.arm,
        args.corpus,
        topofile=args.topofile,
        names=read_names(args.names),
        limit=args.limit,
        n_jobs=n_jobs,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        cif_dir=Path(args.cif_dir) if args.cif_dir else None,
        header=header,
    )
    payload["arguments"] = vars(args)
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    summary = payload["summary"]
    print(f"\n{payload['n_structures']} saved frameworks ({args.arm}) -> {args.output}")
    for key in ("outcomes", "first_reason", "conventions", "tier_transitions"):
        print(f"  {key}: {summary[key]}")
    for flag, counts in summary["flags"].items():
        print(f"  {flag:<26} {counts}")


if __name__ == "__main__":
    main()
