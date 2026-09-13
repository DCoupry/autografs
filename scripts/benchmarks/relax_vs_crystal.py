"""Rebuilt versus experimental crystal: fixed slots, relaxed embedding, control.

Round-6 review, blocking issue 2: does embedding relaxation (#174) move a
rebuild TOWARDS the experimental crystal, before and after a force field?
Each eligible structure is rebuilt on its census net and mapping three
ways, and every arm is compared with the experimental structure both as
built and after a UFF4MOF minimization:

* ``fixed``    - fixed slots (``relax_embedding`` off), the census build;
* ``relaxed``  - ``relax_embedding=True`` (the guard keeps what it keeps;
                 ``equal_budget_control=True`` only adds the control's
                 score to the marker, the build is unchanged);
* ``control``  - ``equal_budget_control="keep"``: the fixed-slot solve
                 restarted from its own endpoint with the closure-only
                 candidate's re-seeded simplex and iteration budget, no
                 displacements. What the restart alone buys.

Population: the eligible structures of the relaxation table - ``closed``
in both census arms (``e1-2025-fixed.json`` / ``e1-2025-relaxed.json``)
with an effective ``n_slot_free >= 2`` in the relaxed arm's marker (82 at
the time of writing; ``--write-eligible`` lists them). The mapping is
re-derived exactly as ``roundtrip.roundtrip_one`` found it: the first
mapping on the census ``rebuilt_net`` whose fixed-slot build verifies and
reproduces the experimental reduced formula. ``census_match`` records
whether that rebuild reproduces the census record's empty slots and worst
bond, so a drifted mapping is visible rather than silent.

Per arm and stage (``asbuilt`` / ``uff``):

* ``rms`` / ``rms_absolute`` - heavy-atom (H removed) RMS displacement to
  the experimental structure after superposition, pymatgen
  ``StructureMatcher.get_rms_dist`` with the fixed tolerances in
  ``MATCHER`` (``scale=True``: shape only, the volume is reported
  separately; ``scale=False``: absolute). pymatgen's value is
  dimensionless, normalized by (V/n)^(1/3) of the matched lattice;
  ``*_angstrom`` multiplies it by the experimental heavy-atom (V/n)^(1/3).
  An interpenetrated crystal (fold > 1) is matched with
  ``allow_subset=True`` (one net against the catenated crystal) and
  flagged ``rms_mode = "subset"``. None when no match is found.
* ``volume_ratio`` - built per-atom volume over experimental per-atom
  volume times the fold, as in ``roundtrip._geometry``.
* ``energy_per_atom`` - UFF4MOF potential energy per atom, kcal/mol: a
  single point (``run 0``) through the native data file for ``asbuilt``,
  the minimized energy for ``uff``.
* ``min_contact`` and ``bond_residual``.

The force field is ``autografs.relax.relax_framework_native`` (our own
data file, soft push-off below 1.3 A, collapse rejection). It chooses its
pair cutoff under half the shortest box length, so lammps-interface's
internal supercell - and its corruption on strained cells - never arises;
the chosen ``pair_style`` is recorded per build.

The experimental reference is the deconstruction's structure (guests
removed), the same reference the census volume ratio uses.

Frameworks are saved to ``<save-dir>/<arm>/<name>.json`` and
``<save-dir>/<arm>-uff/<name>.json`` (``Framework.save``).

Usage:
    python scripts/benchmarks/relax_vs_crystal.py \
        research/paper/data/corpus-2025-files.txt \
        -o research/paper/data/r7-relax-vs-crystal.json \
        --checkpoint research/paper/data/r7-relax-vs-crystal.jsonl \
        --save-dir C:/Users/damie/autografs-runs/round7/relax-vs-crystal \
        --n-jobs 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _corpus import code_version  # noqa: E402
from _corpus import collect as _collect  # noqa: E402
from embedding import bond_residuals  # noqa: E402
from roundtrip import (  # noqa: E402
    _load_checkpoint,
    candidate_mappings,
    slot_type_label,
)

from autografs import Autografs  # noqa: E402
from autografs.exceptions import AutografsError  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "research" / "paper" / "data"
DEFAULT_SAVE_DIR = Path("C:/Users/damie/autografs-runs/round7/relax-vs-crystal")

#: Fixed StructureMatcher tiers, tried in order and stated in the output
#: header; the tier that matched is recorded per comparison. Both looser
#: than pymatgen's defaults (0.2 / 0.3 / 5): an idealized rebuild is not a
#: refinement of the same crystal. The loose tier exists because the
#: strict one refused the smoke structures outright - measured on
#: ja203898s_si_002 (hwx): the rebuild is a P1 double cell (144 heavy
#: atoms, 20.9 x 21.6 x 7.5 A) of a P2_1/c crystal (72), and only
#: ltol 0.5 / stol 1.0 / angle 30 without primitive reduction matched, at
#: a normalized RMS of 0.86 - near that tier's stol ceiling of 1.0, so a
#: loose-tier value close to 1 means "barely superimposable".
MATCHER_TIERS = (
    (
        "strict",
        {
            "ltol": 0.3,
            "stol": 0.5,
            "angle_tol": 10.0,
            "primitive_cell": True,
            "attempt_supercell": True,
        },
    ),
    (
        "loose",
        {
            "ltol": 0.5,
            "stol": 1.0,
            "angle_tol": 30.0,
            "primitive_cell": False,
            "attempt_supercell": True,
        },
    ),
)
MATCHER = dict(MATCHER_TIERS)
FORCE_FIELD = "UFF4MOF"
ARMS = ("fixed", "relaxed", "control")
STAGES = ("asbuilt", "uff")

_WORKER: dict = {}


def eligible_names(relaxed: dict, fixed: dict, min_free: int = 2) -> list[str]:
    """The relaxation table's population, from the two census arms."""
    names = []
    for name, record in relaxed.items():
        marker = record.get("relaxation") or {}
        if (
            record.get("outcome") == "closed"
            and (marker.get("n_slot_free") or 0) >= min_free
            and fixed.get(name, {}).get("outcome") == "closed"
        ):
            names.append(name)
    return sorted(names)


def _heavy(structure):
    heavy = structure.copy()
    heavy.remove_sites(
        [i for i, site in enumerate(heavy) if site.specie.symbol in ("H", "D")]
    )
    return heavy


def heavy_atom_rms(built, experimental, fold: int = 1) -> dict:
    """Heavy-atom RMS of a rebuild against the experimental structure."""
    from pymatgen.analysis.structure_matcher import StructureMatcher

    built_heavy = _heavy(built)
    experimental_heavy = _heavy(experimental)
    subset = fold > 1
    length = (experimental_heavy.volume / len(experimental_heavy)) ** (1 / 3)
    out: dict = {"rms_mode": "subset" if subset else "full"}
    for key, scale in (("rms", True), ("rms_absolute", False)):
        match, tier = None, None
        for tier_name, settings in MATCHER_TIERS:
            matcher = StructureMatcher(scale=scale, allow_subset=subset, **settings)
            try:
                # the larger structure goes first when matching a subset
                match = matcher.get_rms_dist(experimental_heavy, built_heavy)
            except Exception as exc:  # noqa: BLE001 - a matcher failure is data
                out[f"{key}_error"] = f"{type(exc).__name__}: {exc}"[:160]
                match = None
            if match is not None:
                tier = tier_name
                break
        out[f"{key}_tier"] = tier
        out[key] = None if match is None else float(match[0])
        out[f"{key}_max"] = None if match is None else float(match[1])
        out[f"{key}_angstrom"] = None if match is None else float(match[0]) * length
    return out


def single_point_energy(framework, force_field: str = FORCE_FIELD) -> dict:
    """UFF potential energy at the given geometry (``run 0``), kcal/mol.

    Staged through the same native data file ``relax_framework_native``
    minimizes from, without its push-off, so an as-built overlap shows up
    as the energy it really has.
    """
    from autografs.lammps_data import write_lammps_data
    from autografs.relax import _launch_lammps, _quiet

    data = write_lammps_data(framework, force_field=force_field)
    out: dict = {"pair_style": data.styles.get("pair_style"), "energy": None}
    with tempfile.TemporaryDirectory(
        prefix="autografs_sp_", ignore_cleanup_errors=True
    ) as tmp:
        path = (Path(tmp) / "data.framework").as_posix()
        Path(path).write_text(data.text, encoding="utf-8")
        lmp = _launch_lammps()
        try:
            with _quiet(False):
                for command in (
                    "units real",
                    "atom_style full",
                    "boundary p p p",
                    f"pair_style {data.styles['pair_style']}",
                    f"pair_modify {data.styles['pair_modify']}",
                    f"bond_style {data.styles['bond_style']}",
                    f"angle_style {data.styles['angle_style']}",
                    f"dihedral_style {data.styles['dihedral_style']}",
                    f"improper_style {data.styles['improper_style']}",
                    f"special_bonds {data.styles['special_bonds']}",
                    f"comm_modify {data.styles['comm_modify']}",
                    f"read_data {path}",
                    "run 0",
                ):
                    lmp.command(command)
                energy = float(lmp.get_thermo("pe"))
        finally:
            lmp.close()
    out["energy"] = energy if math.isfinite(energy) else None
    return out


#: Pair cutoff every arm's comparable energy is evaluated at, and the atom
#: cap on the supercell that needs. The native data file picks
#: min(12.5, 0.49 * shortest cell vector), so on a small cell the cutoff
#: follows the cell and differs between arms (measured on the smoke hwx
#: rebuilds: lj/cut 3.525 / 3.565 / 3.520 A for fixed / relaxed / control)
#: - energies at different cutoffs are not comparable.
COMMON_CUTOFF = 12.5
COMMON_CUTOFF_MAX_ATOMS = 40000


def common_cutoff_energy(framework, force_field: str = FORCE_FIELD) -> dict:
    """Single-point energy per atom at ``COMMON_CUTOFF`` on a supercell.

    Replicates the cell until every vector is long enough for the data
    writer to choose the full cutoff; the energy per atom of a periodic
    supercell is that of the cell, so arms become comparable.
    """
    lengths = np.linalg.norm(np.asarray(framework.cell, dtype=float), axis=1)
    reps = tuple(
        max(1, math.ceil((COMMON_CUTOFF / 0.49 + 1e-6) / length)) for length in lengths
    )
    out: dict = {"supercell": list(reps), "energy_per_atom": None}
    n_atoms = len(framework) * int(np.prod(reps))
    if n_atoms > COMMON_CUTOFF_MAX_ATOMS:
        out["skipped"] = f"{n_atoms} atoms over {COMMON_CUTOFF_MAX_ATOMS}"
        return out
    supercell = framework if reps == (1, 1, 1) else framework.supercell(reps)
    point = single_point_energy(supercell, force_field)
    out["pair_style"] = point["pair_style"]
    if point["energy"] is not None:
        out["energy_per_atom"] = point["energy"] / len(supercell)
    return out


def _stage_metrics(framework, result) -> dict:
    built = framework.structure
    experimental = result.structure
    fold = result.n_periodic_components
    record = {
        "n_atoms": len(built),
        "volume_ratio": (built.volume / len(built))
        / (experimental.volume / len(experimental) * fold),
        "min_contact": float(framework.min_contact()),
        "bond_residual": bond_residuals(framework),
    }
    record.update(heavy_atom_rms(built, experimental, fold))
    return record


def _common_energy(framework) -> dict:
    """``energy_per_atom_common`` (+ provenance), never raising."""
    try:
        common = common_cutoff_energy(framework)
    except Exception as exc:  # noqa: BLE001 - a LAMMPS failure is data
        return {"energy_common_error": f"{type(exc).__name__}: {exc}"[:200]}
    return {
        "energy_per_atom_common": common["energy_per_atom"],
        "energy_common": {k: v for k, v in common.items() if k != "energy_per_atom"},
    }


def _save(framework, save_dir: Path | None, arm: str, name: str) -> str | None:
    if save_dir is None:
        return None
    path = save_dir / arm / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    framework.save(path)
    return str(path)


def lock_mapping(mofgen: Autografs, result, net: str, max_rmsd: float):
    """The census mapping: first verified, formula-exact fixed-slot build."""
    topology = mofgen.topologies[net]
    formula = result.structure.composition.reduced_formula
    for index, mappings in enumerate(
        candidate_mappings(topology, result.fragments, max_rmsd)
    ):
        try:
            framework = mofgen.build(
                topology, mappings=mappings, max_rmsd=max_rmsd, verify_net=True
            )
        except AutografsError:
            continue
        if framework.structure.composition.reduced_formula == formula:
            return index, mappings, framework
    return None


def compare_one(
    mofgen: Autografs,
    path: Path,
    census: dict,
    *,
    max_rmsd: float = 0.5,
    save_dir: Path | None = None,
    run_ff: bool = True,
    ff_steps: int = 10000,
) -> dict:
    """Rebuild one structure three ways and compare each with experiment."""
    from autografs.relax import relax_framework_native

    name = path.name
    start = time.perf_counter()
    record: dict = {"outcome": None, "net": census.get("rebuilt_net")}
    try:
        result = mofgen.deconstruct(
            str(path), fuse_parallel_bridges=bool(census.get("fused_bridges"))
        )
    except (AutografsError, ValueError, KeyError, IndexError) as exc:
        record["outcome"] = "deconstruction_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    record["fold"] = result.n_periodic_components
    locked = lock_mapping(mofgen, result, record["net"], max_rmsd)
    if locked is None:
        record["outcome"] = "no_census_mapping"
        record["seconds"] = time.perf_counter() - start
        return record
    mapping_index, mappings, fixed = locked
    topology = mofgen.topologies[record["net"]]
    record["mapping_index"] = mapping_index
    # slot types are labelled by their lowest member slot index; a None
    # value is an emptied 2-connected slot type
    record["mapping"] = {
        slot_type_label(topology, key): getattr(value, "name", None)
        for key, value in mappings.items()
    }
    empty = sorted(fixed.graph.graph.get("empty_slots", ()))
    census_worst = (census.get("bond_residual") or {}).get("max")
    rebuilt_worst = (bond_residuals(fixed) or {}).get("max")
    record["census_match"] = {
        "empty_slots": empty == sorted(census.get("empty_slots") or ()),
        "worst_bond": (
            census_worst is not None
            and rebuilt_worst is not None
            and abs(census_worst - rebuilt_worst) < 1e-6
        ),
    }

    built = {"fixed": fixed}
    record["arms"] = {arm: {} for arm in ARMS}
    for arm, control in (("relaxed", True), ("control", "keep")):
        try:
            built[arm] = mofgen.build(
                topology,
                mappings=mappings,
                max_rmsd=max_rmsd,
                verify_net=True,
                relax_embedding=True,
                equal_budget_control=control,
            )
        except AutografsError as exc:
            record["arms"][arm]["error"] = f"{type(exc).__name__}: {exc}"[:200]
    for arm, framework in built.items():
        entry = record["arms"][arm]
        entry["relaxation"] = framework.graph.graph.get("relaxation")
        asbuilt = _stage_metrics(framework, result)
        asbuilt["saved"] = _save(framework, save_dir, arm, name)
        if run_ff:
            try:
                point = single_point_energy(framework)
                asbuilt["pair_style"] = point["pair_style"]
                asbuilt["energy_per_atom"] = (
                    None
                    if point["energy"] is None
                    else point["energy"] / len(framework)
                )
            except Exception as exc:  # noqa: BLE001 - a LAMMPS failure is data
                asbuilt["energy_error"] = f"{type(exc).__name__}: {exc}"[:200]
            asbuilt.update(_common_energy(framework))
        entry["asbuilt"] = asbuilt
        if not run_ff:
            continue
        t0 = time.perf_counter()
        try:
            relaxed = relax_framework_native(framework, FORCE_FIELD, steps=ff_steps)
        except Exception as exc:  # noqa: BLE001 - an FF failure is data
            entry["uff"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            continue
        uff = _stage_metrics(relaxed, result)
        uff["energy_per_atom"] = (
            None if relaxed.energy is None else float(relaxed.energy) / len(relaxed)
        )
        uff["seconds"] = time.perf_counter() - t0
        uff.update(_common_energy(relaxed))
        uff["saved"] = _save(relaxed, save_dir, f"{arm}-uff", name)
        entry["uff"] = uff
    record["outcome"] = "compared"
    record["seconds"] = time.perf_counter() - start
    return record


def _signed_rank(differences: list[float]) -> dict:
    """Paired Wilcoxon signed-rank p and the matched rank-biserial r."""
    from scipy.stats import rankdata, wilcoxon

    nonzero = [d for d in differences if d != 0]
    out: dict = {
        "n": len(differences),
        "median_difference": statistics.median(differences) if differences else None,
        "p": None,
        "r_rb": None,
    }
    if len(nonzero) < 1:
        return out
    ranks = rankdata(np.abs(nonzero))
    positive = float(sum(r for r, d in zip(ranks, nonzero, strict=True) if d > 0))
    negative = float(sum(r for r, d in zip(ranks, nonzero, strict=True) if d < 0))
    out["r_rb"] = (positive - negative) / (positive + negative)
    if len(nonzero) >= 2:
        out["p"] = float(wilcoxon(nonzero).pvalue)
    return out


def _value(record: dict, arm: str, stage: str, metric: str):
    entry = ((record.get("arms") or {}).get(arm) or {}).get(stage) or {}
    value = entry.get(metric)
    if metric == "volume_ratio" and value is not None:
        return abs(value - 1.0)
    if metric == "worst_bond":
        return (entry.get("bond_residual") or {}).get("max")
    return value


def summarise(records: dict) -> dict:
    """Per-arm medians and paired statistics, second arm minus first."""
    metrics = (
        "rms",
        "rms_absolute",
        "volume_ratio",
        "energy_per_atom",
        "min_contact",
        "worst_bond",
    )
    done = [r for r in records.values() if r.get("outcome") == "compared"]
    medians: dict = {}
    paired: dict = {}
    for stage in STAGES:
        for metric in metrics:
            key = f"{stage}:{metric}" + (" (|v-1|)" if metric == "volume_ratio" else "")
            medians[key] = {}
            for arm in ARMS:
                values = [
                    v for r in done if (v := _value(r, arm, stage, metric)) is not None
                ]
                medians[key][arm] = statistics.median(values) if values else None
            paired[key] = {}
            for first, second in (
                ("fixed", "relaxed"),
                ("fixed", "control"),
                ("control", "relaxed"),
            ):
                differences = []
                for r in done:
                    a = _value(r, first, stage, metric)
                    b = _value(r, second, stage, metric)
                    if a is not None and b is not None:
                        differences.append(b - a)
                paired[key][f"{second}-{first}"] = _signed_rank(differences)
    return {"n_compared": len(done), "medians": medians, "paired": paired}


def _init_worker(topofile, census, options) -> None:
    _WORKER["mofgen"] = Autografs(topofile=topofile) if topofile else Autografs()
    _WORKER["census"] = census
    _WORKER["options"] = options


def _run_worker(path: str) -> tuple[str, dict]:
    name = Path(path).name
    try:
        return name, compare_one(
            _WORKER["mofgen"], Path(path), _WORKER["census"][name], **_WORKER["options"]
        )
    except Exception as error:  # noqa: BLE001 - one bad CIF must not kill a run
        return name, {
            "outcome": "driver_error",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(limit=3),
        }


def _report(index: int, total: int, name: str, record: dict, handle) -> None:
    print(f"[{index}/{total}] {name}: {record['outcome']}", flush=True)
    if handle:
        handle.write(json.dumps({"name": name, "record": record}, default=str) + "\n")
        handle.flush()


def run(
    corpus: list[Path],
    census: dict,
    *,
    topofile: str | None = None,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    **options,
) -> dict:
    records = _load_checkpoint(checkpoint) if checkpoint else {}
    if records:
        print(f"resuming: {len(records)} already done")
    todo = [p for p in corpus if p.name not in records]
    handle = checkpoint.open("a", encoding="utf-8") if checkpoint else None
    try:
        if n_jobs > 1 and todo:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            # results are taken as they complete, not in submission order:
            # a relaxation runs for hours, and an ordered map holds every
            # finished record behind the slowest one, unwritten, so a killed
            # run loses them all (measured: 3 of 123 checkpointed after 2 h)
            with ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_worker,
                initargs=(topofile, census, options),
            ) as pool:
                futures = [pool.submit(_run_worker, str(p)) for p in todo]
                for index, future in enumerate(as_completed(futures), 1):
                    name, record = future.result()
                    records[name] = record
                    _report(index, len(todo), name, record, handle)
        else:
            _init_worker(topofile, census, options)
            for index, path in enumerate(todo, 1):
                name, record = _run_worker(str(path))
                records[name] = record
                _report(index, len(todo), name, record, handle)
    finally:
        if handle:
            handle.close()
    return records


def _read_names(path: str) -> list[str]:
    return [
        Path(line.strip()).name
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "corpus",
        nargs="?",
        default=str(DATA / "corpus-2025-files.txt"),
        help="manifest, directory, glob or CIF resolving the structure names",
    )
    parser.add_argument("-o", "--output", default="relax-vs-crystal.json")
    parser.add_argument("--fixed-json", default=str(DATA / "e1-2025-fixed.json"))
    parser.add_argument("--relaxed-json", default=str(DATA / "e1-2025-relaxed.json"))
    parser.add_argument("--names", default=None, help="restrict to these names")
    parser.add_argument(
        "--write-eligible",
        default=None,
        help="write the eligible structure names to this file and exit",
    )
    parser.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR))
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument(
        "--no-ff", action="store_true", help="skip every force-field step"
    )
    parser.add_argument("--ff-steps", type=int, default=10000)
    parser.add_argument("--max-rmsd", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--topofile", default=None)
    args = parser.parse_args(argv)

    fixed = json.loads(Path(args.fixed_json).read_text(encoding="utf-8"))["structures"]
    relaxed = json.loads(Path(args.relaxed_json).read_text(encoding="utf-8"))[
        "structures"
    ]
    eligible = eligible_names(relaxed, fixed)
    if args.write_eligible:
        Path(args.write_eligible).write_text(
            "\n".join(eligible) + "\n", encoding="utf-8"
        )
        print(f"{len(eligible)} eligible structures -> {args.write_eligible}")
        return
    names = _read_names(args.names) if args.names else eligible
    unknown = sorted(set(names) - set(fixed))
    if unknown:
        raise SystemExit(f"names absent from {args.fixed_json}: {unknown[:5]}")
    by_name = {path.name: path for path in _collect(args.corpus)}
    missing = sorted(set(names) - set(by_name))
    if missing:
        raise SystemExit(f"names absent from corpus {args.corpus!r}: {missing[:5]}")
    corpus = [by_name[name] for name in sorted(names)]
    if args.limit is not None:
        corpus = corpus[: args.limit]
    n_jobs = (os.cpu_count() or 1) if args.n_jobs == -1 else args.n_jobs
    header = {
        "benchmark": "relax-vs-crystal",
        "code": code_version(),
        "arguments": vars(args),
        "matcher": MATCHER,
        "force_field": {
            "name": FORCE_FIELD,
            "backend": "relax_framework_native (cutoff < half box, push-off 1.3 A)",
            "steps": args.ff_steps,
        },
        "reference": "Deconstruction.structure (guests removed); heavy atoms = H removed",
        "arms": {
            "fixed": "relax_embedding=False",
            "relaxed": "relax_embedding=True (equal_budget_control=True, kept unchanged)",
            "control": 'relax_embedding=True, equal_budget_control="keep"',
        },
        "eligible_rule": "closed in both census arms, relaxed n_slot_free >= 2",
        "n_eligible": len(eligible),
    }
    print(json.dumps(header, indent=1, default=str), flush=True)
    records = run(
        corpus,
        {path.name: fixed[path.name] for path in corpus},
        topofile=args.topofile,
        n_jobs=n_jobs,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        max_rmsd=args.max_rmsd,
        save_dir=None if args.no_save else Path(args.save_dir),
        run_ff=not args.no_ff,
        ff_steps=args.ff_steps,
    )
    payload = {
        **header,
        "n_structures": len(records),
        "outcomes": dict(Counter(r["outcome"] for r in records.values())),
        "summary": summarise(records),
        "structures": dict(sorted(records.items())),
    }
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{payload['n_structures']} structures -> {args.output}")
    for outcome, count in sorted(payload["outcomes"].items()):
        print(f"  {outcome:<24} {count}")


if __name__ == "__main__":
    main()
