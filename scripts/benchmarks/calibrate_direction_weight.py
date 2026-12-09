"""Calibrate DIRECTION_WEIGHT against the displacement-seeded optimizer.

The shipped weight (0.5) was selected by the #207 sweep, whose optimizer
explored the displacement block through a nearly degenerate initial
simplex (scipy seeds exactly-zero coordinates with zdelt = 0.00025,
four orders of magnitude below xatol), so the calibration never saw the
relaxed objective's true optima. Seeding the main solve reaches them,
and on shape-mismatched nets they are the #197 pathology (pts inflates
its cell 2.9x at guard-passing closure) - so the seeded explorer needs
its own weight, chosen the #207 way: on the population, never on one
material.

Protocol (per structure, first N of the corpus manifest):

1. deconstruct once;
2. lock a (net, mapping): the first candidate mapping whose FIXED-slot
   build passes ``verify_net`` and reproduces the experimental reduced
   formula - the faithful-rebuild criterion of #207, decided by a
   weight-independent build so every arm rebuilds the same thing;
3. rebuild that mapping once per arm: the unseeded shipped config as
   baseline, and each swept weight with the main solve seeded;
4. record packing (|volume_ratio - 1|), closure (worst bond), and which
   candidate the guard kept, per arm.

The pinned stratum (no effective displacement freedom) must come out
byte-identical across arms; it is the measurement's internal check.

Round-7 additions (round-6 review B2/B9; all additive, the per-arm values
the sweep always recorded are unchanged):

* every arm records the full ``bond_residual`` cell (median, max, n_bonds)
  and the guard's per-candidate ``closure_scores``, so no table cell has
  to be transcribed or left empty;
* ``--test-nets pts,tbo`` also builds the shipped library's shape-
  mismatched test nets the way ``tests/test_relax_embedding.py`` does
  (first compatible SBU per slot type, ``max_rmsd=1.0``, shipped library)
  and records each arm's relaxed/fixed cell-volume ratio - the numbers
  behind the "pts x2.9, tbo x2.3" statements. Off by default;
* ``--names FILE`` restricts the corpus to listed structure names (a
  held-out split); ``--write-heldout FILE`` writes one: census-closed
  structures outside the first ``--limit`` manifest entries whose net
  does not occur among the closed structures inside them;
* the output carries a header with ``git describe`` and the arguments.

Usage:
    python scripts/benchmarks/calibrate_direction_weight.py \
        research/paper/data/corpus-2025-files.txt --limit 600 \
        -o calibration-seeded.json --n-jobs 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _corpus import code_version  # noqa: E402
from _corpus import collect as _collect  # noqa: E402
from embedding import bond_residuals  # noqa: E402
from roundtrip import candidate_mappings  # noqa: E402

import autografs.alignment  # noqa: E402
import autografs.builder  # noqa: E402
from autografs import Autografs  # noqa: E402
from autografs.exceptions import AutografsError  # noqa: E402

# the #207 grid, extended one step DOWN: with a working explorer the
# direction terms bite harder, so the optimum may sit below the old one
WEIGHTS = (0.1, 0.25, 0.5, 1.0, 2.0)

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "research" / "paper" / "data"

_WORKER: dict = {}


def arm_specs() -> list[tuple[str, float, bool]]:
    """(label, direction weight, seed main solve) for every relaxed arm."""
    return [("unseeded-0.5", 0.5, False)] + [
        (f"seeded-{weight}", weight, True) for weight in WEIGHTS
    ]


@contextmanager
def _arm(weight: float | None, seed_main: bool):
    """Temporarily set the direction weight and main-solve seeding."""
    saved_weight = autografs.alignment.DIRECTION_WEIGHT
    saved_seed = autografs.builder.SEED_MAIN_SOLVE
    if weight is not None:
        autografs.alignment.DIRECTION_WEIGHT = weight
    autografs.builder.SEED_MAIN_SOLVE = seed_main
    try:
        yield
    finally:
        autografs.alignment.DIRECTION_WEIGHT = saved_weight
        autografs.builder.SEED_MAIN_SOLVE = saved_seed


def _metrics(framework, result) -> dict:
    built = framework.structure
    experimental = result.structure
    fold = result.n_periodic_components
    marker = framework.graph.graph.get("relaxation") or {}
    residuals = bond_residuals(framework)
    return {
        "volume_ratio": (built.volume / len(built))
        / (experimental.volume / len(experimental) * fold),
        "worst_bond": (residuals or {}).get("max"),
        "n_slot_free": marker.get("n_slot_free"),
        "kept": marker.get("kept"),
        # the full bond-residual cell and the guard's candidate scores:
        # the transcribed table left four of six residual cells empty
        "bond_residual": residuals,
        "closure_scores": marker.get("closure_scores"),
    }


def library_net_volume_ratios(nets: list[str], max_rmsd: float = 1.0) -> dict:
    """Relaxed/fixed cell-volume ratio per arm on library test nets.

    Built exactly as ``tests/test_relax_embedding.py`` builds its
    shape-mismatched fixtures (shipped library, first compatible SBU per
    slot type, ``max_rmsd=1.0``) - the source of the pts/tbo inflation
    figures, measured per arm rather than quoted.
    """
    library = Autografs()
    out: dict = {}
    for net in nets:
        entry: dict = {}
        out[net] = entry
        topology = library.topologies[net]
        units = library.list_building_units(sieve=net)
        if not all(units.get(key) for key in topology.mappings):
            entry["skipped"] = "no compatible SBU for every slot type"
            continue
        mappings = {key: options[0] for key, options in units.items()}
        entry["mapping"] = {
            str(min(topology.mappings[key])): getattr(sbu, "name", None)
            for key, sbu in mappings.items()
        }
        try:
            fixed = library.build(topology, mappings=dict(mappings), max_rmsd=max_rmsd)
        except AutografsError as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            continue
        entry["fixed"] = {
            "volume": fixed.structure.volume,
            "bond_residual": bond_residuals(fixed),
        }
        for label, weight, seed_main in arm_specs():
            with _arm(weight, seed_main):
                try:
                    relaxed = library.build(
                        topology,
                        mappings=dict(mappings),
                        max_rmsd=max_rmsd,
                        relax_embedding=True,
                    )
                except AutografsError as exc:
                    entry[label] = {"error": f"{type(exc).__name__}: {exc}"}
                    continue
            marker = relaxed.graph.graph.get("relaxation") or {}
            entry[label] = {
                "volume_ratio_vs_fixed": relaxed.structure.volume
                / fixed.structure.volume,
                "bond_residual": bond_residuals(relaxed),
                "n_slot_free": marker.get("n_slot_free"),
                "kept": marker.get("kept"),
                "closure_scores": marker.get("closure_scores"),
            }
        print(
            f"test net {net}: "
            + ", ".join(
                f"{label} x{entry[label]['volume_ratio_vs_fixed']:.2f}"
                for label, _, _ in arm_specs()
                if "volume_ratio_vs_fixed" in entry.get(label, {})
            ),
            flush=True,
        )
    return out


def heldout_names(corpus: list[Path], census: dict, n_calibration: int) -> dict:
    """Census-closed structures outside the calibration prefix, split by net.

    ``corpus`` is the manifest in its own order (the sweep calibrates on
    its first ``n_calibration`` entries); ``census`` the ``structures`` of
    a round-trip payload. Returns both the structure-disjoint and the
    net-disjoint held-out lists.
    """
    prefix = {path.name for path in corpus[:n_calibration]}
    closed = {
        name: record.get("rebuilt_net")
        for name, record in census.items()
        if record.get("outcome") == "closed"
    }
    calibration_nets = {net for name, net in closed.items() if name in prefix}
    outside = sorted(name for name in closed if name not in prefix)
    return {
        "calibration_nets": sorted(n for n in calibration_nets if n),
        "structure_disjoint": outside,
        "net_disjoint": [n for n in outside if closed[n] not in calibration_nets],
    }


def calibrate_one(mofgen: Autografs, path: Path, max_rmsd: float) -> dict:
    record: dict = {"outcome": None, "seconds": 0.0}
    start = time.perf_counter()
    try:
        result = mofgen.deconstruct(str(path))
    except (AutografsError, ValueError, KeyError, IndexError) as exc:
        record["outcome"] = "deconstruction_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    if result.rod_units or not result.net_candidates:
        record["outcome"] = "rod" if result.rod_units else "unidentified"
        record["seconds"] = time.perf_counter() - start
        return record
    experimental_formula = result.structure.composition.reduced_formula

    # lock (net, mapping) with a weight-independent fixed-slot build so
    # every arm rebuilds the identical assignment
    locked = None
    for net in result.net_candidates:
        topology = mofgen.topologies[net]
        for mappings in candidate_mappings(topology, result.fragments, max_rmsd):
            try:
                framework = mofgen.build(
                    topology, mappings=mappings, max_rmsd=max_rmsd, verify_net=True
                )
            except AutografsError:
                continue
            faithful = (
                framework.structure.composition.reduced_formula == experimental_formula
            )
            if faithful:
                locked = (net, mappings, framework)
                break
        if locked:
            break
    if locked is None:
        record["outcome"] = "no_faithful_rebuild"
        record["seconds"] = time.perf_counter() - start
        return record

    net, mappings, fixed_framework = locked
    record["outcome"] = "calibrated"
    record["net"] = net
    record["arms"] = {"fixed": _metrics(fixed_framework, result)}

    def relaxed_arm(label: str, weight: float, seed_main: bool) -> None:
        with _arm(weight, seed_main):
            try:
                framework = mofgen.build(
                    topology,
                    mappings=mappings,
                    max_rmsd=max_rmsd,
                    verify_net=True,
                    relax_embedding=True,
                )
            except AutografsError as exc:
                record["arms"][label] = {"error": f"{type(exc).__name__}: {exc}"}
                return
        record["arms"][label] = _metrics(framework, result)

    topology = mofgen.topologies[net]
    for label, weight, seed_main in arm_specs():
        relaxed_arm(label, weight, seed_main=seed_main)
    record["seconds"] = time.perf_counter() - start
    return record


def _init_worker(topofile: str | None, max_rmsd: float) -> None:
    _WORKER["mofgen"] = Autografs(topofile=topofile) if topofile else Autografs()
    _WORKER["max_rmsd"] = max_rmsd


def _run_worker(path: str) -> tuple[str, dict]:
    name = Path(path).name
    try:
        return name, calibrate_one(_WORKER["mofgen"], Path(path), _WORKER["max_rmsd"])
    except Exception as error:  # noqa: BLE001 - one bad CIF must not kill a sweep
        return name, {
            "outcome": "driver_error",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(limit=3),
        }


def run(
    corpus: list[Path],
    *,
    max_rmsd: float = 0.5,
    topofile: str | None = None,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    test_nets: list[str] | None = None,
    header: dict | None = None,
) -> dict:
    records: dict[str, dict] = {}
    if checkpoint and checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                records[entry["name"]] = entry["record"]
        print(f"resuming: {len(records)} already done")
    todo = [p for p in corpus if p.name not in records]
    handle = checkpoint.open("a", encoding="utf-8") if checkpoint else None
    try:
        if n_jobs > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_worker,
                initargs=(topofile, max_rmsd),
            ) as pool:
                for index, (name, record) in enumerate(
                    pool.map(_run_worker, [str(p) for p in todo], chunksize=2), 1
                ):
                    records[name] = record
                    _report(index, len(todo), name, record, handle)
        else:
            _init_worker(topofile, max_rmsd)
            for index, path in enumerate(todo, 1):
                name, record = _run_worker(str(path))
                records[name] = record
                _report(index, len(todo), name, record, handle)
    finally:
        if handle:
            handle.close()
    payload = {
        "benchmark": "direction-weight-calibration-seeded",
        "corpus_note": "first N structures of the CoRE MOF 2025 manifest",
        "weights": list(WEIGHTS),
        "max_rmsd": max_rmsd,
        "n_structures": len(records),
        "outcomes": dict(Counter(r["outcome"] for r in records.values())),
        "structures": records,
    }
    if header:
        payload = {**header, **payload}
    if test_nets:
        payload["test_nets"] = library_net_volume_ratios(test_nets)
    return payload


def _report(index: int, total: int, name: str, record: dict, handle) -> None:
    print(f"[{index}/{total}] {name}: {record['outcome']}", flush=True)
    if handle:
        handle.write(json.dumps({"name": name, "record": record}, default=str) + "\n")
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", help="directory, glob, manifest, or single CIF")
    parser.add_argument("-o", "--output", default="calibration-seeded.json")
    parser.add_argument("--max-rmsd", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--topofile", default=None)
    parser.add_argument(
        "--names", default=None, help="restrict the corpus to these structure names"
    )
    parser.add_argument(
        "--test-nets",
        default="",
        help="comma-separated library test nets (e.g. pts,tbo); off by default",
    )
    parser.add_argument(
        "--write-heldout",
        default=None,
        help="write the net-disjoint held-out names (outside the first --limit) "
        "and exit",
    )
    parser.add_argument(
        "--census",
        default=str(DATA / "e1-2025-fixed.json"),
        help="round-trip payload the held-out split reads (with --write-heldout)",
    )
    args = parser.parse_args()

    corpus = _collect(args.corpus)
    if args.write_heldout:
        census = json.loads(Path(args.census).read_text(encoding="utf-8"))
        split = heldout_names(corpus, census["structures"], args.limit or 0)
        lines = [
            f"# held-out split: census-closed in {args.census}, outside the first "
            f"{args.limit} of {args.corpus}, net not among the "
            f"{len(split['calibration_nets'])} calibration nets",
            f"# code {code_version()}; structure-disjoint "
            f"{len(split['structure_disjoint'])}, net-disjoint "
            f"{len(split['net_disjoint'])}",
            *split["net_disjoint"],
        ]
        Path(args.write_heldout).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines[:2]))
        return
    if args.names:
        wanted = {
            Path(line.strip()).name
            for line in Path(args.names).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }
        corpus = [path for path in corpus if path.name in wanted]
    if args.limit is not None:
        corpus = corpus[: args.limit]
    if not corpus:
        raise SystemExit(f"no structures matched {args.corpus!r}")
    n_jobs = os.cpu_count() or 1 if args.n_jobs == -1 else args.n_jobs
    header = {
        "code": code_version(),
        "arguments": vars(args),
        "arms": [
            {"label": label, "weight": weight, "seed_main_solve": seed}
            for label, weight, seed in arm_specs()
        ],
    }
    print(json.dumps(header, default=str), flush=True)
    payload = run(
        corpus,
        max_rmsd=args.max_rmsd,
        topofile=args.topofile,
        n_jobs=n_jobs,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        test_nets=[net.strip() for net in args.test_nets.split(",") if net.strip()],
        header=header,
    )
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{payload['n_structures']} structures -> {args.output}")
    for outcome, count in sorted(payload["outcomes"].items()):
        print(f"  {outcome:<24} {count}")


if __name__ == "__main__":
    main()
