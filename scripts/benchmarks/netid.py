"""Compare net identification against a file of reference labels.

Runs deconstruction-based net identification over a corpus and checks
the candidates against reference topology assignments, reporting
agreement split by matching tier.

The labels file is JSON: ``{"structure.cif": "pcu", ...}`` — values may
also be lists when the reference itself is ambiguous. A structure
agrees when the reference label (any of them) is among our candidates.

Outcomes per structure:
- ``agree`` / ``disagree``     identified, label present
- ``unidentified``             deconstructed, no library net matched
- ``unlabelled``               no reference label for this structure
- ``deconstruction_failed``    with the error message

The output header records the code version, the full arguments and
whether the rod-compatibility filter (#214/#215) was active: e3 was
first run before the filter existed, and a re-run is only comparable
if the output says which side of it it is on.

Usage:
    python scripts/benchmarks/netid.py corpus_dir --labels labels.json -o netid.json \
        [--names FILE] [--limit N] [--n-jobs N] [--checkpoint FILE.jsonl]
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from _corpus import code_version
from _corpus import collect as _collect

from autografs import Autografs
from autografs import deconstruct as _deconstruct
from autografs.exceptions import AutografsError

_WORKER: dict = {}


def rod_filter_status(requested: bool = True) -> dict:
    """Whether the rod-compatibility filter is active in this checkout.

    ``switch_supported`` is False on code that predates the
    ``filter_rod_nets`` switch; there the filter is active whenever
    ``_rod_compatible_nets`` exists (#215) and cannot be turned off.
    """
    supported = (
        "filter_rod_nets" in inspect.signature(_deconstruct.deconstruct).parameters
    )
    exists = hasattr(_deconstruct, "_rod_compatible_nets")
    return {
        "active": exists and (requested or not supported),
        "requested": requested,
        "switch_supported": supported,
    }


def identify_one(
    mofgen: Autografs, source, labels: dict, rod_filter: bool = True
) -> dict:
    """Identify one structure and score it against its label."""
    record: dict = {"outcome": None, "net": None, "tier": None, "error": None}
    name = Path(str(source)).name
    reference = labels.get(name)
    if isinstance(reference, str):
        reference = [reference]
    t0 = time.perf_counter()
    try:
        if rod_filter:
            result = mofgen.deconstruct(source)
        else:
            if not rod_filter_status(False)["switch_supported"]:
                raise SystemExit("this checkout cannot disable the rod filter")
            result = _deconstruct.deconstruct(
                source, topologies=mofgen.topologies, filter_rod_nets=False
            )
    except (AutografsError, ValueError, KeyError, IndexError) as exc:
        record["outcome"] = "deconstruction_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - t0
        return record
    record["seconds"] = time.perf_counter() - t0
    record["net"] = list(result.net_candidates)
    if result.net_candidates:
        record["tier"] = result.subframework_nets[0].tier
    record["fold"] = result.n_periodic_components
    record["n_rods"] = len(result.rod_units)
    record["topological_candidates"] = list(result.topological_candidates)
    record["poe_merged"] = result.poe_merged
    if reference is None:
        record["outcome"] = "unlabelled"
    elif not result.net_candidates:
        record["outcome"] = "unidentified"
        record["label"] = reference
    else:
        record["label"] = reference
        agrees = bool(set(reference) & set(result.net_candidates))
        record["outcome"] = "agree" if agrees else "disagree"
    return record


def _init_worker(topofile: str | None, labels: dict, rod_filter: bool) -> None:
    _WORKER["mofgen"] = Autografs(topofile=topofile) if topofile else Autografs()
    _WORKER.update(labels=labels, rod_filter=rod_filter)


def _run_worker(path: str) -> tuple[str, dict]:
    """Identify one structure in a worker; an unexpected exception is data."""
    name = Path(path).name
    try:
        record = identify_one(
            _WORKER["mofgen"], path, _WORKER["labels"], _WORKER["rod_filter"]
        )
    except Exception as exc:  # noqa: BLE001 - one bad CIF must not kill a sweep
        record = {
            "outcome": "driver_error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=3),
        }
    return name, record


def _load_checkpoint(path: Path) -> dict:
    """``{name: record}`` from a JSONL checkpoint; a truncated last line is dropped."""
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


def run(
    corpus: list[Path],
    mofgen: Autografs | None,
    labels: dict,
    *,
    rod_filter: bool = True,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    topofile: str | None = None,
) -> dict:
    """Score the whole corpus; returns the results payload.

    Serial with no checkpoint is the original behaviour; records are
    keyed by name, so ``n_jobs`` and resuming do not change the output.
    """
    records = _load_checkpoint(checkpoint) if checkpoint is not None else {}
    if records:
        print(f"  resuming: {len(records)} structures already done")
    pending = [path for path in sorted(corpus) if path.name not in records]
    handle = checkpoint.open("a", encoding="utf-8") if checkpoint is not None else None

    def report(name: str, record: dict) -> None:
        records[name] = record
        print(f"  {name:<40} {record['outcome']}", flush=True)
        if handle is not None:
            handle.write(json.dumps({"name": name, "record": record}, default=str))
            handle.write("\n")
            handle.flush()

    try:
        if n_jobs > 1 and pending:
            with ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_worker,
                initargs=(topofile, labels, rod_filter),
            ) as pool:
                for name, record in pool.map(
                    _run_worker, [str(p) for p in pending], chunksize=1
                ):
                    report(name, record)
        else:
            for path in pending:
                if mofgen is None:
                    _init_worker(topofile, labels, rod_filter)
                    mofgen = _WORKER["mofgen"]
                report(path.name, identify_one(mofgen, str(path), labels, rod_filter))
    finally:
        if handle is not None:
            handle.close()
    records = dict(sorted(records.items()))
    outcomes = Counter(record["outcome"] for record in records.values())
    by_tier: Counter[str] = Counter()
    for record in records.values():
        if record["outcome"] in ("agree", "disagree"):
            by_tier[f"{record['outcome']}_{record['tier']}"] += 1
    scored = outcomes["agree"] + outcomes["disagree"]
    return {
        "benchmark": "netid",
        "code": code_version(),
        "rod_filter": rod_filter_status(rod_filter),
        "n_structures": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "agreement_by_tier": dict(sorted(by_tier.items())),
        "agreement_rate": (outcomes["agree"] / scored) if scored else None,
        "structures": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", help="directory, glob, or single CIF")
    parser.add_argument("--labels", required=True, help="JSON name -> net(s)")
    parser.add_argument("-o", "--output", default="netid.json")
    parser.add_argument(
        "--labelled-only",
        action="store_true",
        help="skip structures with no reference label instead of "
        "deconstructing them to report 'unlabelled' - a reference set "
        "usually covers a fraction of a corpus, and the rest is work "
        "whose result the benchmark discards",
    )
    parser.add_argument("--topofile", default=None, help="topology library override")
    parser.add_argument("--names", default=None, help="file of structure names")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1, help="-1 uses all cores")
    parser.add_argument("--checkpoint", default=None, help="JSONL; resumes by name")
    parser.add_argument(
        "--no-rod-filter",
        action="store_true",
        help="identify without the rod-compatibility filter (a measurement "
        "switch: net candidates then equal the topological candidates)",
    )
    args = parser.parse_args()

    corpus = _collect(args.corpus)
    if not corpus:
        raise SystemExit(f"no structures matched {args.corpus!r}")
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    if args.names:
        wanted = {
            Path(line.strip()).name
            for line in Path(args.names).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        corpus = [path for path in corpus if path.name in wanted]
        print(f"  restricted to {len(corpus)} named structures")
    if args.labelled_only:
        corpus = [path for path in corpus if path.name in labels]
        if not corpus:
            raise SystemExit("no structure in the corpus carries a label")
        print(f"  {len(corpus)} labelled structures of {len(labels)} labels")
    if args.limit is not None:
        corpus = sorted(corpus)[: args.limit]
    n_jobs = (os.cpu_count() or 1) if args.n_jobs == -1 else args.n_jobs
    mofgen = Autografs(topofile=args.topofile) if n_jobs <= 1 else None
    payload = run(
        corpus,
        mofgen,
        labels,
        rod_filter=not args.no_rod_filter,
        n_jobs=n_jobs,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        topofile=args.topofile,
    )
    payload = {"args": vars(args), **payload}
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{payload['n_structures']} structures -> {args.output}")
    rate = payload["agreement_rate"]
    print(f"  agreement: {f'{rate:.1%}' if rate is not None else 'n/a'}")
    for outcome, count in payload["outcomes"].items():
        print(f"  {outcome:<24} {count}")


if __name__ == "__main__":
    main()
