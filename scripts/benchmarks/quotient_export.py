"""Export the labelled quotient graphs the identifier saw, for an external identifier.

The census can say that a structure matched no library net, but not
whether the net is absent from RCSR or present and missed by the
coordination-sequence identifier. An external identifier (CrystalNets.jl)
separates the two only if it is given the SAME graph ours was given, so
that identification is isolated from deconstruction. This driver
re-deconstructs each structure and writes, per periodic component
(interpenetrated subframework):

- ``uncontracted``: caps pruned, 2-c vertices kept (the exact tier's input);
- ``contracted``: caps pruned and 2-c vertices contracted
  (``net.contract_quotient_edges``, the contracted tier's input);
- ``raw``: the cut-list graph itself, only when pruning removed something;
- for rod structures, the primary graphs above ARE the per-atom
  points-of-extension graphs, and the grouped (same-axial-height)
  points-of-extension graphs are added as ``poe_grouped_*``.

Each graph is a PeriodicGraphs.jl string, ``"3 u v a b c u v a b c ..."``
with 1-based vertices (renumbered contiguously; the mapping is not kept).
CrystalNets keeps 1-c and 2-c vertices of a graph it is given (measured:
a dangling chain on pcu comes back as an unnamed genome), so the
reduction has to be exported, not left to the external tool.

The graphs are captured, not rebuilt: ``deconstruct._unit_quotient`` is
wrapped for the duration of one call, so the exported edges are the
identifier's inputs bit for bit (including the per-component split).
PeriodicGraph is a simple graph, so parallel quotient edges collapse;
their count is recorded (``n_parallel``) - our coordination sequences
collapse them too.

Usage:
    python scripts/benchmarks/quotient_export.py MANIFEST \
        --from-census e1-2025-fixed.json --outcomes unidentified,no_mapping \
        --n-jobs 30 --checkpoint export.jsonl -o export.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _corpus import code_version  # noqa: E402
from _corpus import collect as _collect  # noqa: E402

from autografs import Autografs  # noqa: E402
from autografs import deconstruct as _deconstruct  # noqa: E402
from autografs.exceptions import AutografsError  # noqa: E402
from autografs.net import contract_quotient_edges  # noqa: E402

Edge = tuple[int, int, tuple[int, int, int]]

_WORKER: dict = {}


def periodic_graph_string(edges: Counter[Edge]) -> dict | None:
    """PeriodicGraphs.jl string of a quotient edge multiset, with counts.

    Vertices are renumbered 1..n in sorted order. Zero-voltage self-loops
    are not representable and are dropped (counted); parallel edges are
    written once (counted). ``None`` when no edge survives.
    """
    kept = sorted(
        (edge, count)
        for edge, count in edges.items()
        if count > 0 and not (edge[0] == edge[1] and tuple(edge[2]) == (0, 0, 0))
    )
    if not kept:
        return None
    vertices = sorted({v for (u, w, _), _ in kept for v in (u, w)})
    index = {vertex: i + 1 for i, vertex in enumerate(vertices)}
    tokens = ["3"]
    for (u, w, voltage), _ in kept:
        tokens += [str(index[u]), str(index[w]), *(str(int(x)) for x in voltage)]
    zero_loops = sum(
        count
        for edge, count in edges.items()
        if edge[0] == edge[1] and tuple(edge[2]) == (0, 0, 0)
    )
    return {
        "graph": " ".join(tokens),
        "n_vertices": len(vertices),
        "n_edges": len(kept),
        "n_parallel": sum(count - 1 for _, count in kept),
        "n_zero_loops": zero_loops,
    }


def parse_periodic_graph_string(text: str) -> Counter[Edge]:
    """Inverse of ``periodic_graph_string`` (3D only), 1-based vertices kept."""
    tokens = [int(token) for token in text.split()]
    if not tokens or tokens[0] != 3 or (len(tokens) - 1) % 5:
        raise ValueError("not a 3-periodic PeriodicGraphs.jl string")
    edges: Counter[Edge] = Counter()
    body = tokens[1:]
    for start in range(0, len(body), 5):
        u, v, a, b, c = body[start : start + 5]
        edges[(u, v, (a, b, c))] += 1
    return edges


def _graph_set(edges: Counter[Edge], prefix: str = "") -> dict:
    """Uncontracted, contracted and (when different) raw graph strings."""
    uncontracted = contract_quotient_edges(edges, contract=False)
    graphs = {
        f"{prefix}uncontracted": periodic_graph_string(uncontracted),
        f"{prefix}contracted": periodic_graph_string(
            contract_quotient_edges(edges, contract=True)
        ),
    }
    if Counter(edges) != uncontracted:
        graphs[f"{prefix}raw"] = periodic_graph_string(edges)
    return graphs


class _QuotientRecorder:
    """Record every ``_unit_quotient`` call made inside one deconstruction.

    Arguments are normalised through the function's signature, so the
    recorder does not depend on how deconstruct passes them.
    """

    def __enter__(self) -> _QuotientRecorder:
        self.original = _deconstruct._unit_quotient
        self.signature = inspect.signature(self.original)
        self.calls: list[tuple[dict, Counter]] = []

        def recording(*args, **kwargs):
            result = self.original(*args, **kwargs)
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            self.calls.append((dict(bound.arguments), result))
            return result

        _deconstruct._unit_quotient = recording
        return self

    def __exit__(self, *exc) -> None:
        _deconstruct._unit_quotient = self.original


def export_one(
    mofgen: Autografs, path: str | Path, fuse_parallel_bridges: bool = False
) -> dict:
    """Deconstruct one structure and export its quotient graphs."""
    record: dict = {"outcome": None, "error": None}
    start = time.perf_counter()
    try:
        with _QuotientRecorder() as recorder:
            result = mofgen.deconstruct(
                str(path), fuse_parallel_bridges=fuse_parallel_bridges
            )
    except (AutografsError, ValueError, KeyError, IndexError) as exc:
        record["outcome"] = "deconstruction_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    base = next(
        arguments for arguments, _ in recorder.calls if arguments["atoms"] is None
    )
    per_component = [
        (arguments["atoms"], edges)
        for arguments, edges in recorder.calls
        if arguments["atoms"] is not None
        and arguments["poe_vertex"] is base["poe_vertex"]
    ]
    whole = next(edges for arguments, edges in recorder.calls if arguments is base)
    if not per_component:
        per_component = [(None, whole)]
    covered: Counter = Counter()
    for _, edges in per_component:
        covered.update(edges)

    rods = list(result.rod_units)
    record.update(
        outcome="exported",
        net=list(result.net_candidates),
        topological_candidates=list(result.topological_candidates),
        tier=result.subframework_nets[0].tier if result.subframework_nets else None,
        sub_matches=[
            {"nets": sorted(matches), "tier": matches.tier}
            for matches in result.subframework_nets
        ],
        rod=bool(rods),
        n_rods=len(rods),
        primary_convention="per_atom_poe" if rods else "units",
        poe_merged=result.poe_merged,
        fold=result.n_periodic_components,
        fused_bridges=result.fused_bridges,
        n_units=len(result.units),
        components_cover_quotient=covered == whole,
    )

    grouped_maps = None
    if rods:
        atom_to_unit = base["atom_to_unit"]
        grouped_maps = _deconstruct._merged_poe_maps(
            result.structure.frac_coords,
            result.structure.lattice.matrix,
            base["unwraps"],
            rods,
            [atom_to_unit[rod.atom_indices[0]] for rod in rods],
            max(atom_to_unit.values()) + 1,
        )
        record["poe_grouping_merges"] = len(grouped_maps[0]) > len(
            set(grouped_maps[0].values())
        )
    components = []
    grouped_consistent = True
    for index, (atoms, edges) in enumerate(per_component):
        entry = {
            "component": index,
            "n_atoms": None if atoms is None else len(atoms),
            "graphs": _graph_set(edges),
        }
        if grouped_maps is not None:
            grouped = recorder.original(
                base["cuts"],
                base["atom_to_unit"],
                base["unwraps"],
                base["unit_images"],
                *grouped_maps,
                atoms=atoms,
            )
            entry["graphs"].update(_graph_set(grouped, prefix="poe_grouped_"))
            if result.poe_merged:
                identifier_saw = [
                    found
                    for arguments, found in recorder.calls
                    if arguments["atoms"] is atoms
                    and arguments["poe_vertex"] is not base["poe_vertex"]
                ]
                grouped_consistent &= bool(identifier_saw) and (
                    identifier_saw[-1] == grouped
                )
        components.append(entry)
    record["components"] = components
    if rods and result.poe_merged:
        record["poe_grouped_matches_identifier"] = grouped_consistent
    record["seconds"] = time.perf_counter() - start
    return record


def _init_worker(topofile: str | None, fuse_parallel_bridges: bool) -> None:
    _WORKER["mofgen"] = Autografs(topofile=topofile) if topofile else Autografs()
    _WORKER["fuse"] = fuse_parallel_bridges


def _run_worker(path: str) -> tuple[str, dict]:
    name = Path(path).name
    try:
        return name, export_one(_WORKER["mofgen"], path, _WORKER["fuse"])
    except Exception as error:  # noqa: BLE001 - one bad CIF must not kill a sweep
        return name, {
            "outcome": "driver_error",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(limit=3),
        }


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
    mofgen: Autografs | None = None,
    *,
    topofile: str | None = None,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    fuse_parallel_bridges: bool = False,
) -> dict:
    """Export every structure; returns the payload (records keyed by name)."""
    records = _load_checkpoint(checkpoint) if checkpoint is not None else {}
    if records:
        print(f"  resuming: {len(records)} structures already done")
    pending = [path for path in sorted(corpus) if path.name not in records]
    handle = checkpoint.open("a", encoding="utf-8") if checkpoint is not None else None
    try:
        if n_jobs > 1 and pending:
            with ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_worker,
                initargs=(topofile, fuse_parallel_bridges),
            ) as pool:
                stream = pool.map(_run_worker, [str(p) for p in pending], chunksize=1)
                for index, (name, record) in enumerate(stream, 1):
                    records[name] = record
                    _report(index, len(pending), name, record, handle)
        elif pending:
            if mofgen is None:
                _init_worker(topofile, fuse_parallel_bridges)
            else:
                _WORKER.update(mofgen=mofgen, fuse=fuse_parallel_bridges)
            for index, path in enumerate(pending, 1):
                name, record = _run_worker(str(path))
                records[name] = record
                _report(index, len(pending), name, record, handle)
    finally:
        if handle is not None:
            handle.close()
    outcomes = Counter(record["outcome"] for record in records.values())
    return {
        "benchmark": "quotient_export",
        "code": code_version(),
        "fuse_parallel_bridges": fuse_parallel_bridges,
        "n_structures": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "n_rod": sum(1 for record in records.values() if record.get("rod")),
        "structures": dict(sorted(records.items())),
    }


def _report(index: int, total: int, name: str, record: dict, handle) -> None:
    print(f"  [{index}/{total}] {name:<40} {record['outcome']}", flush=True)
    if handle is not None:
        handle.write(json.dumps({"name": name, "record": record}, default=str) + "\n")
        handle.flush()


def select_names(
    names_file: str | None, census: str | None, outcomes: str | None
) -> set[str] | None:
    """Structure names allowed by ``--names`` and ``--from-census``/``--outcomes``.

    Both filters intersect; ``None`` means unrestricted.
    """
    allowed: set[str] | None = None
    if names_file:
        allowed = {
            Path(line.strip()).name
            for line in Path(names_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    if census:
        if not outcomes:
            raise SystemExit("--from-census needs --outcomes")
        wanted = {o.strip() for o in outcomes.split(",") if o.strip()}
        payload = json.loads(Path(census).read_text(encoding="utf-8"))
        chosen = {
            name
            for name, record in payload["structures"].items()
            if record.get("outcome") in wanted
        }
        allowed = chosen if allowed is None else allowed & chosen
    return allowed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", help="directory, glob, manifest, or single CIF")
    parser.add_argument("-o", "--output", default="quotient-export.json")
    parser.add_argument("--names", default=None, help="file of structure names")
    parser.add_argument(
        "--from-census",
        default=None,
        help="driver JSON output (roundtrip/netid/rodtrip); restrict to --outcomes",
    )
    parser.add_argument(
        "--outcomes", default=None, help="comma-separated outcomes for --from-census"
    )
    parser.add_argument(
        "--fuse-parallel-bridges",
        action="store_true",
        help="deconstruct with parallel-bridge fusion (off: the graph the "
        "census identified on)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1, help="-1 uses all cores")
    parser.add_argument("--checkpoint", default=None, help="JSONL; resumes by name")
    parser.add_argument("--topofile", default=None, help="topology library override")
    args = parser.parse_args()

    corpus = _collect(args.corpus)
    allowed = select_names(args.names, args.from_census, args.outcomes)
    if allowed is not None:
        corpus = [path for path in corpus if path.name in allowed]
        print(f"  restricted to {len(corpus)} structures")
    if args.limit is not None:
        corpus = corpus[: args.limit]
    if not corpus:
        raise SystemExit(f"no structures matched {args.corpus!r}")
    n_jobs = (os.cpu_count() or 1) if args.n_jobs == -1 else args.n_jobs
    payload = run(
        corpus,
        topofile=args.topofile,
        n_jobs=n_jobs,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        fuse_parallel_bridges=args.fuse_parallel_bridges,
    )
    payload = {"args": vars(args), **payload}
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{payload['n_structures']} structures -> {args.output}")
    for outcome, count in payload["outcomes"].items():
        print(f"  {outcome:<24} {count}")


if __name__ == "__main__":
    main()
