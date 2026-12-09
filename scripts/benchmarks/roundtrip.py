"""Round-trip closure driver: deconstruct -> rebuild -> verify.

For every structure in a corpus, deconstruct it, then try to rebuild it
from its own extracted fragments on every identified net candidate,
gating the rebuild with the exact net-verification gate AND a
composition gate: verify_net proves the graph realizes the net, but a
net with interchangeable slot types can accept a fragment on the wrong
orbit, building a topologically correct framework that is not the input
material. Only a rebuild that also reproduces the experimental reduced
formula closes the loop. The per-structure outcome taxonomy is the
useful output - failures are data:

- ``closed``            rebuild passed verify_net AND reproduced the
                        experimental reduced formula
- ``closed_uncapped``   the rebuild reproduces the framework once its
                        **monotopic** units are set aside. Those are
                        pendant substituents and capping residues on
                        the metal-free (branch-point) path, and no
                        blueprint has a 1-connected slot to host them,
                        so a rebuild is short by exactly those atoms.
                        The net and every polytopic unit are right;
                        this is a scope limit, not a wrong material
- ``closed_wrong_composition``  verified rebuilds exist, but none with
                        the right formula even allowing for that -
                        topologically closed, chemically not the same
                        material (a fragment on the wrong orbit, which
                        is what this gate was added to catch)
- ``rebuild_failed``    every candidate/mapping combination was gated
- ``no_mapping``        no compatible fragment-to-slot assignment
- ``rod``               identified, but contains 1-periodic units this
                        driver does not rebuild: rods go through
                        ``Autografs.build_rod``, not the slot-type
                        mappings enumerated here
- ``unidentified``      deconstructed, but no library net matched
- ``deconstruction_failed``  with the error message

Deterministic (no sampling, sorted corpus order); machine-readable
JSON out plus a summary table on stdout.

``--max-rmsd`` is ONE threshold for both the mapping sieve and the
build's shape gate (the census ran both at 0.5). Opt-in diagnostics, all
off by default so records are unchanged: ``--mapping-log`` (one JSONL
line per attempted structure x net x mapping, the attribution of the
wrong-composition bucket), ``--save-dir``/``--save-wrongcomp`` (saved
rebuilds), ``--bond-slack`` (perception-cap sensitivity),
``--max-mappings-per-net`` (budget convergence), ``--names``.

Usage:
    python scripts/benchmarks/roundtrip.py "corpus/*.cif" -o results.json
    python scripts/benchmarks/roundtrip.py corpus_dir -o results.json --max-rmsd 0.5
    python scripts/benchmarks/roundtrip.py manifest.txt --names names.txt \\
        --mapping-log maps.jsonl --save-dir runs/rt --save-wrongcomp --bond-slack 1.1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from _corpus import code_version, restrict
from _corpus import collect as _collect
from _mapping_order import graded_indices, n_combinations

# sibling driver: the same inter-unit bond measurement, so the two
# benchmarks report the identical quantity. Imported at module level
# like _mapping_order - callers put this directory on sys.path only
# for the import, so a deferred import would not find it.
from embedding import bond_residuals
from pymatgen.core.composition import Composition

from autografs import Autografs
from autografs import deconstruct as _deconstruct
from autografs.exceptions import AlignmentError, AutografsError, NetMismatchError

# fragment-to-slot assignments tried per net candidate before giving
# up; multi-orbit nets with many interchangeable fragments explode
# combinatorially and a closure benchmark must terminate
MAX_MAPPINGS_PER_NET = 16

# the shipped bond-perception cap, frozen at import so --bond-slack
# always scales THIS value and repeated in-process runs never compound
DEFAULT_BOND_LENGTH_SLACK = _deconstruct.BOND_LENGTH_SLACK

# error text is data in the mapping log, but a verification failure can
# list every mismatched edge; bounded so one net cannot bloat the log
MAPPING_LOG_ERROR_CHARS = 300


def slot_type_label(topology, slot_type) -> str:
    """A stable name for a slot type: its orbit's lowest slot index.

    Slot types are Fragment objects with no unique name of their own;
    the lowest member index identifies the orbit within one blueprint.
    """
    return str(min(topology.mappings[slot_type]))


def candidate_mappings(
    topology,
    fragments: dict,
    max_rmsd: float | None = None,
    report: dict | None = None,
):
    """Yield fragment-per-slot-type assignments compatible by geometry.

    ``report``, when given, is filled before the first yield with what
    the per-mapping log needs and the census never recorded: ``n_total``
    (assignments before the budget), ``budget``, ``budget_hit`` and
    ``blocked`` (labels of slot types nothing fits; the sieve then
    yields nothing). With a report every slot type is sieved, so all
    the blocked ones are named; without one the sieve stops at the first,
    as it always has.

    Enumerated in graded order (see ``_mapping_order``) rather than
    ``itertools.product`` order, so the budget varies every slot type
    instead of only the last one.

    ``max_rmsd`` is the threshold the *build* will be gated at, and the
    sieve must use the same one. Sieving at the library default (0.35)
    while building at 0.5 silently reclassified structures: 95 of the
    census's 150 geometry-blocked ``no_mapping`` structures had a
    nearest fit within the build's own gate and were never attempted.

    A **2-connected slot type may be assigned nothing**. That is a
    library capability (an emptied slot's two neighbours bond directly,
    with the periodic offset chained through it) and it is what
    edge-decorated nets require in practice -- HKUST-1 builds on
    ``tbo`` with its 96 two-connected slots empty. Not offering it made
    this driver's ``no_mapping`` bucket measure the driver: 458 corpus
    structures, 9.4% of the whole set, had *every* blocked slot type
    2-connected, so the benchmark refused to attempt a build that the
    library can perform. Most reach this state by being identified on
    the contracted tier, where the net is named only after its
    2-connected slots are contracted away -- so the blueprint that
    matched has slots the deconstruction never produces, by
    construction.

    ``None`` is appended **last**, after any fragment that does fit, so
    the graded enumeration still tries a real decoration first and the
    first combination is unchanged. Emptying a slot is a fallback, not
    a preference, and results that did not need it are unaffected.
    """
    slot_types = list(topology.mappings)
    threshold = {} if max_rmsd is None else {"max_rmsd": max_rmsd}
    options: list[list] = []
    blocked: list[str] = []
    for slot_type in slot_types:
        fitting: list = [
            fragment
            for fragment in fragments.values()
            if fragment.has_compatible_symmetry(slot_type, **threshold)
        ]
        if len(slot_type.atoms.indices_from_symbol("X")) == 2:
            fitting.append(None)
        if not fitting:
            if report is None:
                return
            blocked.append(slot_type_label(topology, slot_type))
        options.append(fitting)
    if blocked:
        report.update(  # type: ignore[union-attr]
            n_total=0, budget=MAX_MAPPINGS_PER_NET, budget_hit=False, blocked=blocked
        )
        return
    sizes = [len(fitting) for fitting in options]
    total = n_combinations(sizes)
    if report is not None:
        report.update(
            n_total=total,
            budget=MAX_MAPPINGS_PER_NET,
            budget_hit=total > MAX_MAPPINGS_PER_NET,
            blocked=[],
        )
    if total > MAX_MAPPINGS_PER_NET:
        print(
            f"    [!] {topology.name}: {total} compatible assignments, "
            f"trying the {MAX_MAPPINGS_PER_NET} nearest the first choice"
        )
    for indices in graded_indices(sizes, MAX_MAPPINGS_PER_NET):
        combo = [option[index] for option, index in zip(options, indices, strict=True)]
        yield dict(zip(slot_types, combo, strict=True))


def uncapped_composition(result) -> tuple[str | None, str | None]:
    """(reduced formula without the monotopic units, their formula).

    A ``cap`` unit is an organic unit of external degree 1 - a pendant
    substituent or capping residue, found on the metal-free
    branch-point path. No blueprint carries a 1-connected slot, so a
    rebuild is short by exactly those atoms however well the net and
    every polytopic unit match; scoring that as "chemically not the
    same material" conflates a scope limit with the wrong-orbit
    assignment the composition gate exists to catch.

    (Metal-bound solvent is *not* a cap: the metal-oxo rule clusters
    C-free metal-bound atoms into the node, so a capped MOF round-trips
    with its full formula and never reaches this path.)

    Returns ``(None, None)`` when the structure has no cap units.
    """
    cap_atoms = [
        index
        for unit in result.units
        if unit.kind == "cap"
        for index in unit.atom_indices
    ]
    if not cap_atoms:
        return None, None
    structure = result.structure
    caps = Composition(Counter(structure[index].specie.symbol for index in cap_atoms))
    kept = Counter(
        site.specie.symbol
        for index, site in enumerate(structure)
        if index not in set(cap_atoms)
    )
    if not kept:
        return None, caps.reduced_formula
    return Composition(kept).reduced_formula, caps.reduced_formula


def _geometry(framework, result) -> dict:
    """Packing and closure of a rebuild, against the experimental cell.

    ``volume_ratio`` is per-atom and divided by the interpenetration
    fold, so it is invariant to supercell choice and compares a single
    net against a catenated crystal. It is the quantity the embedding
    relaxation of #174 moves; ``bond_residual`` is what that movement
    costs. Reported together because the trade between them is the
    whole point - either one alone is misleading.
    """
    built = framework.structure
    experimental = result.structure
    fold = result.n_periodic_components
    return {
        "volume_ratio": (built.volume / len(built))
        / (experimental.volume / len(experimental) * fold),
        "min_contact": framework.min_contact(),
        "bond_residual": bond_residuals(framework),
        "empty_slots": sorted(framework.graph.graph.get("empty_slots", ())),
        # under relax_embedding: the EFFECTIVE freedom after empty-slot
        # pinning, which candidate the closure guard kept, and the
        # per-candidate worst-bond scores. Recorded so the relaxation
        # analysis can stratify on what the build actually did rather
        # than on the blueprint's own n_free -- the variable that
        # misattributed 105 never-ran builds to the guard.
        "relaxation": framework.graph.graph.get("relaxation"),
    }


def gate_outcome(exc: AutografsError) -> str:
    """Which gate refused a mapping, for the per-mapping log.

    The max_rmsd gate's message is the only thing telling it apart from
    the other AlignmentErrors (arm-count and empty-slot refusals, which
    are ``build_error``); verify_net raises NetMismatchError.
    """
    if isinstance(exc, NetMismatchError):
        return "verification_failed"
    if isinstance(exc, AlignmentError) and "exceed max_rmsd=" in str(exc):
        return "shape_gated"
    return "build_error"


def _save_framework(framework, directory: Path, name: str) -> dict:
    """``Framework.save`` to ``directory/<name>.json``; a failure is data."""
    path = directory / f"{name}.json"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        framework.save(path)
    except Exception as exc:  # noqa: BLE001 - a failed save must not lose the record
        return {"save_error": f"{type(exc).__name__}: {exc}"}
    return {"saved": str(path)}


def _log_entry(base: dict, net: str, topology, sieve: dict, attempt, mappings) -> dict:
    """One per-mapping log line; outcome fields are filled after the build."""
    return {
        **base,
        "net": net,
        "n_mappings_total": sieve.get("n_total"),
        "budget": sieve.get("budget"),
        "budget_hit": sieve.get("budget_hit"),
        "attempt": attempt,
        "mapping": None
        if mappings is None
        else {
            slot_type_label(topology, slot_type): None if unit is None else unit.name
            for slot_type, unit in mappings.items()
        },
        "blocked_slot_types": sieve.get("blocked", []),
        "outcome": None,
        "error": None,
        "built_formula": None,
        "composition": None,
    }


def roundtrip_one(
    mofgen: Autografs,
    source,
    max_rmsd: float,
    relax_embedding: bool = False,
    _fused=None,
    *,
    name: str | None = None,
    mapping_log: list | None = None,
    save_dir: Path | None = None,
    save_wrongcomp: bool = False,
) -> dict:
    """Deconstruct one structure and attempt the verified rebuild.

    ``_fused`` is the internal recursion handle for the parallel-bridge
    fallback: a pre-computed fused Deconstruction to attempt instead of
    deconstructing again (and a guard against a second fallback).

    ``mapping_log``, when a list, receives one dict per attempted (net,
    mapping) and one per sieve-rejected net, so the wrong-composition
    bucket can be attributed to capacity (``budget_hit``), gates, or
    orbit assignment. ``save_dir`` saves the closing rebuild to
    ``save_dir/<arm>/<name>.json`` (arm ``fixed`` or ``relaxed``) and,
    with ``save_wrongcomp``, a ``closed_wrong_composition`` structure's
    first verified rebuild to ``save_dir/<arm>-wrongcomp/``. None of
    these changes the outcome; ``saved`` is recorded only when saving.
    """
    record: dict = {"outcome": None, "net": None, "tier": None, "error": None}
    t0 = time.perf_counter()
    if name is None:
        name = (
            Path(source).name if isinstance(source, (str, os.PathLike)) else "structure"
        )
    arm = "relaxed" if relax_embedding else "fixed"
    _already_fused = _fused is not None
    if _already_fused:
        result = _fused
    else:
        try:
            result = mofgen.deconstruct(source)
        except (AutografsError, ValueError, KeyError, IndexError) as exc:
            record["outcome"] = "deconstruction_failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["seconds"] = time.perf_counter() - t0
            return record
    record["n_fragments"] = len(result.fragments)
    record["fold"] = result.n_periodic_components
    record["guests"] = result.guest_formulas
    if result.net_candidates:
        record["net"] = result.net_candidates
        record["tier"] = result.subframework_nets[0].tier
    if result.rod_units:
        # out of scope for *this* driver, not for the pipeline: rods
        # build through Autografs.build_rod (#158/#168/#173), which
        # takes a RodFragment and a run rather than the slot-type
        # mappings this round trip enumerates
        record["outcome"] = "rod" if result.net_candidates else "unidentified"
        record["seconds"] = time.perf_counter() - t0
        return record
    if not result.net_candidates:
        record["outcome"] = "unidentified"
        record["seconds"] = time.perf_counter() - t0
        return record
    experimental_formula = result.structure.composition.reduced_formula
    uncapped_formula, cap_formula = uncapped_composition(result)
    record["caps"] = cap_formula
    log_base = {
        "structure": name,
        "arm": arm,
        "pass": "fused" if _already_fused else "standard",
        "tier": record["tier"],
        "poe_merged": result.poe_merged,
        "target_formula": experimental_formula,
        "uncapped_target_formula": uncapped_formula,
    }
    wrong_framework = None
    saw_mapping = False
    saw_verified = False
    saw_uncapped = False
    for net in result.net_candidates:
        topology = mofgen.topologies[net]
        sieve: dict | None = {} if mapping_log is not None else None
        for attempt, mappings in enumerate(
            candidate_mappings(topology, result.fragments, max_rmsd, sieve)
        ):
            saw_mapping = True
            entry: dict | None = None
            if mapping_log is not None:
                entry = _log_entry(
                    log_base, net, topology, sieve or {}, attempt, mappings
                )
                mapping_log.append(entry)
            try:
                framework = mofgen.build(
                    topology,
                    mappings=mappings,
                    max_rmsd=max_rmsd,
                    verify_net=True,
                    relax_embedding=relax_embedding,
                )
            except AutografsError as exc:
                if entry is not None:
                    entry["outcome"] = gate_outcome(exc)
                    entry["error"] = f"{type(exc).__name__}: {exc}"[
                        :MAPPING_LOG_ERROR_CHARS
                    ]
                continue
            saw_verified = True
            # the reduced formula is invariant to supercell choice and
            # interpenetration fold, so it compares across cells
            built_formula = framework.structure.composition.reduced_formula
            uncapped_match = (
                uncapped_formula is not None and built_formula == uncapped_formula
            )
            if entry is not None:
                entry["outcome"] = "verified"
                entry["built_formula"] = built_formula
                entry["composition"] = (
                    "match"
                    if built_formula == experimental_formula
                    else "uncapped"
                    if uncapped_match
                    else "wrong"
                )
            if built_formula == experimental_formula:
                record["outcome"] = "closed"
                record["rebuilt_net"] = net
                record.update(_geometry(framework, result))
                if save_dir is not None:
                    record.update(_save_framework(framework, save_dir / arm, name))
                record["seconds"] = time.perf_counter() - t0
                return record
            if uncapped_match:
                # everything but the monotopic units: no blueprint has a
                # 1-connected slot for those, so keep looking for a full
                # match and fall back to this if none turns up
                saw_uncapped = True
                record["rebuilt_net"] = net
            elif save_dir is not None and save_wrongcomp and wrong_framework is None:
                # right topology, wrong material: kept only to be saved
                wrong_framework = framework
            # else: right topology, wrong material - keep trying
        if mapping_log is not None and sieve and sieve.get("blocked"):
            entry = _log_entry(log_base, net, topology, sieve, None, None)
            entry["outcome"] = "sieve_rejected"
            mapping_log.append(entry)
    if saw_uncapped:
        record["outcome"] = "closed_uncapped"
    elif saw_verified:
        record["outcome"] = "closed_wrong_composition"
        if wrong_framework is not None and save_dir is not None:
            record.update(
                _save_framework(wrong_framework, save_dir / f"{arm}-wrongcomp", name)
            )
    elif saw_mapping:
        record["outcome"] = "rebuild_failed"
    else:
        record["outcome"] = "no_mapping"
        # fallback convention, mirroring the grouped-PoE tier: when the
        # standard units admit no mapping, retry with parallel ditopic
        # bridges fused into composite units - the dominant no_mapping
        # mechanism is a doubled node the identifier reads at single
        # multiplicity. A structure the standard convention answers
        # never reaches this branch.
        if not _already_fused:
            try:
                fused_result = mofgen.deconstruct(source, fuse_parallel_bridges=True)
            except (AutografsError, ValueError, KeyError, IndexError):
                fused_result = None
            if fused_result is not None and fused_result.fused_bridges:
                fused_record = roundtrip_one(
                    mofgen,
                    source,
                    max_rmsd,
                    relax_embedding,
                    _fused=fused_result,
                    name=name,
                    mapping_log=mapping_log,
                    save_dir=save_dir,
                    save_wrongcomp=save_wrongcomp,
                )
                if fused_record["outcome"] != "no_mapping":
                    fused_record["fused_bridges"] = fused_result.fused_bridges
                    return fused_record
    record["seconds"] = time.perf_counter() - t0
    return record


# one Autografs per worker process: the topology library costs seconds
# to load and is read-only during a run, so it is built once in the
# initializer rather than per structure
_WORKER: dict = {}


def _init_worker(
    topofile: str | None,
    max_rmsd: float,
    relax: bool,
    min_free_displacements: int | None = None,
    options: dict | None = None,
) -> None:
    _WORKER["mofgen"] = Autografs(topofile=topofile)
    _WORKER["max_rmsd"] = max_rmsd
    _WORKER["relax"] = relax
    _set_threshold(min_free_displacements)
    _apply_options(options)


def _set_threshold(min_free_displacements: int | None) -> None:
    """Override ``alignment.MIN_FREE_DISPLACEMENTS`` in this process.

    The threshold is a module constant read at build time, so it has to
    be set in EVERY worker process (a spawned worker does not inherit
    the parent's module state) -- the same lever the mechanism tests'
    ``single_parameter_relaxation`` fixture pulls.
    """
    if min_free_displacements is not None:
        from autografs import alignment

        alignment.MIN_FREE_DISPLACEMENTS = min_free_displacements


def _apply_options(options: dict | None) -> None:
    """Install the opt-in run options in this process.

    ``bond_slack`` scales the shipped ``deconstruct.BOND_LENGTH_SLACK``
    and ``max_mappings`` replaces ``MAX_MAPPINGS_PER_NET``. Both are
    module constants read at call time, so like the displacement
    threshold they are set in every worker initialiser as well as the
    parent. A key left at None touches nothing.
    """
    global MAX_MAPPINGS_PER_NET
    options = dict(options or {})
    _WORKER["options"] = options
    if options.get("bond_slack") is not None:
        _deconstruct.BOND_LENGTH_SLACK = (
            DEFAULT_BOND_LENGTH_SLACK * options["bond_slack"]
        )
    if options.get("max_mappings") is not None:
        MAX_MAPPINGS_PER_NET = options["max_mappings"]


def _restore_options(previous: tuple[float, int]) -> None:
    """Put back the constants ``_apply_options`` may have changed.

    Only the parent needs this: a serial in-process run (the tests, a
    notebook) must not leak a scaled bond cap into the next call.
    """
    global MAX_MAPPINGS_PER_NET
    _deconstruct.BOND_LENGTH_SLACK, MAX_MAPPINGS_PER_NET = previous


def _run_worker(path: str) -> tuple[str, dict]:
    """Round-trip one structure in a worker; never raises.

    A corpus-scale sweep must not lose 4000 results to one pathological
    CIF, and an unexpected exception is itself data - it becomes a
    ``driver_error`` outcome rather than a traceback that kills the run.

    Mapping-log entries ride back on the record under ``_mapping_log``
    and the parent pops them before the record is stored: only the
    parent writes the log, since workers appending to one file could
    interleave lines.
    """
    name = Path(path).name
    options = _WORKER.get("options") or {}
    entries: list | None = [] if options.get("mapping_log") else None
    save_dir = options.get("save_dir")
    try:
        record = roundtrip_one(
            _WORKER["mofgen"],
            path,
            _WORKER["max_rmsd"],
            _WORKER["relax"],
            name=name,
            mapping_log=entries,
            save_dir=None if save_dir is None else Path(save_dir),
            save_wrongcomp=bool(options.get("save_wrongcomp")),
        )
    except Exception as exc:  # noqa: BLE001 - deliberate: see docstring
        record = {
            "outcome": "driver_error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    if entries is not None:
        record["_mapping_log"] = entries
    return name, record


def _open_mapping_log(path: Path, done: set[str]):
    """Open the per-mapping log so it agrees with the checkpoint.

    The parent writes a structure's log lines just before its checkpoint
    line, so a run killed between the two leaves lines for a structure
    that will run again. On resume only lines of checkpointed structures
    are kept (truncated lines dropped); a fresh run starts the log empty.
    """
    kept: list[str] = []
    if done and path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(entry, dict) and entry.get("structure") in done:
                    kept.append(json.dumps(entry, default=str))
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    staging.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    os.replace(staging, path)
    return path.open("a", encoding="utf-8")


def _load_checkpoint(path: Path) -> dict:
    """Read a JSONL checkpoint into ``{name: record}``.

    Truncated trailing lines (a killed run mid-write) are dropped
    rather than fatal.
    """
    records: dict = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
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
    max_rmsd: float = 0.5,
    *,
    relax_embedding: bool = False,
    topofile: str | None = None,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    min_free_displacements: int | None = None,
    bond_slack: float | None = None,
    max_mappings: int | None = None,
    mapping_log: Path | None = None,
    save_dir: Path | None = None,
    save_wrongcomp: bool = False,
    args: dict | None = None,
) -> dict:
    """Round-trip every structure; returns the results payload.

    ``min_free_displacements`` overrides ``alignment.MIN_FREE_DISPLACEMENTS``
    in every worker: at 1 the relaxed arm is *unthresholded* (single-
    parameter nets move), which is the evidence run for the shipped
    constant of 2, not a build anyone should report.

    Opt-in options, all off by default so the records are unchanged:
    ``bond_slack`` multiplies the shipped ``deconstruct.BOND_LENGTH_SLACK``
    (the bond-perception cap) in this process and every worker;
    ``max_mappings`` replaces ``MAX_MAPPINGS_PER_NET`` (a cap-convergence
    check); ``mapping_log`` writes one JSONL line per attempted
    (structure, net, mapping) and per sieve-rejected net; ``save_dir`` /
    ``save_wrongcomp`` save rebuilds (see ``roundtrip_one``). ``args`` is
    the CLI's argument list, recorded in the header.

    Deterministic in sorted corpus order regardless of ``n_jobs`` - the
    results are keyed by structure name, so worker completion order
    does not reach the output.

    ``mofgen`` is used only by the serial path; workers build their own
    (an Autografs does not survive pickling to a spawned process, and
    the library load is why they are built in an initializer rather
    than per structure).
    """
    records = _load_checkpoint(checkpoint) if checkpoint is not None else {}
    if records:
        print(f"  resuming: {len(records)} structures already done")
    pending = [path for path in sorted(corpus) if path.name not in records]
    options = {
        "bond_slack": bond_slack,
        "max_mappings": max_mappings,
        "mapping_log": mapping_log is not None,
        "save_dir": None if save_dir is None else str(save_dir),
        "save_wrongcomp": save_wrongcomp,
    }
    previous = (_deconstruct.BOND_LENGTH_SLACK, MAX_MAPPINGS_PER_NET)
    # the parent too: the serial path deconstructs here, and the header
    # records the value actually in force
    _apply_options(options)
    header = {
        "bond_slack_factor": bond_slack,
        "bond_length_slack": _deconstruct.BOND_LENGTH_SLACK,
        "max_mappings_per_net": MAX_MAPPINGS_PER_NET,
        "mapping_log": None if mapping_log is None else str(mapping_log),
        "save_dir": options["save_dir"],
        "save_wrongcomp": save_wrongcomp,
    }
    handle = checkpoint.open("a", encoding="utf-8") if checkpoint is not None else None
    log_handle = (
        _open_mapping_log(mapping_log, set(records))
        if mapping_log is not None
        else None
    )
    try:
        if n_jobs > 1 and pending:
            executor = ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_worker,
                initargs=(
                    topofile,
                    max_rmsd,
                    relax_embedding,
                    min_free_displacements,
                    options,
                ),
            )
            with executor:
                stream = executor.map(
                    _run_worker, [str(path) for path in pending], chunksize=1
                )
                for index, (name, record) in enumerate(stream, 1):
                    records[name] = record
                    _report(index, len(pending), name, record, handle, log_handle)
        elif pending:
            if mofgen is None:
                _init_worker(
                    topofile, max_rmsd, relax_embedding, min_free_displacements, options
                )
            else:
                _WORKER.update(mofgen=mofgen, max_rmsd=max_rmsd, relax=relax_embedding)
                _set_threshold(min_free_displacements)
            for index, path in enumerate(pending, 1):
                name, record = _run_worker(str(path))
                records[name] = record
                _report(index, len(pending), name, record, handle, log_handle)
    finally:
        for open_handle in (handle, log_handle):
            if open_handle is not None:
                open_handle.close()
        _restore_options(previous)
    outcomes = Counter(record["outcome"] for record in records.values())
    return {
        "benchmark": "roundtrip",
        "code": code_version(),
        "args": args,
        "max_rmsd": max_rmsd,
        "relax_embedding": relax_embedding,
        "min_free_displacements": min_free_displacements,
        **header,
        "n_structures": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "structures": dict(sorted(records.items())),
    }


def _report(
    index: int, total: int, name: str, record: dict, handle, log_handle=None
) -> None:
    # popped before the record is stored or checkpointed: the log lines
    # are a separate file, and the record must stay exactly as without it
    entries = record.pop("_mapping_log", None)
    if log_handle is not None and entries:
        for entry in entries:
            log_handle.write(json.dumps(entry, default=str) + "\n")
        log_handle.flush()
    print(f"  [{index}/{total}] {name:<40} {record['outcome']}", flush=True)
    if handle is not None:
        handle.write(json.dumps({"name": name, "record": record}) + "\n")
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", help="directory, glob, or single CIF")
    parser.add_argument("-o", "--output", default="roundtrip.json")
    parser.add_argument("--max-rmsd", type=float, default=0.5)
    parser.add_argument(
        "--relax-embedding",
        action="store_true",
        help="rebuild with embedding relaxation (#174): symmetry-allowed "
        "slot displacements + anchor-direction objective",
    )
    parser.add_argument(
        "--min-free-displacements",
        type=int,
        default=None,
        help="override alignment.MIN_FREE_DISPLACEMENTS in every worker "
        "(1 = unthresholded relaxation, the evidence run for the shipped 2)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="round-trip only the first N"
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="worker processes (default 1; -1 uses all cores)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="JSONL file of finished structures; resumes from it if present",
    )
    parser.add_argument("--topofile", default=None, help="topology library override")
    parser.add_argument(
        "--names",
        default=None,
        help="file of structure names (census record keys or their stems), one "
        "per line: round-trip only those (applied before --limit)",
    )
    parser.add_argument(
        "--bond-slack",
        type=float,
        default=None,
        metavar="FACTOR",
        help="multiply deconstruct.BOND_LENGTH_SLACK (the bond-perception cap, "
        f"shipped {DEFAULT_BOND_LENGTH_SLACK}) by FACTOR in this process and "
        "every worker; recorded in the header",
    )
    parser.add_argument(
        "--max-mappings-per-net",
        type=int,
        default=None,
        help=f"mapping budget per net candidate (default {MAX_MAPPINGS_PER_NET}); "
        "raise it for a cap-convergence check",
    )
    parser.add_argument(
        "--mapping-log",
        default=None,
        metavar="PATH",
        help="JSONL, one line per attempted (structure, net, mapping) and per "
        "sieve-rejected net: tier, mapping, gate outcome, built vs target "
        "formula, budget hit, mappings before sampling",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        metavar="DIR",
        help="Framework.save every closed rebuild to DIR/<arm>/<structure>.json "
        "(arm fixed or relaxed)",
    )
    parser.add_argument(
        "--save-wrongcomp",
        action="store_true",
        help="with --save-dir, also save each closed_wrong_composition "
        "structure's first verified rebuild under DIR/<arm>-wrongcomp/",
    )
    args = parser.parse_args()
    if args.save_wrongcomp and args.save_dir is None:
        parser.error("--save-wrongcomp needs --save-dir")

    corpus = _collect(args.corpus)
    if args.names is not None:
        corpus = restrict(corpus, args.names)
    if args.limit is not None:
        corpus = corpus[: args.limit]
    if not corpus:
        raise SystemExit(f"no structures matched {args.corpus!r}")
    n_jobs = os.cpu_count() or 1 if args.n_jobs == -1 else args.n_jobs
    payload = run(
        corpus,
        max_rmsd=args.max_rmsd,
        relax_embedding=args.relax_embedding,
        topofile=args.topofile,
        n_jobs=n_jobs,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        min_free_displacements=args.min_free_displacements,
        bond_slack=args.bond_slack,
        max_mappings=args.max_mappings_per_net,
        mapping_log=Path(args.mapping_log) if args.mapping_log else None,
        save_dir=Path(args.save_dir) if args.save_dir else None,
        save_wrongcomp=args.save_wrongcomp,
        args={"argv": sys.argv[1:], **vars(args)},
    )
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{payload['n_structures']} structures -> {args.output}")
    for outcome, count in payload["outcomes"].items():
        print(f"  {outcome:<24} {count}")


if __name__ == "__main__":
    main()
