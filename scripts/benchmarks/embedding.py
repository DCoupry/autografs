"""Compare a net's idealized embedding proportions against real crystals.

A build places every SBU at its blueprint slot centre and only ever
varies the cell's free parameters, so the *relative* placement of units
is whatever the net's idealized (maximum-symmetry, near-equal-edge)
embedding chose. For a real material that can be off, and no choice of
cell can repair a proportion.

This driver measures the gap, without needing a build. For a structure
and the library net it identifies as, both embeddings are reduced to
their **contracted quotient graph** (caps pruned, ditopic linkers and
blueprint edge centers contracted away, so the two are comparable
however they are decorated) and every edge gets a dimensionless
*reduced length*

    lambda = d / (fold * V_cell / n_vertices) ** (1/3)

- ``d``          straight-line distance between the two endpoint
                 centres, through the edge's periodic image;
- ``V/n``        cell volume per surviving vertex, the natural length
                 unit of the embedding;
- ``fold``       interpenetration, so catenated frameworks are compared
                 as the single nets they are.

lambda is invariant under uniform scaling *and* under supercell choice
(V and n scale together), which is what makes an idealized blueprint
and a real crystal in an unrelated setting directly comparable. The
two multisets need not be the same size - one cell may be a multiple of
the other - so they are compared on a normalized rank axis.

Two numbers come out:

- **size**   ``mean(lambda_real) / mean(lambda_ideal) - 1``. The
             embedding packs the same net at a different density than
             the real material. Because a build fixes ``d`` by closing
             bonds, this predicts the built cell volume error directly:
             ``V_built / V_real = (lambda_real / lambda_ideal) ** 3``.
- **shape**  the same comparison after dividing each multiset by its
             own mean: the spread a single scale factor *cannot* fix.

``--rebuild`` additionally builds each structure from its own harvested
fragments (gated by exact net verification) and records the realized
cell, closing the loop on the volume-ratio prediction above. Coverage
is much lower than the measurement itself - most structures have no
compatible fragment-to-slot mapping - so it is off by default. A
2-connected slot type that no harvested fragment fits is rebuilt
**empty** (#179), which is what brings the edge-decorated nets
(``tbo``-class) into scoring range at all.

``--built-dir DIR --arm ARM`` measures the **built** side instead
(round-7 item I13): every framework saved at ``DIR/ARM/<name>.json``
is reduced to its contracted quotient graph from the per-atom slot
provenance, and its reduced lengths are compared with the real
structure's (``built_vs_real``) and with the blueprint's idealized
embedding (``built_vs_ideal``), per structure and by crystal system.
That makes the "a build keeps the ideal proportions and shortens the
edges" reading a measurement rather than an inference from
``size_ratio``: ``built_vs_ideal`` is the proportion the build
actually realized, ``edge_length_ratio`` the absolute edge length it
closed at. The positional corpus spec is then only where the real CIFs
are found, by structure name.

Deterministic (no sampling, sorted corpus order); machine-readable JSON
out plus a summary table on stdout.

Usage:
    python scripts/benchmarks/embedding.py "corpus/*.cif" -o embedding.json
    python scripts/benchmarks/embedding.py corpus_dir --rebuild --limit 200
    python scripts/benchmarks/embedding.py manifest.txt --built-dir saved \\
        --arm fixed --n-jobs 30 --checkpoint built-fixed.jsonl -o built-fixed.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from _corpus import code_version
from _corpus import collect as _collect
from _mapping_order import graded_indices, n_combinations

from autografs import Autografs
from autografs.exceptions import AutografsError
from autografs.net import contract_quotient_edges, topology_quotient_edges

# normalized ranks at which the two reduced-length distributions are
# compared; offset from 0 and 1 so a grid point never lands exactly on
# a step boundary of either multiset
RANK_GRID = (np.arange(101) + 0.5) / 101.0

# fragment-to-slot assignments tried per net candidate under --rebuild
MAX_MAPPINGS_PER_NET = 8


def reduced_lengths(
    centers: dict[int, np.ndarray],
    edges: Counter,
    matrix: np.ndarray,
    volume: float,
    fold: int = 1,
) -> np.ndarray | None:
    """Sorted reduced edge lengths of one embedding.

    Parameters
    ----------
    centers : dict[int, np.ndarray]
        Fractional position of every quotient vertex, keyed as in
        ``edges``. Vertices contracted away are simply never read.
    edges : Counter
        Labeled quotient graph, uncontracted.
    matrix : np.ndarray
        (3, 3) cell matrix the fractional centres refer to.
    volume : float
        Cell volume, Angstrom^3.
    fold : int, optional
        Interpenetration fold; the vertex count is divided by it so a
        catenated structure is measured as the single net it repeats.

    Returns
    -------
    np.ndarray or None
        Ascending reduced lengths, one entry per contracted edge
        (multiplicities included), or None when nothing survives
        contraction (a pure cycle, or an empty graph).
    """
    contracted = contract_quotient_edges(edges)
    if not contracted:
        return None
    vertices = {node for edge in contracted for node in edge[:2]}
    reference = (fold * volume / len(vertices)) ** (1.0 / 3.0)
    lengths: list[float] = []
    for (node_a, node_b, voltage), multiplicity in contracted.items():
        if node_a not in centers or node_b not in centers:
            return None
        delta = (
            centers[node_a] - centers[node_b] - np.asarray(voltage, dtype=float)
        ) @ matrix
        lengths.extend([float(np.linalg.norm(delta))] * multiplicity)
    return np.sort(np.asarray(lengths)) / reference


def _on_rank_grid(values: np.ndarray) -> np.ndarray:
    """Sample an ascending multiset at RANK_GRID by nearest rank.

    Two embeddings of the same net have edge multiplicities in a fixed
    ratio (one cell is a multiple of the other), so sampling both on a
    normalized rank axis lines their orbits up whatever the cell
    choice. Nearest rank, not interpolation: a step between two edge
    orbits is real structure, not something to smooth over.
    """
    index = np.minimum((RANK_GRID * len(values)).astype(int), len(values) - 1)
    return values[index]


def compare(real: np.ndarray, ideal: np.ndarray) -> dict:
    """Size and shape mismatch between two reduced-length multisets."""
    real_grid = _on_rank_grid(real)
    ideal_grid = _on_rank_grid(ideal)
    size = float(real.mean() / ideal.mean())
    shape = (real_grid / real.mean()) / (ideal_grid / ideal.mean())
    return {
        "size_ratio": size,
        "size_error": abs(size - 1.0),
        "shape_error": float(np.abs(shape - 1.0).max()),
        "predicted_volume_ratio": size**3,
        "mean_lambda_real": float(real.mean()),
        "mean_lambda_ideal": float(ideal.mean()),
        "n_edges_real": int(len(real)),
        "n_edges_ideal": int(len(ideal)),
    }


# fractional centres are rounded to this many decimals before wrapping,
# matching autografs.net._WRAP_DECIMALS: a unit sitting exactly on a
# cell boundary (a node on a special position, which is the common case
# in a high-symmetry net) must wrap to the same side the quotient
# graph's voltages were measured against
_WRAP_DECIMALS = 6


def real_centers(result) -> dict[int, np.ndarray]:
    """Home-cell heavy-atom centroid of every building unit, fractional.

    Hydrogens are left out: they hang off a linker asymmetrically and
    would shift its centre away from the ring the blueprint slot sits
    on. Each unit is unwrapped onto its own first heavy atom (its
    first atom when it has none) before averaging, so a unit
    straddling a cell boundary keeps its shape,
    then the centroid is wrapped back into the home cell - the gauge
    ``deconstruct`` measured the quotient voltages in, so a centre and
    a voltage compose into the right periodic image.
    """
    structure = result.structure
    frac = np.asarray(structure.frac_coords)
    centers: dict[int, np.ndarray] = {}
    for index, unit in enumerate(result.units):
        heavy = [
            i for i in unit.atom_indices if structure[i].specie.symbol != "H"
        ] or unit.atom_indices
        block = frac[heavy]
        block = block - np.round(block - block[0])
        centroid = np.round(block.mean(axis=0), _WRAP_DECIMALS)
        centers[index] = centroid - np.floor(centroid)
    return centers


def recipe_centers(result) -> dict[int, np.ndarray] | None:
    """All-atom unit centroids in the gauge the quotient voltages use.

    ``Deconstruction.blueprint.centers``: each unit unwrapped along its
    own bond graph and shifted by the same home image ``deconstruct``
    measured every voltage against. ``real_centers`` instead unwraps a
    unit onto its first heavy atom by minimum image, which breaks for a unit
    reaching more than half a cell from that atom; measured on CoRE MOF
    2025 c8ce01524d2 (kgd), a Cd node centre moved 0.857 of b and the
    contracted reduced lengths went from 1.07-1.30 to 0.78-2.32. Opt-in
    for the no-build measurement (``--recipe-centers``) so existing
    results reproduce; always used by ``--built-dir``. None for rod
    structures, whose recipe indexes the raw partition.
    """
    blueprint = getattr(result, "blueprint", None)
    if blueprint is None or result.rod_units:
        return None
    return {
        index: np.asarray(center, dtype=float)
        for index, center in enumerate(blueprint.centers)
        if center is not None
    }


def blueprint_centers(topology) -> dict[int, np.ndarray]:
    """Slot centres (dummy centroid), fractional - where a build puts
    the SBU it maps onto that slot."""
    centers: dict[int, np.ndarray] = {}
    for index, slot in enumerate(topology.slots):
        dummies = [i for i, site in enumerate(slot.atoms) if site.specie.symbol == "X"]
        cart = slot.atoms.cart_coords[dummies]
        centers[index] = topology.cell.get_fractional_coords(cart).mean(axis=0)
    return centers


def _candidate_mappings(topology, fragments):
    """Fragment-per-slot-type assignments compatible by geometry.

    A 2-connected slot type that *nothing* fits is offered as **empty**
    (#179) rather than abandoning the net. That is not a fallback of
    convenience: many blueprints subdivide their edges with
    2-connected centers the real material does not have - HKUST-1
    bonds its paddlewheels straight onto BTC while ``tbo`` decorates
    every edge - and an absent decoration is exactly what a
    contracted-tier identification means. Without this, the whole
    edge-decorated family (``tbo``-class, and the ``n_free`` 3-5 nets
    that carry the free proportions #174 is about) can never rebuild
    faithfully inside the benchmark, so relaxation has nothing real to
    be scored against.

    Emptying is offered only where nothing fits, never as an extra
    option alongside a fitting fragment: it would multiply the
    combination count for nets that already build, and a decoration
    the material *does* have should be placed.

    Enumerated in graded order (see ``_mapping_order``) rather than
    ``itertools.product`` order, so the budget varies every slot type
    instead of only the last one.
    """
    slot_types = list(topology.mappings)
    options = []
    for slot_type in slot_types:
        fitting = [
            f for f in fragments.values() if f.has_compatible_symmetry(slot_type)
        ]
        if not fitting:
            if len(slot_type.atoms.indices_from_symbol("X")) != 2:
                return  # only 2-connected slots may be emptied
            fitting = [None]
        options.append(fitting)
    sizes = [len(fitting) for fitting in options]
    for indices in graded_indices(sizes, MAX_MAPPINGS_PER_NET):
        combo = [option[index] for option, index in zip(options, indices, strict=True)]
        yield dict(zip(slot_types, combo, strict=True))


def is_buildable(topology, fragments) -> bool:
    """Would the forward pipeline even attempt this structure?

    The population that matters for #174 is the one that *builds* -
    right topology, right composition, wrong packing. A structure whose
    units cannot be placed on the blueprint's slots at all fails for an
    unrelated reason (a square-planar node measured against a
    tetrahedral dia slot) and its reduced lengths say nothing about the
    embedding. Same geometric test the builder applies, before any cell
    work - including the empty-slot option for undecorated edges.
    """
    return next(_candidate_mappings(topology, fragments), None) is not None


def bond_residuals(framework) -> dict:
    """Deviation of every inter-SBU bond from its covalent target.

    This is what the cell optimizer minimizes, so it separates the two
    ways a build can be wrong. Residuals near zero next to a large
    ``size_error`` is the #174 signature: the objective is *already
    satisfied* and the packing is still wrong, so freeing more degrees
    of freedom against the same objective has nothing to pull on. Large
    residuals instead mean the alignment itself failed, and the
    embedding is not the story.
    """
    from pymatgen.analysis.local_env import CovalentRadius

    graph = framework.graph
    cell = np.asarray(graph.graph["cell"], dtype=float)
    inverse = np.linalg.inv(cell)
    deviations: list[float] = []
    skipped: set[str] = set()
    for node_a, node_b in graph.edges():
        data_a = graph.nodes[node_a]
        data_b = graph.nodes[node_b]
        delta = np.asarray(data_a["coord"], float) - np.asarray(data_b["coord"], float)
        crossing = np.round(delta @ inverse)
        if data_a.get("slot") == data_b.get("slot") and not np.any(crossing):
            # internal to one SBU: fixed by the fragment, not the cell.
            # A same-slot bond that *does* cross is a unit bonded to its
            # own periodic image - real, and what emptied edge centers
            # produce (#179), so it must be measured.
            continue
        delta -= crossing @ cell
        # an element absent from the Cordero table has no target: a 0.0
        # fallback would report the whole bond length as the deviation,
        # which reads as a catastrophic build rather than as a missing
        # radius. Skip the bond and say how many were skipped.
        symbols = (data_a["symbol"], data_b["symbol"])
        missing = [s for s in symbols if s not in CovalentRadius.radius]
        if missing:
            skipped.update(missing)
            continue
        target = sum(CovalentRadius.radius[s] for s in symbols)
        deviations.append(abs(float(np.linalg.norm(delta)) - target))
    if not deviations:
        return {}
    ordered = sorted(deviations)
    summary = {
        "median": statistics.median(ordered),
        "max": ordered[-1],
        "n_bonds": len(ordered),
    }
    if skipped:
        summary["skipped_elements"] = sorted(skipped)
    return summary


def _rebuild(
    mofgen, topology, result, max_rmsd: float, relax_embedding: bool = False
) -> dict | None:
    """Build from the structure's own fragments; verified net only.

    No overlap gate: a compressed packing is exactly what this
    benchmark is here to measure, so it must not be rejected.
    """
    tried = 0
    for mappings in _candidate_mappings(topology, result.fragments):
        tried += 1
        try:
            framework = mofgen.build(
                topology,
                mappings=mappings,
                max_rmsd=max_rmsd,
                verify_net=True,
                relax_embedding=relax_embedding,
            )
        except AutografsError:
            continue
        built = framework.structure
        experimental = result.structure
        return {
            "abc": [round(x, 4) for x in built.lattice.abc],
            "angles": [round(x, 2) for x in built.lattice.angles],
            "volume_per_atom": built.volume / len(built),
            "volume_ratio": (built.volume / len(built))
            / (experimental.volume / len(experimental) * result.n_periodic_components),
            "min_contact": framework.min_contact(),
            "bond_residual": bond_residuals(framework),
            # which blueprint slots were rebuilt empty, so a result on
            # an edge-decorated net is interpretable
            "empty_slots": sorted(framework.graph.graph.get("empty_slots", ())),
            # a compatible mapping is not necessarily the *right* one -
            # a net with several interchangeable slot types can take a
            # fragment in the wrong place. Only a rebuild that
            # reproduces the material's own formula is evidence about
            # its packing; the reduced formula is invariant to cell
            # multiples and to interpenetration fold alike.
            "composition_match": (
                built.composition.reduced_formula
                == experimental.composition.reduced_formula
            ),
            "formula": built.composition.reduced_formula,
            "formula_experimental": experimental.composition.reduced_formula,
            # no silent caps: how much of the assignment space the
            # budget actually covered
            "assignments_tried": tried,
            "assignments_total": _assignment_space(topology, result.fragments),
        }
    return None


def _assignment_space(topology, fragments) -> int:
    """Total compatible fragment-per-slot-type assignments, 0 if none."""
    sizes = []
    for slot_type in topology.mappings:
        fitting = sum(
            1 for f in fragments.values() if f.has_compatible_symmetry(slot_type)
        )
        if not fitting:
            if len(slot_type.atoms.indices_from_symbol("X")) != 2:
                return 0
            fitting = 1  # the empty-slot option
        sizes.append(fitting)
    return n_combinations(sizes)


def measure_one(
    mofgen: Autografs,
    source: Path,
    rebuild: bool,
    max_rmsd: float,
    relax_embedding: bool = False,
    recipe: bool = False,
) -> dict:
    """Measure one structure's embedding gap; failures are data.

    ``recipe`` takes the real unit centres from ``recipe_centers``
    instead of ``real_centers`` (see there for the measured reason).
    """
    record: dict = {"outcome": None, "net": None, "error": None}
    t0 = time.perf_counter()
    try:
        result = mofgen.deconstruct(source)
    except (AutografsError, ValueError, KeyError, IndexError) as exc:
        record["outcome"] = "deconstruction_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - t0
        return record
    record["fold"] = result.n_periodic_components
    record["n_units"] = len(result.units)
    if result.rod_units:
        # a rod has no finite unit centre to compare against a slot;
        # the rod pipeline pins its own axis parameter anyway (#158)
        record["outcome"] = "rod"
        record["seconds"] = time.perf_counter() - t0
        return record
    if not result.net_candidates:
        record["outcome"] = "unidentified"
        record["seconds"] = time.perf_counter() - t0
        return record
    record["net"] = result.net_candidates
    record["tier"] = result.subframework_nets[0].tier
    real = reduced_lengths(
        (recipe_centers(result) if recipe else None) or real_centers(result),
        result.quotient_edges,
        result.structure.lattice.matrix,
        result.structure.volume,
        result.n_periodic_components,
    )
    if real is None:
        record["outcome"] = "no_contracted_graph"
        record["seconds"] = time.perf_counter() - t0
        return record
    record["nets"] = {}
    for net in result.net_candidates:
        topology = mofgen.topologies[net]
        if topology.is_2d:
            # a layer blueprint's c is slab padding, so its cell volume
            # is arbitrary and the reduced length is meaningless
            continue
        ideal = reduced_lengths(
            blueprint_centers(topology),
            topology_quotient_edges(topology),
            topology.cell.matrix,
            topology.cell.volume,
        )
        if ideal is None:
            continue
        entry = compare(real, ideal)
        entry["spacegroup"] = topology.spacegroup_number
        entry["buildable"] = is_buildable(topology, result.fragments)
        record["nets"][net] = entry
    if not record["nets"]:
        record["outcome"] = (
            "layer_net"
            if all(mofgen.topologies[net].is_2d for net in result.net_candidates)
            else "no_contracted_graph"
        )
        record["seconds"] = time.perf_counter() - t0
        return record
    # the best-fitting candidate is the fair one to score: a structure
    # is not penalized for a runner-up the identifier also allowed, and
    # a buildable candidate always beats an unbuildable one
    best = min(
        record["nets"],
        key=lambda net: (
            not record["nets"][net]["buildable"],
            record["nets"][net]["size_error"],
        ),
    )
    record["best_net"] = best
    record["buildable"] = record["nets"][best]["buildable"]
    record["size_error"] = record["nets"][best]["size_error"]
    record["shape_error"] = record["nets"][best]["shape_error"]
    # the rebuild closes the loop on *this* structure's volume-ratio
    # prediction, so it belongs to the same population the prediction
    # does: the best candidate, once. Rebuilding every candidate made
    # an ambiguous structure contribute one row to the size/shape
    # statistics but several to the rebuild ones, and cost a full
    # build per runner-up.
    if rebuild and record["buildable"]:
        record["nets"][best]["rebuild"] = _rebuild(
            mofgen, mofgen.topologies[best], result, max_rmsd, relax_embedding
        )
    record["outcome"] = "measured"
    record["seconds"] = time.perf_counter() - t0
    return record


def _crystal_system(number: int | None) -> str:
    """Crystal system of a spacegroup number, for grouping."""
    number = number or 0
    if number >= 195:
        return "cubic"
    if number >= 143:
        return "trigonal/hexagonal"
    if number >= 75:
        return "tetragonal"
    if number >= 16:
        return "orthorhombic"
    if number >= 3:
        return "monoclinic"
    if number >= 1:
        return "triclinic"
    return "unknown"


def _stats(values: list[float]) -> dict:
    # NaN has no order: sorted() leaves it wherever it stood and every
    # quantile read off the list is then arbitrary. Drop non-finite
    # values and say how many there were.
    ordered = sorted(v for v in values if math.isfinite(v))
    dropped = len(values) - len(ordered)
    if not ordered:
        return {"n": 0, "n_nonfinite": dropped}
    return {
        **({"n_nonfinite": dropped} if dropped else {}),
        "n": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p90": ordered[min(int(0.9 * len(ordered)), len(ordered) - 1)],
        "max": ordered[-1],
    }


def _summarize(records: dict) -> dict:
    """Aggregate the measured structures over two populations.

    **buildable** is the population that matters - a compatible mapping
    exists, so the pipeline would produce this structure and its
    packing is the pipeline's responsibility. **all** additionally
    counts structures that identify but could never be placed; their
    gap is real but not attributable to the embedding.
    """
    measured = [r for r in records.values() if r["outcome"] == "measured"]
    buildable = [r for r in measured if r["buildable"]]
    summary: dict = {"n_measured": len(measured), "n_buildable": len(buildable)}
    for label, population in (("buildable", buildable), ("all", measured)):
        if not population:
            continue
        by_system: dict[str, list[float]] = {}
        for record in population:
            system = _crystal_system(record["nets"][record["best_net"]]["spacegroup"])
            by_system.setdefault(system, []).append(record["size_error"])
        summary[label] = {
            "size_error": _stats([r["size_error"] for r in population]),
            "shape_error": _stats([r["shape_error"] for r in population]),
            # signed, so the systematic direction is visible: an
            # absolute error hides whether the idealization is
            # consistently more open than real chemistry or less
            "size_bias": _stats(
                [
                    record["nets"][record["best_net"]]["size_ratio"] - 1.0
                    for record in population
                ]
            ),
            "size_error_by_system": {
                system: _stats(values) for system, values in sorted(by_system.items())
            },
        }
    # one rebuild per *structure*, on its best candidate - the same
    # population the size/shape statistics above are taken from
    rebuilds = [
        record["nets"][record["best_net"]]["rebuild"]
        for record in measured
        if record["nets"][record["best_net"]].get("rebuild")
    ]
    # only rebuilds that reproduced the material's own formula say
    # anything about its packing (see _rebuild)
    faithful = [r for r in rebuilds if r["composition_match"]]
    if rebuilds:
        summary["n_rebuilt"] = len(rebuilds)
        summary["n_rebuilt_faithful"] = len(faithful)
    if faithful:
        summary["rebuilt_min_contact"] = _stats([r["min_contact"] for r in faithful])
        residuals = [
            r["bond_residual"]["median"] for r in faithful if r.get("bond_residual")
        ]
        if residuals:
            summary["rebuilt_bond_residual"] = _stats(residuals)
    return summary


# ---------------------------------------------------------------------------
# saved-framework drivers: shared plumbing (also imported by
# redeconstruct_control.py and research/paper/scripts/geometric_fidelity.py)
# ---------------------------------------------------------------------------

# Framework.save writes .json, or compact .json.gz
SAVED_SUFFIXES = (".json.gz", ".json")

# tolerance for every space-group assignment these drivers record; the
# census convention, loose enough that a build's float noise and an
# experimental CIF's rounding land in the same group
SYMPREC = 0.1


def structure_key(name: str) -> str:
    """A census record key with any ``.cif`` suffix dropped.

    Saved frameworks are named ``<record key>.json`` and a record key is
    a CIF file name, but a names file or a manifest may give either form;
    matching on this key accepts both.
    """
    return name[:-4] if name.lower().endswith(".cif") else name


def read_names(path: str | Path | None) -> set[str] | None:
    """Structure keys listed one per line in ``path`` (None: no filter)."""
    if path is None:
        return None
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {structure_key(Path(line.strip()).name) for line in lines if line.strip()}


def select_names(
    names: list[str], wanted: set[str] | None, limit: int | None
) -> list[str]:
    """Sorted names, restricted to ``wanted`` first, then to ``limit``."""
    chosen = sorted(names)
    if wanted is not None:
        chosen = [name for name in chosen if structure_key(name) in wanted]
    return chosen if limit is None else chosen[:limit]


def saved_frameworks(built_dir: str | Path, arm: str) -> dict[str, Path]:
    """``{structure name: saved path}`` for one arm of a save directory."""
    directory = Path(built_dir) / arm
    if not directory.is_dir():
        raise SystemExit(f"no saved frameworks: {directory} is not a directory")
    saved: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        for suffix in SAVED_SUFFIXES:
            if path.name.endswith(suffix):
                saved[path.name[: -len(suffix)]] = path
                break
    return saved


def source_index(spec: str | None) -> dict[str, Path]:
    """Real structure files of a corpus spec, keyed by ``structure_key``."""
    if not spec:
        return {}
    return {structure_key(path.name): path for path in _collect(spec)}


def load_checkpoint(path: Path | None) -> dict[str, dict]:
    """Read a JSONL checkpoint into ``{name: record}``.

    Header lines (no ``name``) and a truncated trailing line from a
    killed run are skipped rather than fatal.
    """
    records: dict[str, dict] = {}
    if path is None or not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict) and "name" in entry:
                records[entry["name"]] = entry["record"]
    return records


def execute(
    tasks: list[tuple],
    worker,
    initializer,
    initargs: tuple,
    *,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    header: dict | None = None,
    mofgen: Autografs | None = None,
    verbose: bool = True,
) -> dict[str, dict]:
    """Run ``worker`` over ``tasks`` (first element = name), resumably.

    The roundtrip driver's executor, generalized: one library load per
    worker process (``initializer(*initargs)``), results keyed by name so
    completion order never reaches the output, each finished record
    appended to the JSONL checkpoint at once. The serial path calls
    ``initializer(*initargs, mofgen=mofgen)`` so a caller holding a
    library does not load a second one. ``header`` is appended to the
    checkpoint as a name-less line on every (re)start, so a resumed file
    records every code version that wrote into it.
    """
    records = load_checkpoint(checkpoint)
    if records and verbose:
        print(f"  resuming: {len(records)} structures already done")
    pending = [task for task in tasks if task[0] not in records]
    handle = checkpoint.open("a", encoding="utf-8") if checkpoint is not None else None
    if handle is not None and header is not None:
        handle.write(json.dumps({"header": header}, default=str) + "\n")
        handle.flush()

    def _report(index: int, name: str, record: dict) -> None:
        records[name] = record
        if verbose:
            print(
                f"  [{index}/{len(pending)}] {name:<40} {record.get('outcome')}",
                flush=True,
            )
        if handle is not None:
            handle.write(json.dumps({"name": name, "record": record}, default=str))
            handle.write("\n")
            handle.flush()

    try:
        if n_jobs > 1 and pending:
            with ProcessPoolExecutor(
                max_workers=n_jobs, initializer=initializer, initargs=initargs
            ) as executor:
                stream = executor.map(worker, pending, chunksize=1)
                for index, (name, record) in enumerate(stream, 1):
                    _report(index, name, record)
        elif pending:
            initializer(*initargs, mofgen=mofgen)
            for index, task in enumerate(pending, 1):
                name, record = worker(task)
                _report(index, name, record)
    finally:
        if handle is not None:
            handle.close()
    return records


# one Autografs per worker process (the library load costs seconds)
_WORKER: dict = {}


def _init_worker(
    topofile: str | None, options: dict, mofgen: Autografs | None = None
) -> None:
    _WORKER["mofgen"] = mofgen if mofgen is not None else Autografs(topofile=topofile)
    _WORKER.update(options)


def _measure_worker(task: tuple[str, str]) -> tuple[str, dict]:
    """``measure_one`` in a worker; an unexpected exception is data."""
    name, path = task
    try:
        record = measure_one(
            _WORKER["mofgen"],
            Path(path),
            _WORKER["rebuild"],
            _WORKER["max_rmsd"],
            _WORKER["relax_embedding"],
            _WORKER.get("recipe_centers", False),
        )
    except Exception as exc:  # noqa: BLE001 - one bad CIF must not kill a sweep
        record = {"outcome": "driver_error", "error": f"{type(exc).__name__}: {exc}"}
    return name, record


def _built_worker(task: tuple[str, str, str | None]) -> tuple[str, dict]:
    """``measure_built`` in a worker; an unexpected exception is data."""
    name, saved, source = task
    try:
        record = measure_built(
            _WORKER["mofgen"],
            Path(saved),
            Path(source) if source else None,
            _WORKER.get("symprec", SYMPREC),
        )
    except Exception as exc:  # noqa: BLE001 - one bad file must not kill a sweep
        record = {"outcome": "driver_error", "error": f"{type(exc).__name__}: {exc}"}
    return name, record


def spacegroup(structure, symprec: float = SYMPREC) -> dict | None:
    """Space group number, symbol and crystal system; None if spglib fails."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
        return {
            "number": analyzer.get_space_group_number(),
            "symbol": analyzer.get_space_group_symbol(),
            "crystal_system": analyzer.get_crystal_system(),
        }
    except Exception:  # noqa: BLE001 - spglib failure is recorded as None
        return None


def built_centers(
    framework, heavy: bool = True
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Centroid of every placed unit: (home-cell fractional centre,
    integer image) per slot id.

    The built counterpart of ``real_centers`` (``heavy``: hydrogens left
    out, same wrap rounding) or, with ``heavy=False``, of
    ``recipe_centers`` (all atoms) - ``measure_built`` pairs it with the
    latter so both sides average the same atoms. Graph coordinates are unwrapped and a placed SBU never
    straddles itself, so no unwrap is needed. The images are handed to
    ``framework_quotient_edges`` so the voltages are measured in exactly
    the gauge these centres are wrapped into; its default gauge (all-atom
    centroid) can wrap a boundary unit to the other side.
    """
    graph = framework.graph
    inverse = np.linalg.inv(framework.cell)
    members: dict[int, list] = {}
    heavy: dict[int, list] = {}
    for _, data in graph.nodes(data=True):
        members.setdefault(data["slot"], []).append(data["coord"])
        if heavy and data["symbol"] != "H":
            heavy.setdefault(data["slot"], []).append(data["coord"])
    centers: dict[int, np.ndarray] = {}
    images: dict[int, np.ndarray] = {}
    for slot, coords in members.items():
        frac = np.asarray(heavy.get(slot) or coords, dtype=float).mean(axis=0) @ inverse
        stabilized = np.round(frac, _WRAP_DECIMALS)
        image = np.floor(stabilized)
        centers[slot] = stabilized - image
        images[slot] = image.astype(int)
    return centers, images


def quotient_fold(edges: Counter) -> int:
    """Connected components of the contracted quotient graph.

    A library build realizes one net (1); a self-template build of a
    catenated crystal places every component's units, whose quotient is
    disconnected - one component per interpenetrating net. (A connected
    quotient can in principle hide catenation in its voltages; no build
    this driver reads produces that.)
    """
    import networkx

    contracted = contract_quotient_edges(edges)
    graph = networkx.Graph()
    graph.add_edges_from((a, b) for a, b, _ in contracted)
    return max(networkx.number_connected_components(graph), 1)


def _reference_length(edges: Counter, volume: float, fold: int) -> float:
    """The ``(fold * V / n) ** (1/3)`` unit ``reduced_lengths`` divides by."""
    contracted = contract_quotient_edges(edges)
    vertices = {node for edge in contracted for node in edge[:2]}
    return (fold * volume / max(len(vertices), 1)) ** (1.0 / 3.0)


def _pair(built: np.ndarray, reference: np.ndarray) -> dict:
    """``compare`` with the built multiset first, keys named for it.

    ``size_ratio`` is ``mean(lambda_built) / mean(lambda_reference)``.
    ``compare``'s volume prediction is dropped: it assumes the build
    kept the ideal proportions, which is the thing measured here.
    """
    entry = compare(built, reference)
    return {
        "size_ratio": entry["size_ratio"],
        "size_error": entry["size_error"],
        "shape_error": entry["shape_error"],
        "mean_lambda_built": entry["mean_lambda_real"],
        "mean_lambda_reference": entry["mean_lambda_ideal"],
        "n_edges_built": entry["n_edges_real"],
        "n_edges_reference": entry["n_edges_ideal"],
    }


def measure_built(
    mofgen: Autografs,
    saved: Path,
    source: Path | None,
    symprec: float = SYMPREC,
) -> dict:
    """Reduced edge lengths of one saved build against real and ideal.

    - ``built_vs_ideal``: did the build keep the blueprint's proportions?
      For a fixed-slot build on a pinned net it must (size and shape 0
      up to the SBU centroid offset from the slot centre); anything else
      is what relaxation or a bulky unit moved.
    - ``built_vs_real``: the packing gap that is left, measured.
    - ``real_vs_ideal``: the existing no-build measurement on the same
      structure, for the side-by-side.
    - ``edge_length_ratio``: mean built / mean real centre-to-centre
      distance in Angstrom - "the build shortens the edges", measured.
      With ``volume_ratio`` (per atom, per net) it closes the identity
      ``V_b / V_r ~ (edge_length_ratio * lambda_real / lambda_built)^3``.

    The crystal system is the blueprint's when the blueprint is a library
    net (the grouping the no-build summary uses), else the real crystal's
    at ``symprec`` (the self-template blueprint is P1 by construction).
    Rod frameworks are skipped: their slots are rod repeats, not
    blueprint slots, and the real side has no rod centre either.
    """
    from autografs.framework import Framework
    from autografs.net import framework_quotient_edges

    record: dict = {"outcome": None, "blueprint": None, "error": None}
    t0 = time.perf_counter()
    framework = Framework.load(saved)
    record["blueprint"] = framework.name
    record["n_atoms"] = framework.graph.number_of_nodes()
    record["empty_slots"] = sorted(framework.graph.graph.get("empty_slots", ()))
    if framework.is_rod:
        record["outcome"] = "rod_framework"
        record["seconds"] = time.perf_counter() - t0
        return record
    centers, images = built_centers(framework, heavy=False)
    edges = framework_quotient_edges(framework, images=images)
    fold_built = quotient_fold(edges)
    volume_built = abs(float(np.linalg.det(framework.cell)))
    built = reduced_lengths(centers, edges, framework.cell, volume_built, fold_built)
    record["fold_built"] = fold_built
    if built is None:
        record["outcome"] = "no_contracted_graph"
        record["seconds"] = time.perf_counter() - t0
        return record
    built_structure = framework.structure
    record["spacegroup_built"] = spacegroup(built_structure, symprec)
    record["mean_edge_length_built"] = float(built.mean()) * _reference_length(
        edges, volume_built, fold_built
    )

    ideal = None
    blueprint_group = None
    if framework.name in mofgen.topologies:
        topology = mofgen.topologies[framework.name]
        blueprint_group = topology.spacegroup_number
        record["spacegroup_blueprint"] = blueprint_group
        if topology.is_2d:
            # slab padding makes the blueprint volume arbitrary
            record["layer_net"] = True
        else:
            ideal = reduced_lengths(
                blueprint_centers(topology),
                topology_quotient_edges(topology),
                topology.cell.matrix,
                topology.cell.volume,
            )

    real = None
    real_group = None
    if source is None:
        record["real_error"] = "no_source"
    else:
        try:
            result = mofgen.deconstruct(source)
        except (AutografsError, ValueError, KeyError, IndexError) as exc:
            record["real_error"] = f"{type(exc).__name__}: {exc}"
        else:
            experimental = result.structure
            fold_real = result.n_periodic_components
            record["fold_real"] = fold_real
            record["net_real"] = result.net_candidates
            record["spacegroup_real"] = spacegroup(experimental, symprec)
            real_group = (record["spacegroup_real"] or {}).get("number")
            record["volume_ratio"] = (
                built_structure.volume / len(built_structure) * fold_built
            ) / (experimental.volume / len(experimental) * fold_real)
            if result.rod_units:
                record["real_error"] = "rod"
            else:
                real = reduced_lengths(
                    recipe_centers(result) or real_centers(result),
                    result.quotient_edges,
                    experimental.lattice.matrix,
                    experimental.volume,
                    fold_real,
                )
                legacy = reduced_lengths(
                    real_centers(result),
                    result.quotient_edges,
                    experimental.lattice.matrix,
                    experimental.volume,
                    fold_real,
                )
                if real is not None and legacy is not None:
                    # how far the no-build measurement's own real side
                    # (real_centers) is from the gauge-consistent one on
                    # this structure: nonzero flags an affected e2 row
                    record["legacy_real_centers_deviation"] = float(
                        np.abs(real - legacy).max()
                    )
                if real is None:
                    record["real_error"] = "no_contracted_graph"
                else:
                    record["mean_edge_length_real"] = float(
                        real.mean()
                    ) * _reference_length(
                        result.quotient_edges, experimental.volume, fold_real
                    )
                    record["edge_length_ratio"] = (
                        record["mean_edge_length_built"]
                        / record["mean_edge_length_real"]
                    )

    if real is not None:
        record["built_vs_real"] = _pair(built, real)
    if ideal is not None:
        record["built_vs_ideal"] = _pair(built, ideal)
    if real is not None and ideal is not None:
        record["real_vs_ideal"] = compare(real, ideal)
    if blueprint_group is not None:
        record["crystal_system"] = _crystal_system(blueprint_group)
        record["crystal_system_from"] = "blueprint"
    else:
        record["crystal_system"] = _crystal_system(real_group)
        record["crystal_system_from"] = "real"
    measured = real is not None or ideal is not None
    record["outcome"] = "measured" if measured else "no_reference"
    record["seconds"] = time.perf_counter() - t0
    return record


def _comparison_block(rows: list[dict], key: str) -> dict:
    return {
        "size_error": _stats([r[key]["size_error"] for r in rows]),
        "shape_error": _stats([r[key]["shape_error"] for r in rows]),
        # signed: whether builds come out systematically denser or
        # more open than the reference is the question, not |error|
        "size_bias": _stats([r[key]["size_ratio"] - 1.0 for r in rows]),
    }


def summarize_built(records: dict) -> dict:
    """Per comparison, overall and by crystal system; plus the Angstrom
    edge-length and per-atom volume ratios against the real crystal."""
    measured = [r for r in records.values() if r.get("outcome") == "measured"]
    summary: dict = {"n_measured": len(measured)}
    for key in ("built_vs_real", "built_vs_ideal", "real_vs_ideal"):
        rows = [r for r in measured if key in r]
        if not rows:
            continue
        by_system: dict[str, list[dict]] = {}
        for row in rows:
            by_system.setdefault(row["crystal_system"], []).append(row)
        block = _comparison_block(rows, key)
        block["by_system"] = {
            system: _comparison_block(group, key)
            for system, group in sorted(by_system.items())
        }
        summary[key] = block
    for key in ("edge_length_ratio", "volume_ratio"):
        rows = [r for r in measured if r.get(key) is not None]
        if not rows:
            continue
        by_system = {}
        for row in rows:
            by_system.setdefault(row["crystal_system"], []).append(row[key])
        summary[key] = {
            **_stats([r[key] for r in rows]),
            "by_system": {s: _stats(v) for s, v in sorted(by_system.items())},
        }
    return summary


def run_built(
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
    symprec: float = SYMPREC,
    header: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Measure every saved framework of one arm; returns the payload."""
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
        _built_worker,
        _init_worker,
        (topofile, {"symprec": symprec}),
        n_jobs=n_jobs,
        checkpoint=checkpoint,
        header=header,
        mofgen=mofgen,
        verbose=verbose,
    )
    records = {name: records[name] for name in chosen if name in records}
    outcomes = Counter(record.get("outcome") for record in records.values())
    return {
        "benchmark": "embedding_built",
        "code": code_version(),
        "built_dir": str(built_dir),
        "arm": arm,
        "symprec": symprec,
        "n_structures": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "summary": summarize_built(records),
        "structures": records,
    }


def run(
    corpus: list[Path],
    mofgen: Autografs,
    rebuild: bool = False,
    max_rmsd: float = 0.5,
    verbose: bool = True,
    relax_embedding: bool = False,
    *,
    n_jobs: int = 1,
    checkpoint: Path | None = None,
    topofile: str | None = None,
    header: dict | None = None,
    recipe_centers: bool = False,
) -> dict:
    """Measure every structure; returns the results payload.

    ``n_jobs > 1`` or a ``checkpoint`` routes through ``execute``
    (worker processes, JSONL resume); the defaults keep the serial loop.
    """
    records: dict[str, dict] = {}
    pooled = n_jobs > 1 or checkpoint is not None
    if pooled:
        tasks = [(Path(path).name, str(path)) for path in sorted(corpus)]
        done = execute(
            tasks,
            _measure_worker,
            _init_worker,
            (
                topofile,
                {
                    "rebuild": rebuild,
                    "max_rmsd": max_rmsd,
                    "relax_embedding": relax_embedding,
                    "recipe_centers": recipe_centers,
                },
            ),
            n_jobs=n_jobs,
            checkpoint=checkpoint,
            header=header,
            mofgen=mofgen,
            verbose=verbose,
        )
        records = {name: done[name] for name, _ in tasks if name in done}
    for path in [] if pooled else sorted(corpus):
        record = measure_one(
            mofgen, path, rebuild, max_rmsd, relax_embedding, recipe_centers
        )
        records[Path(path).name] = record
        if verbose:
            detail = (
                f"{record['best_net']:<8} size {record['size_error']:+.3f} "
                f"shape {record['shape_error']:.3f}"
                f"{'' if record['buildable'] else '  (not buildable)'}"
                if record["outcome"] == "measured"
                else ""
            )
            print(f"  {Path(path).name:<32} {record['outcome']:<22} {detail}")
    outcomes = Counter(record["outcome"] for record in records.values())
    payload = {
        "benchmark": "embedding",
        "code": code_version(),
        "rebuild": rebuild,
        "n_structures": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "summary": _summarize(records),
        "structures": records,
    }
    if recipe_centers:
        payload["recipe_centers"] = True
    return payload


def _print_built(payload: dict, output: str) -> None:
    """Summary table of a --built-dir run."""
    print(
        f"\n{payload['n_structures']} saved frameworks ({payload['arm']}) -> {output}"
    )
    for outcome, count in payload["outcomes"].items():
        print(f"  {outcome:<24} {count}")
    summary = payload["summary"]
    for key in ("built_vs_ideal", "built_vs_real", "real_vs_ideal"):
        if key not in summary:
            continue
        block = summary[key]
        print(f"\n  {key} ({block['size_error']['n']} structures)")
        for stat in ("size_bias", "shape_error"):
            values = block[stat]
            print(
                f"    {stat:<12} median {values['median']:+.3f}  "
                f"({values['min']:+.3f} .. {values['max']:+.3f})"
            )
        for system, group in block["by_system"].items():
            values = group["size_bias"]
            print(
                f"      {system:<20} n={values['n']:<4} "
                f"size_bias median {values['median']:+.3f}"
            )
    for key in ("edge_length_ratio", "volume_ratio"):
        if key in summary:
            values = summary[key]
            print(
                f"\n  {key:<18} n={values['n']:<4} median {values['median']:.3f}"
                f"  ({values['min']:.3f} .. {values['max']:.3f})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", help="directory, glob, or single CIF")
    parser.add_argument("-o", "--output", default="embedding.json")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="also build from the harvested fragments and record the cell",
    )
    parser.add_argument("--max-rmsd", type=float, default=0.5)
    parser.add_argument(
        "--relax-embedding",
        action="store_true",
        help="rebuild with embedding relaxation (#174): slot displacements "
        "+ anchor-direction objective",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="measure only the first N structures"
    )
    parser.add_argument("--topofile", default=None, help="topology library override")
    parser.add_argument(
        "--names",
        default=None,
        help="file of structure names (one per line) to restrict the run to",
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
    parser.add_argument(
        "--recipe-centers",
        action="store_true",
        help="real unit centres from the deconstruction's bond-graph unwrap "
        "(Deconstruction.blueprint) instead of the first-atom minimum image, "
        "which misplaces units spanning over half a cell",
    )
    parser.add_argument(
        "--built-dir",
        default=None,
        help="measure saved builds at BUILT_DIR/ARM/<name>.json instead "
        "(round-7 I13); the corpus spec then only locates the real CIFs",
    )
    parser.add_argument(
        "--arm", default=None, help="save-directory arm (fixed, relaxed, self, ...)"
    )
    parser.add_argument(
        "--symprec",
        type=float,
        default=SYMPREC,
        help="space-group tolerance for --built-dir records (default 0.1)",
    )
    args = parser.parse_args()
    n_jobs = (os.cpu_count() or 1) if args.n_jobs == -1 else args.n_jobs
    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    header = {"code": code_version(), "arguments": vars(args)}

    if args.built_dir is not None:
        if not args.arm:
            raise SystemExit("--built-dir needs --arm")
        payload = run_built(
            args.built_dir,
            args.arm,
            args.corpus,
            topofile=args.topofile,
            names=read_names(args.names),
            limit=args.limit,
            n_jobs=n_jobs,
            checkpoint=checkpoint,
            symprec=args.symprec,
            header=header,
        )
        payload["arguments"] = vars(args)
        Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
        _print_built(payload, args.output)
        return

    corpus = _collect(args.corpus)
    wanted = read_names(args.names)
    if wanted is not None:
        corpus = [path for path in corpus if structure_key(path.name) in wanted]
    if args.limit is not None:
        corpus = corpus[: args.limit]
    if not corpus:
        raise SystemExit(f"no structures matched {args.corpus!r}")
    pooled = n_jobs > 1 or checkpoint is not None
    mofgen = None if n_jobs > 1 else Autografs(topofile=args.topofile)
    payload = run(
        corpus,
        mofgen,
        rebuild=args.rebuild,
        max_rmsd=args.max_rmsd,
        relax_embedding=args.relax_embedding,
        n_jobs=n_jobs,
        checkpoint=checkpoint,
        topofile=args.topofile,
        header=header if pooled else None,
        recipe_centers=args.recipe_centers,
    )
    payload["arguments"] = vars(args)
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{payload['n_structures']} structures -> {args.output}")
    for outcome, count in payload["outcomes"].items():
        print(f"  {outcome:<24} {count}")
    summary = payload["summary"]
    for label in ("buildable", "all"):
        if label not in summary:
            continue
        block = summary[label]
        print(f"\n  {label} ({block['size_error']['n']} structures)")
        for key in ("size_error", "shape_error"):
            values = block[key]
            print(
                f"    {key:<12} median {values['median']:.3f}  "
                f"p90 {values['p90']:.3f}  max {values['max']:.3f}"
            )
        values = block["size_bias"]
        print(
            f"    {'size_bias':<12} median {values['median']:+.3f}  "
            f"({values['min']:+.3f} .. {values['max']:+.3f})"
        )
        print("    size error by crystal system:")
        for system, values in block["size_error_by_system"].items():
            print(
                f"      {system:<20} n={values['n']:<4} median {values['median']:.3f}"
                f"  p90 {values['p90']:.3f}"
            )
    if "n_rebuilt" in summary:
        print(
            f"\n  rebuilt {summary['n_rebuilt']} "
            f"({summary['n_rebuilt_faithful']} reproduced the real formula)"
        )
    if "rebuilt_min_contact" in summary:
        values = summary["rebuilt_min_contact"]
        print(
            f"  rebuilt min_contact  n={values['n']}  "
            f"median {values['median']:.2f} A  worst {values['min']:.2f} A"
        )
    if "rebuilt_bond_residual" in summary:
        values = summary["rebuilt_bond_residual"]
        print(
            f"  rebuilt bond residual  median {values['median']:.3f} A  "
            f"worst {values['max']:.3f} A"
        )


if __name__ == "__main__":
    main()
