"""Self-templated round trips: rebuild each crystal from its OWN blueprint.

The library round trip (``roundtrip.py``) asks whether a structure is
expressible in the *cataloged* abstraction: its net must match a library
blueprint and its harvested units must fit that blueprint's slots. This
driver removes the library from the question entirely
(coverage plan stage 3). ``topology_from_deconstruction`` erects the
structure's own blueprint - one slot per building unit at its real
position, one shared connection point per cut bond - and the rebuild
maps every slot to its own unit's deduplicated representative fragment.

What remains under test is the rigid-unit abstraction itself: can rigid
representative building blocks, placed on the crystal's own net
embedding with the cell re-optimized from covalent targets, regenerate
the material? Failures are therefore attributable to unit rigidity and
instance-to-representative variation, not to net identification,
library coverage, slot-type capacity, or the idealized embedding.

``verify_net`` runs against the self-blueprint - near-tautological by
construction, kept as an internal consistency check whose failures
expose representation limits (e.g. a linker bonding the same unit pair
through two images, which the simple-graph min-image convention cannot
hold) - and the decisive gates are composition and realized geometry.

Ablations and the control arm (round 7, all off by default; a default
run is the census self arm bit-for-bit):

- ``--bond-slack F`` multiplies ``deconstruct.BOND_LENGTH_SLACK`` (both arms).
- ``--no-dedup`` gives every unit instance its own fragment; ``--dedup-tol X``
  replaces ``deconstruct.DEDUPLICATION_MAX_RMSD`` (0.1). The tolerance only
  reaches units with 3+ connections: ``Fragment.has_compatible_symmetry``
  accepts any 1- or 2-arm pair before the RMSD is read, so caps and ditopic
  linkers merge on formula and connection count alone at every tolerance.
  Both arms.
- ``--start-cell-scale S`` / ``--random-start SEED`` move the cell
  optimizer's START, i.e. the analytic guess ``BuildPlan.initial_parameters``
  returns. Scaling the template cell instead is a no-op: the guess
  rescales the blueprint by required / current bond-through distance, which
  cancels any isotropic template scale exactly. Random start: every free
  length times U(0.9, 1.1), every free angle plus U(-5, 5) degrees, drawn
  from (SEED, crc32(structure name)) so it does not depend on worker order.
- ``--cell-restriction crystal-system`` optimizes only the parameters the
  experimental crystal system leaves free (SpacegroupAnalyzer, symprec
  0.1), the library arm's restriction on the structure's own blueprint. A
  stored cell whose setting does not conform to that system (lengths within
  1%, angles within 1 degree of its metric) gets the most restrictive lower
  system the setting does admit (a cubic crystal in its primitive
  rhombohedral cell -> rhombohedral), else P1; ``cell_restriction_conforms``
  and ``cell_system_applied`` record which.
- The three cell options apply to the finite path only: a rod rebuild's
  cell is one transverse scale with the run axis pinned, and its trust band
  is centred on the known true scale, so those structures are recorded as
  ``skipped_rod_ablation``.
- ``--save-dir DIR`` saves every closed rebuild to ``DIR/self/<name>.json``
  (finite) or ``DIR/rod-self/<name>.json`` (rod).

Usage:
    python scripts/benchmarks/selftemplate.py CORPUS -o selftemplate.json \
        --checkpoint selftemplate.jsonl --n-jobs 10
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _corpus import code_version  # noqa: E402
from _corpus import collect as _collect  # noqa: E402
from embedding import bond_residuals  # noqa: E402

from autografs import Autografs  # noqa: E402
from autografs.builder import build_framework  # noqa: E402
from autografs.exceptions import (  # noqa: E402
    AutografsError,
    NetMismatchError,
    TopologyExtractionError,
)
from autografs.extract_topology import topology_from_deconstruction  # noqa: E402

_WORKER: dict = {}

# the deconstruct module itself: ``autografs.deconstruct`` may be shadowed
# by the function of the same name at package level
_DECONSTRUCT = importlib.import_module("autografs.deconstruct")
# captured at import so repeated in-process runs scale the shipped value,
# never an already-scaled one
_SHIPPED_BOND_LENGTH_SLACK = _DECONSTRUCT.BOND_LENGTH_SLACK
_SHIPPED_DEDUPLICATION_MAX_RMSD = _DECONSTRUCT.DEDUPLICATION_MAX_RMSD

#: Random-start amplitude: each free length times U(1 - L, 1 + L), each free
#: angle plus U(-A, A) degrees. 10% / 5 degrees is well beyond a real cell's
#: thermal or refinement spread and well inside Nelder-Mead's reach from an
#: isotropic guess, so a failure means the basin, not an absurd start.
RANDOM_START_LENGTH = 0.10
RANDOM_START_ANGLE = 5.0

#: Crystal system of the experimental cell. 0.1 A: CoRE MOF cells are
#: refined structures with solvent removed, and spglib's 0.01 A default
#: reads their rounding noise as broken symmetry.
CELL_SYSTEM_SYMPREC = 0.1
CELL_SYSTEM_ANGLE_TOLERANCE = 5.0
#: How far the stored cell may sit from its system's ideal metric and still
#: be restricted: beyond this the CIF setting is not the system's own and
#: forcing the metric would distort the embedding, not restrict it.
CONFORM_LENGTH_TOLERANCE = 0.01  # relative
CONFORM_ANGLE_TOLERANCE = 1.0  # degrees

# one spacegroup number per crystal system, the only thing
# alignment.CellParametrization reads from it (trigonal and hexagonal
# resolve to hexagonal or rhombohedral axes from the cell angles)
_SYSTEM_SPACEGROUP = {
    "triclinic": 1,
    "monoclinic": 3,
    "orthorhombic": 16,
    "tetragonal": 75,
    "trigonal": 143,
    "hexagonal": 168,
    "cubic": 195,
}

# lower systems whose metric the same lattice can satisfy in another cell
# (cubic F/I -> rhombohedral primitive or body-centred tetragonal, hexagonal
# -> C-centred orthorhombic, ...), most restrictive first; tried in order
# when the stored cell does not conform to the crystal's own system
_SUBSYSTEMS: dict[str, tuple[str, ...]] = {
    "cubic": ("trigonal", "tetragonal", "orthorhombic", "monoclinic"),
    "hexagonal": ("orthorhombic", "monoclinic"),
    "trigonal": ("monoclinic",),
    "tetragonal": ("orthorhombic", "monoclinic"),
    "orthorhombic": ("monoclinic",),
    "monoclinic": (),
    "triclinic": (),
}

# positions of the angle entries in CellParametrization's free vector;
# every other entry is a length
_ANGLE_ENTRIES = {
    "rhombohedral": (1,),
    "monoclinic": (3,),
    "triclinic": (3, 4, 5),
    "layer_oblique": (2,),
}

DEFAULT_OPTIONS: dict = {
    "save_dir": None,
    "bond_slack": None,
    "no_dedup": False,
    "dedup_tol": None,
    "start_cell_scale": None,
    "random_start": None,
    "cell_restriction": None,
}


def git_describe() -> str | None:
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


def read_names(path: str | Path) -> set[str]:
    """Structure names from a file, one per line; blanks and ``#`` skipped."""
    names = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.add(Path(line).name)
    return names


def filter_names(corpus: list[Path], names: set[str]) -> list[Path]:
    """Corpus entries whose record key (file name) or stem is listed."""
    return [path for path in corpus if path.name in names or path.stem in names]


def _options(options: dict | None) -> dict:
    merged = {**DEFAULT_OPTIONS, **(options or {})}
    unknown = set(merged) - set(DEFAULT_OPTIONS)
    if unknown:
        raise ValueError(f"unknown self-template options: {sorted(unknown)}")
    if merged["no_dedup"] and merged["dedup_tol"] is not None:
        raise ValueError("no_dedup and dedup_tol are mutually exclusive")
    return merged


def _cell_ablation(options: dict) -> bool:
    return (
        options["start_cell_scale"] is not None
        or options["random_start"] is not None
        or options["cell_restriction"] is not None
    )


def _resolve_name_without_dedup(library, instance, base_name: str):
    """``deconstruct._resolve_name`` with the geometric identity test removed.

    Every instance takes the first free suffixed name, so each unit maps to
    its own geometry rather than to the first instance of its type.
    """
    name = base_name
    suffix = 1
    while name in library:
        suffix += 1
        name = f"{base_name}_{suffix}"
    return None, name


def apply_process_options(options: dict | None) -> Callable[[], None]:
    """Set the deconstruction constants in THIS process; returns the undo.

    Module constants are read at call time, and a spawned worker does not
    inherit the parent's module state, so this runs in every worker
    initializer as well as in the main process.
    """
    options = _options(options)
    saved = (
        _DECONSTRUCT.BOND_LENGTH_SLACK,
        _DECONSTRUCT.DEDUPLICATION_MAX_RMSD,
        _DECONSTRUCT._resolve_name,
    )
    if options["bond_slack"] is not None:
        _DECONSTRUCT.BOND_LENGTH_SLACK = _SHIPPED_BOND_LENGTH_SLACK * float(
            options["bond_slack"]
        )
    if options["dedup_tol"] is not None:
        _DECONSTRUCT.DEDUPLICATION_MAX_RMSD = float(options["dedup_tol"])
    if options["no_dedup"]:
        _DECONSTRUCT._resolve_name = _resolve_name_without_dedup

    def restore() -> None:
        (
            _DECONSTRUCT.BOND_LENGTH_SLACK,
            _DECONSTRUCT.DEDUPLICATION_MAX_RMSD,
            _DECONSTRUCT._resolve_name,
        ) = saved

    return restore


def _start_override(options: dict, name: str) -> dict | None:
    """The start-cell transform for one structure, or None (default start)."""
    scale = options["start_cell_scale"]
    seed = options["random_start"]
    if scale is None and seed is None:
        return None
    factors = np.ones(3)
    offsets = np.zeros(3)
    if seed is not None:
        rng = np.random.default_rng([int(seed), zlib.crc32(name.encode("utf-8"))])
        factors = 1.0 + rng.uniform(-RANDOM_START_LENGTH, RANDOM_START_LENGTH, 3)
        offsets = rng.uniform(-RANDOM_START_ANGLE, RANDOM_START_ANGLE, 3)
    return {
        "scale": 1.0 if scale is None else float(scale),
        "factors": factors,
        "offsets": offsets,
    }


@contextlib.contextmanager
def start_cell(override: dict | None, record: dict) -> Iterator[None]:
    """Transform the optimizer's start cell for the builds inside the block.

    ``BuildPlan.initial_parameters`` has one caller (``build_framework``),
    so wrapping it moves exactly the Nelder-Mead start and nothing else.
    Lengths are scaled (``scale * factor``), angles offset, both in the
    crystal system's free vector, so a restricted start stays restricted.
    The reference and transformed start cells go into ``record``.
    """
    if override is None:
        yield
        return
    from autografs.alignment import BuildPlan

    original = BuildPlan.initial_parameters
    record["start_cell_reference"] = None
    record["start_cell"] = None

    def transformed(plan) -> np.ndarray:
        x0 = np.array(original(plan), dtype=float)
        param = plan.cell_param
        n_cell = param.n_free
        record["start_cell_reference"] = [float(v) for v in param.expand(x0[:n_cell])]
        angle_entries = _ANGLE_ENTRIES.get(param.system, ())
        n_length = n_angle = 0
        for entry in range(n_cell):
            if entry in angle_entries:
                x0[entry] += override["offsets"][n_angle]
                n_angle += 1
            else:
                x0[entry] *= override["scale"] * override["factors"][n_length]
                n_length += 1
        record["start_cell"] = [float(v) for v in param.expand(x0[:n_cell])]
        return x0

    BuildPlan.initial_parameters = transformed
    try:
        yield
    finally:
        BuildPlan.initial_parameters = original


def _with_cell(topology, lattice, spacegroup_number: int):
    """A copy of ``topology`` on ``lattice``, slot fractional coordinates kept."""
    from pymatgen.core import Molecule

    restricted = topology.copy()
    slots = []
    for slot in topology.slots:
        moved = copy.deepcopy(slot)
        frac = topology.cell.get_fractional_coords(slot.atoms.cart_coords)
        moved.atoms = Molecule(
            slot.atoms.species,
            lattice.get_cartesian_coords(frac),
            site_properties=slot.atoms.site_properties,
        )
        # deepcopy carries the source slot's cached arm geometry
        moved._clear_geometry_caches()
        slots.append(moved)
    restricted.slots = np.array(slots, dtype=object)
    restricted.cell = lattice
    restricted.spacegroup_number = spacegroup_number
    return restricted


def restrict_cell(topology, structure) -> tuple[object, dict]:
    """Restrict the self-blueprint's cell freedom to the crystal's system.

    ``topology_from_deconstruction`` sets spacegroup 1 (all six parameters
    free); ``CellParametrization`` reads only the spacegroup number and the
    blueprint cell, so a representative number of the experimental crystal
    system plus the cell snapped to that system's ideal metric is the
    library arm's restriction, with no src change. Returns the topology to
    build and the record fields describing what was applied.
    """
    from pymatgen.core import Lattice
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    from autografs.alignment import CellParametrization

    info: dict = {"cell_system": None, "cell_system_applied": "triclinic"}
    try:
        system = SpacegroupAnalyzer(
            structure,
            symprec=CELL_SYSTEM_SYMPREC,
            angle_tolerance=CELL_SYSTEM_ANGLE_TOLERANCE,
        ).get_crystal_system()
    except Exception as exc:  # noqa: BLE001 - spglib failure keeps P1
        info["cell_restriction_error"] = f"{type(exc).__name__}: {exc}"
        return topology, info
    info["cell_system"] = system
    if system == "triclinic":
        info["cell_restriction_conforms"] = True
        return topology, info
    abc = np.array(topology.cell.abc, dtype=float)
    stored_angles = np.array(topology.cell.angles, dtype=float)

    def ideal_metric(candidate: str) -> tuple[int, np.ndarray] | None:
        number = _SYSTEM_SPACEGROUP[candidate]
        angles = tuple(float(a) for a in stored_angles)
        if candidate in ("trigonal", "hexagonal") and np.allclose(
            angles, (90.0, 90.0, 120.0), atol=CONFORM_ANGLE_TOLERANCE
        ):
            # hexagonal axes are detected at 1e-3 degrees; snap them first
            angles = (90.0, 90.0, 120.0)
        param = CellParametrization(
            spacegroup_number=number, blueprint_abc=tuple(abc), blueprint_angles=angles
        )
        ideal = np.array(param.expand(param.seed(abc)), dtype=float)
        conforms = np.all(
            np.abs(ideal[:3] / abc - 1.0) <= CONFORM_LENGTH_TOLERANCE
        ) and np.all(np.abs(ideal[3:] - stored_angles) <= CONFORM_ANGLE_TOLERANCE)
        return (number, ideal) if conforms else None

    # the crystal's own system first, then the lower systems the same
    # lattice can satisfy in another cell (a primitive rhombohedral cell of
    # an F-centred cubic crystal: measured on ja4012707_si_003, a = b = c,
    # 60 degrees). The stored cell is never re-set: the self-blueprint and
    # every other arm are erected in it
    for rank, candidate in enumerate((system, *_SUBSYSTEMS[system])):
        found = ideal_metric(candidate)
        if rank == 0:
            info["cell_restriction_conforms"] = found is not None
        if found is None:
            continue
        number, ideal = found
        restricted = _with_cell(topology, Lattice.from_parameters(*ideal), number)
        info["cell_system_applied"] = CellParametrization(
            spacegroup_number=number,
            blueprint_abc=tuple(float(v) for v in restricted.cell.abc),
            blueprint_angles=tuple(float(v) for v in restricted.cell.angles),
        ).system
        return restricted, info
    return topology, info


def _save(framework, save_dir: str | None, arm: str, name: str, record: dict) -> None:
    """``Framework.save`` a closed rebuild to ``save_dir/arm/<name>.json``."""
    if save_dir is None:
        return
    path = Path(save_dir) / arm / f"{name}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        framework.save(path)
        record["saved"] = str(path)
    except Exception as exc:  # noqa: BLE001 - a failed save must not lose the record
        record["save_error"] = f"{type(exc).__name__}: {exc}"


def selftemplate_one(
    mofgen: Autografs, source, max_rmsd: float, options: dict | None = None
) -> dict:
    options = _options(options)
    name = Path(str(source)).name
    record: dict = {"outcome": None, "error": None, "seconds": 0.0}
    start = time.perf_counter()
    try:
        result = mofgen.deconstruct(source)
    except (AutografsError, ValueError, KeyError, IndexError) as exc:
        record["outcome"] = "deconstruction_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    record["n_units"] = len(result.units)
    record["n_fragment_types"] = len(result.fragments)
    record["fold"] = result.n_periodic_components
    if result.rod_units:
        if _cell_ablation(options):
            record["outcome"] = "skipped_rod_ablation"
            record["seconds"] = time.perf_counter() - start
            return record
        return _rod_selftemplate(
            mofgen,
            result,
            record,
            start,
            max_rmsd,
            save_dir=options["save_dir"],
            name=name,
        )
    # catenated structures are IN scope: the recipe holds every
    # component's units, so the erected blueprint is a disconnected
    # quotient whose nets share the one real cell at their true
    # relative offset, and the build places all of them together
    try:
        topology, mapping = topology_from_deconstruction(result)
    except TopologyExtractionError as exc:
        record["outcome"] = "no_blueprint"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    record["n_slots"] = len(topology)
    mappings = {
        index: copy.deepcopy(result.fragments[fragment_name])
        for index, fragment_name in mapping.items()
    }
    if _cell_ablation(options):
        record["experimental_cell"] = [
            float(v) for v in (*topology.cell.abc, *topology.cell.angles)
        ]
    if options["cell_restriction"] == "crystal-system":
        topology, restriction = restrict_cell(topology, result.structure)
        record.update(restriction)
    try:
        with start_cell(_start_override(options, name), record):
            framework = build_framework(
                topology, mappings, max_rmsd=max_rmsd, verify_net=True
            )
    except NetMismatchError as exc:
        record["outcome"] = "verify_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    except AutografsError as exc:
        record["outcome"] = "build_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    except Exception as exc:  # noqa: BLE001 - a build bug is data
        record["outcome"] = "build_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    built = framework.structure
    experimental = result.structure
    record["volume_ratio"] = (built.volume / len(built)) / (
        experimental.volume / len(experimental)
    )
    record["min_contact"] = framework.min_contact()
    record["bond_residual"] = bond_residuals(framework)
    matched = (
        built.composition.reduced_formula == experimental.composition.reduced_formula
    )
    record["formula"] = built.composition.reduced_formula
    record["experimental_formula"] = experimental.composition.reduced_formula
    record["outcome"] = "closed_self" if matched else "composition_mismatch"
    record["seconds"] = time.perf_counter() - start
    if record["outcome"] == "closed_self":
        _save(framework, options["save_dir"], "self", name, record)
    return record


def _rod_selftemplate(
    mofgen: Autografs,
    result,
    record: dict,
    start: float,
    max_rmsd: float,
    *,
    save_dir: str | None = None,
    name: str = "structure",
) -> dict:
    """The rod arm: rebuild on the crystal's own slot run.

    Single rod, single periodic component only (the multi-rod and
    catenated-rod cases await their own increment). Closure gates on
    exact net verification against the injected run - the rod-form
    signature comparison, the rod's continuation supplied by the run
    since a self-blueprint has no edge centers to contract - plus
    composition and whole-supercell atom count (the builder stacks at
    least two repeats), with per-atom packing recorded. Earlier sweeps
    recorded verification without gating on it and let the verifier
    re-detect runs on the blueprint, which a P1 self-blueprint defeats:
    0 of 203 composition-exact rebuilds verified, for that reason and
    not for any property of the builds.
    """
    from autografs.extract_topology import rod_topology_from_deconstruction

    if len(result.rod_units) != 1 or result.n_periodic_components != 1:
        record["outcome"] = "skipped_multirod"
        record["seconds"] = time.perf_counter() - start
        return record
    try:
        topology, run, lateral_mapping, fragment = rod_topology_from_deconstruction(
            result
        )
    except (TopologyExtractionError, AutografsError, ValueError) as exc:
        record["outcome"] = "no_blueprint"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    laterals = {
        index: copy.deepcopy(result.fragments[name])
        for index, name in lateral_mapping.items()
    }
    from autografs.rod_build import build_rod_framework

    try:
        framework = build_rod_framework(
            topology,
            fragment,
            laterals,
            run=run,
            # the same shape gate as the finite arm. Left at the rod
            # builder's default (0.35) this arm gated at a threshold the
            # header claimed was 0.5 (round-5 review, A6)
            max_rmsd=max_rmsd,
            min_distance=None,
            bond_tolerance=10.0,
            verify_net=False,
            # the self-blueprint is at the crystal's own size, so the
            # transverse scale starts at exactly 1 - the library-net
            # heuristic landed orders of magnitude off on real P1
            # embeddings (measured: scale 183 where 1 was correct) -
            # and the band guards against the compressed pairing basin
            # (measured: seeded-only sweep median |vr-1| 0.324)
            initial_scale=1.0,
            scale_band=0.25,
        )
    except AutografsError as exc:
        record["outcome"] = "build_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    except Exception as exc:  # noqa: BLE001 - a build bug is data
        record["outcome"] = "build_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = time.perf_counter() - start
        return record
    built = framework.structure
    experimental = result.structure
    record["rod"] = True
    record["volume_ratio"] = (built.volume / len(built)) / (
        experimental.volume / len(experimental)
    )
    record["min_contact"] = framework.min_contact()
    record["bond_residual"] = bond_residuals(framework)
    try:
        framework.verify_net(topology, runs=[run])
        record["net_verified"] = True
    except AutografsError as exc:
        record["net_verified"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"
    matched = (
        built.composition.reduced_formula == experimental.composition.reduced_formula
        and len(built) % len(experimental) == 0
    )
    record["formula"] = built.composition.reduced_formula
    record["experimental_formula"] = experimental.composition.reduced_formula
    # the same gate order as the finite arm: a build that realizes a
    # different net is verify_failed whatever its formula says
    if not record["net_verified"]:
        record["outcome"] = "verify_failed"
    else:
        record["outcome"] = "closed_self" if matched else "composition_mismatch"
    record["seconds"] = time.perf_counter() - start
    if record["outcome"] == "closed_self":
        _save(framework, save_dir, "rod-self", name, record)
    return record


def _init_worker(
    topofile: str | None, max_rmsd: float, options: dict | None = None
) -> Callable[[], None]:
    _WORKER["mofgen"] = Autografs(topofile=topofile) if topofile else Autografs()
    _WORKER["max_rmsd"] = max_rmsd
    _WORKER["options"] = _options(options)
    return apply_process_options(options)


def _run_worker(path: str) -> tuple[str, dict]:
    name = Path(path).name
    try:
        return name, selftemplate_one(
            _WORKER["mofgen"], path, _WORKER["max_rmsd"], _WORKER["options"]
        )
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
    options: dict | None = None,
    args: dict | None = None,
) -> dict:
    """Self-template every structure; returns the results payload.

    ``options`` holds the round-7 ablations (``DEFAULT_OPTIONS`` keys, all
    off by default); ``args`` is the command line, recorded in the header.
    A checkpoint is per arm: it records no options, so resuming one under
    different options would mix arms.
    """
    options = _options(options)
    records: dict[str, dict] = {}
    if checkpoint and checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    # a run killed mid-write leaves a truncated last line
                    continue
                records[entry["name"]] = entry["record"]
        print(f"resuming: {len(records)} already done")
    todo = [p for p in corpus if p.name not in records]
    handle = checkpoint.open("a", encoding="utf-8") if checkpoint else None
    # the main process too: the header reads the effective constants
    restore = apply_process_options(options)
    effective = {
        "bond_length_slack": _DECONSTRUCT.BOND_LENGTH_SLACK,
        "deduplication_max_rmsd": (
            None if options["no_dedup"] else _DECONSTRUCT.DEDUPLICATION_MAX_RMSD
        ),
    }
    try:
        if n_jobs > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_worker,
                initargs=(topofile, max_rmsd, options),
            ) as pool:
                for index, (name, record) in enumerate(
                    pool.map(_run_worker, [str(p) for p in todo], chunksize=2), 1
                ):
                    records[name] = record
                    _report(index, len(todo), name, record, handle)
        else:
            _init_worker(topofile, max_rmsd, options)
            for index, path in enumerate(todo, 1):
                name, record = _run_worker(str(path))
                records[name] = record
                _report(index, len(todo), name, record, handle)
    finally:
        restore()
        if handle:
            handle.close()
    return {
        "benchmark": "selftemplate",
        "code": code_version(),
        "git_describe": git_describe(),
        "args": args,
        "options": options,
        **effective,
        "random_start_amplitude": {
            "length": RANDOM_START_LENGTH,
            "angle_degrees": RANDOM_START_ANGLE,
        },
        "max_rmsd": max_rmsd,
        "n_structures": len(records),
        "outcomes": dict(Counter(r["outcome"] for r in records.values())),
        "structures": records,
    }


def _report(index: int, total: int, name: str, record: dict, handle) -> None:
    print(f"[{index}/{total}] {name}: {record['outcome']}", flush=True)
    if handle:
        handle.write(json.dumps({"name": name, "record": record}, default=str) + "\n")
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", help="directory, glob, manifest, or single CIF")
    parser.add_argument("-o", "--output", default="selftemplate.json")
    parser.add_argument("--max-rmsd", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--topofile", default=None)
    parser.add_argument(
        "--names",
        default=None,
        help="file of structure names (record keys or stems), one per line",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="save closed rebuilds to DIR/self/<name>.json and "
        "DIR/rod-self/<name>.json",
    )
    parser.add_argument(
        "--bond-slack",
        type=float,
        default=None,
        help="multiply deconstruct.BOND_LENGTH_SLACK by this factor",
    )
    dedup = parser.add_mutually_exclusive_group()
    dedup.add_argument(
        "--no-dedup",
        action="store_true",
        help="each unit instance is its own fragment (no representative)",
    )
    dedup.add_argument(
        "--dedup-tol",
        type=float,
        default=None,
        help="deconstruct.DEDUPLICATION_MAX_RMSD override (shipped 0.1)",
    )
    parser.add_argument(
        "--start-cell-scale",
        type=float,
        default=None,
        help="scale the cell optimizer's start lengths (finite path)",
    )
    parser.add_argument(
        "--random-start",
        type=int,
        default=None,
        metavar="SEED",
        help="perturb the start cell: lengths x U(0.9,1.1), angles +U(-5,5) deg",
    )
    parser.add_argument(
        "--cell-restriction",
        choices=["crystal-system"],
        default=None,
        help="optimize only the experimental crystal system's free parameters",
    )
    args = parser.parse_args()
    if args.bond_slack is not None and args.bond_slack <= 0:
        parser.error("--bond-slack must be positive")
    if args.dedup_tol is not None and args.dedup_tol < 0:
        parser.error("--dedup-tol must be non-negative")
    if args.start_cell_scale is not None and args.start_cell_scale <= 0:
        parser.error("--start-cell-scale must be positive")
    if args.random_start is not None and args.random_start < 0:
        parser.error("--random-start SEED must be non-negative")

    corpus = _collect(args.corpus)
    if args.names is not None:
        corpus = filter_names(corpus, read_names(args.names))
    if args.limit is not None:
        corpus = corpus[: args.limit]
    if not corpus:
        raise SystemExit(f"no structures matched {args.corpus!r}")
    n_jobs = os.cpu_count() or 1 if args.n_jobs == -1 else args.n_jobs
    header_args = {"argv": sys.argv, **vars(args)}
    print(f"git {git_describe()} args {json.dumps(header_args)}", flush=True)
    payload = run(
        corpus,
        max_rmsd=args.max_rmsd,
        topofile=args.topofile,
        n_jobs=n_jobs,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        options={
            "save_dir": args.save_dir,
            "bond_slack": args.bond_slack,
            "no_dedup": args.no_dedup,
            "dedup_tol": args.dedup_tol,
            "start_cell_scale": args.start_cell_scale,
            "random_start": args.random_start,
            "cell_restriction": args.cell_restriction,
        },
        args=header_args,
    )
    Path(args.output).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{payload['n_structures']} structures -> {args.output}")
    for outcome, count in sorted(payload["outcomes"].items()):
        print(f"  {outcome:<24} {count}")


if __name__ == "__main__":
    main()
