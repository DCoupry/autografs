"""
Builder module for AuToGraFS framework generation.

This module contains the main Autografs class responsible for generating
Metal-Organic Frameworks (MOFs) and other periodic crystalline structures
from topological blueprints and Secondary Building Units (SBUs).

Classes
-------
Autografs
    Main framework maker class for generating structures.

Functions
---------
build_framework
    Library-independent build core, usable from worker processes.

Examples
--------
>>> from autografs.builder import Autografs
>>> mofgen = Autografs()
>>> topology = mofgen.topologies["pcu"]
>>> mappings = mofgen.list_building_units(sieve="pcu")
>>> graph = mofgen.build(topology, mappings={k: v[0] for k, v in mappings.items()})
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import time
from collections import deque
from collections.abc import Iterable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any

import dill
import numpy as np
from pymatgen.core.structure import Structure
from scipy.optimize import minimize
from tqdm.auto import tqdm

import autografs.alignment
import autografs.data
import autografs.deconstruct
import autografs.enumeration
import autografs.harvest
import autografs.rod_build
import autografs.rods
import autografs.topology_io
import autografs.utils
import autografs.validation
from autografs.exceptions import (
    AlignmentError,
    MissingLibraryError,
    NetMismatchError,
    OverlapError,
    RelaxationError,
    ValidationError,
)
from autografs.fragment import Fragment
from autografs.framework import Framework
from autografs.topology import Topology

__all__ = [
    "Autografs",
    "build_framework",
]

logger = logging.getLogger(__name__)

# Constants for cell parameter optimization
NELDER_MEAD_XATOL = 0.1  # Absolute tolerance for cell parameter convergence
NELDER_MEAD_FATOL = 0.01  # Absolute tolerance for RMSE convergence
# Iteration budget PER FREE CELL PARAMETER: cubic optimizes a single
# length, triclinic six parameters - a flat budget starved the latter
NELDER_MEAD_MAXITER = 100

# Embedding relaxation (#197): how much worse the relaxed solution's
# worst bond may close than the best reference before that reference is
# kept instead. NOT zero, and not noise-sized: a modest closure cost
# bought with a large packing gain is exactly what #174 is for - the
# corpus measurement that motivated it traded bond residual 0.091 ->
# 0.214 A for a 5x better volume ratio, and refusing that would refuse
# the feature. What this budget exists to catch is the pathological
# case, where the objective walks off to a 0.9 A open bond for nothing.
CLOSURE_REGRESSION_TOLERANCE = 0.2


# Initial-simplex step for slot-displacement coordinates, in Angstroms
# (the displacement bases are metric-orthonormalized, so a step IS a
# distance). scipy seeds coordinates that start at exactly zero with
# zdelt = 0.00025 - four orders of magnitude below both the cell
# coordinates' steps and NELDER_MEAD_XATOL - and every displacement
# starts at exactly zero, so by default the displacement block of the
# simplex is born nearly degenerate and Nelder-Mead explores it slowly
# or not at all.
#
# Deliberately applied ONLY to the closure-only guard reference, not to
# the main relaxed solve. Seeding the main solve lets it reach the
# relaxed objective's true optimum, and on shape-mismatched nets that
# optimum IS the #197 pathology (measured here: pts x2.88 cell, etb-e
# x1.58, guard-passing closure) - the shipped DIRECTION_WEIGHT was
# calibrated against the hobbled explorer, so un-hobbling it without
# recalibrating the weight re-opens the very failure #197 closed. The
# closure-only reference is safe to seed: it starts AT the fixed-slot
# solution and minimizes pure closure, so it can only refine that
# solution locally, and unseeded it under-converged so badly it lost to
# a solution its feasible set strictly contains.
DISPLACEMENT_SIMPLEX_STEP = 0.25

# Whether the MAIN relaxed solve gets the displacement-seeded simplex.
# Off, by measurement, and not pending a better weight: the seeded
# sweep (scripts/benchmarks/calibrate_direction_weight.py, first 600
# CoRE MOF 2025, weights 0.1-2.0) found that at EVERY weight the seeded
# explorer's optimum on shape-mismatched nets is the #197 pathology
# (pts x2.9, tbo x2.3, at guard-passing closure - the relaxed candidate
# closes acceptably, so no closure budget catches it), and no volume
# screen separates that from genuine corrections (the corpus's largest
# real win inflates x1.69; the etb-e pathology sits at x1.56). The
# working design splits the explorers instead: unseeded for the relaxed
# objective, seeded-from-the-fixed-solution for the closure-only
# reference. The calibration driver flips this per arm.
SEED_MAIN_SOLVE = False


def _displacement_simplex(plan, x0) -> np.ndarray | None:
    """A simplex whose displacement steps are bond-scale, not zdelt."""
    if not plan.n_slot_free:
        return None
    x0 = np.asarray(x0, dtype=float)
    n_cell = plan.cell_param.n_free
    vertices = [x0]
    for index in range(x0.size):
        vertex = x0.copy()
        if index < n_cell:
            # scipy's own rule for the cell block, reproduced so the
            # explicit simplex does not change behaviour there
            vertex[index] += 0.05 * vertex[index] if vertex[index] else 0.00025
        else:
            vertex[index] += DISPLACEMENT_SIMPLEX_STEP
        vertices.append(vertex)
    return np.asarray(vertices)


def _data_dir() -> Path:
    """The bundled package data directory."""
    return Path(autografs.data.__path__[0])


def _check_subset(subset, available, what: str) -> None:
    """Raise on subset entries absent from the available names."""
    unknown = set(subset) - set(available)
    if unknown:
        raise ValueError(f"Unknown {what} in subset: {sorted(unknown)}")


def _nm_options(n_free: int) -> dict:
    """Nelder-Mead convergence options, maxiter scaled per free parameter."""
    return {
        "xatol": NELDER_MEAD_XATOL,
        "fatol": NELDER_MEAD_FATOL,
        "maxiter": NELDER_MEAD_MAXITER * n_free,
    }


def _refine(plan, x0, objective=None, seed_displacements=False):
    """Nelder-Mead over a plan's free parameters."""
    options = _nm_options(plan.cell_param.n_free + plan.n_slot_free)
    if seed_displacements:
        simplex = _displacement_simplex(plan, x0)
        if simplex is not None:
            options["initial_simplex"] = simplex
    result = minimize(
        plan.residual if objective is None else objective,
        x0,
        method="Nelder-Mead",
        options=options,
    )
    return result.x


def _refine_cell_only(plan, x0):
    """The fixed-slot solution, in the relaxed plan's parameter space.

    Optimizes the closure over the cell block alone with every slot
    displacement pinned at zero, so the result is the build the caller
    would get with the flag off - the reference the relaxation
    guarantee is stated against.
    """
    n_cell = plan.cell_param.n_free
    zeros = np.zeros(plan.n_slot_free)

    def objective(cell_free: np.ndarray) -> float:
        return float(plan.closure_residual(np.concatenate([cell_free, zeros])))

    result = minimize(
        objective,
        np.asarray(x0)[:n_cell],
        method="Nelder-Mead",
        options=_nm_options(n_cell),
    )
    return np.concatenate([result.x, zeros])


def _equal_budget_control(plan, fixed_parameters):
    """The fixed-slot solution restarted on the closure-only budget.

    Diagnostic only (round-6 review, B2). The closure-only candidate
    differs from the fixed-slot reference in two ways at once: it frees
    the slot displacements, AND it is a second Nelder-Mead leg from a
    fresh simplex with a larger iteration budget. This control keeps the
    second and drops the first - the same start (the fixed-slot
    endpoint), the same re-seeded simplex restricted to the cell block,
    the same ``maxiter``, every displacement pinned at zero - so a
    closure-only gain the control also reaches is the restart, not the
    freedom.
    """
    n_cell = plan.cell_param.n_free
    zeros = np.zeros(plan.n_slot_free)
    start = np.asarray(fixed_parameters, dtype=float)
    # equal budget: maxiter counted over the FULL relaxed parameter set,
    # exactly as the closure-only candidate's _refine counts it
    options = _nm_options(n_cell + plan.n_slot_free)
    simplex = _displacement_simplex(plan, start)
    if simplex is not None:
        # vertices 0..n_cell are the start and its cell-block steps; their
        # cell coordinates are the closure-only candidate's own simplex
        # with the displacement vertices dropped
        options["initial_simplex"] = simplex[: n_cell + 1, :n_cell]

    def objective(cell_free: np.ndarray) -> float:
        return float(plan.closure_residual(np.concatenate([cell_free, zeros])))

    result = minimize(objective, start[:n_cell], method="Nelder-Mead", options=options)
    return np.concatenate([result.x, zeros])


#: ``equal_budget_control`` value that also KEEPS the control solution
#: (the build the relax-vs-crystal benchmark needs as its third arm).
EQUAL_BUDGET_KEEP = "keep"


def build_framework(
    topology: Topology,
    mappings: dict[int, Fragment],
    refine_cell: bool = True,
    verbose: bool = False,
    max_rmsd: float | None = None,
    min_distance: float | None = None,
    verify_net: bool = False,
    relax_embedding: bool = False,
    empty_slots: Iterable[int] = (),
    bond_tolerance: float | None = None,
    strict: bool = False,
    bond_target_scale: float = 1.0,
    relieve: bool = False,
    equal_budget_control: bool | str = False,
) -> Framework:
    """Build one framework from validated slot-index mappings.

    This is the library-independent core of Autografs.build(): it
    needs no SBU or topology library, only a topology and one private
    Fragment per slot index, which also makes it usable from worker
    processes. Most callers want Autografs.build(), which resolves
    names and slot types first.

    Parameters
    ----------
    topology : Topology
        The blueprint; not modified.
    mappings : dict[int, Fragment]
        One (private) Fragment per slot index, as produced by
        Autografs._validate_mappings.
    refine_cell : bool, optional
        Optimize the crystal system's free cell parameters.
    verbose : bool, optional
        Log alignment details.
    max_rmsd : float or None, optional
        Directional shape-mismatch gate; see Autografs.build.
    min_distance : float or None, optional
        Post-build overlap gate; see Autografs.build.
    verify_net : bool, optional
        Topological gate; see Autografs.build.
    relax_embedding : bool, optional
        Embedding relaxation (#174): free the blueprint's
        symmetry-allowed slot displacements alongside the cell and add
        anchor-direction terms to the objective; see Autografs.build.
    empty_slots : iterable of int, optional
        2-connected slots deliberately left empty (#179); see
        Autografs.build.
    bond_tolerance : float or None, optional
        Closure gate; see Autografs.build.
    strict : bool, optional
        Refuse structures that are not usable; see Autografs.build. Off by default.
    equal_budget_control : bool or "keep", optional
        Diagnostic for embedding relaxation; see Autografs.build. Off by
        default.

    Returns
    -------
    Framework
        The built framework.
    """
    t0 = time.time()
    if equal_budget_control not in (False, True, EQUAL_BUDGET_KEEP):
        raise ValueError(
            f"equal_budget_control must be False, True or {EQUAL_BUDGET_KEEP!r}, "
            f"not {equal_budget_control!r}."
        )
    if equal_budget_control and not relax_embedding:
        # a diagnostic that silently does nothing reads as a measurement
        raise ValueError("equal_budget_control needs relax_embedding=True.")
    if strict:
        # strict turns the existing gates on together rather than
        # introducing new ones, and never overrides a threshold the
        # caller stated: an explicit bond_tolerance=1.0 means 1.0.
        if bond_tolerance is None:
            bond_tolerance = autografs.validation.STRICT_BOND_TOLERANCE
        if min_distance is None:
            min_distance = autografs.validation.STRICT_MIN_DISTANCE
    empty_slots = sorted(set(empty_slots))
    plan = autografs.alignment.prepare_build(
        topology,
        mappings,
        relax_embedding=relax_embedding,
        empty_slots=empty_slots,
        bond_target_scale=bond_target_scale,
    )
    x0 = plan.initial_parameters()
    relaxation_report: dict | None = None
    if refine_cell and plan.has_pairs:
        # Nelder-Mead on the bond-length pair residual over the
        # crystal system's free parameters only (a cubic net
        # optimizes a single length) plus, under embedding
        # relaxation, the slot displacements; the objective works on
        # plain arrays — no Molecule/Fragment copies per evaluation
        # (one Lattice is constructed per cell evaluation)
        best_parameters = _refine(plan, x0, seed_displacements=SEED_MAIN_SOLVE)
        if plan.n_slot_free:
            # freeing the slots must not COST closure (#197). The
            # relaxed objective carries the anchor-direction terms as
            # well, so its optimum is not the best-closing point and on
            # a net whose SBU/slot shape mismatch is large it can be a
            # much worse one. Two references are optimized for
            # comparison and the best-closing of the three is kept:
            #
            #  - the *fixed-slot* solution (displacements pinned at
            #    zero). This is the one the caller actually compares
            #    against - "did turning the flag on make my structure
            #    worse?" - so it is the reference the guarantee is
            #    stated in terms of.
            #  - closure alone over the FULL relaxed parameter set,
            #    which can beat both when the extra dof genuinely help
            #    and only the direction terms were leading it astray.
            #
            # The tolerance is deliberately not zero: a small closure
            # cost bought with a large packing gain is the whole point
            # of #174 (measured on the corpus: bond residual 0.091 ->
            # 0.214 A for a 5x better volume ratio), so only a
            # regression past CLOSURE_REGRESSION_TOLERANCE is refused.
            fixed_parameters = _refine_cell_only(plan, x0)
            candidates = [
                ("relaxed", best_parameters),
                # started from the FIXED-SLOT solution, not x0: its
                # feasible set contains that solution (displacements at
                # zero are admissible), so from this start it can only
                # match or beat the reference. From x0 it routinely
                # under-converged and lost to the reference it strictly
                # contains, which quietly disarmed this candidate.
                (
                    "closure-only",
                    _refine(
                        plan,
                        fixed_parameters,
                        objective=plan.closure_residual,
                        seed_displacements=True,
                    ),
                ),
                ("fixed-slot", fixed_parameters),
            ]
            scored = [
                (name, params, float(plan.closure_deviations(params).max()))
                for name, params in candidates
            ]
            relaxed_worst = scored[0][2]
            budget = min(worst for _, _, worst in scored) + CLOSURE_REGRESSION_TOLERANCE
            kept = "relaxed"
            if relaxed_worst > budget:
                kept, best_parameters, worst = min(scored[1:], key=lambda s: s[2])
                logger.debug(
                    f"Embedding relaxation on {topology.name!r} closed to "
                    f"{relaxed_worst:.3f} A, past the "
                    f"{CLOSURE_REGRESSION_TOLERANCE:.2f} A budget over the "
                    f"best reference; keeping the {kept} solution "
                    f"({worst:.3f} A)."
                )
            relaxation_report = {
                "n_slot_free": plan.n_slot_free,
                "kept": kept,
                "closure_scores": {name: worst for name, _, worst in scored},
            }
            if equal_budget_control:
                # scored AFTER the guard has decided, and outside its
                # candidate list, so the kept solution is untouched unless
                # the caller asked to keep the control explicitly
                control = _equal_budget_control(plan, fixed_parameters)
                relaxation_report["closure_scores"]["equal-budget-control"] = float(
                    plan.closure_deviations(control).max()
                )
                if equal_budget_control == EQUAL_BUDGET_KEEP:
                    best_parameters = control
                    relaxation_report["kept"] = "equal-budget-control"
    else:
        if verbose:
            logger.info("\t[x] No cell refinement performed.")
        best_parameters = x0
    best_alignment, lattice, slot_rmsds = plan.finalize(best_parameters)
    relief_report: dict | None = None
    if relieve:
        # spin the 2-connected units about their own anchor line: every
        # bond is preserved exactly, so this runs AFTER closure is
        # settled and cannot disturb it
        best_alignment, before_contact, after_contact = (
            autografs.alignment.relieve_clashes(plan, lattice, best_alignment)
        )
        if math.isfinite(before_contact):
            relief_report = {
                "contact_before": before_contact,
                "contact_after": after_contact,
            }
            if verbose:
                logger.info(
                    f"	Relief pass: closest inter-unit contact "
                    f"{before_contact:.2f} -> {after_contact:.2f} A."
                )
    if max_rmsd is not None:
        bad_slots = {i: r for i, r in slot_rmsds.items() if r > max_rmsd}
        if bad_slots:
            worst = max(bad_slots.values())
            raise AlignmentError(
                f"{len(bad_slots)} of {len(slot_rmsds)} slots exceed "
                f"max_rmsd={max_rmsd:.3f} (worst: {worst:.3f}) "
                f"on topology {topology.name}: {sorted(bad_slots)}"
            )
    # how well the build actually closes. max_rmsd measures the *shape*
    # match of each SBU against its slot and min_distance measures
    # overlap; neither can see a framework whose units are correctly
    # shaped and comfortably spaced with every bond between them half an
    # Angstrom too long. Measured separately from the optimizer's own
    # score because under embedding relaxation the objective carries
    # direction terms too and can trade closure against them.
    worst_bond = 0.0
    if plan.has_pairs:
        worst_bond = float(plan.closure_deviations(best_parameters).max())
        if bond_tolerance is not None and worst_bond > bond_tolerance:
            raise AlignmentError(
                f"Build on {topology.name} does not close: worst "
                f"inter-SBU bond deviates {worst_bond:.2f} A from its "
                f"covalent target (bond_tolerance={bond_tolerance})."
            )
    if verbose:
        a, b, c = lattice.abc
        alpha, beta, gamma = lattice.angles
        logger.info("\t[x] Best cell parameters:")
        logger.info(f"\t\ta={a:<.2f} b={b:<.2f} c={c:<.2f}")
        logger.info(f"\t\talpha={alpha:<.1f} beta={beta:<.1f} gamma={gamma:<.1f}")
        logger.info(f"\t[x] Worst inter-SBU bond deviation: {worst_bond:.3f} A")
        logger.info(
            f"\t[x] Aligned {len(best_alignment)} fragments in {time.time() - t0:.1f} seconds"
        )
    graph = autografs.utils.fragments_to_networkx(
        best_alignment, cell=lattice.matrix, slots=sorted(mappings)
    )
    if empty_slots:
        # verify_net contracts these on the blueprint side, and
        # framework_io / replicated_graph keep the marker alive
        graph.graph["empty_slots"] = list(empty_slots)
    if relief_report is not None:
        graph.graph["relief"] = relief_report
    if relax_embedding:
        # diagnostic, not a schema commitment: which candidate the
        # closure guard kept and at what worst-bond score, plus the
        # EFFECTIVE freedom after empty-slot pinning. n_slot_free == 0
        # means relaxation was requested and disabled -- without this
        # marker that build is indistinguishable from a guard rejection,
        # and a corpus analysis stratified on the blueprint's own count
        # misattributed exactly that population (the paper's #174 arm).
        graph.graph["relaxation"] = relaxation_report or {
            "n_slot_free": plan.n_slot_free,
            "kept": "fixed-slot" if plan.n_slot_free == 0 else "unrefined",
            "closure_scores": None,
        }
    framework = Framework(graph, name=topology.name)
    if min_distance is not None:
        contact = framework.min_contact(cutoff=min_distance)
        if contact < min_distance:
            raise OverlapError(
                f"Closest non-bonded contact is {contact:.2f} A, below "
                f"min_distance={min_distance:.2f} A, on topology "
                f"{topology.name}: overlapping or interpenetrating output."
            )
    if strict:
        # the checks with no gate of their own. Closure and overlap
        # already raised above through bond_tolerance/min_distance, so
        # what is left is the pair of defects nothing could catch:
        # free-floating molecules (measured on 10 builds this way) and
        # coincident atoms.
        report = framework.validate(
            bond_tolerance=None, min_distance=None, require_connected=True
        )
        if not report.ok:
            raise ValidationError(
                f"Build on {topology.name} is not a usable structure: {report}"
            )
    if verify_net:
        framework.verify_net(topology)
    return framework


# combinations are shipped to workers in chunks of this many: the
# topology is pickled once per chunk instead of once per combination
BUILD_CHUNK_SIZE = 8


def _build_one(
    topology: Topology,
    mappings: dict[int, Fragment],
    refine_cell: bool,
    max_rmsd: float | None,
    min_distance: float | None,
    build_options: Mapping[str, Any] | None = None,
) -> Framework | None:
    """Worker-safe build: expected failures become None, not raises.

    ``build_options`` carries the further ``build_framework`` keywords
    ``build_all`` passes through (strict, relieve, bond_tolerance, ...);
    None or empty builds exactly as before they existed.
    """
    try:
        return build_framework(
            topology,
            mappings,
            refine_cell=refine_cell,
            max_rmsd=max_rmsd,
            min_distance=min_distance,
            **(build_options or {}),
        )
    except (AlignmentError, OverlapError, ValidationError, NetMismatchError):
        # the quality gates rejecting a combination is the expected
        # outcome of an enumeration sweep; nothing to report. The last
        # two are raised only by the opt-in strict / verify_net gates.
        return None
    except (AssertionError, ValueError):
        # unexpected failure types: still skip the combination (a sweep
        # must not abort), but leave a diagnosable trace instead of
        # only inflating the error-rate statistic
        logger.debug(f"Unexpected failure building on {topology.name!r}", exc_info=True)
        return None


def _build_chunk(
    args: tuple[
        Topology,
        list[dict[int, Fragment]],
        bool,
        float | None,
        float | None,
        dict[str, Any],
    ],
) -> list[Framework | None]:
    """Build several combinations against one shared topology pickle."""
    topology, chunk, refine_cell, max_rmsd, min_distance, build_options = args
    return [
        _build_one(
            topology, mappings, refine_cell, max_rmsd, min_distance, build_options
        )
        for mappings in chunk
    ]


#: build_framework keywords build_all passes through, with build()'s
#: defaults. Only values differing from these reach a checkpoint key, so
#: a default run keeps the ledger keys it always had.
BUILD_ALL_PASSTHROUGH_DEFAULTS: dict[str, Any] = {
    "verify_net": False,
    "relax_embedding": False,
    "bond_tolerance": None,
    "strict": False,
    "bond_target_scale": 1.0,
    "relieve": False,
}


def _batched(iterable: Iterable, size: int):
    """Consecutive lists of up to ``size`` items (itertools.batched is
    3.12+ and the runtime floor is 3.11)."""
    iterator = iter(iterable)
    while chunk := list(itertools.islice(iterator, size)):
        yield chunk


def _deduplicate_frameworks(frameworks: list[Framework]) -> list[Framework]:
    """Keep the first representative of each equivalence class.

    Structures are pre-binned by reduced formula (different formulas
    can never match), then compared within a bin with pymatgen's
    StructureMatcher at its default tolerances. First occurrence wins,
    so the result order is a stable subsequence of the input.
    """
    from pymatgen.analysis.structure_matcher import StructureMatcher

    matcher = StructureMatcher()
    kept: list[Framework] = []
    kept_by_formula: dict[str, list[int]] = {}
    for framework in frameworks:
        formula = framework.structure.composition.reduced_formula
        indices = kept_by_formula.setdefault(formula, [])
        if any(
            matcher.fit(kept[index].structure, framework.structure) for index in indices
        ):
            continue
        indices.append(len(kept))
        kept.append(framework)
    if len(kept) < len(frameworks):
        logger.info(
            f"\t[x] Removed {len(frameworks) - len(kept)} structurally "
            "equivalent duplicates."
        )
    return kept


def _iter_combinations(
    options: list[list[str]],
    max_count: int | None,
    rng: np.random.Generator,
):
    """Yield SBU-name combinations: all of them, or a seeded sample.

    When the full product exceeds max_count, distinct index tuples are
    drawn from the seeded generator (deterministic for a given seed)
    and yielded in sorted order.
    """
    total = math.prod(len(choices) for choices in options)
    if max_count is None or total <= max_count:
        yield from itertools.product(*options)
        return
    picks: set[tuple[int, ...]] = set()
    attempts = 0
    limit = 20 * max_count
    while len(picks) < max_count and attempts < limit:
        picks.add(tuple(int(rng.integers(len(choices))) for choices in options))
        attempts += 1
    for pick in sorted(picks):
        yield tuple(options[i][j] for i, j in enumerate(pick))


class _Checkpoint:
    """On-disk ledger of finished build_all combinations.

    One entry per (topology, SBU-choice) combination, keyed by a
    digest of the names: ``<digest>.json.gz`` holds the built
    framework, ``<digest>.failed`` marks a gate rejection. Writes go
    through a temp file and an atomic replace, so a killed run never
    leaves a truncated entry; a rerun pointed at the same directory
    skips finished combinations and reloads their outcomes. The ledger
    records outcomes only, not build settings - reruns must use the
    same gates and seed for the restored results to mean anything.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, Path] = {}
        for path in self.directory.iterdir():
            # a .tmp piece is a write that never committed: ignore it,
            # the combination will simply be rebuilt
            if ".tmp" in path.suffixes:
                continue
            if path.name.endswith((".json.gz", ".failed")):
                self._entries[path.name.split(".", 1)[0]] = path

    @staticmethod
    def key(
        topology_name: str,
        choice: tuple[str, ...],
        settings: Mapping[str, Any] | None = None,
    ) -> str:
        """Deterministic filename-safe digest of one combination.

        ``settings`` are the non-default pass-through build options: a
        combination built strict (say) is a different outcome from the
        same combination built without, so they key differently. With
        none, the payload - and so the key - is exactly what it was
        before the options existed, and old ledgers still resume.
        """
        entries: list[Any] = [topology_name, *choice]
        if settings:
            entries.append({"build_options": dict(settings)})
        payload = json.dumps(entries, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def completed(self, key: str) -> bool:
        return key in self._entries

    def load(self, key: str) -> Framework | None:
        """Recorded outcome: the framework, or None for a rejection."""
        path = self._entries[key]
        if path.name.endswith(".failed"):
            return None
        return Framework.load(path)

    def record(self, key: str, framework: Framework | None) -> None:
        name = f"{key}.json.gz" if framework is not None else f"{key}.failed"
        final = self.directory / name
        # the temp name keeps the real extension last so Framework.save
        # still picks gzip, while '.tmp' marks it uncommitted
        tmp = self.directory / f"{key}.tmp.{name.split('.', 1)[1]}"
        if framework is None:
            tmp.touch()
        else:
            framework.save(tmp)
        tmp.replace(final)
        self._entries[key] = final


class Autografs:
    """Framework maker class to generate periodic structures from topologies.

    AuToGraFS: Automatic Topological Generator for Framework Structures.

    This class manages libraries of Secondary Building Units (SBUs) and
    topological blueprints, providing methods to combine them into
    periodic framework structures.

    Attributes
    ----------
    topologies : dict[str, Topology]
        Dictionary of available topology blueprints, keyed by name.
    sbu : dict[str, Fragment]
        Dictionary of available Secondary Building Units, keyed by name.

    References
    ----------
    .. [1] Addicoat, M., Coupry, D. E., & Heine, T. (2014).
           The Journal of Physical Chemistry A, 118(40), 9607-14.

    Examples
    --------
    >>> mofgen = Autografs()
    >>> print(len(mofgen.topologies))  # Available topologies
    >>> print(len(mofgen.sbu))  # Available building units
    """

    def __init__(
        self,
        xyzfile: str | None = None,
        topofile: str | None = None,
    ) -> None:
        """Initialize the Autografs framework generator.

        Parameters
        ----------
        xyzfile : str or None, optional
            Path to an XYZ file containing custom Secondary Building Units.
            If provided, these SBUs will be added to the default library.
        topofile : str or None, optional
            Path to a pickle file containing custom topologies.
            If None, uses the default RCSR topology library.

        Examples
        --------
        >>> mofgen = Autografs()  # Use defaults
        >>> mofgen = Autografs(xyzfile="my_sbus.xyz")  # Add custom SBUs
        """
        super().__init__()
        # Initialize instance attributes to avoid sharing between instances
        self.topologies: Mapping[str, Topology] = {}
        self.sbu: dict[str, Fragment] = {}
        logger.info(f"{'*':*^78}")
        logger.info(f"*{'AuToGraFS':^76}*")
        logger.info(
            f"*{'Automatic Topological Generator for Framework Structures':^76}*"
        )
        logger.info(f"*{'Addicoat, M., Coupry, D. E., & Heine, T. (2014)':^76}*")
        logger.info(f"*{'The Journal of Physical Chemistry A, 118(40), 9607-14':^76}*")
        logger.info(f"{'*':*^78}")
        logger.info("")
        logger.info("Setting up libraries...")
        self._setup_sbu(xyzfile=xyzfile)
        self._setup_topologies(topofile=topofile)
        logger.info("")

    def build_all(
        self,
        sbu_subset: list[str] | None = None,
        topology_subset: list[str] | None = None,
        refine_cell: bool = True,
        max_rmsd: float | None = None,
        min_distance: float | None = None,
        max_per_topology: int | None = None,
        seed: int | None = None,
        n_jobs: int = 1,
        deduplicate: bool = False,
        checkpoint_dir: str | Path | None = None,
        verify_net: bool = False,
        relax_embedding: bool = False,
        bond_tolerance: float | None = None,
        strict: bool = False,
        bond_target_scale: float = 1.0,
        relieve: bool = False,
        rank_by_spread: bool = False,
        keep_best: int | None = None,
    ) -> list[Framework]:
        """
        Builds all available structures based on the SBU and Topologies libraries

        Parameters
        ----------
        sbu_subset : list[str] | None, optional
            The subset of SBU to build on, by default None
        topology_subset : list[str] | None, optional
            the subset of topologies to build on, by default None
        refine_cell : bool, optional
            If True, optimizes cell parameters for each build, by default True
        max_rmsd : float or None, optional
            Per-slot alignment RMSD gate forwarded to build(); rejected
            structures are counted as errors, by default None
        min_distance : float or None, optional
            Post-build overlap gate forwarded to build(); structures
            with non-bonded atoms closer than this are counted as
            errors, by default None
        max_per_topology : int or None, optional
            Cap on the SBU combinations attempted per topology. The
            full product over slot types explodes combinatorially on
            multinodal nets; when it exceeds the cap, a seeded random
            sample of distinct combinations is built instead. -1 (or
            None, the default) disables the cap and enumerates
            exhaustively; the total combination count is logged before
            building starts so the cost is visible up front.
        seed : int or None, optional
            Seed for the sampling generator; a fixed seed makes the
            sampled enumeration reproducible.
        n_jobs : int, optional
            Number of worker processes; 1 (default) builds serially in
            this process. Builds are independent, so speedup is close
            to linear once workers are warm. On Windows and macOS the
            spawn start method re-imports the package (pymatgen
            included) in every worker, so a few seconds of warmup
            precede the first results.
        deduplicate : bool, optional
            Drop structurally equivalent duplicates from the result
            (different SBU combinations can converge to the same
            crystal). Matching uses pymatgen's StructureMatcher, keeps
            the first representative of each equivalence class, and is
            off by default: it is quadratic per composition group, and
            the raw enumeration is sometimes the point.
        checkpoint_dir : str, Path or None, optional
            Directory for on-disk checkpointing. Every finished
            combination is recorded there atomically (built frameworks
            as .json.gz, gate rejections as .failed markers); a rerun
            pointed at the same directory skips finished combinations
            and reloads their outcomes instead of rebuilding, so an
            interrupted enumeration resumes where it stopped. The
            ledger records outcomes, not settings - rerun with the
            same gates and seed. None (default) disables checkpointing.
            Pass-through build options that differ from their defaults
            (below) ARE part of each entry's key, so a strict rerun
            never restores a non-strict outcome; default runs keep the
            keys they always had.
        verify_net, relax_embedding, bond_tolerance, strict : optional
            See below.
        bond_target_scale, relieve : optional
            Forwarded to every build, serial or in worker processes,
            with exactly ``build()``'s meaning and defaults; see
            ``Autografs.build``. Rejections by the ``strict`` and
            ``verify_net`` gates (``ValidationError``,
            ``NetMismatchError``) are counted as failures like the other
            gates.
        rank_by_spread : bool, optional
            Order each topology's enumerated combinations by predicted
            edge-scale spread (``validation.scale_spread``, the steric
            balance ``suggest_mappings`` optimizes), best-proportioned
            first, so the returned list and any partial run favour them.
            The ranking is applied to the combinations that would be
            enumerated anyway (after ``max_per_topology`` sampling). It
            is a proxy for packing, not a measured build-quality order.
            False by default: enumeration order is unchanged.
        keep_best : int or None, optional
            Build only the ``keep_best`` lowest-spread combinations per
            topology (implies ``rank_by_spread``). Applied after
            ``max_per_topology`` sampling, so to prune the full product
            leave that cap off. None (default) builds every enumerated
            combination.

        Returns
        -------
        list[Framework]
            the frameworks produced by the building method
        """
        if keep_best is not None and (
            isinstance(keep_best, bool)
            or not isinstance(keep_best, int | np.integer)
            or keep_best < 1
        ):
            raise ValueError(f"keep_best must be a positive integer, got {keep_best}")
        rank = rank_by_spread or keep_best is not None
        build_options: dict[str, Any] = {
            "verify_net": verify_net,
            "relax_embedding": relax_embedding,
            "bond_tolerance": bond_tolerance,
            "strict": strict,
            "bond_target_scale": bond_target_scale,
            "relieve": relieve,
        }
        changed_options = {
            name: value
            for name, value in build_options.items()
            if value != BUILD_ALL_PASSTHROUGH_DEFAULTS[name]
        }
        if max_per_topology is not None and max_per_topology < 1:
            if max_per_topology != -1:
                raise ValueError(
                    "max_per_topology must be a positive integer, or -1/None "
                    f"for no cap, got {max_per_topology}"
                )
            max_per_topology = None
        checkpoint = _Checkpoint(checkpoint_dir) if checkpoint_dir is not None else None
        logger.info("Building All Available Structures! This will take some time.")
        logger.info("============================================================")
        rng = np.random.default_rng(seed)
        frameworks: list[Framework] = []
        attempted = 0
        restored = 0
        # sieve pass first, so the full enumeration size is known (and
        # logged) before the first build starts: exhaustive runs can be
        # cost-estimated and aborted while still cheap
        plans: list[tuple[str, list[Fragment | int], list[list[str]]]] = []
        total = 0
        sampled = 0
        sieve_pbar = tqdm(self.list_topologies(subset=topology_subset))
        for topology_name in sieve_pbar:
            sieve_pbar.set_description(f"Sieving topology {topology_name:<5}")
            topology = self.topologies[topology_name]
            sbu_dict = self.list_building_units(
                sieve=topology_name, verbose=False, subset=sbu_subset
            )
            # slot types with no compatible SBU are absent from the
            # dict entirely, so completeness needs an explicit check
            if len(sbu_dict) != len(topology.mappings):
                continue
            if not all(sbu_dict.values()):
                continue
            slot_types = list(sbu_dict.keys())
            options = [sbu_dict[slot_type] for slot_type in slot_types]
            count = math.prod(len(choices) for choices in options)
            total += count
            if max_per_topology is not None and count > max_per_topology:
                sampled += 1
            plans.append((topology_name, slot_types, options))
        logger.info(
            f"\t[x] {total} SBU combinations over {len(plans)} buildable topologies."
        )
        if sampled:
            logger.info(
                f"\t[x] Sampling {sampled} topologies down to "
                f"{max_per_topology} combinations each."
            )
        executor = ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None
        # cap on submitted-but-unfinished chunks: bounds the validated
        # mappings (deep-copied fragments) alive at any moment
        max_pending = 2 * n_jobs

        def finish(
            keys: list[str],
            results: list[Framework | None],
            i: int,
            framework: Framework | None,
        ) -> None:
            if checkpoint is not None:
                checkpoint.record(keys[i], framework)
            results[i] = framework

        def drain(
            pending: deque[tuple[list[int], Future[list[Framework | None]]]],
            keys: list[str],
            results: list[Framework | None],
        ) -> None:
            indices, future = pending.popleft()
            for i, framework in zip(indices, future.result(), strict=True):
                finish(keys, results, i, framework)

        try:
            topology_pbar = tqdm(plans)
            for topology_name, slot_types, options in topology_pbar:
                topology_pbar.set_description(f"Processing topology {topology_name:<5}")
                topology = self.topologies[topology_name]
                # combination name-tuples are cheap to hold; the heavy
                # deep-copied fragment mappings are produced lazily
                choices = list(_iter_combinations(options, max_per_topology, rng))
                if rank:
                    # after sampling, so the seeded generator is consumed
                    # exactly as in an unranked run
                    enumerated = len(choices)
                    choices = autografs.enumeration.rank_combinations(
                        topology, slot_types, choices, self.sbu, keep_best=keep_best
                    )
                    if len(choices) < enumerated:
                        logger.debug(
                            f"\t[x] {topology_name}: kept the {len(choices)} "
                            f"lowest-spread of {enumerated} combinations."
                        )
                attempted += len(choices)
                # per-topology results are indexed by choice so restored
                # and freshly built outcomes interleave in stable order
                results: list[Framework | None] = [None] * len(choices)
                keys: list[str] = []
                pending_idx = list(range(len(choices)))
                if checkpoint is not None:
                    keys = [
                        checkpoint.key(topology_name, choice, changed_options)
                        for choice in choices
                    ]
                    pending_idx = []
                    for i, key in enumerate(keys):
                        if checkpoint.completed(key):
                            results[i] = checkpoint.load(key)
                            restored += 1
                        else:
                            pending_idx.append(i)
                # enumeration never empties slots, so only the filled
                # mapping (element 0) is consumed here
                validated_iter = (
                    (
                        i,
                        self._validate_mappings(
                            topology=topology,
                            mappings=dict(zip(slot_types, choices[i], strict=True)),
                        )[0],
                    )
                    for i in pending_idx
                )

                if executor is None:
                    for i, mappings in validated_iter:
                        framework = _build_one(
                            topology,
                            mappings,
                            refine_cell,
                            max_rmsd,
                            min_distance,
                            build_options=build_options,
                        )
                        finish(keys, results, i, framework)
                else:
                    # chunked, windowed submission: the topology is
                    # pickled once per chunk (not per combination), and
                    # the FIFO window keeps ordering deterministic and
                    # memory flat
                    pending: deque[tuple[list[int], Future[list[Framework | None]]]] = (
                        deque()
                    )
                    for batch in _batched(validated_iter, BUILD_CHUNK_SIZE):
                        indices = [i for i, _ in batch]
                        chunk = [mappings for _, mappings in batch]
                        pending.append(
                            (
                                indices,
                                executor.submit(
                                    _build_chunk,
                                    (
                                        topology,
                                        chunk,
                                        refine_cell,
                                        max_rmsd,
                                        min_distance,
                                        build_options,
                                    ),
                                ),
                            )
                        )
                        if len(pending) >= max_pending:
                            drain(pending, keys, results)
                    while pending:
                        drain(pending, keys, results)
                frameworks.extend(fw for fw in results if fw is not None)
        finally:
            if executor is not None:
                executor.shutdown()
        if checkpoint is not None and restored:
            logger.info(
                f"\t[x] Restored {restored} finished combinations from "
                f"{checkpoint.directory}."
            )
        logger.info(f"\t[x] Generated a total of {len(frameworks):^6} frameworks.")
        if attempted:
            logger.info(
                f"\t[x] Rate of error: {1.0 - len(frameworks) / attempted:2.2%}."
            )
        if deduplicate:
            frameworks = _deduplicate_frameworks(frameworks)
        return frameworks

    def build(
        self,
        topology: Topology,
        mappings: Mapping[Fragment | int, Fragment | str | None],
        refine_cell: bool = True,
        verbose: bool = False,
        max_rmsd: float | None = None,
        min_distance: float | None = None,
        verify_net: bool = False,
        relax_embedding: bool = False,
        bond_tolerance: float | None = None,
        strict: bool = False,
        bond_target_scale: float = 1.0,
        relieve: bool = False,
        equal_budget_control: bool | str = False,
    ) -> Framework:
        """
        Generates a framework from a mapping of SBU to topology slots.

        Parameters
        ----------
        topology : Topology
            the topology to consider
        mappings : dict[Fragment | int, Fragment | str | None]
            the mappings to go from a slot to a compatible SBU. A slot
            (or slot type) mapped to None is deliberately left
            **empty** (#179): its two neighbours bond directly, the
            way a real material bonds node to linker where the
            blueprint decorates the edge with a 2-connected center
            (HKUST-1 on tbo). Only 2-connected slots may be emptied;
            verify_net compares against the blueprint with those slots
            contracted, so the gate still applies.
        refine_cell : bool, optional
            If True, optimizes the cell parameters so that bonded dummy
            pairs coincide, by default True. The analytic starting cell
            is already exact for uninodal isotropic nets.
        verbose : bool, optional
            If True, will log additional information, by default False
        max_rmsd : float or None, optional
            Maximum acceptable per-slot directional RMSD: the shape
            mismatch between the SBU's unit arm vectors and the slot's,
            independent of size (0 = perfect, 2 = opposite). If any
            slot exceeds it, AlignmentError is raised instead of
            silently returning a distorted structure. None (default)
            disables the gate.
        min_distance : float or None, optional
            Minimum acceptable distance in Angstrom between non-bonded
            atoms in the built framework, all periodic images
            included. If any pair is closer, OverlapError is raised
            instead of returning an overlapping or interpenetrating
            structure. None (default) disables the screening.
        verify_net : bool, optional
            If True, verify that the output realizes the requested
            topology by comparing labeled quotient graphs (see
            Framework.verify_net); NetMismatchError is raised on a
            mismatch. Catches mis-paired anchors and wrong periodic
            images, which the geometric gates cannot see. False by
            default.
        relax_embedding : bool, optional
            Embedding relaxation (#174): additionally optimize the
            slot centres, one displacement per crystallographic orbit
            restricted to its site-symmetry-allowed directions (see
            autografs.symmetry), and add anchor-direction terms to the
            objective so the bond leaves each anchor along the
            direction the SBU's own chemistry points. The idealized
            (maximum-symmetry, near-equal-edge) embedding fixes the
            *proportions* of the structure, and for lower-symmetry
            nets those can be measurably wrong for real chemistry; a
            fully pinned net (pcu and most high-symmetry blueprints)
            has nothing to relax and builds exactly as without the
            flag. The net's declared symmetry is preserved by
            construction. False by default.
        bond_tolerance : float or None, optional
            Closure gate, in Angstrom: reject the build when any
            inter-SBU bond deviates from its covalent target by more
            than this. The other two gates cannot see this failure -
            max_rmsd measures the *shape* match of each SBU against
            its slot, min_distance measures overlap, and a framework
            whose units are correctly shaped and comfortably spaced
            can still have every bond between them half an Angstrom
            too long. ``build_rod`` gates on the same quantity.

            **Off by default, deliberately.** An arbitrary SBU on an
            arbitrary net frequently cannot close: over a 120-net
            library sample of builds that pass ``max_rmsd=0.5`` today,
            the median worst-bond deviation is 0.43 A and the 90th
            percentile 1.14 A, so any default value would silently
            change which builds the library produces. Set it when
            closure matters (screening, round-trip work, anything
            using relax_embedding); the realized value is reported
            under ``verbose`` either way.

        relieve : bool
            Spin every 2-connected unit about the line through its own
            two anchors, one shared angle per crystallographic orbit,
            to open up the closest inter-unit contact. Every bond is
            preserved exactly - the anchors sit ON the rotation axis,
            which is why only units whose anchors are collinear with
            their dummies qualify - so this cannot disturb closure or
            the net. It is the finite counterpart of the relief pass
            `rod_build` has run since #168, and it targets the clash a
            cell scale cannot fix: two slots wanting different scales
            drive their units together, and no cell parameter separates
            coplanar rings. Off by default so existing builds
            reproduce; the result records a `relief` graph marker.
        bond_target_scale : float
            Multiplier on every inter-unit covalent bond target. 1.0
            (the default) is the chemistry; a larger value builds a
            deliberately open framework whose bonds are too long. Its
            one measured use is as a RETRY for a force-field relaxation
            that fails from the correct build: a strained embedding can
            place atoms close enough that the Lennard-Jones term is
            unrecoverable, and an open start descends where the correct
            one cannot. Where the relaxation already converges the
            result is unchanged (MOF-5: a = 12.63 A at every scale from
            1.0 to 2.0), but on strained builds it reaches a different
            and systematically larger minimum - so never build a
            reported structure with it, only a re-relaxed one.
        strict : bool, optional
            Refuse to return a structure that is not usable. Turns on
            the gates above **together** - ``bond_tolerance=0.5`` and
            ``min_distance=1.5`` unless you passed your own - and adds
            the two checks that have no gate of their own: free
            (0-periodic) molecules floating in the cell, and coincident
            atoms.

            **Off by default, so existing behaviour is unchanged**, but
            it is the right setting for anyone who wants confidence
            rather than output. Measured over 1895 builds: with the
            stock defaults 1105 of them do not close and 521 overlap,
            and both are returned as successes. Even on blueprints
            whose every slot is pinned by site symmetry only about a
            quarter of builds pass all three checks, so a returned
            Framework is not by itself evidence of a sensible
            structure. Use ``Framework.validate()`` to see the same
            checks as a report instead of an exception, and
            ``Autografs.assess()`` to judge a combination *before*
            spending the build.
        equal_budget_control : bool or "keep", optional
            Diagnostic for ``relax_embedding`` (which it requires). The
            closure-only guard candidate differs from the fixed-slot
            reference twice over: it frees the slot displacements AND
            restarts Nelder-Mead from the fixed-slot endpoint with a
            re-seeded simplex and a larger iteration budget. True
            additionally runs that restart with the displacements pinned
            at zero - same start, same simplex (cell block), same
            ``maxiter`` - and records its worst-bond score as
            ``closure_scores["equal-budget-control"]`` in the
            ``relaxation`` graph marker; the kept solution is unchanged.
            ``"keep"`` also returns the control solution as the build
            (marker ``kept="equal-budget-control"``), for benchmarks that
            need it as an arm. Nothing is computed on a blueprint with
            no effective freedom. False by default.

        Returns
        -------
        Framework
            The built framework: structure, bond graph, and exports
            (write_cif, to_ase, to_gulp). The underlying networkx
            graph is available as Framework.graph.

        Raises
        ------
        AlignmentError
            If an SBU's connection count does not match its slot, if
            max_rmsd is set and any slot alignment exceeds it, or if
            bond_tolerance is set and any inter-SBU bond exceeds it.
        OverlapError
            If min_distance is set and any non-bonded contact in the
            output is closer than it.
        ValidationError
            If strict is set and the output carries free molecules or
            coincident atoms.
        NetMismatchError
            If verify_net is set and the output does not realize the
            blueprint's net.
        ValueError
            If the mappings leave topology slots unfilled.

        Examples
        --------
        >>> mof = mofgen.build(topology, mappings, strict=True)
        >>> mof.validate().ok
        True
        """
        validated, empty_slots = self._validate_mappings(
            topology=topology, mappings=mappings
        )
        if verbose:
            logger.info("Starting building process:")
            logger.info(f"\tTopology =  {topology}")
            formatted_mappings = autografs.utils.format_mappings(
                {slot: sbu.name for slot, sbu in validated.items()}
            )
            logger.info(f"\tMappings =  {formatted_mappings}")
            if empty_slots:
                logger.info(f"\tEmpty slots =  {empty_slots}")
            logger.info("Aligning with cell scaling...")
        return build_framework(
            topology,
            validated,
            refine_cell=refine_cell,
            verbose=verbose,
            max_rmsd=max_rmsd,
            min_distance=min_distance,
            verify_net=verify_net,
            relax_embedding=relax_embedding,
            empty_slots=empty_slots,
            bond_tolerance=bond_tolerance,
            strict=strict,
            bond_target_scale=bond_target_scale,
            relieve=relieve,
            equal_budget_control=equal_budget_control,
        )

    def build_relaxed(
        self,
        topology: Topology,
        mappings: Mapping[Fragment | int, Fragment | str | None],
        *,
        retry_scales: Iterable[float] = (2.0,),
        relax_options: Mapping[str, Any] | None = None,
        **build_options: Any,
    ) -> Framework:
        """Build and relax, retrying from an open build if that fails.

        A strained embedding can place two atoms close enough that the
        force field's r^-12 term overflows before the minimizer takes a
        useful step. Rebuilding the same combination with deliberately
        over-long bonds (``bond_target_scale``) gives it a start it can
        descend from. This is the retry, and it has to live here rather
        than on ``Framework.relax``: a built framework carries no record
        of the blueprint and units it came from, so it cannot rebuild
        itself, and the one substitute a framework CAN do - dilating
        its own cell - was measured to be actively worse (it stretches
        every bond without re-optimizing, and the relaxation then lands
        in collapsed minima: two structures came back with atoms 0.00
        and 0.09 A apart, reported as successes).

        The retry is only ever a way to reach a structure that relaxes.
        Where the relaxation already converges the scale changes
        nothing (MOF-5 relaxes to a = 12.63 A from every scale between
        1.0 and 2.0), but on a strained build it reaches a different
        and systematically larger minimum - so what comes back is the
        re-relaxed structure, never the inflated build itself.

        Parameters
        ----------
        topology, mappings
            As for ``build``.
        retry_scales : Iterable[float], optional
            ``bond_target_scale`` values to retry with, in order.
            Empty disables the retry.
        relax_options : Mapping, optional
            Forwarded to ``Framework.relax`` (force_field, calculator,
            cutoff, steps, ...).
        **build_options
            Forwarded to ``build``.

        Returns
        -------
        Framework
            The relaxed framework. When a retry produced it, its graph
            records ``relax_retry_scale`` - the build was not the
            faithful one, and anything reading the result should know.

        Raises
        ------
        RelaxationError
            If the first build and every retry fail to relax.
        """
        options = dict(relax_options or {})
        framework = self.build(topology, mappings, **build_options)
        try:
            return framework.relax(**options)
        except RelaxationError as first_failure:
            failure: RelaxationError = first_failure

        for scale in retry_scales:
            logger.info(
                f"Relaxation of {framework.name!r} failed; retrying from a "
                f"build opened up to bond_target_scale={scale}."
            )
            try:
                opened = self.build(
                    topology, mappings, bond_target_scale=scale, **build_options
                )
                relaxed = opened.relax(**options)
            except (RelaxationError, AlignmentError, OverlapError) as exc:
                failure = exc if isinstance(exc, RelaxationError) else failure
                continue
            relaxed.graph.graph["relax_retry_scale"] = float(scale)
            return relaxed
        raise failure

    def assess(
        self,
        topology: Topology,
        mappings: Mapping[Fragment | int, Fragment | str | None],
        max_rmsd: float | None = None,
    ) -> autografs.validation.BuildAssessment:
        """Judge a (net, SBU) combination *before* building it.

        Answers "is this combination going to give me something
        sensible?" from the blueprint and the units alone - no
        alignment, no cell optimization - so a screening loop can skip
        what was never going to work, and a user gets a reason rather
        than a surprise.

        Three things decide it, all cheap. Every slot's SBU is scored by
        the directional shape RMSD behind the sieve, so a comfortable
        fit is distinguishable from one that merely clears the
        threshold. The blueprint's own symmetry freedom
        (``symmetry.orbit_displacements``) says whether its proportions
        are fixed at all. And ``scale_spread`` measures whether the
        units are proportioned consistently enough for one cell scale to
        suit every edge - the packing predictor, and the dominant
        failure mode in practice: clashing builds overlap between
        *bonded* slots, because the cell that closes a bond is too small
        for the units on it.

        A poor spread is usually fixable rather than fatal - see
        ``suggest_mappings``, which chooses units that agree.

        It remains a screen, not a guarantee: it works from the units
        and the blueprint, while the realized packing also depends on
        the cell the optimizer settles on. Confirm with
        ``Framework.validate()`` or ``build(..., strict=True)``.

        Parameters
        ----------
        topology : Topology
            The blueprint to build on.
        mappings : dict[Fragment | int, Fragment | str | None]
            Same form ``build`` takes; emptied slots are skipped.
        max_rmsd : float or None, optional
            Shape threshold to judge against; defaults to the sieve's
            own COMPATIBILITY_MAX_RMSD.

        Returns
        -------
        BuildAssessment
            ``confidence`` is one of "infeasible", "low", "medium",
            "high"; ``reasons`` says why, and ``slots`` carries the
            per-slot fit so a single bad slot can be swapped out.

        Examples
        --------
        >>> report = mofgen.assess(mofgen.topologies["pcu"], mappings)
        >>> report.confidence
        'high'
        >>> print(report)
        pcu: high (every slot fits and the blueprint is fully pinned)
        """
        validated, _ = self._validate_mappings(topology=topology, mappings=mappings)
        return autografs.validation.assess_build(topology, validated, max_rmsd=max_rmsd)

    def suggest_mappings(
        self,
        topology: Topology,
        subset: list[str] | None = None,
    ) -> tuple[dict, float | None]:
        """Propose SBUs whose proportions actually suit this net.

        The sieve says which SBUs *fit* a slot, judging arm directions
        only - it never looks at length, and for a 2-connected slot it
        is vacuous, because any two arms seen from their own centroid
        are antiparallel. So a 30-atom linker and a 6-atom one are
        equally "compatible" with the same edge, and picking the first
        name off the list is a coin flip that usually loses.

        This picks instead: each blueprint edge needs its own cell
        scale ``(sbu arms) / (slot arms)``, the cell has only one, and
        that requirement is a weighted average of the two slots' own
        ratios - so choosing SBUs whose ratios are *uniform* makes every
        edge agree at once.

        Measured over 355 builds, the resulting spread predicts the
        packing: below 1.05 30% of builds come out clash-free, above
        1.6 only 1 in 160 does.

        Parameters
        ----------
        topology : Topology
            The blueprint to fill.
        subset : list[str] or None, optional
            Restrict the candidate SBUs by name; defaults to the whole
            library.

        Returns
        -------
        tuple[dict, float | None]
            A {slot type: Fragment} mapping ready for ``build``, and its
            predicted edge-scale spread (1.0 is perfect agreement; None
            when the blueprint has too few paired edges to compare).
            The mapping is empty when some slot type has no compatible
            SBU at all.

        Examples
        --------
        >>> mappings, spread = mofgen.suggest_mappings(topology)
        >>> mofgen.assess(topology, mappings).confidence
        'high'
        >>> mof = mofgen.build(topology, mappings, strict=True)
        """
        available = self.list_building_units(sieve=topology.name, subset=subset)
        if len(available) != len(topology.mappings) or not all(available.values()):
            return {}, None
        candidates = {
            slot_type: [self.sbu[name] for name in names]
            for slot_type, names in available.items()
        }
        return autografs.validation.balance_mappings(topology, candidates)

    def _validate_mappings(
        self,
        topology: Topology,
        mappings: Mapping[Fragment | int, Fragment | str | None],
    ) -> tuple[dict[int, Fragment], list[int]]:
        """Validate and normalize the slot-to-fragment mappings.

        Converts string SBU names to Fragment objects and ensures all
        topology slots have corresponding mappings. A slot (or slot
        type) mapped to None is deliberately left empty (#179): its
        two neighbours bond directly, the way a real material bonds
        node to linker where the blueprint decorates the edge with a
        2-connected center. Only 2-connected slots may be emptied.

        Parameters
        ----------
        topology : Topology
            The topology blueprint being filled.
        mappings : dict[Fragment | int, Fragment | str | None]
            User-provided mappings from slot identifiers to SBU names
            or objects, or None to leave the slot(s) empty.

        Returns
        -------
        tuple[dict[int, Fragment], list[int]]
            Normalized mappings from slot indices to private Fragment
            copies, and the sorted indices of the emptied slots.
            Neither the input dict nor the library fragments are
            aliased: alignment mutates fragments in place, and shared
            references would corrupt the SBU library.

        Raises
        ------
        ValueError
            If any topology slot is left uncovered by the mappings, or
            an emptied slot is not 2-connected.
        """

        def to_fragment(value: Fragment | str) -> Fragment:
            return self.sbu[value] if isinstance(value, str) else value

        # slot-type keys first, so that index keys override them
        true_mappings: dict[int, Fragment | None] = {}
        for k, v in mappings.items():
            if not isinstance(k, int):
                if k not in topology.mappings:
                    valid = ", ".join(repr(s) for s in topology.mappings)
                    raise ValueError(
                        f"{k!r} is not a slot type of topology "
                        f"{topology.name!r}; its slot types are: {valid}. "
                        "Use the keys from list_building_units(sieve=...) "
                        "or plain slot indices."
                    )
                fragment = None if v is None else to_fragment(v)
                for i in topology.mappings[k]:
                    true_mappings[i] = None if fragment is None else fragment.copy()
        for k, v in mappings.items():
            if isinstance(k, int):
                true_mappings[k] = None if v is None else to_fragment(v).copy()
        all_indices = set(itertools.chain.from_iterable(topology.mappings.values()))
        missing = all_indices - true_mappings.keys()
        if missing:
            raise ValueError(f"Unfilled slots in mappings: {sorted(missing)}")
        empty = sorted(i for i, v in true_mappings.items() if v is None)
        for i in empty:
            n_connections = len(topology.slots[i].atoms.indices_from_symbol("X"))
            if n_connections != 2:
                raise ValueError(
                    f"Slot {i} of {topology.name!r} is "
                    f"{n_connections}-connected; only 2-connected slots "
                    "can be left empty."
                )
        filled = {i: v for i, v in true_mappings.items() if v is not None}
        return filled, empty

    def _setup_sbu(self, xyzfile: str | None = None) -> None:
        """Load Secondary Building Units from XYZ files.

        Loads default SBUs from the package data directory and optionally
        adds custom SBUs from a user-provided file.

        Parameters
        ----------
        xyzfile : str or None, optional
            Path to an XYZ file containing additional SBUs to load.
            Custom SBUs with the same name as defaults will override them.
        """
        t0 = time.time()
        data_dir = _data_dir()
        sbu = autografs.utils.xyz_to_sbu(str(data_dir / "defaults.xyz"))
        # the PORMAKE building-block library (MIT, see PORMAKE_LICENSE.md
        # in the data directory), converted by scripts/import_pormake_bbs.py
        pormake_path = data_dir / "pormake.xyz"
        if pormake_path.exists():
            sbu.update(autografs.utils.xyz_to_sbu(str(pormake_path)))
        logger.info(
            f"\t[x] loaded {len(sbu)} default building units in {time.time() - t0:.0f} seconds."
        )
        if xyzfile is not None:
            t0 = time.time()
            added_sbu = autografs.utils.xyz_to_sbu(xyzfile)
            sbu.update(added_sbu)
            logger.info(
                f"\t[x] loaded {len(added_sbu)} custom building units in {time.time() - t0:.0f} seconds."
            )
        self.sbu = sbu

    def _setup_topologies(self, topofile: str | None = None) -> None:
        """Load topologies from a serialized library file.

        Loads topology blueprints from a JSON library (see
        autografs.topology_io) or, for backward compatibility, from a
        legacy dill pickle.

        Parameters
        ----------
        topofile : str or None, optional
            Path to a topology library (.json / .json.gz / legacy .pkl).
            If None, loads the library ``autografs-topologies`` installed
            on this machine (``topology_io.default_library_path()``) and
            raises ``MissingLibraryError`` when there is none.
        """
        t0 = time.time()
        if topofile is None:
            # no net data ships in the wheel: the default library is the
            # one autografs-topologies built on this machine
            path = autografs.topology_io.default_library_path()
            if not path.exists():
                raise MissingLibraryError(
                    f"No topology library is installed (looked for {path}). "
                    "AuToGraFS ships no third-party net data. Build the "
                    "default library once with\n\n"
                    "    autografs-topologies --use_rcsr\n\n"
                    "which shows the source's terms, asks you to accept "
                    "them, and converts the nets locally (add "
                    "--accept-licenses in scripts). Or pass topofile= "
                    "with a library of your own."
                )
        else:
            path = Path(topofile)
        if path.name.endswith((".json", ".json.gz")):
            topologies = autografs.topology_io.load_topologies(path)
        else:
            logger.warning(
                "Loading topologies from a pickle file. Pickles can execute "
                "arbitrary code and break across pymatgen versions; convert "
                "to JSON with autografs.topology_io.save_topologies."
            )
            with open(path, "rb") as topo:
                topologies = dill.load(topo)
        logger.info(
            f"\t[x] loaded {len(topologies)} topologies in {time.time() - t0:.0f} seconds."
        )
        if isinstance(topologies, autografs.topology_io.LazyTopologyLibrary):
            # IZA framework codes alias onto the RCSR nets that carry
            # them in lowercase (FAU -> fau); lookup-only, so nothing
            # is enumerated twice. attach_aliases drops entries whose
            # target is absent, so custom libraries are safe.
            alias_path = _data_dir() / "iza_aliases.json"
            if alias_path.exists():
                aliases = json.loads(alias_path.read_text(encoding="utf-8"))
                attached = topologies.attach_aliases(aliases)
                if attached:
                    logger.info(
                        f"\t[x] {attached} IZA framework codes alias onto library nets."
                    )
        # assignment, not dict.update(): the JSON loader returns a lazy
        # mapping, and update() would materialize every topology
        self.topologies = topologies

    def list_topologies(
        self,
        sieve: str | None = None,
        verbose: bool = False,
        subset: list[str] | None = None,
    ) -> list[str]:
        """List available topologies, optionally filtered by SBU compatibility.

        Parameters
        ----------
        sieve : str or None, optional
            Name of an SBU to filter topologies by compatibility.
            Only topologies with slots matching this SBU will be returned.
        verbose : bool, optional
            If True, logs detailed information about the filtering process.
        subset : list[str] or None, optional
            If provided, only consider topologies in this list.

        Returns
        -------
        list[str]
            Sorted list of available topology names.

        Examples
        --------
        >>> mofgen = Autografs()
        >>> all_topos = mofgen.list_topologies()
        >>> compatible = mofgen.list_topologies(sieve="Benzene_linear")
        """
        if subset is not None:
            _check_subset(subset, self.topologies.keys(), "topologies")
            full_list = sorted(subset)
        else:
            full_list = sorted(self.topologies.keys())
        if sieve is not None:
            candidate = self.sbu[sieve]
            if verbose:
                logger.info(
                    f"filtering topologies for compatibility with {candidate} building unit..."
                )
            full_list = [
                name
                for name in full_list
                if any(
                    indices
                    for indices in self.topologies[name]
                    .get_compatible_slots(candidate=candidate)
                    .values()
                )
            ]
        if verbose:
            logger.info(f"\t[x] {len(full_list):>5} topologies available.")
        return full_list

    def list_building_units(
        self,
        sieve: str | None = None,
        verbose: bool = False,
        subset: list[str] | None = None,
    ) -> dict[Fragment | int, list[str]]:
        """List available SBUs, optionally filtered by topology compatibility.

        Parameters
        ----------
        sieve : str or None, optional
            Name of a topology to filter SBUs by compatibility.
            Returns SBUs grouped by compatible slot types. Without a
            sieve, all SBUs are returned grouped by connectivity
            (integer keys = number of connection points).
        verbose : bool, optional
            If True, logs detailed information about available SBUs per slot.
        subset : list[str] or None, optional
            If provided, only consider SBUs in this list.

        Returns
        -------
        dict[Fragment | int, list[str]]
            With a sieve: compatible SBU names keyed by slot type (the
            topology's representative slot Fragments); slot types with
            no compatible SBU are absent from the dict. Without a
            sieve: all SBU names keyed by connectivity (int).

        Examples
        --------
        >>> mofgen = Autografs()
        >>> sbu_dict = mofgen.list_building_units(sieve="pcu")
        >>> for slot, sbus in sbu_dict.items():
        ...     print(f"Slot {slot}: {len(sbus)} compatible SBUs")
        >>> by_connectivity = mofgen.list_building_units()
        >>> print(sorted(by_connectivity))  # [1, 2, 3, 4, ...]
        """
        if subset is not None:
            _check_subset(subset, self.sbu.keys(), "SBUs")
            sbus = [self.sbu[k] for k in subset]
        else:
            sbus = list(self.sbu.values())
        if sieve is None:
            # no topology to sieve against: an empty dict here read as
            # "no SBUs exist", so group the whole library by
            # connectivity instead (cheap: dummy counts only)
            by_connectivity: dict[Fragment | int, set[str]] = {}
            for sbu in sbus:
                connectivity = len(sbu.atoms.indices_from_symbol("X"))
                by_connectivity.setdefault(connectivity, set()).add(sbu.name)
            grouped = {k: sorted(v) for k, v in sorted(by_connectivity.items())}
            if verbose:
                for conn, names in grouped.items():
                    logger.info(f"\t[x] {len(names):>5} SBU with {conn} connections")
            return grouped
        building_units: dict[Fragment, set[str]] = {}
        topology = self.topologies[sieve]
        if verbose:
            logger.info(
                f"filtering building units for compatibility with {topology} topology..."
            )
        for sbu in sbus:
            compatible = topology.get_compatible_slots(candidate=sbu)
            for slot_type, indices in compatible.items():
                if indices:
                    building_units.setdefault(slot_type, set()).add(sbu.name)
        out_dict: dict[Fragment | int, list[str]] = {
            k: sorted(v) for k, v in building_units.items()
        }
        if verbose:
            for k, v in out_dict.items():
                logger.info(f"\t[x] {len(v):>5} SBU available for slot {k}")
            # report slot types that no SBU can fill
            for slot_type in topology.mappings:
                if slot_type not in out_dict:
                    logger.info(f"\t[!] {0:>5} SBU available for slot {slot_type}")
        return out_dict

    def add_building_unit(
        self, fragment: Fragment, name: str | None = None, overwrite: bool = False
    ) -> str:
        """Add a building unit to this instance's SBU library.

        Thin entry point for units made in Python (e.g.
        ``Fragment.from_molecule`` / ``from_smiles``, see
        ``autografs.sbu_import``): afterwards the sieve, ``build`` and
        ``build_all`` see it exactly like a unit loaded from XYZ.

        Parameters
        ----------
        fragment : Fragment
            The unit; a copy is stored (renamed when ``name`` is given).
        name : str or None, optional
            Library key, default ``fragment.name``.
        overwrite : bool, optional
            Replace an existing unit of that name instead of raising.

        Returns
        -------
        str
            The key the unit was stored under.
        """
        key = fragment.name if name is None else name
        if not key:
            raise ValueError("a building unit needs a non-empty name")
        if not fragment.atoms.indices_from_symbol("X"):
            raise ValueError(f"building unit {key!r} has no X dummy atoms")
        if key in self.sbu and not overwrite:
            raise ValueError(
                f"a building unit named {key!r} already exists; "
                "pass overwrite=True to replace it"
            )
        unit = fragment.copy()
        unit.name = key
        self.sbu[key] = unit
        return key

    def deconstruct(
        self,
        source: Structure | str | Path,
        fuse_parallel_bridges: bool = False,
        allow_layers: bool = False,
        resolve_disorder: bool = False,
    ) -> autografs.deconstruct.Deconstruction:
        """Deconstruct a structure into SBUs and identify its net.

        The inverse pipeline: bonds are detected with the builder's
        own strategy, atoms are clustered into metal-oxo building
        units, cut bonds become dummy atoms, and the resulting
        quotient graph is matched against this instance's topology
        library. See autografs.deconstruct for details and scope.

        Parameters
        ----------
        source : Structure or str or Path
            A pymatgen Structure, or the path of any structure file
            pymatgen reads (CIF included).
        fuse_parallel_bridges : bool, optional
            See autografs.deconstruct.deconstruct.
        allow_layers : bool, optional
            Report 2-periodic (layer) units instead of raising; see
            autografs.deconstruct.deconstruct. Off by default.
        resolve_disorder : bool, optional
            Order a partially occupied input instead of refusing it
            (autografs.disorder.resolve_disorder); off by default.

        Returns
        -------
        Deconstruction
            Library-ready fragments, placed units, quotient graph and
            net candidates.

        Examples
        --------
        >>> result = mofgen.deconstruct("IRMOF-1.cif")
        >>> result.net_candidates
        ['pcu']
        >>> result.write_xyz("harvested_sbus.xyz")
        """
        return autografs.deconstruct.deconstruct(
            source,
            topologies=self.topologies,
            fuse_parallel_bridges=fuse_parallel_bridges,
            allow_layers=allow_layers,
            resolve_disorder=resolve_disorder,
        )

    def harvest(
        self,
        sources: Structure | str | Path | Iterable[Structure | str | Path],
    ) -> autografs.harvest.HarvestResult:
        """Harvest a deduplicated SBU library from many structures.

        Runs :meth:`deconstruct` over a batch (a directory of CIFs, a
        glob, or an iterable of paths/Structures) and merges the
        building units into one library-ready fragment set, keeping
        per-fragment provenance and a failure report. See
        autografs.harvest for details.

        Parameters
        ----------
        sources : path, Structure, or iterable of them
            A directory (its ``.cif`` files are globbed), a glob
            pattern, a single CIF path or Structure, or an iterable
            mixing them.

        Returns
        -------
        HarvestResult
            Deduplicated fragments, provenance, per-source nets and
            failures.

        Examples
        --------
        >>> result = mofgen.harvest("core_mof_subset/")
        >>> result.write_xyz("harvested.xyz")
        """
        return autografs.harvest.harvest(sources, topologies=self.topologies)

    def build_rod(
        self,
        topology: Topology,
        rod: autografs.rod_build.RodSpec,
        linkers: Fragment | str | dict[Fragment | int, Fragment | str | None],
        max_rmsd: float = autografs.rod_build.DEFAULT_MAX_RMSD,
        min_distance: float | None = 1.0,
        verify_net: bool = False,
        verbose: bool = False,
        relax_embedding: bool = False,
    ) -> Framework:
        """Build a rod framework — straight or helical (rod Stage C).

        Places a harvested rod (``HarvestResult.rods`` or
        ``autografs.rods.load_rods``) onto the blueprint's matching slot
        run(s) and finite SBUs onto every other slot — the forward
        counterpart of rod deconstruction. Scoped to runs along a single
        cell axis; see :mod:`autografs.rod_build` for the full contract.

        Parameters
        ----------
        topology : Topology
            The blueprint; must have a slot run matching the rod — a
            straight axial one (e.g. ``pcu``) for a screwless rod, a
            helical one (e.g. ``etb``) for a screw.
        rod : RodFragment, list or dict
            A harvested rod fragment, or several rod species: a list
            (each takes the helical runs its screw fits) or a
            ``{run | (run, ...): rod}`` mapping. See
            :func:`autografs.rod_build.build_rod_framework`.
        linkers : Fragment or str or dict
            The SBUs filling the non-run slots: one linker (library SBU
            name or Fragment) for all of them, or a mapping keyed by
            slot type or slot index, as :meth:`build` takes. Polytopic
            SBUs are allowed and bond to each other where the blueprint
            says so; a 2-connected slot mapped to ``None`` is left empty
            and its two neighbours bond directly.
        max_rmsd : float, optional
            Directional gate on each linker's arm alignment.
        min_distance : float or None, optional
            Post-build closest-contact gate.
        verify_net : bool, optional
            Verify the build realizes the blueprint net (rod PoE form)
            and raise ``NetMismatchError`` otherwise.
        verbose : bool, optional
            Log the optimized cell and residuals.

        Returns
        -------
        Framework
            The built rod framework.

        Raises
        ------
        AlignmentError
            For out-of-scope inputs or failed gates.
        OverlapError
            When the structure violates ``min_distance``.

        Examples
        --------
        >>> harvest = mofgen.harvest("mof74_family/")
        >>> rod = harvest.rods["rod_MgO4"]
        >>> mof = mofgen.build_rod(mofgen.topologies["pcu"], rod, "Benzene_linear")
        """

        def resolve(value: Fragment | str | None) -> Fragment | None:
            return self.sbu[value].copy() if isinstance(value, str) else value

        resolved: Fragment | dict[Fragment | int, Fragment | None]
        if isinstance(linkers, dict):
            resolved = {key: resolve(value) for key, value in linkers.items()}
        else:
            fragment = resolve(linkers)
            if fragment is None:
                raise ValueError("build_rod needs at least one linker species.")
            resolved = fragment
        return autografs.rod_build.build_rod_framework(
            topology,
            rod,
            resolved,
            max_rmsd=max_rmsd,
            min_distance=min_distance,
            verify_net=verify_net,
            verbose=verbose,
            relax_embedding=relax_embedding,
        )
