"""
Post-build substitution: swap placed SBUs and exchange metal sites.

The editing module (``autografs.editing``) can rotate, mirror, remove
and decorate placed SBUs, but not *replace* one. This module adds the
two replacement edits a multivariate (mixed-linker, mixed-metal)
framework needs:

- ``substitute_sbu``: swap a seeded random fraction (or an explicit
  list) of the placed SBUs of one name for another Fragment, aligned
  onto the connections the old unit made, so its bonds to the
  neighbours are kept. Combined with ``Framework.supercell`` this gives
  statistically mixed linkers (MTV-MOF style).
- ``exchange_metal``: an element swap on metal sites, with the UFF4MOF
  atom types of the exchanged atoms re-derived from their bonded
  neighbours.

Both return a new Framework and refuse rod frameworks, like the other
tag-based edits.

Placement of a substituted unit (``_fit_unit``):

1. The old unit's connections are its bonds to atoms outside it
   (minimum-image partner positions, since coordinates are unwrapped).
2. Arm assignment: ``alignment.match_directions`` between the old
   connections' directions (bond midpoints seen from their centroid)
   and the replacement's arm units - the same Hungarian + Kabsch
   matching the builder uses, with the same proper-rotations-only
   convention.
3. Rigid fit: each replacement dummy defines where the replacement
   *wants* its partner atom - a Cordero covalent bond length from its
   anchor, along the anchor->dummy direction. Those points are Kabsch
   fitted (proper rotation + translation) onto the actual partner
   atoms. When the partners are collinear (a ditopic linker) the spin
   about the connection axis is undetermined by the connections; it is
   set so the replacement's widest transverse direction matches the
   old unit's (a ring stays in the plane the build put the old ring in);
   that match is sign-free, so both half-turn-related spins are tried.
4. Of the candidate placements (near-best arm assignments x spins), the
   one that best overlays the old unit is kept. Self-substitution is
   exact for symmetric units (MOF-5's BDC, Zn4O) but not in general:
   the fit targets covalent lengths along anchor->dummy directions, not
   the build's compromise, so a bent linker can shift by a few tenths
   of an Angstrom even on a well-closed build, and further on a
   strained one (docs/editing.md lists measured values).

The replacement is rigid: no neighbour moves and the cell does not
change. A replacement whose arm span differs from the old unit's
therefore leaves stretched or compressed bonds, reported per call by
the worst bond deviation and gated by ``bond_tolerance``. Relax the
result (``Framework.relax``) before using it quantitatively.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import networkx
import numpy as np
from pymatgen.analysis.graphs import MoleculeGraph
from pymatgen.core.bonds import get_bond_length
from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Molecule
from scipy.optimize import linear_sum_assignment

import autografs.utils
from autografs.alignment import (
    _MATCH_ITERATIONS,
    _START_ROTATIONS,
    kabsch,
    match_directions,
)
from autografs.editing import (
    _axis_rotation,
    _bond_image_shift,
    _copy_graph,
    _reject_rod,
    _relabel,
    _require_provenance,
    _rotation_between,
)
from autografs.exceptions import AlignmentError
from autografs.fragment import COMPATIBILITY_MAX_RMSD, Fragment
from autografs.framework import Framework

__all__ = ["substitute_sbu", "exchange_metal"]

logger = logging.getLogger(__name__)

# partner points are treated as collinear when the second singular
# value of their centered coordinates is below this (Angstrom)
_COLLINEAR_TOLERANCE = 1e-3

# transverse spread ratio below which a unit has no preferred spin
# direction about its connection axis (e.g. a cylindrically symmetric
# acetylene): the spin is then left as the fit produced it
_ISOTROPIC_SPREAD_RATIO = 1.05

# arm assignments whose directional RMSD is within this of the best
# one are treated as equivalent (symmetry-related labellings of a
# slightly distorted built unit) and ranked by overlay instead
_EQUIVALENT_RMSD = 0.05


# ----------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------


def _strip_charges(graph: networkx.Graph, operation: str) -> None:
    """Drop partial charges: they no longer describe the edited chemistry."""
    had = graph.graph.pop("charge_method", None) is not None
    for _, data in graph.nodes(data=True):
        had = (data.pop("charge", None) is not None) or had
    if had:
        logger.warning(
            f"{operation} discards the framework's partial charges; "
            "reassign them with assign_charges()."
        )


def _sample(
    candidates: list[int], fraction: float, seed: int | None, what: str
) -> list[int]:
    """Seeded draw without replacement, rounded like Framework.defects."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be within [0, 1], got {fraction}.")
    count = round(fraction * len(candidates))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(candidates), size=count, replace=False)
    selected = sorted(candidates[int(i)] for i in chosen)
    if not selected:
        logger.warning(f"{what} selection is empty; returning an unchanged copy.")
    return selected


# ----------------------------------------------------------------------
# SBU substitution
# ----------------------------------------------------------------------


def _connections(
    graph: networkx.Graph, nodes: set[int], cell: np.ndarray, slot: int
) -> list[tuple[int, int, np.ndarray]]:
    """The old unit's bonds to the rest of the framework.

    Returns (anchor node, partner node, partner image position) per
    bond, the partner position being the image bonded to the anchor in
    the unit's own unwrapped frame. Sorted for determinism.
    """
    inv_cell = np.linalg.inv(cell)
    connections = []
    for node in sorted(nodes):
        coord = np.asarray(graph.nodes[node]["coord"], dtype=float)
        for partner in sorted(graph.neighbors(node)):
            partner_coord = np.asarray(graph.nodes[partner]["coord"], dtype=float)
            shift = _bond_image_shift(coord, partner_coord, inv_cell)
            if partner in nodes:
                if np.any(shift != 0):
                    raise ValueError(
                        f"Slot {slot} bonds to its own periodic image; "
                        "substituting it would need both ends of that bond "
                        "replaced at once. Take a supercell first."
                    )
                continue
            connections.append((node, partner, partner_coord + shift @ cell))
    return connections


def _transverse_direction(
    points: np.ndarray, axis: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """Widest spread direction of points perpendicular to an axis.

    Returns the unit direction and the ratio of the two transverse
    spreads, or None when the points have no transverse extent.
    """
    offsets = points - points.mean(axis=0)
    offsets = offsets - np.outer(offsets @ axis, axis)
    if float(np.abs(offsets).max(initial=0.0)) < 1e-6:
        return None
    _, singular, vt = np.linalg.svd(offsets, full_matrices=False)
    ratio = float(singular[0] / max(singular[1], 1e-12))
    return np.asarray(vt[0]), ratio


def _fit_unit(
    replacement: Fragment,
    connections: list[tuple[int, int, np.ndarray]],
    graph: networkx.Graph,
    old_coords: np.ndarray,
    max_rmsd: float,
    slot: int,
    anchor_of: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Place the replacement onto the old unit's connections.

    Returns the placed coordinates of every replacement atom (dummies
    included, in the Fragment's atom order) and, per connection, the
    replacement dummy index assigned to it.
    """
    atoms = replacement.atoms
    coords = np.asarray(atoms.cart_coords, dtype=float)
    symbols = [site.specie.symbol for site in atoms]
    dummies = [i for i, s in enumerate(symbols) if s == "X"]
    real = [i for i, s in enumerate(symbols) if s != "X"]
    n = len(connections)
    if len(dummies) != n:
        raise ValueError(
            f"Slot {slot} makes {n} connections but {replacement.name!r} "
            f"has {len(dummies)} connection points."
        )
    if n < 2:
        raise ValueError(
            f"Slot {slot} makes {n} connection(s); substitution needs at least "
            "2 to fix the replacement's orientation."
        )
    anchors_old = np.array([graph.nodes[a]["coord"] for a, _, _ in connections])
    partners = np.array([p for _, _, p in connections])
    partner_symbols = [graph.nodes[p]["symbol"] for _, p, _ in connections]

    # 1. arm assignment by direction, as the builder does
    midpoints = 0.5 * (anchors_old + partners)
    targets = midpoints - midpoints.mean(axis=0)
    norms = np.linalg.norm(targets, axis=1, keepdims=True)
    if np.any(norms < 1e-9):
        raise AlignmentError(f"Slot {slot} has a degenerate connection geometry.")
    targets = targets / norms
    arms = replacement.arm_units
    _, _, rmsd = match_directions(targets, arms)
    if rmsd > max_rmsd:
        raise AlignmentError(
            f"{replacement.name!r} does not fit slot {slot}: directional RMSD "
            f"{rmsd:.3f} exceeds max_rmsd={max_rmsd}."
        )
    # a symmetric connection set admits several equally good arm
    # assignments, placing the replacement in different orientations
    # (MOF-5's Zn4O core fits an octahedral arm set two ways), and a
    # ditopic unit's spin is only fixed modulo a half turn: keep the
    # candidate that best overlays the unit being replaced
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for perm in _equivalent_assignments(targets, arms, rmsd):
        assigned = np.asarray([dummies[int(j)] for j in perm])
        for placed in _place(
            coords, symbols, anchor_of, assigned, partners, partner_symbols, old_coords
        ):
            overlay = _overlay_score(placed[real], old_coords)
            if best is None or overlay < best[0] - 1e-9:
                best = (overlay, placed, assigned)
    assert best is not None  # the match_directions assignment is a candidate
    return best[1], best[2]


def _anchor_of(coords: np.ndarray, real: list[int], dummies: list[int]) -> dict:
    """Nearest real atom of each dummy: the atom its bond is made from."""
    return {
        dummy: min(real, key=lambda k: float(np.linalg.norm(coords[k] - coords[dummy])))
        for dummy in dummies
    }


def _equivalent_assignments(
    targets: np.ndarray, arms: np.ndarray, best_rmsd: float
) -> list[np.ndarray]:
    """Every arm assignment within ``_EQUIVALENT_RMSD`` of the best one.

    The builder's multi-start (Hungarian + Kabsch alternation from each
    of ``alignment._START_ROTATIONS``), keeping all distinct near-best
    permutations instead of the first best: starts in different cosets
    of the arm set's symmetry group land on the different labellings.
    """
    perms: dict[bytes, np.ndarray] = {}
    n = len(targets)
    for start in _START_ROTATIONS:
        rotation = start
        perm = np.full(n, -1)
        for _ in range(_MATCH_ITERATIONS):
            rotated = arms @ rotation.T
            _, new_perm = linear_sum_assignment(-2.0 * (targets @ rotated.T))
            if np.array_equal(new_perm, perm):
                break
            perm = new_perm
            rotation = kabsch(arms[perm], targets)
        residual = targets - arms[perm] @ rotation.T
        score = float(np.sqrt((residual**2).sum(axis=1).mean()))
        if score <= best_rmsd + _EQUIVALENT_RMSD:
            perms.setdefault(np.asarray(perm).tobytes(), np.asarray(perm))
    return [perms[key] for key in sorted(perms)]


def _overlay_score(new: np.ndarray, old: np.ndarray) -> float:
    """Mean distance from each new atom to its nearest old atom."""
    distances = np.linalg.norm(new[:, None, :] - old[None, :, :], axis=2)
    return float(distances.min(axis=1).mean())


def _place(
    coords: np.ndarray,
    symbols: list[str],
    anchor_of: dict,
    assigned: np.ndarray,
    partners: np.ndarray,
    partner_symbols: list[str],
    old_coords: np.ndarray,
) -> list[np.ndarray]:
    """Rigidly fit the replacement for one arm assignment.

    Returns the candidate placements: one for non-collinear partners;
    two for collinear ones (a ditopic unit), related by a half turn
    about the connection axis. The connections cannot tell those apart
    and the transverse-direction match is sign-free, yet for a unit
    without an axial C2 (a bent or asymmetric linker) they are
    different placements - the caller ranks them by overlay.
    """
    n = len(assigned)
    real = [i for i, s in enumerate(symbols) if s != "X"]
    # where each assigned dummy wants its partner atom
    wanted = np.empty((n, 3))
    for i, dummy in enumerate(assigned):
        anchor = anchor_of[int(dummy)]
        direction = coords[dummy] - coords[anchor]
        direction /= np.linalg.norm(direction)
        length = float(
            get_bond_length(symbols[anchor], partner_symbols[i], bond_order=1)
        )
        wanted[i] = coords[anchor] + length * direction

    # rigid fit of the wanted points onto the partners
    wanted_center = wanted.mean(axis=0)
    partner_center = partners.mean(axis=0)
    centered = partners - partner_center
    singular = np.linalg.svd(centered, compute_uv=False)
    if len(singular) >= 2 and singular[1] >= _COLLINEAR_TOLERANCE:
        rotation = kabsch(wanted - wanted_center, centered)
        return [np.asarray((coords - wanted_center) @ rotation.T + partner_center)]
    # connection axis fixed by the two extreme points; spin about it
    # taken from the old unit's widest transverse direction
    source_axis = wanted[-1] - wanted[0]
    target_axis = partners[-1] - partners[0]
    source_axis /= np.linalg.norm(source_axis)
    target_axis /= np.linalg.norm(target_axis)
    rotation = _rotation_between(source_axis, target_axis)
    moved = (coords[real] - wanted_center) @ rotation.T
    new_dir = _transverse_direction(moved, target_axis)
    old_dir = _transverse_direction(old_coords, target_axis)
    angle = 0.0
    if (
        new_dir is not None
        and old_dir is not None
        and new_dir[1] > _ISOTROPIC_SPREAD_RATIO
        and old_dir[1] > _ISOTROPIC_SPREAD_RATIO
    ):
        u, v = new_dir[0], old_dir[0]
        # directions are sign-free: this aligns them modulo a half turn
        angle = float(np.arctan2(np.cross(u, v) @ target_axis, u @ v))
    return [
        np.asarray(
            (coords - wanted_center) @ (_axis_rotation(target_axis, spin) @ rotation).T
            + partner_center
        )
        for spin in (angle, angle + np.pi)
    ]


def substitute_sbu(
    framework: Framework,
    old: str,
    new: Fragment,
    fraction: float | None = None,
    slots: Iterable[int] | None = None,
    seed: int | None = None,
    max_rmsd: float = COMPATIBILITY_MAX_RMSD,
    bond_tolerance: float | None = None,
) -> Framework:
    """Replace placed SBUs named ``old`` by the Fragment ``new``.

    See Framework.substitute for the user-facing documentation.
    """
    _reject_rod(framework, "substitute")
    _require_provenance(framework)
    if not isinstance(new, Fragment):
        raise TypeError(
            f"new must be a Fragment (e.g. mofgen.sbu[name]), got {type(new)!r}."
        )
    if not new.name:
        raise ValueError(
            "The replacement Fragment needs a name: it becomes the 'sbu' "
            "provenance of the substituted atoms."
        )
    placed = framework.slots
    candidates = [s for s, name in placed.items() if name == old]
    if not candidates:
        raise ValueError(
            f"No placed SBU named {old!r}; present: {sorted(set(placed.values()))}."
        )
    if (fraction is None) == (slots is None):
        raise ValueError("Give exactly one of 'fraction' and 'slots'.")
    if slots is not None:
        chosen = sorted(set(slots))
        wrong = [s for s in chosen if placed.get(s) != old]
        if wrong:
            raise ValueError(f"Slots {wrong} do not hold a placed {old!r}.")
        if not chosen:
            logger.warning("Substitution selection is empty; returning a copy.")
    else:
        assert fraction is not None
        chosen = _sample(candidates, fraction, seed, "Substitution")

    graph = _copy_graph(framework.graph)
    if not chosen:
        return Framework(graph, name=framework.name)
    cell = framework.cell
    _strip_charges(graph, "substitute")
    # each dummy's bond is made from its nearest real atom; a rigid
    # placement keeps that, so it is read once off the Fragment
    symbols = [site.specie.symbol for site in new.atoms]
    real = [i for i, s in enumerate(symbols) if s != "X"]
    dummies = [i for i, s in enumerate(symbols) if s == "X"]
    anchor_of = _anchor_of(
        np.asarray(new.atoms.cart_coords, dtype=float), real, dummies
    )
    local_of = {atom: k for k, atom in enumerate(real)}
    inv_cell = np.linalg.inv(cell)
    worst = 0.0
    # slots are replaced one after another on the live graph, so a
    # substituted unit bonded to an earlier one fits onto that one's
    # NEW atoms
    for slot in chosen:
        nodes = {n for n, d in graph.nodes(data=True) if d["slot"] == slot}
        connections = _connections(graph, nodes, cell, slot)
        old_coords = np.array([graph.nodes[n]["coord"] for n in sorted(nodes)])
        coords, assigned = _fit_unit(
            new, connections, graph, old_coords, max_rmsd, slot, anchor_of
        )
        unit = new.copy()
        unit.atoms = Molecule(
            [site.specie for site in new.atoms],
            coords,
            site_properties={
                "tags": [
                    (list(assigned).index(i) + 1) if i in assigned else 0
                    for i in range(len(new.atoms))
                ]
            },
        )
        unit._clear_geometry_caches()
        # typing and intra-unit bonds exactly as at build time
        subgraph = autografs.utils.fragments_to_networkx(
            [unit], cell=cell, slots=[slot]
        )
        base = max(graph) + 1
        for local, data in subgraph.nodes(data=True):
            data = dict(data)
            data["tag"] = 0
            data["coord"] = np.asarray(data["coord"], dtype=float)
            graph.add_node(base + local, **data)
        for i, j, data in subgraph.edges(data=True):
            graph.add_edge(base + i, base + j, **dict(data))
        # inter-unit bonds: dummy -> nearest real atom (build convention)
        for (old_anchor, partner, partner_coord), dummy in zip(
            connections, assigned, strict=True
        ):
            node = base + local_of[anchor_of[int(dummy)]]
            graph.nodes[node]["tag"] = graph.nodes[old_anchor]["tag"]
            graph.add_edge(node, partner, bond_order=1.0)
            target = float(
                get_bond_length(
                    graph.nodes[node]["symbol"],
                    graph.nodes[partner]["symbol"],
                    bond_order=1,
                )
            )
            # the realized bond, through the image the min-image
            # convention will recover - must be the fitted one
            realized = graph.nodes[node]["coord"] - partner_coord
            shift = _bond_image_shift(
                graph.nodes[node]["coord"],
                np.asarray(graph.nodes[partner]["coord"], dtype=float),
                inv_cell,
            )
            check = (
                graph.nodes[node]["coord"]
                - np.asarray(graph.nodes[partner]["coord"], dtype=float)
                - shift @ cell
            )
            if not np.allclose(check, realized, atol=1e-6):
                raise AlignmentError(
                    f"Substituted bond at slot {slot} is longer than half the "
                    "cell; its periodic image is ambiguous."
                )
            worst = max(worst, abs(float(np.linalg.norm(realized)) - target))
        graph.remove_nodes_from(nodes)
    logger.info(
        f"Substituted {len(chosen)} {old!r} -> {new.name!r}; worst "
        f"inter-unit bond deviation {worst:.3f} A."
    )
    if bond_tolerance is not None and worst > bond_tolerance:
        raise AlignmentError(
            f"Substitution leaves an inter-unit bond {worst:.3f} A off its "
            f"covalent length (bond_tolerance={bond_tolerance}); the "
            f"replacement's arm span does not match {old!r}."
        )
    return Framework(_relabel(graph), name=framework.name)


# ----------------------------------------------------------------------
# metal exchange
# ----------------------------------------------------------------------


def _uff_prefix(symbol: str) -> str:
    return symbol if len(symbol) == 2 else f"{symbol}_"


def _retype(graph: networkx.Graph, node: int, inv_cell: np.ndarray) -> str:
    """UFF4MOF type of one atom from its bonded neighbours.

    The builder's rule (``utils.find_mmtypes``: element, then
    coordination, then the angle to the two closest neighbours) applied
    to the atom and its bonded neighbours as one explicit-bond cluster,
    so the framework's bond graph - not a distance perception - decides
    the coordination.
    """
    cell = np.asarray(graph.graph["cell"], dtype=float)
    center = np.asarray(graph.nodes[node]["coord"], dtype=float)
    symbols = [graph.nodes[node]["symbol"]]
    positions = [center]
    for neighbor in sorted(graph.neighbors(node)):
        coord = np.asarray(graph.nodes[neighbor]["coord"], dtype=float)
        shift = _bond_image_shift(center, coord, inv_cell)
        symbols.append(graph.nodes[neighbor]["symbol"])
        positions.append(coord + shift @ cell)
    molecule = Molecule(symbols, np.array(positions))
    edges: dict[tuple[int, int], dict | None] = {
        (0, k): None for k in range(1, len(symbols))
    }
    molgraph = MoleculeGraph.from_edges(molecule, edges)
    uff_lib, uff_symbs = autografs.utils.load_uff_lib(molecule)
    return autografs.utils.find_mmtypes(molgraph, uff_lib, uff_symbs)[0]


def exchange_metal(
    framework: Framework,
    old: str,
    new: str,
    fraction: float | None = None,
    seed: int | None = None,
) -> Framework:
    """Swap the element of metal sites from ``old`` to ``new``.

    See Framework.exchange_metal for the user-facing documentation.
    """
    _reject_rod(framework, "exchange_metal")
    for symbol in (old, new):
        try:
            element = Element(symbol)
        except ValueError:
            raise ValueError(f"{symbol!r} is not an element symbol.") from None
        if not element.is_metal:
            raise ValueError(
                f"{symbol!r} is not a metal; exchange_metal swaps metal sites only."
            )
    if not autografs.utils._uff_types_for_prefix(_uff_prefix(new)):
        raise ValueError(f"No UFF4MOF atom type for {new!r}.")
    sites = sorted(n for n, d in framework.graph.nodes(data=True) if d["symbol"] == old)
    if not sites:
        raise ValueError(f"No {old!r} atom in the framework.")
    if fraction is None:
        chosen = sites
    else:
        chosen = _sample(sites, fraction, seed, "Metal exchange")
    graph = _copy_graph(framework.graph)
    if not chosen:
        return Framework(graph, name=framework.name)
    _strip_charges(graph, "exchange_metal")
    inv_cell = np.linalg.inv(framework.cell)
    for node in chosen:
        graph.nodes[node]["symbol"] = new
    # types after every swap: a retyped metal's own type depends only on
    # its neighbours' positions, never their elements, but keep the
    # graph final before reading it
    for node in chosen:
        graph.nodes[node]["ufftype"] = _retype(graph, node, inv_cell)
    return Framework(graph, name=framework.name)
