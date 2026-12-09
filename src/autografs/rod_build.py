"""
Forward building of rod frameworks — straight and helical (rod Stage C).

``build_rod_framework`` places a harvested :class:`~autografs.rods.RodFragment`
onto one of a blueprint's axial slot runs (``autografs.net.axial_runs``)
and finite SBUs onto the remaining slots — the forward counterpart
of rod deconstruction:

- the rod must carry its internal bond graph (``bonds``, recorded at
  harvest since Stage C1); helical rods are supported since the
  screw-aware bond recording (#158);
- the run follows a single cell axis. A *helical* run
  (``autografs.net.helical_runs``, a MOF-74 / etb-class screw) has
  ``screw_order`` node slots that the rod's chemical repeats fill 1:1
  by the screw operation, no supercell (#158). A *straight* run
  (``autografs.net.axial_runs``) usually has one PoE-bearing slot per
  period and is supercelled up, but may **chain several** — 66 library
  nets do — in which case the period already holds that many repeats
  (#168);
- the non-run (*lateral*) slots take a **per-slot mapping** of finite
  SBUs of any connectivity — one ditopic species everywhere is just
  the common case, and a single Fragment still means exactly that
  (#168).

A *cross-linked multi-rod* net (etb / MOF-74 proper) passes **several**
helical runs: one rod is placed on each of the net's interleaved
helices (the enantiomer on the opposite-handedness runs — etb is
centrosymmetric, three helices of each hand), and the linkers
bridge *between* different rods rather than within one (#158).

A *woven* net (bmn) spirals along several cell axes at once. Runs are
grouped into **axis families**, each pinning its own cell parameter and
carrying its own rotation and axial phase (#168); a fully woven packing
pins all three axes, which determines the cell outright. One rod pins
every axis it runs along to the same length, so only runs of equal
period can be woven together.

A channel need not close after one cell: twt's helix advances c/3 and
turns 60 degrees per node, so a translation by c lands on a half-turn
rotated copy and the run closes on ``(0, 0, 2)``. Such a run is still
axis-parallel and the pin is simply *divided* by that multiple - one
cell then holds two interleaved passes of the same rod rather than one
pass of it (#173, see ``_run_axis``).

A run may also follow a lattice **diagonal** (bcu chains along its body
diagonals). Its period ``|direction @ cell|`` is a *combination* of cell
parameters, so the pin cannot be substituted into a cell row: instead
the whole cell is stretched along the run's own direction to the rod's
length, leaving one free scale perpendicular to it (#173, see
``_RodBuild.cell``). The cell's symmetry drops, which is right - a rod
down one body diagonal singles that diagonal out - and the two things
the rest of the pipeline needs hold at every scale: the run's period is
exactly the rod's length, and the run *direction* does not move.

A straight run's nodes can be collinear yet *turn*: cds alternates two
4-connected nodes 90 degrees apart, so the rod that fills it is a 4_1
screw even though nothing about the run's geometry is helical
(``_run_nodes`` measures that turn from the nodes' own arm directions,
which is the only place it shows up — their centres sit on the axis,
where a positional screw fit is degenerate).

What is structurally different from the finite-SBU pipeline:

- **The rod pins a cell parameter** (pitfall 9). The run axis length
  is fixed to ``n_repeats x chemical repeat`` — never a free
  parameter. The remaining freedom reduces (v1) to one in-plane
  scale, optimized together with the rod's own two placement freedoms
  — rotation about the axis and axial phase (pitfall 10) — against
  covalent-length targets for the bonded anchor pairs.
- **Repeats are placed by the screw operation.** ``n_repeats`` copies
  (``_repeat_counts``: ``max(2, screw_order)`` rounded up to whole
  blueprint periods when a run chains several PoE nodes per period)
  are laid down the axis; copy *n* is
  rotated ``n x screw_angle`` about the axis (pure translation for a
  straight rod) and the linkers spiral with it, so the built
  framework is a genuine helix. Two is the minimum so a continuation
  bond is a distinct node pair, not a parallel edge.
- **Inter-unit bonds are explicit edges, not tag pairs.** The tag
  mechanism assumes one connection per atom; a rod anchor (the
  pillar's Zn, MOF-74's metal) carries several. Rod frameworks hold
  inter-unit bonds directly and all atoms carry tag 0; editing
  operations that rely on anchor tags refuse rods (Stage C4).
- **Every connection point is paired against every other** (#168).
  Polytopic lateral slots bond to *each other*, not only to the rod
  (no library net has polytopic laterals that touch run nodes
  alone), so the optimizer pairs the whole port set — rod arm tips
  and every SBU dummy — by shortest min-image separation rather than
  matching rod arms onto linker anchors bipartitely. Greedy nearest
  pairing, not a general min-weight matching: the blueprint puts the
  right partners nearest by a wide margin, and it stays cheap enough
  to run inside the optimizer loop.
- **Self-closure is exact by construction** (pitfall 11): the cell
  pin makes continuation bonds screw images of the recorded internal
  bonds, and ``min_contact`` exempts them like any other graph edge
  (pitfall 15).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import networkx
import numpy as np
from pymatgen.analysis.local_env import CovalentRadius
from pymatgen.core.structure import Molecule
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from autografs.alignment import (
    RELIEF_CHUNK_ELEMENTS,
    kabsch,
    match_directions,
)
from autografs.alignment import (
    _unit as _unit_rows,
)
from autografs.exceptions import AlignmentError, OverlapError
from autografs.fragment import Fragment
from autografs.framework import Framework
from autografs.net import HelicalRun, SlotRun, axial_runs, helical_runs

if TYPE_CHECKING:
    from autografs.rods import RodFragment
    from autografs.topology import Topology

logger = logging.getLogger(__name__)

__all__ = ["build_rod_framework"]

DEFAULT_MAX_RMSD = 0.35
DEFAULT_BOND_TOLERANCE = 0.35

# arms this close to antiparallel share one rotation axis, so a linker
# can be spun about it without moving its anchors (the relief pass)
RELIEF_COLLINEAR_DOT = 0.98

#: Largest disagreement (Angstrom) between the periods two rod species
#: pin onto one run direction in a multi-species build. Both rods must
#: close their own continuation across the same cell boundary, so a
#: mismatch strains one of those bonds by up to half of it; 0.05 A keeps
#: that well inside the default closure gate (``DEFAULT_BOND_TOLERANCE``).
MULTI_ROD_PIN_TOLERANCE = 0.05

# port kinds, as recorded in a bond's endpoint tuples
_ROD_PORT = 0
_LINKER_PORT = 1


def _covalent_radius(symbol: str, fallback: float = 0.75) -> float:
    return float(CovalentRadius.radius.get(symbol, fallback))


def _screw_matrices(
    screw_rad: float, axis_hat: np.ndarray, count: int
) -> np.ndarray | None:
    """(count, 3, 3) rotation matrices of the 0..count-1 screw images.

    None for a screwless rod. The screw angle and axis are constants of
    a build, so these are computed once instead of one Rotation per
    repeat per objective evaluation.
    """
    if not screw_rad:
        return None
    steps = np.arange(count)[:, None] * (screw_rad * axis_hat)
    return np.asarray(Rotation.from_rotvec(steps).as_matrix())


def _run_direction(run: SlotRun | HelicalRun, cell: np.ndarray) -> np.ndarray:
    """Unit cartesian direction a run advances along, in a given cell.

    ``run.direction`` is the lattice generator one period closes on, so
    the run advances along ``direction @ cell`` whether that is a cell
    row (the common case), a multiple of one (#173), or a lattice
    diagonal. The scale-invariance matters: the cell parametrization
    stretches the run direction and everything perpendicular to it
    separately, so this direction is the same at every scale.
    """
    vector = np.asarray(run.direction, dtype=float) @ cell
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:  # pragma: no cover - a run closes on a nonzero generator
        raise AlignmentError(f"Run direction {run.direction} is degenerate.")
    return np.asarray(vector / norm)


def _run_axis(run: SlotRun | HelicalRun) -> tuple[int | None, int]:
    """(cell axis a run follows, how many cells one of its periods spans).

    A run's ``direction`` is the lattice generator it closes on. Usually
    that is a unit axis vector and its period *is* the cell parameter,
    so the pin substitutes straight into that cell row.

    Two things complicate it, and the axis index plus the multiple are
    what tell them apart:

    - a helical run may close only after **several** cells along its
      axis. Its screw carries the channel onto a differently-oriented
      copy of itself each cell and it returns to the original only after
      ``multiple`` of them, giving a direction like ``(0, 0, 2)`` (twt's
      6_1 channel turns 180 degrees per c; uom, uoo, fne, fnt, twt-e and
      src do the same, and mdf-family nets close on ``(0, 0, 3)``). The
      channel still follows one cell axis, so the pin is simply divided
      by the multiple - the cell then holds one period's worth of
      repeats spread over ``multiple`` interleaved copies of the rod
      rather than a single pass of it (#173).
    - a run along a lattice **diagonal** has no cell row at all. Its
      axis index is ``None``, and the pin becomes a stretch of the whole
      cell along the run's own direction rather than a substitution
      (see ``_RodBuild.cell``). ``multiple`` is the direction's gcd,
      which is one for every diagonal run in the library.
    """
    vector = np.asarray(run.direction, dtype=int)
    nonzero = np.abs(vector[vector != 0])
    multiple = int(np.gcd.reduce(nonzero)) if nonzero.size else 1
    if np.count_nonzero(vector) != 1:
        return None, multiple
    return int(np.argmax(np.abs(vector))), multiple


def _slot_geometry(slot, blueprint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(fractional center, fractional arm vectors) of a blueprint slot.

    Arms are kept fractional so their *directions* can be recomputed in
    whatever cell the optimizer is trying: the rod pins one axis while
    the others scale, so a slot's arm directions are not the blueprint's
    (this matters for polytopic slots, where the arm assignment and the
    alignment RMSD both depend on them).
    """
    inv = np.linalg.inv(blueprint)
    coords = np.asarray(slot.atoms.cart_coords)
    dummy_idx = list(slot.atoms.indices_from_symbol("X"))
    center = coords.mean(axis=0)
    arms = coords[dummy_idx] - center
    return center @ inv, arms @ inv


def _unwrapped_run_positions(
    topology: Topology, run: SlotRun | HelicalRun
) -> dict[int, np.ndarray]:
    """Cartesian position of every slot on a run, unwrapped along the
    run's own walk rather than taken from its home cell.

    ``helical_runs`` derives ``axis_point`` from the *unwrapped* walk
    (slots accumulated step by step from ``run.slots[0]``); a slot's
    home-cell image can be a perpendicular-wrapped copy sitting well off
    that cylinder, which would place the rod at the wrong radius and
    azimuth. Walking the run the same way puts every slot back on the
    run's own line or cylinder - which is also the only frame in which
    a run's nodes can be ordered along the axis.
    """
    from autografs.net import _topology_slot_images, topology_quotient_edges

    cell = np.asarray(topology.cell.matrix, dtype=float)
    images = _topology_slot_images(topology)
    centers = np.array(
        [np.asarray(s.atoms.cart_coords).mean(axis=0) for s in topology.slots]
    )
    wrapped = centers - np.array([images[i] for i in range(len(centers))]) @ cell
    steps: dict[int, list[tuple[int, np.ndarray]]] = {
        i: [] for i in range(len(centers))
    }
    for (a, b, voltage), _count in topology_quotient_edges(topology).items():
        for u, w, sign in ((a, b, 1), (b, a, -1)):
            disp = (
                wrapped[w]
                + (sign * np.asarray(voltage, dtype=float)) @ cell
                - wrapped[u]
            )
            if np.linalg.norm(disp) > 1e-9:
                steps[u].append((w, disp))
    pos = {run.slots[0]: wrapped[run.slots[0]]}
    cur = run.slots[0]
    for nxt in run.slots[1:]:
        # a run detected on a blueprint steps between quotient-adjacent
        # slots, but a caller-supplied run need not: a self-derived
        # blueprint cuts only rod-to-lateral bonds, so its run nodes -
        # related through the rod itself - share no edge at all. Fall
        # back to the minimum image of the two centres, which is the
        # same displacement whenever an edge does exist and is right by
        # construction for a self-blueprint (its slot centres are
        # already unwrapped onto the run axis).
        disp = next((d for w, d in steps[cur] if w == nxt), None)
        if disp is None:
            delta = wrapped[nxt] - wrapped[cur]
            disp = delta - np.round(delta @ np.linalg.inv(cell)) @ cell
        pos[nxt] = pos[cur] + disp
        cur = nxt
    return pos


def _node_slots(topology: Topology, run: SlotRun | HelicalRun) -> list[int]:
    """The run's point-of-extension slots.

    A detected run alternates nodes with 2-connected edge centers, so
    carrying more than two connections is what marks a node. A run that
    knows its own nodes says so and is believed: a hand-built run - a
    structure's own blueprint, say - has no edge centers to tell apart,
    and a repeat binding only two laterals looks exactly like one under
    the convention. Reading it literally there dropped real nodes and
    collapsed the repeat arithmetic.
    """
    if run.nodes is not None:
        return list(run.nodes)
    return [s for s in run.slots if _slot_degree(topology, s) > 2]


def _slot_degree(topology: Topology, slot: int) -> int:
    """Connection count of one blueprint slot (its dummy count)."""
    return len(topology.slots[slot].atoms.indices_from_symbol("X"))


def _min_image_norms(
    delta: np.ndarray, cell: np.ndarray, inv: np.ndarray
) -> np.ndarray:
    """Minimum-image lengths of cartesian difference vectors."""
    frac = delta @ inv
    frac -= np.round(frac)
    return np.asarray(np.linalg.norm(frac @ cell, axis=-1))


def _unwrapped_node_frac(topology: Topology, run: HelicalRun) -> np.ndarray:
    """Fractional coord of a helical run's first node, unwrapped."""
    cell = np.asarray(topology.cell.matrix, dtype=float)
    positions = _unwrapped_run_positions(topology, run)
    node0 = _node_slots(topology, run)[0]
    return np.asarray(positions[node0] @ np.linalg.inv(cell))


@dataclass(frozen=True)
class _RunNodes:
    """How a run's point-of-extension nodes sit along its axis.

    A rod's chemical repeats are evenly spaced by construction and each
    is a screw image of the last, so a run can host a rod only if its
    nodes are spaced the same way. ``rotations`` holds every angle that
    carries one node's lateral arm directions onto the next's - several
    when the arm set has its own rotational symmetry, none when the
    nodes simply do not line up under any rotation.
    """

    slots: tuple[int, ...]  # in axial order
    even: bool  # equally spaced, k per run period
    rotations: tuple[float, ...]  # degrees, ascending; empty if none fits


# a run's node spacing and its arm rotations are compared at these
# tolerances: blueprint coordinates carry roundtrip noise, and the
# library's idealized angles land within a degree or so
_SPACING_TOL = 1e-3
_ROTATION_TOL = 2.0
_ROTATION_STEP = 0.25


def _run_nodes(topology: Topology, run: SlotRun | HelicalRun) -> _RunNodes:
    """Order a run's nodes along its axis and measure the screw between.

    See :class:`_RunNodes`. Nodes are ordered in the run's own unwrapped
    walk frame, which is the order a rod's repeats are laid down in.
    """
    cell = np.asarray(topology.cell.matrix, dtype=float)
    axis_hat = _run_direction(run, cell)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(seed @ axis_hat)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    e1 = seed - (seed @ axis_hat) * axis_hat
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis_hat, e1)

    positions = _unwrapped_run_positions(topology, run)
    nodes = sorted(_node_slots(topology, run), key=lambda s: positions[s] @ axis_hat)
    heights = np.array([float(positions[s] @ axis_hat) for s in nodes])
    gaps = np.diff(heights)
    even = bool(
        len(nodes) == 1
        or (
            np.allclose(gaps, gaps[0], atol=_SPACING_TOL)
            and abs(gaps[0] * len(nodes) - run.period) < _SPACING_TOL
        )
    )

    azimuths = []
    for slot in nodes:
        _center, frac_arms = _slot_geometry(topology.slots[slot], cell)
        units = _unit_rows(frac_arms @ cell)
        lateral = units[np.abs(units @ axis_hat) < 0.9]
        if not len(lateral):
            return _RunNodes(tuple(nodes), even, ())
        azimuths.append(np.sort(np.degrees(np.arctan2(lateral @ e2, lateral @ e1))))
    if len({len(a) for a in azimuths}) > 1:
        return _RunNodes(tuple(nodes), even, ())

    def wrapped(angles: np.ndarray) -> np.ndarray:
        return np.sort((angles + 180.0) % 360.0 - 180.0)

    # score every rotation by how well it carries each node's arm set
    # onto the next's, the last onto the first included: the run closes
    # on its own period
    grid = np.arange(0.0, 360.0, _ROTATION_STEP)
    scores = np.array(
        [
            max(
                float(
                    np.abs(
                        wrapped(azimuths[i] + angle)
                        - wrapped(azimuths[(i + 1) % len(nodes)])
                    ).max()
                )
                for i in range(len(nodes))
            )
            for angle in grid
        ]
    )
    # keep one representative per contiguous band of fitting angles: the
    # tolerance makes a whole neighbourhood fit, and only its best
    # member is the rotation the blueprint actually holds
    fits = scores <= _ROTATION_TOL
    rotations = []
    start = None
    for index in range(len(grid) + 1):
        inside = bool(fits[index % len(grid)]) and index < len(grid)
        if inside and start is None:
            start = index
        elif not inside and start is not None:
            band = slice(start, index)
            rotations.append(float(grid[band][int(np.argmin(scores[band]))]))
            start = None
    return _RunNodes(tuple(nodes), even, tuple(rotations))


def _screw_fits(nodes: _RunNodes, screw_angle: float) -> bool:
    """Does a rod turning ``screw_angle`` per repeat fit these nodes?"""
    target = screw_angle % 360.0
    return any(
        min(abs(rotation - target), 360.0 - abs(rotation - target)) <= _ROTATION_TOL
        for rotation in nodes.rotations
    )


def _min_safe_repeats(rod: RodFragment, limit: int = 6) -> int:
    """Fewest repeats that keep every rod bond a distinct graph edge.

    Laying down ``n`` repeats wires bond ``(a, b, m)`` between atom *a*
    of repeat *i* and atom *b* of repeat ``(i + m) % n``, which spoils
    two ways when ``n`` is too small: two bonds over the same atom pair
    whose offsets agree modulo ``n`` collapse into one graph edge (a
    real bond silently lost), and a bond from an atom to *itself* one
    repeat on becomes a self-loop when ``m`` vanishes modulo ``n``.

    Two repeats clear both for any rod carrying a continuation bond
    over a pair it also bonds internally, or one that bonds its own
    image - which is why two was the blanket rule. Computing the actual
    bound instead lets the rods that need neither lay down a single
    repeat, and that is what makes a **diagonal** run buildable at all:
    stacking a second blueprint period along a diagonal is a supercell
    transformation rod building does not do (#173).
    """
    offsets: dict[tuple[int, int], list[int]] = {}
    self_bonds: list[int] = []
    for a, b, m in rod.bonds:
        if a == b:
            self_bonds.append(int(m))
            continue
        pair = (min(a, b), max(a, b))
        offsets.setdefault(pair, []).append(int(m) if a <= b else -int(m))
    for n in range(1, limit + 1):
        if any(m % n == 0 for m in self_bonds):
            continue
        if all(len({m % n for m in ms}) == len(ms) for ms in offsets.values()):
            return n
    return limit


def _repeat_counts(
    nodes_per_period: int, screw_order: int, min_repeats: int = 2
) -> tuple[int, int]:
    """(blueprint periods to stack, rod repeats laid down) for a run.

    One blueprint period already holds ``nodes_per_period`` of the rod's
    chemical repeats - one per point-of-extension node. Enough periods
    are stacked to close the rod's screw and to reach ``min_repeats``,
    the count below which the rod's own bonds stop being distinct graph
    edges (``_min_safe_repeats``; two unless a caller knows better).

    The familiar cases fall out: a one-node straight run (pcu) stacks
    two periods for two repeats, a helical run's period already holds
    its whole screw so it stacks one, and a straight run chaining k
    nodes needs no supercell at all once k is two or more (#168).
    """
    wanted = max(min_repeats, screw_order)
    copies = max(1, -(-wanted // nodes_per_period))
    return copies, nodes_per_period * copies


def _linker_anchor_rows(linker: Fragment) -> list[int]:
    """The linker atom bonded through each dummy (nearest real atom)."""
    coords = np.asarray(linker.atoms.cart_coords)
    dummy_idx = list(linker.atoms.indices_from_symbol("X"))
    real_idx = [i for i, site in enumerate(linker.atoms) if site.specie.symbol != "X"]
    if not real_idx:
        raise AlignmentError("Linker fragment has no real atoms.")
    anchors = []
    for dummy in dummy_idx:
        distances = np.linalg.norm(coords[real_idx] - coords[dummy], axis=1)
        anchors.append(real_idx[int(np.argmin(distances))])
    return anchors


@dataclass
class _Species:
    """Geometry of one lateral SBU species, precomputed once.

    Several slots usually share a species (a whole orbit takes the same
    SBU), and the placement loop runs it thousands of times inside the
    optimizer, so everything that does not depend on the cell lives
    here.
    """

    fragment: Fragment
    symbols: list[str]
    coords: np.ndarray  # (n, 3) cartesian, as given
    dummy_center: np.ndarray  # (3,) dummy centroid, the placement origin
    dummy_rows: list[int]
    real_rows: list[int]
    arm_units: np.ndarray  # (m, 3) unit arm vectors from the centroid
    anchor_rows: list[int]  # per dummy: the real atom bonded through it
    anchor_radii: np.ndarray  # (m,) covalent radius of each anchor
    real_radii: np.ndarray  # (len(real_rows),) covalent radius of each atom
    stripped_rows: dict[int, int]  # row -> row once dummies are removed
    # the axis a ditopic linker can be spun about without moving its
    # anchors (the relief pass); None whenever no such axis exists
    relief_axis: np.ndarray | None

    @property
    def n_arms(self) -> int:
        return len(self.dummy_rows)


def _species_of(linker: Fragment) -> _Species:
    """Precompute one lateral SBU species."""
    coords = np.asarray(linker.atoms.cart_coords, dtype=float)
    dummy_rows = list(linker.atoms.indices_from_symbol("X"))
    if not dummy_rows:
        raise AlignmentError(f"Linker {linker.name!r} has no connection points.")
    real_rows = [i for i, site in enumerate(linker.atoms) if site.specie.symbol != "X"]
    anchor_rows = _linker_anchor_rows(linker)
    symbols = [site.specie.symbol for site in linker.atoms]
    center = coords[dummy_rows].mean(axis=0)
    arms = coords[dummy_rows] - center
    if len(dummy_rows) == 1:
        # a monotopic cap has no dummy spread to measure an arm against:
        # the dummy centroid IS its one dummy, so the difference above is
        # zero. The direction that orients it is the one its own bond
        # points along, anchor -> dummy. Rod self-templates raise these
        # routinely - a solvent capping the rod is a building unit like
        # any other, where a harvested library drops monotopic caps.
        arms = coords[dummy_rows] - coords[anchor_rows]
    arm_units = _unit_rows(arms)
    relief_axis = None
    if len(dummy_rows) == 2 and -arm_units[0] @ arm_units[1] > RELIEF_COLLINEAR_DOT:
        # a straight ditopic linker: its anchors sit on the arm axis, so
        # spinning about it leaves every bond closed
        relief_axis = arm_units[0]
    dummy_set = set(dummy_rows)
    stripped = {
        row: row - sum(1 for d in dummy_set if d < row) for row in range(len(symbols))
    }
    return _Species(
        fragment=linker,
        symbols=symbols,
        coords=coords,
        dummy_center=center,
        dummy_rows=dummy_rows,
        real_rows=real_rows,
        arm_units=arm_units,
        anchor_rows=anchor_rows,
        anchor_radii=np.array([_covalent_radius(symbols[r]) for r in anchor_rows]),
        real_radii=np.array([_covalent_radius(symbols[r]) for r in real_rows]),
        stripped_rows=stripped,
        relief_axis=relief_axis,
    )


def _port_candidates(
    port_slot: np.ndarray, budget: dict[tuple[int, int], int]
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate port pairs the blueprint's budget allows, as index arrays.

    Depends only on the port-to-slot layout and the budget, both fixed
    across a whole optimization, so ``_RodBuild.evaluate`` computes it
    once and passes it back into ``_pair_ports`` on every call instead
    of rebuilding the O(ports^2) membership mask per objective
    evaluation.
    """
    rows, cols = np.triu_indices(len(port_slot), k=1)
    slot_a = np.minimum(port_slot[rows], port_slot[cols])
    slot_b = np.maximum(port_slot[rows], port_slot[cols])
    allowed = np.fromiter(
        ((int(a), int(b)) in budget for a, b in zip(slot_a, slot_b, strict=True)),
        dtype=bool,
        count=len(rows),
    )
    return rows[allowed], cols[allowed]


def _pair_ports(
    tips: np.ndarray,
    port_slot: np.ndarray,
    budget: dict[tuple[int, int], int],
    cell: np.ndarray,
    inv: np.ndarray,
    candidates: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Pair every connection point with its nearest legitimate partner.

    Ports are the build's half-bonds - rod arm tips and SBU dummies -
    and each pairs with exactly one other. *Which* slots may bond is the
    blueprint's business, not geometry's: ``budget`` carries one entry
    per bonded slot pair of the blueprint's rod form, with the number of
    bonds it expects. Geometry only decides which individual ports (and
    hence which periodic images) realize them, greedily by ascending
    min-image separation.

    Letting geometry choose the partners too - the obvious "pair whatever
    is nearest" - is not good enough: the objective landscape over the
    cell scale is then multi-modal, and its *global* minimum can be a
    spurious pairing at a badly inflated cell, where unrelated ports
    happen to meet. Spending the blueprint's budget instead makes the
    built edge multiset equal the blueprint's by construction, so those
    minima do not exist and a wrong cell simply reads as a large residual.

    The budgets also make the matching complete for free: every slot's
    budgets sum to its port count, so ports run out exactly when budgets
    do.

    Parameters
    ----------
    tips : np.ndarray
        (p, 3) cartesian port positions.
    port_slot : np.ndarray
        (p,) blueprint slot each port belongs to.
    budget : dict
        (slot_a, slot_b) with slot_a <= slot_b -> number of bonds.
    cell, inv : np.ndarray
        The (3, 3) cell matrix and its inverse.
    candidates : tuple of np.ndarray, optional
        Precomputed ``_port_candidates(port_slot, budget)``, for callers
        evaluating the same port layout repeatedly.

    Returns
    -------
    np.ndarray
        (p / 2, 2) array of paired port indices.

    Raises
    ------
    AlignmentError
        If the port count is odd, or the budgets and the ports do not
        add up (the rod and the linkers do not cover the blueprint's
        connectivity).
    """
    n_ports = len(tips)
    if n_ports % 2:
        raise AlignmentError(
            f"Rod build has {n_ports} connection points: an odd number "
            "cannot pair up. Check the rod's arms against the run's node "
            "slots and each linker against its slot."
        )
    if sum(budget.values()) * 2 != n_ports:
        raise AlignmentError(
            f"The blueprint expects {sum(budget.values())} inter-unit bonds "
            f"but the rod and the linkers bring {n_ports} connection points "
            f"({n_ports // 2} bonds); they do not cover its connectivity."
        )
    rows, cols = (
        candidates if candidates is not None else _port_candidates(port_slot, budget)
    )
    distance = _min_image_norms(tips[rows] - tips[cols], cell, inv)
    order = np.argsort(distance, kind="stable")
    free = np.ones(n_ports, dtype=bool)
    remaining = dict(budget)
    pairs: list[tuple[int, int]] = []
    for index in order:
        i, j = int(rows[index]), int(cols[index])
        if not (free[i] and free[j]):
            continue
        key = (
            int(min(port_slot[i], port_slot[j])),
            int(max(port_slot[i], port_slot[j])),
        )
        if not remaining[key]:
            continue
        remaining[key] -= 1
        free[i] = free[j] = False
        pairs.append((i, j))
        if len(pairs) * 2 == n_ports:
            break
    if len(pairs) * 2 != n_ports:  # pragma: no cover - the counts rule it out
        raise AlignmentError(
            f"{int(free.sum())} of {n_ports} connection points found no "
            "partner allowed by the blueprint."
        )
    return np.asarray(pairs)


@dataclass
class _Lateral:
    """One lateral (non-run) blueprint slot and the SBU filling it."""

    slot_index: int
    center_frac: np.ndarray  # (3,)
    frac_arms: np.ndarray  # (m, 3)
    species: int  # index into _RodBuild.species
    orbit: int  # crystallographic orbit, for the shared relief angle
    perm: np.ndarray  # (m,) SBU arm assigned to each slot dummy


class _RodBuild:
    """Geometry of one rod build, evaluated per (scale, theta, z0).

    ``initial_scale``, when set, overrides ``initial_guess``'s scale
    heuristic outright. A self-derived blueprint (a rod self-template)
    is already at the crystal's own size, so its correct start is
    exactly 1.0 by construction - the heuristic below measures
    node-to-lateral separations that were calibrated for idealized
    library nets and can land whole orders of magnitude off on a real
    P1 embedding (measured: transverse scale 183 on one corpus
    structure whose correct value was 1).
    """

    initial_scale: float | None = None
    frozen_scale: float | None = None
    #: weight on the covalent-contact bound (``clash_penalty``). Zero
    #: reproduces the closure-only objective bit for bit.
    #:
    #: **Calibrated, and the answer was "stay off by default"**
    #: (scripts/rods/calibrate_clash_weight.py, 30 structures, two arms).
    #: On recombinations the bound is transformative - without it those
    #: builds do not merely clash, they *collapse*: median cell volume
    #: 247 A^3 at weight 0 against 980 at 0.5, because a smaller cell
    #: closes bonds more easily and nothing charged for the overlap. It
    #: repairs closure as well as packing there (worst bond 1.316 ->
    #: 0.741, contact p10 0.146 -> 1.012), so the unbounded objective
    #: was simply in a degenerate basin.
    #:
    #: But on self-templates - faithful builds, the control - closure
    #: degrades monotonically with the weight (worst bond 0.299 at 0,
    #: 0.358 at 0.5, 0.400 at 1.0), and at 0.5 that is enough to break a
    #: validated library build: `unc` stops realizing its own net
    #: (identify_net returns nothing). A term that rescues pathological
    #: builds by breaking correct ones cannot be the default, however
    #: good the treatment arm looks - so callers who are recombining
    #: opt in, and everything else keeps the objective it was tuned
    #: against.
    clash_weight: float = 0.0
    #: give each free cell row its own scale instead of one shared
    #: factor. A substituted unit is rarely wrong by the same factor in
    #: both transverse directions, and an isotropic scale can only trade
    #: one against the other.
    #:
    #: **Corpus-measured, and the honest answer is "it does not pay"**
    #: (30 structures, two arms, alongside the clash-weight sweep). An
    #: 8-structure probe suggested it halved the worst inter-unit bond
    #: (2.078 -> 0.429 and similar) and that claim reached this
    #: docstring; the population contradicts it. Worst bond is *worse*
    #: with anisotropy on - control 0.299 -> 0.327 at weight 0 and
    #: 0.358 -> 0.408 at 0.5 - and combined with the covalent-contact
    #: bound it is much worse than the bound alone (treatment worst
    #: bond 0.741 -> 1.381, contact p10 1.012 -> 0.597). Same trap as
    #: the first DIRECTION_WEIGHT calibration: a few structures showing
    #: a dramatic effect that the corpus does not reproduce.
    #:
    #: What *does* survive is collapse mitigation on its own: at weight
    #: 0 the treatment arm's median cell goes 247 -> 599 A^3 and its
    #: contact 0.330 -> 0.571. So the extra rows help a build that
    #: would otherwise implode, and hurt one the bound is already
    #: handling. Keep it off unless building without the bound.
    #:
    #: Off by default also because it triples the head of the parameter
    #: vector and every validated library build was tuned against the
    #: isotropic objective. A **diagonal** family stays isotropic
    #: regardless - it stretches along its own direction rather than
    #: along a row, so per-row factors have nothing to act on and the
    #: mean is used.
    anisotropic: bool = False

    def __init__(
        self,
        topology: Topology,
        rod: RodFragment,
        linkers: Fragment | dict[int, Fragment | None],
        run: SlotRun | HelicalRun | list[SlotRun | HelicalRun],
        relax_embedding: bool = False,
        rods: list[RodFragment] | None = None,
        run_species: list[int] | None = None,
    ) -> None:
        # several rod species (``rods`` + one species index per run, in
        # ``run`` order) is the multi-species path; without them every
        # run takes ``rod`` and the build is exactly the one-species one
        if rods is None or run_species is None:
            rods, run_species = [rod], None
        self.rods = list(rods)
        self.multi_species = run_species is not None
        self.rod = rod
        # a helical run spirals its nodes: the screw axis is a fixed
        # line offset from the nodes (run.axis_point), the blueprint is
        # the *full* crystallographic period (screw_order node slots,
        # filled 1:1 by the rod's repeats - no supercell), and each
        # lateral slot takes exactly one linker. A straight run keeps
        # the original path: node at the axis, one period supercelled.
        # A cross-linked *multi-rod* net (etb) passes several helical
        # runs: one rod is placed on each, and the lateral linkers
        # bridge between different rods (see rod_specs / evaluate).
        self.runs = list(run) if isinstance(run, list) else [run]
        primary = self.runs[0]
        self.helical = isinstance(primary, HelicalRun)
        blueprint = np.asarray(topology.cell.matrix, dtype=float)
        self.blueprint = blueprint
        self.period = float(rod.repeat.repeat_length)
        self.screw_rad = np.radians(rod.repeat.screw_angle)
        # how many of the rod's repeats one blueprint period already
        # holds: the run's point-of-extension node count. A helical run
        # has screw_order of them; a straight run usually one, but 66
        # library nets chain several per period (#168).
        self.nodes_per_period = len(_node_slots(topology, primary))
        # a diagonal run cannot stack periods (that is a supercell
        # transformation), so it gets the rod's true minimum instead of
        # the blanket two - see _min_safe_repeats
        min_repeats = _min_safe_repeats(rod) if _run_axis(primary)[0] is None else 2
        self.copies, self.n_repeats = _repeat_counts(
            self.nodes_per_period, rod.repeat.screw_order, min_repeats
        )
        self.axis_length = self.n_repeats * self.period
        # per run: which rod species fills it and how many of its repeats
        # are laid down. One species reproduces the build-wide values; a
        # multi-species build counts each run against its own rod, which
        # only the helical path does (one period, no supercell)
        self.run_species = (
            list(run_species) if run_species is not None else [0] * len(self.runs)
        )
        self.run_repeats = [self.n_repeats] * len(self.runs)
        if self.multi_species:
            for k, a_run in enumerate(self.runs):
                species_rod = self.rods[self.run_species[k]]
                copies, repeats = _repeat_counts(
                    len(_node_slots(topology, a_run)),
                    species_rod.repeat.screw_order,
                    _min_safe_repeats(species_rod)
                    if _run_axis(a_run)[0] is None
                    else 2,
                )
                if copies != 1:  # pragma: no cover - guarded by the caller
                    raise AlignmentError(
                        "A multi-species rod build places every rod on one "
                        "blueprint period; this run would need a supercell."
                    )
                self.run_repeats[k] = repeats

        # runs grouped into *direction families* - a woven packing spirals
        # along several cell axes at once (bmn: six 4_1 helices, two per
        # axis, covering every node slot). Each family pins its own share
        # of the cell and carries its own transverse frame and placement
        # freedoms; a single-direction build is just the one-family case.
        # A multi-species build splits a direction further by species:
        # every family carries its own (theta, z0), and two different rods
        # share no frame or phase convention - only symmetry-related
        # copies of ONE rod may share them. Families on one direction pin
        # one length (_family_pin, checked across all their species).
        by_direction: dict[tuple, list[SlotRun | HelicalRun]] = {}
        on_direction: dict[tuple[int, int, int], list[SlotRun | HelicalRun]] = {}
        run_index_of: dict[int, int] = {}
        for k, a_run in enumerate(self.runs):
            group_key: tuple = (
                (a_run.direction, self.run_species[k])
                if self.multi_species
                else a_run.direction
            )
            by_direction.setdefault(group_key, []).append(a_run)
            on_direction.setdefault(a_run.direction, []).append(a_run)
            run_index_of[id(a_run)] = k
        self.families: list[dict] = []
        for group_key in sorted(by_direction):
            direction = group_key[0] if self.multi_species else group_key
            a_run = by_direction[group_key][0]
            axis_index, multiple = _run_axis(a_run)
            axis_length = self.axis_length
            if self.multi_species:
                axis_length = self._family_pin(
                    topology, direction, on_direction[direction], run_index_of
                )
            axis_hat = _run_direction(a_run, blueprint)
            # transverse orthonormal pair the rod's local x/y embed along
            seed = np.array([1.0, 0.0, 0.0])
            if abs(float(seed @ axis_hat)) > 0.9:
                seed = np.array([0.0, 1.0, 0.0])
            e1 = seed - (seed @ axis_hat) * axis_hat
            e1 /= np.linalg.norm(e1)
            self.families.append(
                {
                    # None for a diagonal run: there is no cell row to
                    # substitute the pin into (#173)
                    "axis_index": axis_index,
                    "axis_hat": axis_hat,
                    "e1": e1,
                    "e2": np.cross(axis_hat, e1),
                    "direction": direction,
                    "runs": by_direction[group_key],
                    # cells one of this family's run periods spans: the
                    # pinned parameter is the period divided by it (#173)
                    "multiple": multiple,
                    # the run period this family's rods pin (one species:
                    # the build-wide axis_length)
                    "axis_length": axis_length,
                    # a diagonal family stretches the blueprint along its
                    # own direction by this factor instead (see cell())
                    "pin_scale": axis_length
                    / float(
                        np.linalg.norm(np.asarray(direction, dtype=float) @ blueprint)
                    ),
                }
            )
        if len({f["axis_index"] is None for f in self.families}) > 1:
            raise AlignmentError(
                f"Runs of {topology.name!r} mix cell-axis and diagonal "
                "directions; a diagonal pin stretches the whole cell along "
                "its own direction, which cannot also leave a cell row free."
            )
        # one entry per pinned row; a multi-species build may hold several
        # families on one direction, which _family_pin gave one length
        pinned = list(
            {
                (f["axis_index"], f["direction"]): f["axis_index"]
                for f in self.families
                if f["axis_index"] is not None
            }.values()
        )
        if len(set(pinned)) != len(pinned):  # pragma: no cover
            # runs are selected for a shared period, and on one axis the
            # period *is* the multiple times the cell parameter, so two
            # families never land on the same row. Guarded because the
            # second would silently overwrite the first's pin.
            raise AlignmentError(
                f"Two run directions of {topology.name!r} pin the same cell "
                "axis to different lengths; one rod cannot satisfy both."
            )
        self.n_families = len(self.families)
        # the primary family's frame, for the single-direction code paths
        self.axis_index = self.families[0]["axis_index"]
        self.axis_hat = self.families[0]["axis_hat"]
        self.e1 = self.families[0]["e1"]
        self.e2 = self.families[0]["e2"]
        self.axis_multiple = self.families[0]["multiple"]

        # the reference node repeat 0 is placed on: the first along the
        # axis, since the repeats are laid down in axial order
        self.run_nodes = _run_nodes(topology, primary)
        self.node_slot_index = self.run_nodes.slots[0]
        self.node_center_frac, _node_arms = _slot_geometry(
            topology.slots[self.node_slot_index], blueprint
        )

        # one placement spec per rod (per helical run): which axis family
        # it belongs to, where its axis line sits, the fractional centre
        # of its first node (fixes the azimuth + height its repeat 0
        # lands on), its signed screw, and whether the harvested rod must
        # be reflected to match the run's handedness (etb hosts both
        # hands; the enantiomer is a proper copy for an achiral
        # metal-oxo rod).
        self.rod_specs: list[dict] = []
        if self.helical:
            inverse = np.linalg.inv(blueprint)
            for family_index, family in enumerate(self.families):
                for a_run in family["runs"]:
                    assert isinstance(a_run, HelicalRun)
                    k_run = run_index_of[id(a_run)]
                    species_rod = self.rods[self.run_species[k_run]]
                    rod_sign = 1.0 if species_rod.repeat.screw_angle >= 0 else -1.0
                    self.rod_specs.append(
                        {
                            "family": family_index,
                            # fractional, so the axis line follows an
                            # anisotropic cell instead of a scalar scale
                            # (a woven build pins more than one axis)
                            "axis_point_frac": np.asarray(a_run.axis_point) @ inverse,
                            # the reference node, unwrapped onto the run's
                            # own cylinder (a home-cell image can sit off it)
                            "node_frac": _unwrapped_node_frac(topology, a_run),
                            "screw_rad": np.radians(a_run.screw_angle),
                            "reflect": (1.0 if a_run.screw_angle >= 0 else -1.0)
                            != rod_sign,
                            # which rod species fills this run, and how
                            # many of its repeats (multi-species builds)
                            "species": self.run_species[k_run],
                            "n_repeats": self.run_repeats[k_run],
                        }
                    )

        # lateral (linker) slots: everything not claimed by *any* rod run.
        # Each takes its own SBU species - one uniform ditopic linker is
        # just the common case (#168) - of any connectivity, or None to
        # leave the slot empty so its neighbours bond directly.
        run_slots = {s for a_run in self.runs for s in a_run.slots}
        self.lateral_slot_indices = [
            s for s in range(len(topology.slots)) if s not in run_slots
        ]
        per_slot = (
            linkers
            if isinstance(linkers, dict)
            else dict.fromkeys(self.lateral_slot_indices, linkers)
        )
        self.empty_slots = [s for s in self.lateral_slot_indices if per_slot[s] is None]
        self.species: list[_Species] = []
        species_index: dict[int, int] = {}  # id(fragment) -> species index
        self.lateral: list[_Lateral] = []
        for s in self.lateral_slot_indices:
            fragment = per_slot[s]
            if fragment is None:
                continue
            key = id(fragment)
            if key not in species_index:
                species_index[key] = len(self.species)
                self.species.append(_species_of(fragment))
            species = self.species[species_index[key]]
            center, frac_arms = _slot_geometry(topology.slots[s], blueprint)
            if len(frac_arms) != species.n_arms:
                raise AlignmentError(
                    f"Linker {fragment.name!r} has {species.n_arms} connection "
                    f"points but lateral slot {s} of {topology.name!r} needs "
                    f"{len(frac_arms)}."
                )
            orbit = topology.slots[s].equivalence_class
            # the reference arm assignment, at the blueprint cell; the
            # optimizer refreshes it once the cell has moved
            _, perm, _ = match_directions(
                _unit_rows(frac_arms @ blueprint), species.arm_units
            )
            self.lateral.append(
                _Lateral(
                    slot_index=s,
                    center_frac=center,
                    frac_arms=frac_arms,
                    species=species_index[key],
                    orbit=orbit if orbit is not None else -1 - s,
                    perm=perm,
                )
            )

        # a straight ditopic linker is free to rotate about its own arm
        # axis without moving its anchors; symmetry-equivalent slots
        # share that rotation (one free phi per orbit) so the built
        # framework keeps its symmetry. Slots with no such axis (a
        # polytopic SBU has none) take no phi at all.
        distinct = sorted(
            {
                lateral.orbit
                for lateral in self.lateral
                if self.species[lateral.species].relief_axis is not None
            }
        )
        self.orbit_position = {orbit: k for k, orbit in enumerate(distinct)}
        self.n_orbits = len(distinct)

        # embedding relaxation (#174) for the rod path, restricted to
        # the LATERAL slots. The other candidates are all unusable, by
        # construction rather than by choice:
        #
        # - a helical run's axis line is generally a screw axis of the
        #   net, i.e. a symmetry element, and a rotation of order >= 2
        #   fixes no transverse vector (order 2 sends v -> -v), so the
        #   line cannot move and rod-to-rod spacing is set by the cell -
        #   which ``scale`` already varies. Measured directly rather
        #   than assumed: expanding every symmetry-allowed displacement
        #   mode and looking for a common transverse shift of a run's
        #   node slots gives EXACTLY zero on all six nets with helical
        #   runs that the rod path is validated on (etb, etb-e, unc,
        #   bmn, twt; srs is pinned outright). Caveat worth keeping:
        #   the same test flags ~1 in 5 of a wider library sample, and
        #   it is not established whether those are real axis-line
        #   freedoms or an artifact of the test - ``helical_runs``
        #   fits a screw geometrically, and the fitted screw's rotation
        #   part being in the group does not put the LINE on a symmetry
        #   element. None of them is known to be buildable. See #210.
        # - a run node's freedom is transverse (the nodes sit off the
        #   axis), but that moves the *helix radius*, and a harvested
        #   rod is rigid: placement reads only the node's azimuth and
        #   height, never its radius. What is left of it - the azimuth -
        #   is ``theta``.
        # - a run's edge centers are contracted into the rod's own
        #   continuation and never placed.
        #
        # The laterals are the genuine gap, and the one #174 was opened
        # on: etb-e carries 3 free lateral parameters, exactly where the
        # CAXVOO node-to-linker proportion was measured wrong. They are
        # also better conditioned here than in the finite pipeline: the
        # rods are symmetry-pinned anchors, so a linker between them is
        # fixed by closure rather than floppy.
        self.slot_disp = None
        self.n_slot_free = 0
        if relax_embedding and self.lateral:
            from dataclasses import replace as dataclass_replace

            from autografs.symmetry import orbit_displacements

            placed = {lateral.slot_index for lateral in self.lateral}
            disp = orbit_displacements(topology)
            bases = {
                orbit: (
                    basis if disp.representatives[orbit] in placed else np.zeros((0, 3))
                )
                for orbit, basis in disp.bases.items()
            }
            disp = dataclass_replace(disp, bases=bases)
            if disp.n_free:
                self.slot_disp = disp
                self.n_slot_free = disp.n_free
                logger.debug(
                    f"Rod embedding relaxation on {topology.name!r}: "
                    f"{disp.n_free} lateral slot parameters."
                )
        # linker copies per lateral slot, one per blueprint period the
        # build stacks: a helical blueprint is already the full period
        # (one linker each), a straight one holding a single node is
        # supercelled n_repeats up, and one holding k of them needs only
        # n_repeats / k copies (#168)
        self.linker_copies = self.copies

        self._rod_radius = [_covalent_radius(symbol) for symbol in rod.repeat.symbols]
        self._arm_rows = [row for row, _ in rod.arms]
        self._arm_local = np.array([vec for _, vec in rod.arms])
        # the enantiomer template + arms (reflect the local tangential
        # axis y -> -y, i.e. azimuth -> -azimuth): placed on an
        # opposite-handedness run, screwed by that run's negative angle,
        # this reproduces the mirror helix - the bridging atoms land on
        # the correct side (a straight/single-hand build never uses it)
        self._reflect = np.array([1.0, -1.0, 1.0])
        self._positions_reflected = self.rod.positions * self._reflect
        self._arm_local_reflected = (
            self._arm_local * self._reflect if len(self._arm_local) else self._arm_local
        )
        # the same placement data for every rod species, index-aligned
        # with self.rods (species 0 is the attributes above)
        self._templates: list[dict] = []
        for species_rod in self.rods:
            arm_local = np.array([vec for _, vec in species_rod.arms])
            self._templates.append(
                {
                    "rod": species_rod,
                    "n_atoms": len(species_rod.positions),
                    "period": float(species_rod.repeat.repeat_length),
                    "radius": [
                        _covalent_radius(symbol)
                        for symbol in species_rod.repeat.symbols
                    ],
                    "arm_rows": [row for row, _ in species_rod.arms],
                    "positions": species_rod.positions,
                    "positions_reflected": species_rod.positions * self._reflect,
                    "arm_local": arm_local,
                    "arm_local_reflected": (
                        arm_local * self._reflect if len(arm_local) else arm_local
                    ),
                }
            )
        # rods placed this build: one per helical run (etb: several),
        # a single rod otherwise
        self.n_rods = len(self.rod_specs) if self.helical else 1

        # which blueprint node slot each rod repeat sits on: a helical
        # run's nodes are screw images of one another in walk order, so
        # repeat n fills the nth; a straight run's are taken in axial
        # order and the sequence repeats once per stacked period.
        # Indexed like rod_specs, i.e. grouped by axis family.
        self.repeat_slot: list[list[int]] = []
        ordered = [a_run for family in self.families for a_run in family["runs"]]
        for a_run in ordered:
            nodes = (
                _node_slots(topology, a_run)
                if self.helical
                else list(_run_nodes(topology, a_run).slots)
            )
            run_repeats = self.run_repeats[run_index_of[id(a_run)]]
            self.repeat_slot.append(nodes * (run_repeats // len(nodes)))
        self.port_budget = self._port_budget(topology)
        # the port layout is fixed for the whole optimization; evaluate
        # fills this on its first call and reuses it every one after
        self._port_candidates_cache: tuple[np.ndarray, np.ndarray] | None = None
        # so is each rod's screw: precompute the per-repeat rotations
        for spec in self.rod_specs:
            spec["screw_mats"] = _screw_matrices(
                spec["screw_rad"],
                self.families[spec["family"]]["axis_hat"],
                spec["n_repeats"],
            )
        # where each placed rod's atoms start in the flat rod-atom array,
        # and per rod atom: its covalent radius and the blueprint node
        # slot its repeat fills. One species makes these exactly the
        # ri * n_repeats * n_atoms layout of a uniform build.
        layout = (
            [(spec["species"], spec["n_repeats"]) for spec in self.rod_specs]
            if self.helical
            else [(0, self.n_repeats)]
        )
        offset = 0
        atom_radius: list[float] = []
        atom_slot: list[int] = []
        self.rod_offsets: list[int] = []
        for ri, (rod_species, repeats) in enumerate(layout):
            template = self._templates[rod_species]
            self.rod_offsets.append(offset)
            for n in range(repeats):
                atom_radius.extend(template["radius"])
                atom_slot.extend([self.repeat_slot[ri][n]] * template["n_atoms"])
            offset += repeats * template["n_atoms"]
        self.rod_layout = layout
        self.n_rod_atoms = offset
        self._rod_atom_radius = atom_radius
        self._rod_atom_slot = atom_slot
        self._screw_mats = _screw_matrices(
            self.screw_rad, self.axis_hat, self.n_repeats
        )

    def _family_pin(
        self,
        topology: Topology,
        direction: tuple[int, int, int],
        runs: list[SlotRun | HelicalRun],
        run_index_of: dict[int, int],
    ) -> float:
        """The run period a direction family's rods pin, several species.

        Every run along one direction shares one cell length, so each
        rod on it must span the same period with its own repeats
        (``n_repeats x repeat_length``). Two species that disagree by
        more than :data:`MULTI_ROD_PIN_TOLERANCE` cannot both close their
        continuation across the cell boundary, and the build is refused
        rather than strained; within the tolerance the family pins the
        mean, so no rod's continuation is off by more than half of it.
        """
        # keyed by species index: species are told apart by identity, and
        # two distinct rods may well share a name
        lengths: dict[int, float] = {}
        for a_run in runs:
            k = run_index_of[id(a_run)]
            species_rod = self.rods[self.run_species[k]]
            lengths[self.run_species[k]] = self.run_repeats[k] * float(
                species_rod.repeat.repeat_length
            )
        values = list(lengths.values())
        if max(values) - min(values) > MULTI_ROD_PIN_TOLERANCE:
            spans = ", ".join(
                f"{self.rods[index].name} {value:.3f} A"
                for index, value in lengths.items()
            )
            raise AlignmentError(
                f"Rod species on direction {direction} of {topology.name!r} "
                f"pin its period to different lengths ({spans}); one cell "
                f"cannot hold both (tolerance {MULTI_ROD_PIN_TOLERANCE} A)."
            )
        return float(np.mean(values))

    def _port_budget(self, topology: Topology) -> dict[tuple[int, int], int]:
        """How many bonds the blueprint expects between each slot pair.

        Read off the blueprint's rod form - the runs' axial edge centers
        and any emptied lateral slot already contracted away - minus the
        edges that are the rods' *own* continuation (a node bonding
        along its own run is an internal rod bond, not a connection
        point). Multiplied by the number of copies a straight run's
        supercell lays down.
        """
        from autografs.net import topology_rod_quotient_edges

        run_of_node = {
            slot: index
            for index, slots in enumerate(self.repeat_slot)
            for slot in slots
        }
        budget: dict[tuple[int, int], int] = {}
        contracted = topology_rod_quotient_edges(
            topology, list(self.runs), self.empty_slots
        )
        for (slot_a, slot_b, _voltage), count in contracted.items():
            if (
                slot_a in run_of_node
                and slot_b in run_of_node
                and run_of_node[slot_a] == run_of_node[slot_b]
            ):
                continue  # the rod's own continuation
            key = (min(slot_a, slot_b), max(slot_a, slot_b))
            budget[key] = budget.get(key, 0) + count * self.linker_copies
        return budget

    # ------------------------------------------------------------------
    # parameterized geometry
    # ------------------------------------------------------------------

    def cell(self, scale: float | np.ndarray) -> np.ndarray:
        """The cell at this scale, with every rod-bearing direction pinned.

        A family's run period is fixed by its rods (``n_repeats`` x the
        chemical repeat). How that enters the cell depends on the run's
        direction:

        - along a **cell axis**, the period is that cell parameter times
          the number of cells the run closes on, so the pin substitutes
          straight into the row (divided by the multiple, #173).
          ``scale`` then stretches the other rows freely, and a fully
          woven packing pins all three and leaves nothing for it to do.
        - along a **diagonal** there is no row to substitute into: the
          pinned quantity ``|direction @ cell|`` is a combination of
          cell parameters. Instead the whole cell is stretched by
          ``pin_scale`` along the run's own direction and by ``scale``
          perpendicular to it. That map fixes the run's period exactly
          (the period vector is parallel to the run, so only
          ``pin_scale`` acts on it) while leaving the run direction
          itself untouched at every scale - so the transverse frame,
          the screw axis and the arm embedding are all scale-invariant
          as before. It lowers the cell's symmetry, which is right: a
          rod running down one body diagonal of bcu genuinely picks
          that diagonal out.
        """
        # a (3,) scale re-proportions the free rows independently: a
        # swapped or substituted unit is rarely wrong by the same factor
        # in both transverse directions, and one scalar can only trade
        # the two against each other. Rows a family pins are overwritten
        # below either way, so only the free ones see it.
        factors = np.broadcast_to(np.asarray(scale, dtype=float), (3,))
        cell = self.blueprint * factors[:, None]
        stretched: set[tuple[int, int, int]] = set()
        for family in self.families:
            axis_index = family["axis_index"]
            if axis_index is not None:
                cell[axis_index] = family["axis_hat"] * (
                    family["axis_length"] / family["multiple"]
                )
                continue
            # a diagonal family stretches along its own direction rather
            # than along a row, so it has no per-row factor to use: the
            # mean is the only isotropic reading of an anisotropic scale.
            # Several species' families on one diagonal stretch it once.
            if family["direction"] in stretched:
                continue
            stretched.add(family["direction"])
            mean_scale = float(factors.mean())
            axis_hat = family["axis_hat"]
            along = self.blueprint @ axis_hat  # each row's share of the pin
            cell = cell + np.outer(along, axis_hat) * (family["pin_scale"] - mean_scale)
        return np.asarray(cell, dtype=float)

    def _cell_one_period(self, scale: float | np.ndarray) -> np.ndarray:
        """The cell of ONE blueprint period, which holds
        ``nodes_per_period`` of the rod's chemical repeats.

        Only the straight path uses this. A straight run along a cell
        axis always closes on a single cell (``axis_multiple`` is one
        there), so one period is one cell along that axis; a diagonal
        run is only built when no supercell is needed, so one period is
        the whole cell.
        """
        if self.axis_index is None:
            return self.cell(scale)
        cell = self.blueprint * scale
        cell[self.axis_index] = self.axis_hat * (
            self.nodes_per_period * self.period / self.axis_multiple
        )
        return cell

    def _embed(self, local: np.ndarray, theta: float, family: dict) -> np.ndarray:
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        x = cos_t * local[..., 0] - sin_t * local[..., 1]
        y = sin_t * local[..., 0] + cos_t * local[..., 1]
        return (
            np.outer(x, family["e1"])
            + np.outer(y, family["e2"])
            + np.outer(local[..., 2], family["axis_hat"])
        )

    def _screw_about(
        self,
        points: np.ndarray,
        axis_point: np.ndarray,
        axis_hat: np.ndarray,
        mats: np.ndarray | None,
        n: int,
        period: float | None = None,
    ) -> np.ndarray:
        """The nth screw image about a given axis line: rotate the
        perpendicular part of (points - axis_point) by the nth
        precomputed screw rotation (``_screw_matrices``; None for a
        screwless rod), keep the axial part, then translate n*period
        along the axis (the build's rod period unless a species' own
        is given)."""
        if period is None:
            period = self.period
        rel = points - axis_point
        axial = (rel @ axis_hat)[:, None] * axis_hat
        perp = rel - axial
        if mats is not None:
            perp = perp @ mats[n].T
        return np.asarray(axis_point + axial + perp + n * period * axis_hat)

    def evaluate(
        self,
        scale: float | np.ndarray,
        theta: np.ndarray | float,
        z0: np.ndarray | float,
        phi: np.ndarray | None = None,
        shifts: np.ndarray | None = None,
    ) -> dict:
        """Place everything for one parameter set.

        ``theta`` and ``z0`` carry one value per axis family (a scalar
        is accepted for the single-axis case): the rotation about that
        family's axis and the axial phase of its rods.

        Returns a dict with rod positions, arm tips, linker
        placements, the connection-point pairing and the per-bond
        residuals |distance - covalent target|. ``phi`` (one angle per
        relievable lateral orbit) rotates each straight ditopic linker
        about its own arm axis to relieve ring-plane clashes without
        moving its anchors.
        """
        n_atoms = len(self.rod.positions)
        thetas = np.broadcast_to(np.atleast_1d(theta), (self.n_families,))
        z0s = np.broadcast_to(np.atleast_1d(z0), (self.n_families,))
        cell_p = self._cell_one_period(scale)
        cell_full = self.cell(scale)

        arms: list[tuple[int, np.ndarray]] = []
        if self.helical:
            # one rod per helical run: place its repeat 0 at that run's
            # first node (azimuth + height), reflected to the run's
            # handedness, then screw n_repeats copies about the run's own
            # axis line. Lateral linkers are placed once (not screwed).
            linker_cell = cell_full
            rod_positions = np.empty((self.n_rod_atoms, 3))
            for ri, spec in enumerate(self.rod_specs):
                species = self._templates[spec["species"]]
                n_atoms = species["n_atoms"]
                family = self.families[spec["family"]]
                axis_hat, e1, e2 = family["axis_hat"], family["e1"], family["e2"]
                theta_f = float(thetas[spec["family"]])
                if self.multi_species and spec["reflect"]:
                    # the reflected template is the mirror image about
                    # the plane through the axis and the node, so its
                    # rotation is mirrored too: azimuth offset d -> -d.
                    # Without it a shared theta only fits a rod whose
                    # frame puts its arms symmetric about azimuth 0 (the
                    # one-species path keeps +theta, bit-for-bit).
                    theta_f = -theta_f
                z0_f = float(z0s[spec["family"]])
                axis_point = spec["axis_point_frac"] @ cell_full
                node_cart = spec["node_frac"] @ cell_full
                rel = node_cart - axis_point
                phi0 = float(np.arctan2(rel @ e2, rel @ e1))
                z_node = float(node_cart @ axis_hat)
                template = (
                    species["positions_reflected"]
                    if spec["reflect"]
                    else species["positions"]
                )
                arm_local = (
                    species["arm_local_reflected"]
                    if spec["reflect"]
                    else species["arm_local"]
                )
                screw_mats = spec["screw_mats"]
                rod0 = self._embed(template, phi0 + theta_f, family) + (
                    axis_point + (z_node + z0_f) * axis_hat
                )
                arm_vec0 = (
                    self._embed(arm_local, phi0 + theta_f, family)
                    if len(arm_local)
                    else np.empty((0, 3))
                )
                base = self.rod_offsets[ri]
                for n in range(spec["n_repeats"]):
                    start = base + n * n_atoms
                    rod_positions[start : start + n_atoms] = self._screw_about(
                        rod0, axis_point, axis_hat, screw_mats, n, species["period"]
                    )
                    arm_vec_n = (
                        arm_vec0 @ screw_mats[n].T
                        if screw_mats is not None and len(arm_vec0)
                        else arm_vec0
                    )
                    for k, row in enumerate(species["arm_rows"]):
                        arms.append(
                            (start + row, rod_positions[start + row] + arm_vec_n[k])
                        )

            def screw(points: np.ndarray, n: int) -> np.ndarray:
                return points  # helical linkers are placed once, unscrewed
        else:
            line = self.node_center_frac @ cell_p
            line_perp = line - (line @ self.axis_hat) * self.axis_hat
            linker_cell = cell_p

            def screw(points: np.ndarray, n: int) -> np.ndarray:
                """The nth screw image about the rod axis line (pure
                translation for a straight rod, screw 0)."""
                return self._screw_about(
                    points, line_perp, self.axis_hat, self._screw_mats, n
                )

            rod0 = self._embed(
                self.rod.positions, float(thetas[0]), self.families[0]
            ) + (line_perp + float(z0s[0]) * self.axis_hat)
            arm_vec0 = (
                self._embed(self._arm_local, float(thetas[0]), self.families[0])
                if len(self._arm_local)
                else np.empty((0, 3))
            )
            rod_positions = np.empty((self.n_repeats * n_atoms, 3))
            for n in range(self.n_repeats):
                start = n * n_atoms
                rod_positions[start : start + n_atoms] = screw(rod0, n)
                arm_vec_n = (
                    arm_vec0 @ self._screw_mats[n].T
                    if self._screw_mats is not None and len(arm_vec0)
                    else arm_vec0
                )
                for k, row in enumerate(self._arm_rows):
                    arms.append(
                        (start + row, rod_positions[start + row] + arm_vec_n[k])
                    )

        placements: list[dict] = []
        for lateral in self.lateral:
            species = self.species[lateral.species]
            directions = _unit_rows(lateral.frac_arms @ linker_cell)
            ordered = species.arm_units[lateral.perm]
            rotation = kabsch(ordered, directions)
            rmsd = float(
                np.sqrt(((directions - ordered @ rotation.T) ** 2).sum(axis=1).mean())
            )
            centered = species.coords - species.dummy_center
            if phi is not None and species.relief_axis is not None:
                # pre-rotate about the arm axis: it fixes the arm
                # directions, so the alignment above is unchanged, but
                # the ring plane swings
                angle = float(phi[self.orbit_position[lateral.orbit]])
                centered = Rotation.from_rotvec(angle * species.relief_axis).apply(
                    centered
                )
            center_frac = lateral.center_frac
            if shifts is not None:
                # embedding relaxation: the slot centre moves within its
                # site symmetry, the SBU rides along rigidly
                center_frac = center_frac + shifts[lateral.slot_index]
            linker0 = centered @ rotation.T + center_frac @ linker_cell
            for n in range(self.linker_copies):
                placements.append(
                    {
                        # a copy is one blueprint period further along,
                        # i.e. nodes_per_period of the rod's own steps
                        "coords": screw(linker0, n * self.nodes_per_period),
                        "species": lateral.species,
                        "slot": lateral.slot_index,
                        "rmsd": rmsd,
                    }
                )

        cell = self.cell(scale)
        inv = np.linalg.inv(cell)

        # every connection point in the build is a *port*: a rod arm tip
        # or an SBU dummy. Ports pair with each other - rod to linker,
        # but also linker to linker, which every polytopic lateral net
        # needs (#168) - and the two anchors behind a paired couple bond.
        tips = [tip for _, tip in arms]
        anchors = [rod_positions[atom_index] for atom_index, _ in arms]
        radii = [self._rod_atom_radius[atom_index] for atom_index, _ in arms]
        # the blueprint slot behind each port: the node slot this rod
        # repeat fills, or the lateral slot this linker sits on
        slots = [self._rod_atom_slot[atom_index] for atom_index, _ in arms]
        owners: list[tuple[int, ...]] = [
            (_ROD_PORT, atom_index) for atom_index, _ in arms
        ]
        for p_index, placement in enumerate(placements):
            species = self.species[placement["species"]]
            coords = placement["coords"]
            for k, dummy_row in enumerate(species.dummy_rows):
                anchor_row = species.anchor_rows[k]
                tips.append(coords[dummy_row])
                anchors.append(coords[anchor_row])
                radii.append(float(species.anchor_radii[k]))
                slots.append(placement["slot"])
                owners.append((_LINKER_PORT, p_index, anchor_row))
        if not arms:
            raise AlignmentError("Rod build has no connectable arms.")

        port_slot = np.asarray(slots)
        if self._port_candidates_cache is None:
            self._port_candidates_cache = _port_candidates(port_slot, self.port_budget)
        pairs = _pair_ports(
            np.asarray(tips),
            port_slot,
            self.port_budget,
            cell,
            inv,
            candidates=self._port_candidates_cache,
        )
        left, right = pairs[:, 0], pairs[:, 1]
        anchor_array = np.asarray(anchors)
        distances = _min_image_norms(
            anchor_array[left] - anchor_array[right], cell, inv
        )
        radius_array = np.asarray(radii)
        residuals = np.abs(distances - (radius_array[left] + radius_array[right]))
        return {
            "cell": cell,
            "rod_positions": rod_positions,
            "arms": arms,
            "placements": placements,
            "bonds": [(owners[i], owners[j]) for i, j in pairs],
            "residuals": residuals,
        }

    def unpack(
        self, params: np.ndarray
    ) -> tuple[float | np.ndarray, np.ndarray, np.ndarray]:
        """(scale, theta per family, z0 per family) from a flat vector.

        Reads the head only; any trailing lateral-displacement block
        (embedding relaxation) is left to ``lateral_shifts``. With
        ``frozen_scale`` set the scale coordinate is inert: every
        evaluation sees the frozen value, so a re-optimization cannot
        leave the caller's basin whatever the objective prefers - the
        fallback arm of the scale band (see build_rod_framework).
        """
        n_scale = self.n_scale
        head = np.asarray(params[n_scale : n_scale + 2 * self.n_families], dtype=float)
        rest = head.reshape(self.n_families, 2)
        if self.frozen_scale is not None:
            scale: float | np.ndarray = float(self.frozen_scale)
        elif n_scale == 1:
            scale = float(params[0])
        else:
            scale = np.asarray(params[:n_scale], dtype=float)
        return scale, rest[:, 0], rest[:, 1]

    def family_species(self, family_index: int) -> int:
        """Rod species of a direction family's first placed rod (0 for a
        straight or one-species build)."""
        for spec in self.rod_specs:
            if spec["family"] == family_index:
                return int(spec["species"])
        return 0

    def phase_span(self, family_index: int) -> float:
        """Axial phase range the coarse grid sweeps for one family: one
        chemical repeat of the rod on it, beyond which it maps onto
        itself. Species sharing a family share its phase, so a mixed
        family sweeps the longest of their repeats."""
        species = {
            spec["species"] for spec in self.rod_specs if spec["family"] == family_index
        } or {0}
        return max(
            float(self._templates[k]["rod"].repeat.repeat_length) for k in species
        )

    @property
    def n_scale(self) -> int:
        """Scale parameters at the head of the vector: 1 or 3."""
        return 3 if self.anisotropic else 1

    def lateral_shifts(self, params: np.ndarray) -> np.ndarray | None:
        """Per-slot fractional displacements from the parameter tail."""
        if self.slot_disp is None:
            return None
        tail = np.asarray(params[self.n_scale + 2 * self.n_families :], dtype=float)
        return self.slot_disp.expand(tail)

    def objective(self, params: np.ndarray) -> float:
        scale, theta, z0 = self.unpack(params)
        if np.any(np.asarray(scale) <= 0.05):
            return 1e6
        placed = self.evaluate(scale, theta, z0, shifts=self.lateral_shifts(params))
        closure = float(np.sqrt((placed["residuals"] ** 2).mean()))
        if not self.clash_weight:
            return closure
        # one-sided, so this only ever acts on a placement that puts
        # non-bonded atoms inside covalent contact; a comfortable build
        # scores exactly as it did before the term existed
        return closure + self.clash_weight * self.clash_penalty(placed)

    def initial_guess(self) -> np.ndarray:
        """(scale, then theta/z0 per family) good enough for Nelder-Mead."""
        if self.initial_scale is not None:
            scale0 = float(self.initial_scale)
        elif self.helical:
            # scale: the rod sits on the run's cylinder, so match the
            # rod's own radius to the (unscaled) blueprint node radius
            spec = self.rod_specs[0]
            node0 = spec["node_frac"] @ self.blueprint
            rel = node0 - spec["axis_point_frac"] @ self.blueprint
            node_radius = float(
                np.linalg.norm(rel - (rel @ self.axis_hat) * self.axis_hat)
            )
            # (the first placed rod's own species; one species: self.rod)
            first = self._templates[spec["species"]]
            rows, positions = first["arm_rows"], first["positions"]
            rod_radius = (
                float(np.linalg.norm(positions[rows[0]][:2]))
                if rows
                else float(np.linalg.norm(positions[0][:2]))
            )
            scale0 = rod_radius / node_radius if node_radius > 1e-9 else 1.0
        elif self.axis_index is None:
            # a diagonal run already fixes the size through its own pin,
            # so the natural start is the blueprint's *own* proportions
            # at that size: scale == pin_scale makes the map isotropic.
            # The perpendicular estimate below cannot be used here - it
            # measures a home-cell separation, which for a diagonal is
            # not the bonded one and lands the optimizer in the wrong
            # basin entirely (fcu 2.1 against a true 5.9).
            scale0 = float(self.families[0]["pin_scale"])
        elif not self.lateral:
            scale0 = 1.0  # nothing but the rod: the closure gate decides
        else:
            # scale: lateral node-to-node distance should fit two rod arms
            # plus the linker span between its dummies
            center_cart = self.node_center_frac @ self.blueprint
            lateral_center = self.lateral[0].center_frac @ self.blueprint
            blueprint_half = np.linalg.norm(
                lateral_center
                - center_cart
                - ((lateral_center - center_cart) @ self.axis_hat) * self.axis_hat
            )
            arm_length = (
                float(np.linalg.norm(self._arm_local, axis=1).mean())
                if len(self._arm_local)
                else 1.0
            )
            first = self.species[self.lateral[0].species]
            span = (
                float(
                    np.linalg.norm(
                        first.coords[first.dummy_rows[0]]
                        - first.coords[first.dummy_rows[1]]
                    )
                )
                if first.n_arms == 2
                else 0.0
            )
            wanted = 2.0 * arm_length + span
            scale0 = (
                float(wanted / (2.0 * blueprint_half)) if blueprint_half > 1e-9 else 1.0
            )
        # z0: put the mean arm-carrying atom at the node height. For a
        # helical run z0 is an *offset* from each rod's own node axial
        # (added per spec in evaluate), so it starts near -z_arms; a
        # straight run places the rod absolutely, so z0 carries the whole
        # node height (in the supercelled single period).
        z_arms = (
            float(np.mean([self.rod.positions[row][2] for row in self._arm_rows]))
            if self._arm_rows
            else 0.0
        )
        # lateral displacements start at the idealized embedding; an
        # anisotropic build starts isotropic, so its first evaluation is
        # exactly the isotropic one and the extra rows only ever earn
        # their keep
        head = [scale0] * self.n_scale
        tail = [0.0] * self.n_slot_free
        if self.helical:
            if self.multi_species:
                # each family starts from its own (first) rod's arm height
                per_family = []
                for family_index in range(self.n_families):
                    species = self._templates[self.family_species(family_index)]
                    rows = species["arm_rows"]
                    z_family = (
                        float(np.mean([species["positions"][row][2] for row in rows]))
                        if rows
                        else 0.0
                    )
                    per_family.extend([0.0, -z_family])
            else:
                per_family = [0.0, -z_arms] * self.n_families
            return np.array([*head, *per_family, *tail])
        cell_p = self._cell_one_period(scale0)
        z_node = float((self.node_center_frac @ cell_p) @ self.axis_hat)
        return np.array([*head, 0.0, z_node - z_arms, *tail])

    def refresh_assignments(self, scale: float | np.ndarray) -> None:
        """Re-solve which SBU arm fills which slot dummy, at this cell.

        The reference assignment is made at the blueprint cell, but the
        rod pins one axis while the others scale, so the slot arm
        *directions* move with the optimized scale - and with them,
        for a polytopic SBU, the best assignment. Mirrors the finite
        pipeline's re-solve in ``BuildPlan.finalize``.
        """
        cell = self.cell(scale) if self.helical else self._cell_one_period(scale)
        for lateral in self.lateral:
            species = self.species[lateral.species]
            if species.n_arms < 3:
                continue  # a ditopic assignment is settled by the rotation
            _, perm, _ = match_directions(
                _unit_rows(lateral.frac_arms @ cell), species.arm_units
            )
            lateral.perm = perm

    def min_inter_unit_contact(self, placed: dict) -> float:
        """Closest approach between atoms of different building units.

        Rod atoms and each linker's real atoms are separate units; a
        bond within a unit is rigid under the linker rotation, so only
        inter-unit distances change and only they can clash. Matched
        rod-linker anchor bonds are ~one covalent length and never the
        binding constraint, so they need no special exemption.

        A build with a *single* unit has no inter-unit pair at all -
        one rod on a net whose every lateral slot is emptied (#168/
        #179) - and reports ``inf``, the same "nothing within reach"
        convention ``Framework.min_contact`` uses.
        """
        closest = math.inf
        for dist, cross, _floor in self._cross_unit_chunks(placed):
            closest = min(closest, float(dist[cross].min()))
        return closest

    def _cross_unit_chunks(self, placed: dict):
        """Chunked min-image scan of the cross-unit pair distances.

        Yields ``(distances, cross-unit mask, covalent floor)`` blocks
        over row chunks of the pairwise matrix; blocks with no
        cross-unit pair are skipped, and a single-unit build yields
        nothing. Chunked because the full n x n x 3 difference array is
        gigabytes on a large framework - the finite pipeline's relief
        pass hit exactly that (``alignment.RELIEF_CHUNK_ELEMENTS``).
        """
        points, unit, radii = self._inter_unit_atoms(placed)
        if len(np.unique(unit)) < 2 or len(points) < 2:
            return
        cell = placed["cell"]
        inverse = np.linalg.inv(cell)
        fractional = points @ inverse
        rows = max(1, RELIEF_CHUNK_ELEMENTS // len(points))
        for start in range(0, len(points), rows):
            stop = min(start + rows, len(points))
            cross = unit[start:stop, None] != unit[None, :]
            if not cross.any():
                continue
            delta = fractional[start:stop, None, :] - fractional[None, :, :]
            delta -= np.round(delta)
            dist = np.linalg.norm(delta @ cell, axis=2)
            yield dist, cross, radii[start:stop, None] + radii[None, :]

    def _inter_unit_atoms(
        self, placed: dict
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(positions, unit label, covalent radius) of every placed atom.

        Each rod is its own unit - a bond inside one is rigid, and in a
        multi-rod net different rods can still clash - and each linker
        placement is another.
        """
        coords = [placed["rod_positions"]]
        labels = [
            np.concatenate(
                [
                    np.full(repeats * self._templates[species]["n_atoms"], -(ri + 1))
                    for ri, (species, repeats) in enumerate(self.rod_layout)
                ]
            )
        ]
        radii = [np.asarray(self._rod_atom_radius, dtype=float)]
        for p_index, placement in enumerate(placed["placements"]):
            species = self.species[placement["species"]]
            reals = placement["coords"][species.real_rows]
            coords.append(reals)
            labels.append(np.full(len(reals), p_index))
            radii.append(species.real_radii)
        return np.vstack(coords), np.concatenate(labels), np.concatenate(radii)

    def clash_penalty(self, placed: dict) -> float:
        """How far the placement drives non-bonded atoms inside contact.

        Closure alone does not forbid two units occupying the same
        space: the objective only ever asked for bonds of the right
        length, so an optimizer free to re-proportion the cell will
        happily buy a closed bond with an overlap. That is what leaves
        most recombined frameworks unusable, and no amount of force
        field fixes a structure it cannot even parse.

        The bound is physical rather than tuned: two atoms that are not
        bonded to each other have no business being as close as they
        would be *if* they were, so the floor for a pair is the sum of
        their Cordero covalent radii. Only violations count - the term
        is one-sided, so a comfortably packed build is unaffected and
        this cannot pull a structure towards some denser optimum.
        """
        total = 0.0
        for dist, cross, floor in self._cross_unit_chunks(placed):
            violation = np.where(cross, floor - dist, 0.0)
            np.maximum(violation, 0.0, out=violation)
            total += float((violation**2).sum())
        # halved: the full matrix counts each pair twice
        return total / 2.0


def _typed_repeat_molgraph(build: _RodBuild, result: dict, ri: int = 0):
    """UFF-typed molgraph of one placed rod repeat.

    The repeat is typed like any fragment: its molecule plus X dummies
    at the arm tips and at the axial continuation midpoints, through
    ``fragment_to_molgraph`` (X -> H for typing, dummies stripped).
    ``ri`` picks the placed rod whose first repeat is typed (the first
    rod of each species in a multi-species build).
    """
    from autografs.utils import fragment_to_molgraph

    species_index, n_repeats = build.rod_layout[ri]
    rod = build.rods[species_index]
    offset = build.rod_offsets[ri]
    n_atoms = len(rod.positions)
    full = result["rod_positions"]
    positions = full[offset : offset + n_atoms]
    species = list(rod.repeat.symbols)
    coords = [positions[i] for i in range(n_atoms)]
    for atom_index, tip in result["arms"]:
        if offset <= atom_index < offset + n_atoms:
            species.append("X")
            coords.append(tip)
    for a, b, m in rod.bonds:
        if m != 0:
            partner = offset + (0 + m) % n_repeats * n_atoms + b
            species.append("X")
            coords.append(0.5 * (full[offset + a] + full[partner]))
    molecule = Molecule(species, coords, site_properties={"tags": [0] * len(species)})
    return fragment_to_molgraph(Fragment(atoms=molecule, name=rod.name))


def _select_runs(
    topology: Topology, rod: RodFragment, rod_is_helical: bool
) -> list[SlotRun | HelicalRun]:
    """The run(s) a rod occupies.

    A straight rod takes one straight axial run. A helical rod takes
    *every* helical run whose screw matches the rod's - one distinct run
    per interleaved helix (etb has six, three of each hand). Runs are
    matched on node count (``screw_order``) and screw *magnitude*; the
    sign is handled per rod (an opposite-hand run hosts the reflected
    rod), so a centrosymmetric net with both hands is filled from one
    harvested rod. Runs are deduplicated by their node set, since
    ``helical_runs`` reports a helix once per starting node.

    Runs along **several** cell axes are taken together - a woven rod
    packing (bmn: six 4_1 helices, two along each cubic axis, covering
    every node slot). Each axis pins its own cell parameter to the rod's
    length, so only axes whose runs share the rod's period can be woven
    together; where they differ, the busiest period wins and the other
    runs' slots stay lateral, needing linkers like any other slot rather
    than being built along an axis pinned to the wrong length.
    """
    if rod_is_helical:

        def _nodeset(a_run: HelicalRun) -> frozenset[int]:
            # NOT _node_slots: the dedup compares detected runs by the
            # degree convention alone, whatever a run's own `nodes` says
            return frozenset(s for s in a_run.slots if _slot_degree(topology, s) > 2)

        seen: set[frozenset[int]] = set()
        by_period: dict[float, list[SlotRun | HelicalRun]] = {}
        for a_run in helical_runs(topology):
            if a_run.screw_order != rod.repeat.screw_order:
                continue
            if abs(abs(a_run.screw_angle) - abs(rod.repeat.screw_angle)) > 5.0:
                continue
            ns = _nodeset(a_run)
            if ns in seen:
                continue
            seen.add(ns)
            key = next(
                (p for p in by_period if abs(p - a_run.period) < 1e-6), a_run.period
            )
            by_period.setdefault(key, []).append(a_run)
        if by_period:
            # busiest period first, its value as a deterministic tie-break
            period, matches = min(
                by_period.items(), key=lambda item: (-len(item[1]), item[0])
            )
            if len(by_period) > 1:
                logger.info(
                    f"\t[!] {topology.name!r} carries matching helical runs of "
                    f"{len(by_period)} different periods; building the "
                    f"{period:.3f} ones (one rod pins every axis it runs "
                    "along to the same length). The others' slots need "
                    "linkers like any other slot."
                )
            return matches
        # no matching helical run: a 2_1 (180 deg) screw still builds on
        # a straight run - a ditopic linker's arm sign-flip is a no-op,
        # so pcu hosts it - while a higher screw would fail the closure
        # gate there, which is the correct rejection
    runs = axial_runs(topology)
    if not runs:
        raise AlignmentError(
            f"Topology {topology.name!r} has no straight axial slot run "
            "(nor a matching helical one); rod building needs one."
        )
    # a straight run chaining several nodes per period only hosts a rod
    # whose own screw matches the turn between them (#168), so prefer a
    # run this rod actually fits; falling back to the first keeps the
    # rejection message about the run the caller most likely meant
    for straight in runs:
        nodes = _run_nodes(topology, straight)
        if len(nodes.slots) == 1 or (
            nodes.even and _screw_fits(nodes, rod.repeat.screw_angle)
        ):
            return [straight]
    return [runs[0]]


#: Default for ``rod_fits_topology(..., diagonal_helices=None)``. False
#: keeps the identifier's rod filter exactly as before (#214); a driver
#: measuring the diagonal extension (``rodtrip.py --diagonal-helices``)
#: sets it in its worker processes, since ``deconstruct`` calls the
#: predicate without the keyword.
DIAGONAL_HELICAL_COMPATIBILITY = False


def rod_fits_topology(
    topology: Topology,
    screw_order: int,
    screw_angle: float,
    diagonal_helices: bool | None = None,
) -> bool:
    """Can a rod with this screw occupy any slot run of this blueprint?

    The compatibility test ``_select_runs`` applies, exposed so that
    *identification* can apply it too. A rod framework's quotient graph
    carries no blueprint edge centers, so it matches on the contracted
    points-of-extension tier - which compares connectivity alone and
    discards the screw. Without this check the identifier proposes nets
    whose channels the rod cannot occupy: measured over CoRE MOF, 17 of
    21 structures assigned ``etb`` (3_1 helical channels) have no
    three-fold axis in their space group at all, one of them P1 (#214).

    Returns True when at least one run could host the rod. It is a
    necessary condition, not a sufficient one - closure and contact
    still gate the build.

    ``diagonal_helices`` (None reads :data:`DIAGONAL_HELICAL_COMPATIBILITY`)
    also accepts helical runs along a lattice diagonal
    (``helical_runs(..., diagonals=True)``), matched on
    ``primitive_screw_order`` because a centred cell's diagonal period
    can hold several turns (dia's [110] zig-zag: four nodes at 180
    degrees, a 2_1 screw). This is compatibility only: ``build_rod``'s
    own run selection never picks a diagonal helical run, though it builds
    one passed as ``run=``.
    """
    if diagonal_helices is None:
        diagonal_helices = DIAGONAL_HELICAL_COMPATIBILITY
    if screw_order > 1:
        for candidate in helical_runs(topology, diagonals=diagonal_helices):
            if _run_axis(candidate)[0] is None:
                if candidate.primitive_screw_order != screw_order:
                    continue
            elif candidate.screw_order != screw_order:
                continue
            if abs(abs(candidate.screw_angle) - abs(screw_angle)) <= 5.0:
                return True
        # a 2_1 screw still builds on any straight run: a ditopic
        # linker's arm sign-flip is a no-op there. A higher order builds
        # on a straight run only when the run chains several nodes whose
        # own turn matches the screw (#168 - cds: two 4-c nodes 90 deg
        # apart hosting a 4_1 rod). _select_runs accepts that build and
        # it validates, so this filter must accept it too; refusing all
        # straight runs at order > 2 disagreed with the builder.
        if screw_order != 2:
            for straight in axial_runs(topology):
                nodes = _run_nodes(topology, straight)
                if (
                    len(nodes.slots) > 1
                    and nodes.even
                    and _screw_fits(nodes, screw_angle)
                ):
                    return True
            # a single-node straight run cannot turn with the screw:
            # _select_runs would fall back to one and the closure gate
            # would reject the build, so refusing here matches the
            # builder's outcome
            return False
    runs = axial_runs(topology)
    if not runs:
        return False
    for straight in runs:
        nodes = _run_nodes(topology, straight)
        if len(nodes.slots) == 1 or (nodes.even and _screw_fits(nodes, screw_angle)):
            return True
    # a multi-node run whose turn this rod does not match; _select_runs
    # would fall back to it and the closure gate would reject the build
    return False


def _slot_adjacency(topology: Topology) -> dict[int, list[int]]:
    """Neighbour slot per half-edge, so len(adjacency[s]) is s's degree.

    Self-loops contribute both their ends, and parallel edges through
    different periodic images stay distinct: what is counted here is
    connections, not distinct neighbours.
    """
    from autografs.net import topology_quotient_edges

    adjacency: dict[int, list[int]] = {s: [] for s in range(len(topology.slots))}
    for (a, b, _voltage), count in topology_quotient_edges(topology).items():
        for _ in range(count):
            adjacency[a].append(b)
            adjacency[b].append(a)
    return adjacency


def _validate_linkers(
    topology: Topology,
    linkers: Fragment | dict[Fragment | int, Fragment | None],
    lateral_slots: list[int],
) -> Fragment | dict[int, Fragment | None]:
    """Normalize the lateral SBU mapping to one fragment per slot.

    Accepts a single Fragment (every lateral slot takes it - the common
    ditopic case) or a mapping keyed by slot type (a ``topology.mappings``
    key, covering a whole orbit) or by plain slot index, as
    ``Autografs.build`` does. Only the *lateral* slots need covering:
    the run slots are the rod's.

    A slot may be mapped to ``None``, which leaves it **empty**: nothing
    is placed and its two neighbours bond to each other directly. Real
    rod MOFs need this - MOF-74's metal-oxo rod bonds straight onto the
    4-connected DOBDC, while the blueprint (etb-e) decorates every edge
    with a 2-connected slot the structure has no unit for (#168). Only a
    2-connected slot can be emptied: contracting anything else is not a
    pass-through.
    """
    if not isinstance(linkers, dict):
        return linkers
    lateral = set(lateral_slots)
    per_slot: dict[int, Fragment | None] = {}
    for key, value in linkers.items():  # slot types first, indices override
        if isinstance(key, int):
            continue
        if key not in topology.mappings:
            valid = ", ".join(repr(s) for s in topology.mappings)
            raise AlignmentError(
                f"{key!r} is not a slot type of topology {topology.name!r}; "
                f"its slot types are: {valid}."
            )
        for slot in topology.mappings[key]:
            if slot in lateral:
                per_slot[slot] = value
    for key, value in linkers.items():
        if isinstance(key, int):
            if key not in lateral:
                raise AlignmentError(
                    f"Slot {key} of {topology.name!r} is not a lateral slot: "
                    "it belongs to the rod's run (or does not exist)."
                )
            per_slot[key] = value
    missing = lateral - per_slot.keys()
    if missing:
        raise AlignmentError(
            f"No linker given for lateral slot(s) {sorted(missing)} of "
            f"{topology.name!r}; every non-run slot needs an SBU (or None "
            "to leave it empty)."
        )
    for slot, value in per_slot.items():
        if value is None:
            degree = len(topology.slots[slot].atoms.indices_from_symbol("X"))
            if degree != 2:
                raise AlignmentError(
                    f"Slot {slot} of {topology.name!r} is {degree}-connected; "
                    "only a 2-connected slot can be left empty, since "
                    "emptying it bonds its two neighbours directly."
                )
    return per_slot


#: What ``build_rod_framework`` accepts as ``rod``: one rod, a list of rod
#: species (runs assigned by screw), or an explicit mapping from a run -
#: or a tuple of runs, a *run group* - to the rod filling it. (Typing
#: only: autografs.rods is imported lazily here.)
if TYPE_CHECKING:
    RodSpec = (
        RodFragment
        | list[RodFragment]
        | tuple[RodFragment, ...]
        | dict[
            SlotRun | HelicalRun | tuple[SlotRun | HelicalRun, ...],
            RodFragment,
        ]
    )


def _rod_fits_run(a_run: SlotRun | HelicalRun, rod: RodFragment) -> bool:
    """Does this rod's screw match this helical run's (``_select_runs``'
    criterion: node count and screw magnitude, the hand being handled by
    reflection)? A diagonal run is matched on its primitive order, as
    ``rod_fits_topology`` does. Straight runs are not judged here."""
    if not isinstance(a_run, HelicalRun):
        return True
    order = (
        a_run.primitive_screw_order
        if _run_axis(a_run)[0] is None
        else a_run.screw_order
    )
    return (
        order == rod.repeat.screw_order
        and abs(abs(a_run.screw_angle) - abs(rod.repeat.screw_angle)) <= 5.0
    )


def _resolve_rod_species(
    topology: Topology, spec: RodSpec
) -> tuple[list[RodFragment], list[SlotRun | HelicalRun], list[int]]:
    """(rod species, runs, species index per run) for a multi-species call.

    A **list** of rods assigns each species every helical run its screw
    fits (``_select_runs``, per species). Two species fitting the same
    run is ambiguous - no geometric criterion tells which one a channel
    should hold - and is refused with a pointer to the explicit form,
    as is a species fitting no helical run at all.

    A **mapping** names the runs outright: ``{run: rod}`` or, for a run
    group, ``{(run_a, run_b, ...): rod}``. Every helical run's screw
    must fit its rod. Species are told apart by identity, so passing the
    same RodFragment object twice is one species on several runs.

    Runs are checked disjoint: no blueprint slot may belong to two runs.
    """
    from autografs.rods import STRAIGHT_SCREW_TOL, RodFragment

    rods: list[RodFragment] = []
    index_of: dict[int, int] = {}

    def species_of(candidate: object) -> int:
        if not isinstance(candidate, RodFragment):
            raise TypeError(
                f"Rod species must be RodFragment objects, got {type(candidate)!r}."
            )
        if id(candidate) not in index_of:
            index_of[id(candidate)] = len(rods)
            rods.append(candidate)
        return index_of[id(candidate)]

    runs: list[SlotRun | HelicalRun] = []
    run_species: list[int] = []
    if isinstance(spec, dict):
        for key, species_rod in spec.items():
            group = list(key) if isinstance(key, (tuple, frozenset)) else [key]
            k = species_of(species_rod)
            for a_run in group:
                if not isinstance(a_run, (SlotRun, HelicalRun)):
                    raise TypeError(
                        "Rod mapping keys must be runs (SlotRun / HelicalRun) "
                        f"or tuples of runs, got {type(a_run)!r}."
                    )
                if isinstance(a_run, HelicalRun) and not _rod_fits_run(
                    a_run, species_rod
                ):
                    raise AlignmentError(
                        f"Rod {species_rod.name!r} "
                        f"({species_rod.repeat.screw_order}-fold, "
                        f"{species_rod.repeat.screw_angle:.1f} deg) does not fit "
                        f"the {a_run.screw_order}-fold "
                        f"{a_run.screw_angle:.1f} deg run it is mapped to on "
                        f"{topology.name!r}."
                    )
                runs.append(a_run)
                run_species.append(k)
    else:
        claimed: dict[frozenset[int], str] = {}
        assert not isinstance(spec, RodFragment)
        for species_rod in spec:
            k = species_of(species_rod)
            helical = (
                species_rod.repeat.screw_order > 1
                and abs(species_rod.repeat.screw_angle) > STRAIGHT_SCREW_TOL
            )
            selected = _select_runs(topology, species_rod, helical) if helical else []
            if not selected or not all(isinstance(r, HelicalRun) for r in selected):
                raise AlignmentError(
                    f"Rod {species_rod.name!r} fits no helical run of "
                    f"{topology.name!r}; assigning several rod species by screw "
                    "needs every one of them helical. Pass a {run: rod} "
                    "mapping to place them explicitly."
                )
            for a_run in selected:
                nodes = frozenset(a_run.slots)
                if nodes in claimed:
                    raise AlignmentError(
                        f"Rods {claimed[nodes]!r} and {species_rod.name!r} both "
                        f"fit the same helical runs of {topology.name!r}; which "
                        "species fills which channel is ambiguous. Pass an "
                        "explicit {run: rod} mapping."
                    )
                claimed[nodes] = species_rod.name
                runs.append(a_run)
                run_species.append(k)
    if not runs:
        raise ValueError("No rod species given.")
    owner: dict[int, int] = {}
    for k_run, a_run in enumerate(runs):
        for slot in a_run.slots:
            if owner.setdefault(slot, k_run) != k_run:
                raise AlignmentError(
                    f"Slot {slot} of {topology.name!r} lies on two of the "
                    "given rod runs; each slot can hold one rod."
                )
    return rods, runs, run_species


def build_rod_framework(
    topology: Topology,
    rod: RodSpec,
    linkers: Fragment | dict[Fragment | int, Fragment | None],
    run: SlotRun | HelicalRun | None = None,
    max_rmsd: float = DEFAULT_MAX_RMSD,
    min_distance: float | None = 1.0,
    bond_tolerance: float = DEFAULT_BOND_TOLERANCE,
    verify_net: bool = False,
    verbose: bool = False,
    relax_embedding: bool = False,
    initial_scale: float | None = None,
    scale_band: float | None = None,
) -> Framework:
    """Build a rod framework - straight or helical - from a rod and linkers.

    Parameters
    ----------
    topology : Topology
        The blueprint. Must have a matching slot run: a straight axial
        run (``autografs.net.axial_runs``) for a screwless rod, or a
        helical run (``autografs.net.helical_runs``) whose screw agrees
        with the rod's for a helical one.
    rod : RodFragment
        A harvested rod (``HarvestResult.rods`` / ``load_rods``),
        straight or helical (``screw_order``/``screw_angle``), carrying
        its internal bond graph. Several rod **species** may be given
        instead: a list (each species takes every helical run its screw
        fits; two species fitting the same run is refused as ambiguous)
        or an explicit mapping ``{run: rod}`` / ``{(run, ...): rod}``.
        Multi-species builds place one rod per run on helical runs only,
        each species with its own rotation and axial phase; species on
        one run direction must pin it to the same length (within
        :data:`MULTI_ROD_PIN_TOLERANCE`) or the build is refused. A
        single rod - or a one-element list - is the plain build.
    linkers : Fragment or dict
        The finite SBUs filling the non-run (lateral) slots: one
        Fragment for all of them, or a mapping keyed by slot type
        (a ``topology.mappings`` key) or slot index, as
        ``Autografs.build`` takes. Any connectivity is allowed; a
        polytopic SBU bonds to its lateral neighbours as well as to
        the rod (#168). A 2-connected slot may be mapped to ``None``
        to leave it **empty**, bonding its two neighbours directly -
        how a real rod MOF binds its metal-oxo rod straight onto a
        polytopic linker where the blueprint decorates that edge.
    run : SlotRun or None, optional
        Which run the rod occupies; the first detected run when None
        (symmetry-equivalent runs give equivalent frameworks).
    max_rmsd : float, optional
        Directional gate on each linker's arm alignment.
    min_distance : float or None, optional
        Post-build closest-contact gate (continuation and inter-unit
        bonds are graph edges, hence exempt).
    bond_tolerance : float, optional
        Closure gate: largest allowed deviation of an optimized
        inter-unit bond from its covalent-length target, in Angstrom.
    verify_net : bool, optional
        When set, verify the built framework against ``topology``'s
        points-of-extension form (``Framework.verify_net``) and raise
        ``NetMismatchError`` if it does not realize the blueprint net.
    verbose : bool, optional
        Log the optimized cell and residuals.
    initial_scale : float or None, optional
        Start the transverse-scale optimization here instead of at the
        library-net heuristic. A self-derived blueprint (rod
        self-template) is at the crystal's own size, so its correct
        start is exactly 1.
    scale_band : float or None, optional
        Trust band around ``initial_scale``, as a relative half-width
        (0.25 = +/-25%). The greedy port-image pairing makes the
        objective multi-modal over the transverse scale, and a spurious
        pairing at a compressed cell can outscore the true branch - so
        when the free solve's scale leaves the band, the build re-solves
        with the scale frozen at ``initial_scale`` (theta/z0 only) and
        keeps that solution unconditionally. Requires ``initial_scale``.

    Returns
    -------
    Framework
        The built framework: ``n_repeats`` chemical repeats of the rod
        along the pinned axis (screw-generated for a helical rod) plus
        the linkers on the lateral slots.

    Raises
    ------
    AlignmentError
        For out-of-scope inputs (missing bonds, no matching run, an
        uncovered or mis-sized lateral slot) and failed gates.
    OverlapError
        When the built structure violates ``min_distance``.
    """
    from autografs.utils import find_element_cutoffs, load_uff_lib

    # several rod species: a list (runs assigned by screw) or an explicit
    # run -> rod mapping. Anything that resolves to one rod on one run
    # falls through to the single-species path unchanged.
    rods: list[RodFragment] | None = None
    run_species: list[int] | None = None
    multi_runs: list[SlotRun | HelicalRun] = []
    if isinstance(rod, (list, tuple)) and len(rod) == 1:
        rod = rod[0]  # one species in a list is the plain call
    if isinstance(rod, (list, tuple, dict)):
        if run is not None:
            raise ValueError(
                "run= selects the run of a single rod; with several rod "
                "species pass a {run: rod} mapping instead."
            )
        rods, multi_runs, run_species = _resolve_rod_species(topology, rod)
        if len(rods) == 1 and len(multi_runs) <= 1:
            rod = rods[0]
            run = multi_runs[0] if multi_runs else None
            rods, run_species = None, None
        else:
            rod = rods[0]
    assert not isinstance(rod, (list, tuple, dict))
    for species_rod in rods if rods is not None else [rod]:
        if not species_rod.bonds:
            raise AlignmentError(
                f"Rod {species_rod.name!r} carries no internal bond graph; "
                "re-harvest with a current AuToGraFS (RodFragment.bonds is "
                "required)."
            )
        if not species_rod.arms:
            raise AlignmentError(f"Rod {species_rod.name!r} has no connection arms.")
    if scale_band is not None and initial_scale is None:
        raise ValueError("scale_band needs initial_scale as its reference")

    from autografs.rods import STRAIGHT_SCREW_TOL

    rod_is_helical = (
        rod.repeat.screw_order > 1 and abs(rod.repeat.screw_angle) > STRAIGHT_SCREW_TOL
    )
    if rods is None or run_species is None:
        runs = [run] if run is not None else _select_runs(topology, rod, rod_is_helical)
        run_rods = [rod] * len(runs)
    else:
        runs = multi_runs
        run_rods = [rods[k] for k in run_species]
    run_slots = {s for a_run in runs for s in a_run.slots}
    adjacency = _slot_adjacency(topology)
    for a_run, rod_on_run in zip(runs, run_rods, strict=True):
        # a run follows a cell axis (several *different* ones across
        # runs is fine - that is a woven packing), possibly closing only
        # after a multiple of cells along it, or a lattice diagonal
        # (#173). Which it is decides how the period enters the cell;
        # see _RodBuild.cell.
        axis_index, multiple = _run_axis(a_run)
        # A helical run along a lattice diagonal is never *selected* here
        # (_select_runs walks cell axes only), but one passed as ``run=`` is
        # built: the rod self-template injects exactly such runs when a
        # rod's axis is a diagonal of its P1 cell, and net verification
        # checks the result.
        if not isinstance(a_run, HelicalRun):
            if any(other.direction != a_run.direction for other in runs):
                raise AlignmentError(
                    "Woven (multi-axis) rod packings are supported for "
                    "helical runs only; a straight run is supercelled along "
                    "its own axis."
                )
            if axis_index is not None and multiple != 1:
                # the straight path supercells whole blueprint periods,
                # and a period spanning several cells would need the
                # lateral slots replicated per cell instead. No library
                # net has such a run (every axis-multiple one is
                # helical), so this stays out rather than untested.
                raise AlignmentError(
                    f"Straight run of {topology.name!r} closes on "
                    f"{multiple} cells (direction {a_run.direction}); only "
                    "helical runs are supported across several cells."
                )
        node_slots = _node_slots(topology, a_run)
        if axis_index is None:
            # a diagonal run: the build must fit in one blueprint cell.
            # Stacking periods along a diagonal is a genuine supercell
            # *transformation* (a sublattice basis), not the axis path's
            # row scale, so a run that needs one stays out. 91% of the
            # library's diagonal runs chain enough nodes per period not
            # to need it.
            copies, _repeats = _repeat_counts(
                max(len(node_slots), 1),
                rod_on_run.repeat.screw_order,
                _min_safe_repeats(rod_on_run),
            )
            if copies != 1:
                raise AlignmentError(
                    f"The diagonal run {a_run.direction} of {topology.name!r} "
                    f"carries {len(node_slots)} point-of-extension node(s) per "
                    f"period, so rod {rod_on_run.name!r} would need {copies} periods "
                    "stacked along the diagonal - a supercell transformation "
                    "rod building does not do. A run chaining more nodes per "
                    "period (or a rod whose bonds stay distinct over fewer "
                    "repeats) needs none."
                )
        if isinstance(a_run, HelicalRun):
            # a helical run's nodes are the screw's own orbit, filled
            # 1:1 by the rod's repeats
            if len(node_slots) != a_run.screw_order:
                raise AlignmentError(
                    f"Rod building expects {a_run.screw_order} PoE-bearing "
                    f"node slot(s) on this helical run but found "
                    f"{len(node_slots)}."
                )
        elif len(node_slots) > 1:
            # a straight run chaining several nodes per period holds
            # that many of the rod's repeats (#168). The rod's repeats
            # are evenly spaced and each is a screw image of the last,
            # so the run's nodes have to be arranged the same way.
            nodes = _run_nodes(topology, a_run)
            if not nodes.even:
                raise AlignmentError(
                    f"The {len(node_slots)} node slots of this run of "
                    f"{topology.name!r} are not evenly spaced along its "
                    "axis; a rod's chemical repeats are, so none can fill "
                    "them."
                )
            if not nodes.rotations:
                raise AlignmentError(
                    f"The {len(node_slots)} node slots of this run of "
                    f"{topology.name!r} are not related by a constant "
                    "rotation about its axis; no single rod can fill them."
                )
            if not _screw_fits(nodes, rod_on_run.repeat.screw_angle):
                turns = ", ".join(f"{r:.1f}" for r in nodes.rotations)
                raise AlignmentError(
                    f"Rod {rod_on_run.name!r} turns {rod_on_run.repeat.screw_angle:.1f} deg "
                    f"per repeat but this run of {topology.name!r} turns "
                    f"{turns} deg between consecutive node slots."
                )
        for node in node_slots:
            # lateral connections of a node = its degree minus the
            # connections the run itself consumes (its continuation).
            # Counted from run membership, not assumed to be two: a
            # blueprint node can sit on a run with any local geometry.
            degree = len(topology.slots[node].atoms.indices_from_symbol("X"))
            consumed = sum(1 for nb in adjacency[node] if nb in run_slots)
            if len(rod_on_run.arms) != degree - consumed:
                raise AlignmentError(
                    f"Rod {rod_on_run.name!r} carries {len(rod_on_run.arms)} arms per "
                    f"repeat but node slot {node} of this run expects "
                    f"{degree - consumed} lateral connections."
                )
    # lateral (linker) slots are whatever no rod run claims
    lateral_slots = [s for s in range(len(topology.slots)) if s not in run_slots]
    per_slot = _validate_linkers(topology, linkers, lateral_slots)

    if run_species is not None:
        # several species place one rod per run, all on one blueprint
        # period: only the helical path does that (a straight run is
        # supercelled along its own axis, one rod for the whole build)
        if not all(isinstance(a_run, HelicalRun) for a_run in runs):
            raise AlignmentError(
                "Several rod species (or one rod on several explicitly "
                "mapped runs) are supported on helical runs only; a straight "
                "run is supercelled along its own axis around a single rod."
            )
    build = _RodBuild(
        topology,
        rod,
        per_slot,
        runs if len(runs) > 1 else runs[0],
        relax_embedding=relax_embedding,
        rods=rods,
        run_species=run_species,
    )
    # a caller who knows the blueprint's true size (a self-derived
    # blueprint is at the crystal's own scale by construction) starts
    # the transverse-scale optimization there instead of at the
    # library-net heuristic
    build.initial_scale = initial_scale

    # optimize: coarse (rotation, axial phase) grid per axis family - a
    # full product grid over families would be 16^families - then refine
    # everything with Nelder-Mead. The two are swept TOGETHER because
    # which arm meets which linker depends on both; the phase spans one
    # chemical repeat, beyond which the placed rod maps onto itself, and
    # the offsets are relative to initial_guess so its heuristic
    # placement stays among the candidates. Sweeping the phase only pays
    # once the node slots are ON the run axis: while a self-blueprint put
    # them transverse to it the crystal's placement was unreachable at
    # every start, and this grid moved a 6 A error by 0.1 A.
    def solve() -> Any:
        start = build.initial_guess()
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        head = build.n_scale
        for family in range(build.n_families):
            phases = np.linspace(0.0, build.phase_span(family), 8, endpoint=False)
            base_z = float(start[head + 1 + 2 * family])

            def value_at(
                candidate: tuple[float, float],
                family: int = family,
                z: float = base_z,
                head: int = head,
            ) -> float:
                trial = start.copy()
                trial[head + 2 * family] = candidate[0]
                trial[head + 1 + 2 * family] = z + candidate[1]
                return build.objective(trial)

            angle, phase = min(((a, p) for a in angles for p in phases), key=value_at)
            start[head + 2 * family] = angle
            start[head + 1 + 2 * family] = base_z + phase
        return minimize(
            build.objective,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000},
        )

    result = solve()
    scale, theta, z0 = build.unpack(result.x)
    if (
        scale_band is not None
        and initial_scale is not None
        and abs(float(np.mean(scale)) / initial_scale - 1.0) > scale_band
    ):
        # The free solve left the caller's trust band. The greedy
        # port-image pairing makes the objective multi-modal over the
        # transverse scale, and a spurious pairing at a compressed or
        # inflated cell can genuinely score better than the true branch
        # (the CAXVOO lesson, again) - so the free objective cannot be
        # the referee here. Freeze the scale at the reference and
        # re-solve theta/z0 only; the frozen solution replaces the free
        # one unconditionally.
        build.frozen_scale = float(initial_scale)
        result = solve()
        scale, theta, z0 = build.unpack(result.x)
    shifts = build.lateral_shifts(result.x)
    # the polytopic arm assignments were fixed at the blueprint cell;
    # re-solve them now that the cell has moved
    build.refresh_assignments(scale)

    # relieve ditopic-linker ring-plane clashes: rotating each linker
    # about its own arm axis keeps the anchors (hence the bonds) fixed,
    # so maximize the minimum inter-unit contact over one phi per
    # relievable lateral orbit. A ring has pi symmetry, so the search
    # spans [0, pi); grid then refine.
    def relief(phi: np.ndarray) -> float:
        return -build.min_inter_unit_contact(
            build.evaluate(scale, theta, z0, phi=phi, shifts=shifts)
        )

    best_phi: np.ndarray | None = None
    if build.n_orbits == 1:
        grid = np.linspace(0.0, np.pi, 24, endpoint=False)
        best_phi = np.array([min(grid, key=lambda a: relief(np.array([a])))])
    elif build.n_orbits > 1:
        best_phi = np.zeros(build.n_orbits)
        for _ in range(4):  # coordinate ascent over the orbits
            for k in range(build.n_orbits):
                grid = np.linspace(0.0, np.pi, 16, endpoint=False)

                def score(a: float, k: int = k) -> float:
                    trial = best_phi.copy()  # type: ignore[union-attr]
                    trial[k] = a
                    return relief(trial)

                best_phi[k] = min(grid, key=score)
    if best_phi is not None:
        refined = minimize(
            relief,
            best_phi,
            method="Nelder-Mead",
            options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400},
        )
        if -refined.fun >= -relief(best_phi):
            best_phi = refined.x
    placed = build.evaluate(scale, theta, z0, phi=best_phi, shifts=shifts)

    worst_bond = float(placed["residuals"].max())
    if worst_bond > bond_tolerance:
        raise AlignmentError(
            f"Rod build on {topology.name!r} does not close: worst "
            f"inter-unit bond deviates {worst_bond:.2f} A from its "
            f"covalent target (bond_tolerance={bond_tolerance})."
        )
    worst_rmsd = max((p["rmsd"] for p in placed["placements"]), default=0.0)
    if worst_rmsd > max_rmsd:
        raise AlignmentError(
            f"Linker arm alignment RMSD {worst_rmsd:.3f} exceeds "
            f"max_rmsd={max_rmsd} on topology {topology.name!r}."
        )
    if verbose:
        a, b, c = np.linalg.norm(placed["cell"], axis=1)
        logger.info(
            f"\t[x] Rod build cell a={a:.2f} b={b:.2f} c={c:.2f}; worst "
            f"bond residual {worst_bond:.3f} A."
        )

    graph = _assemble_graph(build, placed, find_element_cutoffs, load_uff_lib)
    rod_name = (
        rod.name
        if rods is None
        else "+".join(dict.fromkeys(species_rod.name for species_rod in rods))
    )
    framework = Framework(graph, name=f"{topology.name}_{rod_name}")
    if min_distance is not None:
        contact = framework.min_contact(cutoff=min_distance)
        if contact < min_distance:
            raise OverlapError(
                f"Closest non-bonded contact is {contact:.2f} A, below "
                f"min_distance={min_distance:.2f} A, on rod build "
                f"{framework.name!r}."
            )
    if verify_net:
        from autografs.net import verify_net as _verify_net

        # a caller-chosen run is the blueprint the build answers to;
        # detection stays the reference only when the run was detected
        # here too (a self-blueprint has nothing detection can read). A
        # multi-species build answers to exactly the runs its species
        # were assigned, so it is verified against those.
        explicit = run is not None or run_species is not None
        _verify_net(framework, topology, list(build.runs) if explicit else None)
    return framework


def _assemble_graph(build: _RodBuild, result: dict, find_cutoffs, load_uff):
    """The built framework's bond graph, from placed geometry.

    Mirrors ``utils.fragments_to_networkx`` conventions (node attrs,
    intra-unit bonds with orders) with two rod specifics: rod internal
    bonds come from the recorded ``RodFragment.bonds`` (continuations
    wrap between repeats), and every inter-unit bond - rod to linker
    and linker to linker alike - is an explicit edge from the
    optimizer's port pairing. All tags are 0.
    """
    from pymatgen.core.bonds import get_bond_order

    # rod_build marks the framework so tag/anchor-based editing ops
    # (defects, flip, rotate, functionalize) refuse it - see editing._reject_rod.
    # rod_empty_slots records the blueprint slots deliberately left empty,
    # so net verification contracts them out of the blueprint too.
    graph = networkx.Graph(cell=result["cell"], rod_build=True)
    if build.empty_slots:
        graph.graph["rod_empty_slots"] = list(build.empty_slots)
    # rod atoms: typed once on the first repeat of each species,
    # replicated across every repeat of every rod (a multi-rod net places
    # one rod per helical run; each rod-repeat is its own slot so
    # verify_net can tell them apart). Global atom ids match
    # result["rod_positions"] indices, so the optimizer's matching (which
    # uses those) wires up directly.
    rod_types: dict[int, list[str]] = {}
    for ri, (species_index, _repeats) in enumerate(build.rod_layout):
        if species_index not in rod_types:
            molgraph = _typed_repeat_molgraph(build, result, ri)
            rod_types[species_index] = [
                molgraph.molecule[i].properties["ufftype"]
                for i in range(len(build.rods[species_index].positions))
            ]
    slot_id = 0
    for ri, (species_index, n_repeats) in enumerate(build.rod_layout):
        rod = build.rods[species_index]
        n_atoms = len(rod.positions)
        for n in range(n_repeats):
            start = build.rod_offsets[ri] + n * n_atoms
            for i in range(n_atoms):
                graph.add_node(
                    start + i,
                    symbol=rod.repeat.symbols[i],
                    coord=result["rod_positions"][start + i],
                    tag=0,
                    ufftype=rod_types[species_index][i],
                    slot=slot_id,
                    sbu=rod.name,
                )
            slot_id += 1
    for ri, (species_index, n_repeats) in enumerate(build.rod_layout):
        rod = build.rods[species_index]
        n_atoms = len(rod.positions)
        for n in range(n_repeats):
            start = build.rod_offsets[ri] + n * n_atoms
            for a, b, m in rod.bonds:
                partner_start = build.rod_offsets[ri] + ((n + m) % n_repeats) * n_atoms
                graph.add_edge(start + a, partner_start + b, bond_order=1.0)

    # linkers: one molgraph per placement for types, bonds and orders
    offset = build.n_rod_atoms
    n_rod_slots = slot_id
    anchor_nodes: list[dict[int, int]] = []
    for p_index, placement in enumerate(result["placements"]):
        linker = build.species[placement["species"]]
        molgraph = _placed_linker_molgraph(build, p_index, result)
        molecule = molgraph.molecule
        species = [s.specie.symbol for s in molecule]
        bond_lengths = find_cutoffs(*load_uff(molecule))
        row_to_node: dict[int, int] = {}
        for i in range(len(molecule)):
            graph.add_node(
                offset + i,
                symbol=species[i],
                coord=np.asarray(molecule[i].coords),
                tag=0,
                ufftype=molecule[i].properties["ufftype"],
                slot=n_rod_slots + p_index,
                sbu=linker.fragment.name,
            )
            row_to_node[i] = offset + i
        for i in range(len(molecule)):
            for site in molgraph.get_connected_sites(i):
                j, distance = site.index, site.dist
                uff_bl = bond_lengths[(species[i], species[j])]
                order = get_bond_order(
                    species[i], species[j], distance, tol=0.2, default_bl=uff_bl
                )
                graph.add_edge(offset + i, offset + j, bond_order=order)
        anchor_nodes.append(row_to_node)
        offset += len(molecule)

    def node_of(owner: tuple[int, ...]) -> int:
        """Graph node behind one paired port."""
        if owner[0] == _ROD_PORT:
            return owner[1]  # rod atom ids are the graph ids
        # a linker anchor row indexes the original SBU (dummies
        # included); map it onto the dummy-stripped molgraph row
        _kind, p_index, anchor_row = owner
        linker = build.species[result["placements"][p_index]["species"]]
        return anchor_nodes[p_index][linker.stripped_rows[anchor_row]]

    # inter-unit bonds from the optimizer's port pairing: rod to linker,
    # and linker to linker wherever the blueprint's laterals touch (#168)
    for owner_a, owner_b in result["bonds"]:
        graph.add_edge(node_of(owner_a), node_of(owner_b), bond_order=1.0)
    return graph


def _placed_linker_molgraph(build: _RodBuild, p_index: int, result: dict):
    """UFF-typed molgraph of one placed linker (dummies included then
    stripped by fragment_to_molgraph)."""
    from autografs.utils import fragment_to_molgraph

    placement = result["placements"][p_index]
    linker = build.species[placement["species"]]
    # the placement transformed every atom of the original linker
    # (real and dummy) together; "coords" holds them all
    molecule = Molecule(
        linker.symbols,
        placement["coords"],
        site_properties={"tags": [0] * len(linker.symbols)},
    )
    return fragment_to_molgraph(Fragment(atoms=molecule, name=linker.fragment.name))
