"""
Tests for rod canonicalization and harvest dedup (autografs.rods).

Rod identity is exercised three ways: through full deconstruction of
the synthetic Zn-O pillar rod MOF (shared with test_deconstruct),
through hand-built helical rods where the screw operation is known
exactly (4-fold helix: chemical repeat = L/4, screw angle 90, and the
enantiomer must NOT match — proper flips preserve helicity), and
end-to-end through harvest (1x and 2x supercell deconstructions of
the same rod dedupe into one family; a metal swap does not).
"""

import math
from collections import Counter

import numpy as np
import pytest
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure

from autografs.deconstruct import RodUnit
from autografs.rods import RodRepeat, canonical_rod, merge_rod

from .test_deconstruct import _helical_rod_structure, _rod_pillar_structure


@pytest.fixture(scope="module")
def mofgen():
    import os

    from autografs import Autografs

    fixture = os.path.join(os.path.dirname(__file__), "data", "topologies_fixture.json")
    return Autografs(topofile=fixture)


def _pillar_repeat(mofgen, n_repeats=1, metal="Zn"):
    structure = _rod_pillar_structure(n_repeats)
    if metal != "Zn":
        structure = Structure(
            structure.lattice,
            [metal if s.specie.symbol == "Zn" else s.specie.symbol for s in structure],
            structure.frac_coords,
        )
    result = mofgen.deconstruct(structure)
    assert len(result.rod_units) == 1
    return canonical_rod(result.structure, result.rod_units[0])


def _helix(sense=1, length=8.0, order=4, rho=1.5, cell=25.0):
    """A hand-built helical rod: C atoms on a screw, N marking phase.

    Returns (structure, rod_unit). Each chemical repeat holds one CN
    pair; the crystallographic repeat is ``order`` chemical ones.
    """
    species = []
    coords = []
    step = length / order
    for j in range(order):
        theta = sense * math.radians(90.0) * j
        x = 10.0 + rho * math.cos(theta)
        y = 10.0 + rho * math.sin(theta)
        species += ["C", "N"]
        coords += [
            [x, y, j * step],
            [
                10.0 + (rho + 1.2) * math.cos(theta),
                10.0 + (rho + 1.2) * math.sin(theta),
                j * step,
            ],
        ]
    structure = Structure(
        Lattice.tetragonal(cell, length),
        species,
        coords,
        coords_are_cartesian=True,
    )
    rod = RodUnit(
        atom_indices=list(range(len(species))),
        axis=np.array([0.0, 0.0, 1.0]),
        repeat_length=length,
        generator=(0, 0, 1),
        poe_indices=[i for i in range(len(species)) if species[i] == "N"],
        n_connections=order,
    )
    return structure, rod


def _unwrapped_walk(topology, run):
    """(slot -> unwrapped position, slot -> [(neighbour, displacement)]).

    Walks a run the same way ``helical_runs`` does, so its nodes come
    out on the run's own cylinder rather than as home-cell images that
    can sit well off it. Shared by the hand-matched rod fixtures below.
    """
    from autografs.net import _topology_slot_images, topology_quotient_edges

    cell = np.asarray(topology.cell.matrix)
    images = _topology_slot_images(topology)
    centers = np.array(
        [np.asarray(s.atoms.cart_coords).mean(axis=0) for s in topology.slots]
    )
    wrapped = centers - np.array([images[i] for i in range(len(centers))]) @ cell
    steps: dict[int, list] = {i: [] for i in range(len(centers))}
    for (a, b, v), _ in topology_quotient_edges(topology).items():
        for u, w, sg in ((a, b, 1), (b, a, -1)):
            disp = wrapped[w] + (sg * np.asarray(v, float)) @ cell - wrapped[u]
            if np.linalg.norm(disp) > 1e-9:
                steps[u].append((w, disp))
    pos = {run.slots[0]: wrapped[run.slots[0]]}
    cur = run.slots[0]
    for nxt in run.slots[1:]:
        pos[nxt] = pos[cur] + next(d for w, d in steps[cur] if w == nxt)
        cur = nxt
    return pos, steps


def _slot_arms(topology, slot_index):
    """(centre, arm vectors) of one blueprint slot, cartesian."""
    slot = topology.slots[slot_index]
    coords = np.asarray(slot.atoms.cart_coords)
    dummies = list(slot.atoms.indices_from_symbol("X"))
    center = coords.mean(axis=0)
    return center, coords[dummies] - center


def _unc_helical_rod(unc, scale=4.0):
    """A RodFragment hand-matched to unc's 4_1 run, plus a ditopic linker.

    A -Zn-O- helix (screw order 4, +90 deg): one Zn per chemical repeat
    on a cylinder about the run axis, an inner bridging O to the next
    repeat (kept clear of the outward linkers so it clusters with the
    metal, not the organic), and two lateral arms per Zn pointing at
    unc's non-run slots. Deriving the geometry from unc's own run makes
    the build close exactly. Returns (rod, linker).
    """
    from pymatgen.core.structure import Molecule

    from autografs.fragment import Fragment
    from autografs.net import helical_runs
    from autografs.rods import RodFragment

    cell = unc.cell.matrix
    run = next(r for r in helical_runs(unc) if r.screw_order == 4)
    axis_index = int(np.argmax(np.abs(run.direction)))
    axis_hat = cell[axis_index] / np.linalg.norm(cell[axis_index])
    counts = [len(s.atoms.indices_from_symbol("X")) for s in unc.slots]
    nodes = [s for s in run.slots if counts[s] > 2]
    pos, steps = _unwrapped_walk(unc, run)

    n0 = nodes[0]
    axis_pt = np.array(run.axis_point)
    rel0 = (pos[n0] - axis_pt) - ((pos[n0] - axis_pt) @ axis_hat) * axis_hat
    radius = np.linalg.norm(rel0)
    e1 = rel0 / radius
    e2 = np.cross(axis_hat, e1)
    basis = np.array([e1, e2, axis_hat])
    run_set = set(run.slots)
    lateral = np.array([d for w, d in steps[n0] if w not in run_set])
    arm_local = lateral @ basis.T  # (2, 3): radial, tangential, axial

    chemical = float(run.period / 4) * scale
    r_zn = radius * scale
    r_o = r_zn * 0.45  # inner bridge, clear of the outward linkers
    arms = arm_local * scale
    half = np.radians(run.screw_angle) / 2.0
    positions = np.array(
        [
            [r_zn, 0.0, 0.0],
            [r_o * np.cos(half), r_o * np.sin(half), chemical / 2],
        ]
    )
    repeat = RodRepeat(
        symbols=["Zn", "O"],
        axial=np.array([0.0, chemical / 2]),
        radial=np.array([r_zn, r_o]),
        angular=np.array([0.0, half]),
        repeat_length=chemical,
        screw_order=4,
        screw_angle=float(run.screw_angle),
        n_connections=2,
    )
    rod = RodFragment(
        repeat=repeat,
        positions=positions,
        arms=[(0, arms[0]), (0, arms[1])],
        bonds=[(0, 1, 0), (1, 0, 1)],
        name="rod_unc4",
    )
    linker = Fragment(
        atoms=Molecule(
            ["X", "C", "C", "X"],
            [[-1.9, 0, 0], [-0.7, 0, 0], [0.7, 0, 0], [1.9, 0, 0]],
            site_properties={"tags": [1, 0, 0, 2]},
        ),
        name="cc",
    )
    return rod, linker


def _etb_helical_rod(etb, scale=6.0):
    """A RodFragment matched to etb's 3_1 metal-oxo helix, plus a linker.

    etb (MOF-74's net) is a cross-linked multi-rod net: six interleaved
    3_1 helices per cell, three of each hand (etb is centrosymmetric),
    joined by ditopic linkers that bridge helices of *opposite* hand.
    One rod species fills all six - the enantiomer is placed on the
    opposite-hand runs. The rod is derived from a +120 deg helix; each
    3-connected node carries a single lateral arm. Returns (rod, linker).
    """
    from pymatgen.core.structure import Molecule

    from autografs.fragment import Fragment
    from autografs.net import helical_runs
    from autografs.rods import RodFragment

    cell = etb.cell.matrix
    axis_hat = cell[2] / np.linalg.norm(cell[2])
    counts = [len(s.atoms.indices_from_symbol("X")) for s in etb.slots]
    plus = next(
        r for r in helical_runs(etb) if r.screw_order == 3 and r.screw_angle > 0
    )
    pos, steps = _unwrapped_walk(etb, plus)

    n0 = next(s for s in plus.slots if counts[s] > 2)
    axis_pt = np.array(plus.axis_point)
    rel0 = (pos[n0] - axis_pt) - ((pos[n0] - axis_pt) @ axis_hat) * axis_hat
    radius = np.linalg.norm(rel0)
    e1 = rel0 / radius
    e2 = np.cross(axis_hat, e1)
    basis = np.array([e1, e2, axis_hat])
    lateral = np.array([d for w, d in steps[n0] if w not in set(plus.slots)])
    arm_dir = (lateral[0] @ basis.T) / np.linalg.norm(lateral[0])

    chemical = float(plus.period / 3) * scale
    r_zn = radius * scale
    r_o = r_zn * 0.45  # inner bridge, clear of the outward linkers
    half = np.radians(plus.screw_angle) / 2.0
    positions = np.array(
        [
            [r_zn, 0.0, 0.0],
            [r_o * np.cos(half), r_o * np.sin(half), chemical / 2],
        ]
    )
    repeat = RodRepeat(
        symbols=["Zn", "O"],
        axial=np.array([0.0, chemical / 2]),
        radial=np.array([r_zn, r_o]),
        angular=np.array([0.0, half]),
        repeat_length=chemical,
        screw_order=3,
        screw_angle=float(plus.screw_angle),
        n_connections=1,
    )
    rod = RodFragment(
        repeat=repeat,
        positions=positions,
        arms=[(0, arm_dir * 1.2)],
        bonds=[(0, 1, 0), (1, 0, 1)],
        name="rod_etb",
    )
    linker = Fragment(
        atoms=Molecule(
            ["X", "C", "C", "X"],
            [[-1.8, 0, 0], [-0.7, 0, 0], [0.7, 0, 0], [1.8, 0, 0]],
            site_properties={"tags": [1, 0, 0, 2]},
        ),
        name="cc",
    )
    return rod, linker


def _bmn_woven_rod(bmn, scale=6.53):
    """A rod hand-matched to bmn's woven 4_1 helices, plus a linker.

    bmn is a *woven* net: six 4_1 helices per cubic cell, two along
    each axis, together covering every one of its 24 three-connected
    node slots without sharing a single one. One rod species fills all
    six, so all three cell parameters end up pinned by the same rod
    length - the multi-axis case (#168 item 2), where the single
    in-plane scale of a one-axis build has nothing left to vary.

    Each node keeps one lateral connection (degree 3 = two along its
    own helix plus one out), so the rod carries a single arm per
    repeat and the twelve remaining 2-connected slots take a ditopic
    linker. Returns (rod, linker).
    """
    from pymatgen.core.structure import Molecule

    from autografs.fragment import Fragment
    from autografs.net import helical_runs
    from autografs.rods import RodFragment

    radius_c, radius_zn = 0.75, 1.22
    cell = np.asarray(bmn.cell.matrix)
    counts = [len(s.atoms.indices_from_symbol("X")) for s in bmn.slots]
    runs: dict[frozenset, object] = {}
    for run in helical_runs(bmn):
        runs.setdefault(frozenset(s for s in run.slots if counts[s] > 2), run)
    reference = next(r for r in runs.values() if r.screw_angle > 0)
    axis_index = int(np.argmax(np.abs(reference.direction)))
    axis_hat = cell[axis_index] / np.linalg.norm(cell[axis_index])
    pos, steps = _unwrapped_walk(bmn, reference)

    run_slots = {s for run in runs.values() for s in run.slots}
    n0 = next(s for s in reference.slots if counts[s] > 2)
    axis_point = np.asarray(reference.axis_point)
    rel0 = (pos[n0] - axis_point) - ((pos[n0] - axis_point) @ axis_hat) * axis_hat
    radius = float(np.linalg.norm(rel0))
    basis = np.array([rel0 / radius, np.cross(axis_hat, rel0 / radius), axis_hat])

    _, node_arms = _slot_arms(bmn, n0)
    lateral = next(d for w, d in steps[n0] if w not in run_slots)
    unit = lateral / np.linalg.norm(lateral)
    arm_node = float(
        np.linalg.norm(max(node_arms, key=lambda a: (a / np.linalg.norm(a)) @ unit))
    )

    chemical = float(reference.period / reference.screw_order) * scale
    half = np.radians(reference.screw_angle) / 2.0
    metal_radius = radius * scale
    positions = np.array(
        [
            [metal_radius, 0.0, 0.0],
            [
                metal_radius * 0.45 * np.cos(half),
                metal_radius * 0.45 * np.sin(half),
                chemical / 2,
            ],
        ]
    )
    rod = RodFragment(
        repeat=RodRepeat(
            symbols=["Zn", "O"],
            axial=positions[:, 2].copy(),
            radial=np.linalg.norm(positions[:, :2], axis=1),
            angular=np.arctan2(positions[:, 1], positions[:, 0]),
            repeat_length=chemical,
            screw_order=reference.screw_order,
            screw_angle=float(reference.screw_angle),
            n_connections=1,
        ),
        positions=positions,
        arms=[(0, (unit @ basis.T) * (arm_node * scale))],
        bonds=[(0, 1, 0), (1, 0, 1)],
        name="rod_bmn",
    )
    laterals = [s for s in range(len(bmn.slots)) if s not in run_slots]
    arm_lateral = float(np.linalg.norm(_slot_arms(bmn, laterals[0])[1][0]))
    span = (arm_node + arm_lateral) * scale - radius_zn - radius_c
    linker = Fragment(
        atoms=Molecule(
            ["X", "C", "C", "X"],
            [
                [-arm_lateral * scale, 0, 0],
                [-span, 0, 0],
                [span, 0, 0],
                [arm_lateral * scale, 0, 0],
            ],
            site_properties={"tags": [0, 0, 0, 0]},
        ),
        name="cc",
    )
    return rod, linker


def _twt_axis_multiple_rod(twt, scale=6.0):
    """A rod matched to twt's 6_1 channel, which closes on *two* cells.

    twt's helix advances c/3 and turns 60 degrees per node, so
    translating it by c lands on a 180-degree-rotated copy of itself and
    it only comes back onto itself after 2c: its run direction is
    ``(0, 0, 2)`` (#173). One cell therefore holds all six of the run's
    node slots, filled by two interleaved passes of the same rod, and
    the pinned cell parameter is the run period *divided by two*.

    Each node is 3-connected (two along its own helix, one out), so the
    rod carries a single arm per repeat and twt's three 2-connected
    slots take a ditopic linker. Returns (rod, linker).
    """
    from pymatgen.core.structure import Molecule

    from autografs.fragment import Fragment
    from autografs.net import helical_runs
    from autografs.rods import RodFragment

    radius_c, radius_zn = 0.75, 1.22
    cell = np.asarray(twt.cell.matrix)
    counts = [len(s.atoms.indices_from_symbol("X")) for s in twt.slots]
    run = next(r for r in helical_runs(twt) if r.screw_order == 6)
    axis_hat = cell[2] / np.linalg.norm(cell[2])
    pos, steps = _unwrapped_walk(twt, run)

    n0 = next(s for s in run.slots if counts[s] > 2)
    axis_point = np.asarray(run.axis_point)
    rel0 = (pos[n0] - axis_point) - ((pos[n0] - axis_point) @ axis_hat) * axis_hat
    radius = float(np.linalg.norm(rel0))
    basis = np.array([rel0 / radius, np.cross(axis_hat, rel0 / radius), axis_hat])

    _, node_arms = _slot_arms(twt, n0)
    lateral = next(d for w, d in steps[n0] if w not in set(run.slots))
    unit = lateral / np.linalg.norm(lateral)
    arm_node = float(
        np.linalg.norm(max(node_arms, key=lambda a: (a / np.linalg.norm(a)) @ unit))
    )

    chemical = float(run.period / run.screw_order) * scale
    half = np.radians(run.screw_angle) / 2.0
    metal_radius = radius * scale
    positions = np.array(
        [
            [metal_radius, 0.0, 0.0],
            [
                metal_radius * 0.45 * np.cos(half),
                metal_radius * 0.45 * np.sin(half),
                chemical / 2,
            ],
        ]
    )
    rod = RodFragment(
        repeat=RodRepeat(
            symbols=["Zn", "O"],
            axial=positions[:, 2].copy(),
            radial=np.linalg.norm(positions[:, :2], axis=1),
            angular=np.arctan2(positions[:, 1], positions[:, 0]),
            repeat_length=chemical,
            screw_order=run.screw_order,
            screw_angle=float(run.screw_angle),
            n_connections=1,
        ),
        positions=positions,
        arms=[(0, (unit @ basis.T) * (arm_node * scale))],
        bonds=[(0, 1, 0), (1, 0, 1)],
        name="rod_twt",
    )
    laterals = [s for s in range(len(twt.slots)) if s not in set(run.slots)]
    arm_lateral = float(np.linalg.norm(_slot_arms(twt, laterals[0])[1][0]))
    span = (arm_node + arm_lateral) * scale - radius_zn - radius_c
    linker = Fragment(
        atoms=Molecule(
            ["X", "C", "C", "X"],
            [
                [-arm_lateral * scale, 0, 0],
                [-span, 0, 0],
                [span, 0, 0],
                [arm_lateral * scale, 0, 0],
            ],
            site_properties={"tags": [0, 0, 0, 0]},
        ),
        name="cc",
    )
    return rod, linker


def _diagonal_run(topology):
    """The topology's first straight run along a lattice diagonal."""
    from autografs.net import axial_runs

    return next(
        run
        for run in axial_runs(topology)
        if np.count_nonzero(np.asarray(run.direction)) > 1
    )


def _bcu_diagonal_rod(bcu, scale=6.0):
    """A screwless rod matched to bcu's <111> body-diagonal run (#173).

    bcu's eight-connected nodes chain along all four body diagonals. A
    run down one of them carries two nodes per period - so no supercell
    is needed - and consumes two of each node's eight connections,
    leaving six lateral arms for the ditopic linkers on the six
    remaining slots.

    The diagonal is the point: its period is |direction @ cell|, a
    combination of cell parameters rather than one of them, so the pin
    stretches the whole cell along the run instead of substituting into
    a row. Returns (rod, linker).
    """
    from pymatgen.core.structure import Molecule

    from autografs.fragment import Fragment
    from autografs.rod_build import _run_direction, _run_nodes
    from autografs.rods import RodFragment

    radius_c, radius_zn = 0.75, 1.22
    cell = np.asarray(bcu.cell.matrix)
    run = _diagonal_run(bcu)
    axis_hat = _run_direction(run, cell)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(seed @ axis_hat)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    e1 = seed - (seed @ axis_hat) * axis_hat
    e1 /= np.linalg.norm(e1)
    basis = np.array([e1, np.cross(axis_hat, e1), axis_hat])

    nodes = _run_nodes(bcu, run)
    _center, node_arms = _slot_arms(bcu, nodes.slots[0])
    units = node_arms / np.linalg.norm(node_arms, axis=1, keepdims=True)
    # the run itself consumes the two arms along its own direction
    lateral = np.abs(units @ axis_hat) < 0.99
    arm_node = float(np.linalg.norm(node_arms[lateral][0]))

    chemical = float(run.period / len(nodes.slots)) * scale
    # the metal sits on the run's own line (a straight run's nodes are
    # collinear), with a bridging atom off it
    positions = np.array([[0.0, 0.0, 0.0], [0.3 * scale, 0.0, chemical / 2]])
    rod = RodFragment(
        repeat=RodRepeat(
            symbols=["Zn", "O"],
            axial=positions[:, 2].copy(),
            radial=np.linalg.norm(positions[:, :2], axis=1),
            angular=np.arctan2(positions[:, 1], positions[:, 0]),
            repeat_length=chemical,
            screw_order=1,
            screw_angle=0.0,
            n_connections=int(lateral.sum()),
        ),
        positions=positions,
        arms=[(0, (u @ basis.T) * (arm_node * scale)) for u in units[lateral]],
        bonds=[(0, 1, 0), (1, 0, 1)],
        name="rod_bcu",
    )
    laterals = [s for s in range(len(bcu.slots)) if s not in set(run.slots)]
    arm_lateral = float(np.linalg.norm(_slot_arms(bcu, laterals[0])[1][0]))
    span = (arm_node + arm_lateral) * scale - radius_zn - radius_c
    linker = Fragment(
        atoms=Molecule(
            ["X", "C", "C", "X"],
            [
                [-arm_lateral * scale, 0, 0],
                [-span, 0, 0],
                [span, 0, 0],
                [arm_lateral * scale, 0, 0],
            ],
            site_properties={"tags": [0, 0, 0, 0]},
        ),
        name="cc",
    )
    return rod, linker


def _multipoe_run(topology):
    """The topology's axis-aligned straight run with several PoE nodes."""
    from autografs.net import axial_runs
    from autografs.rod_build import _node_slots

    return next(
        run
        for run in axial_runs(topology)
        if len(_node_slots(topology, run)) > 1
        and sorted(np.abs(np.asarray(run.direction)).tolist()) == [0, 0, 1]
    )


def _cds_multipoe_rod(cds, scale=5.0, bridge_radius=0.35):
    """A rod matched to cds's two-node straight run, plus a linker.

    cds chains *two* point-of-extension nodes per period on one straight
    run - the multi-PoE case (#168) - and turns 90 degrees between them,
    so the rod filling it is a 4_1 screw whose repeats land on alternate
    nodes. Its metal sits on the run's own line (the nodes are collinear
    by construction) with an off-axis bridging atom, which is what makes
    the screw real rather than a relabelling.

    Returns (rod, linker).
    """
    from pymatgen.core.structure import Molecule

    from autografs.fragment import Fragment
    from autografs.net import axial_runs
    from autografs.rod_build import _node_slots, _run_nodes
    from autografs.rods import RodFragment

    radius_c, radius_zn = 0.75, 1.22
    cell = np.asarray(cds.cell.matrix)
    counts = [len(s.atoms.indices_from_symbol("X")) for s in cds.slots]
    run = next(
        r
        for r in axial_runs(cds)
        if len(_node_slots(cds, r)) > 1
        and sorted(np.abs(np.asarray(r.direction)).tolist()) == [0, 0, 1]
    )
    nodes = _run_nodes(cds, run)
    axis_index = int(np.argmax(np.abs(np.asarray(run.direction))))
    axis_hat = cell[axis_index] / np.linalg.norm(cell[axis_index])
    seed = np.array([1.0, 0.0, 0.0])
    if abs(seed @ axis_hat) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    e1 = seed - (seed @ axis_hat) * axis_hat
    e1 /= np.linalg.norm(e1)
    basis = np.array([e1, np.cross(axis_hat, e1), axis_hat])

    _center, node_arms = _slot_arms(cds, nodes.slots[0])
    units = node_arms / np.linalg.norm(node_arms, axis=1, keepdims=True)
    lateral = np.abs(units @ axis_hat) < 0.9
    arm_node = float(np.linalg.norm(node_arms[lateral][0]))

    rotation = nodes.rotations[0]
    chemical = float(run.period / len(nodes.slots)) * scale
    half = np.radians(rotation) / 2.0
    bridge = bridge_radius * scale
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [bridge * np.cos(half), bridge * np.sin(half), chemical / 2],
        ]
    )
    rod = RodFragment(
        repeat=RodRepeat(
            symbols=["Zn", "O"],
            axial=positions[:, 2].copy(),
            radial=np.linalg.norm(positions[:, :2], axis=1),
            angular=np.arctan2(positions[:, 1], positions[:, 0]),
            repeat_length=chemical,
            # the repeats close onto a pure translation after a full turn
            screw_order=int(round(360.0 / rotation)),
            screw_angle=float(rotation),
            n_connections=int(lateral.sum()),
        ),
        positions=positions,
        arms=[(0, (u @ basis.T) * (arm_node * scale)) for u in units[lateral]],
        bonds=[(0, 1, 0), (1, 0, 1)],
        name="rod_cds",
    )
    laterals = [s for s in range(len(cds.slots)) if s not in set(run.slots)]
    arm_lateral = float(np.linalg.norm(_slot_arms(cds, laterals[0])[1][0]))
    span = (arm_node + arm_lateral) * scale - radius_zn - radius_c
    linker = Fragment(
        atoms=Molecule(
            ["X", "C", "C", "X"],
            [
                [-arm_lateral * scale, 0, 0],
                [-span, 0, 0],
                [span, 0, 0],
                [arm_lateral * scale, 0, 0],
            ],
            site_properties={"tags": [0, 0, 0, 0]},
        ),
        name="cc",
    )
    assert counts[nodes.slots[0]] == 4  # two run connections, two lateral
    return rod, linker


def _etbe_mixed_mapping(etbe, scale=7.43, arm_atom=1.5, empty_decorations=False):
    """A rod plus *two* linker species hand-matched to etb-e (#168).

    etb-e is etb's edge net: the same six 3_1 helices, but each helix
    node is 4-connected and its lateral neighbours are 2-connected
    decorations that carry on to a 4-connected linker (MOF-74's DOBDC
    is exactly that tetratopic bridge). It is the smallest library net
    that forces everything mixed mappings are for - two lateral
    species, a polytopic lateral slot, and linker-to-linker bonds that
    never touch the rod.

    Geometry is solved from the blueprint so the build closes exactly:
    every bonded pair of slots shares a dummy site, so putting each
    anchor its own bond-budget back from that site along its arm makes
    every anchor pair land one covalent bond apart at ``scale``. The
    rod carries its lateral arms on their own atoms (``arm_atom`` from
    the metal, as a real carboxylate carbon does), which is what leaves
    the ditopic linker symmetric - an asymmetric one has no way to know
    which end faces the rod.

    With ``empty_decorations`` the 2-connected slots are left empty
    instead - how a real MOF-74 bonds, its rod binding straight onto
    the tetratopic linker - and the tetratopic species is stretched to
    span the whole gap on its own.

    Returns (rod, ditopic, tetratopic, ditopic slots, tetratopic slots);
    ``ditopic`` is None when the decorations are left empty.
    """
    from pymatgen.core.structure import Molecule

    from autografs.fragment import Fragment
    from autografs.net import helical_runs
    from autografs.rods import RodFragment

    radius_c = 0.75  # Cordero covalent radius of carbon
    cell = np.asarray(etbe.cell.matrix)
    counts = [len(s.atoms.indices_from_symbol("X")) for s in etbe.slots]
    runs: dict[frozenset, object] = {}
    for run in helical_runs(etbe):
        runs.setdefault(frozenset(s for s in run.slots if counts[s] > 2), run)
    plus = next(r for r in runs.values() if r.screw_angle > 0)
    axis_hat = cell[2] / np.linalg.norm(cell[2])
    pos, steps = _unwrapped_walk(etbe, plus)

    run_slots = {s for run in runs.values() for s in run.slots}
    n0 = next(s for s in plus.slots if counts[s] > 2)
    axis_point = np.asarray(plus.axis_point)
    rel0 = (pos[n0] - axis_point) - ((pos[n0] - axis_point) @ axis_hat) * axis_hat
    radius = float(np.linalg.norm(rel0))
    basis = np.array([rel0 / radius, np.cross(axis_hat, rel0 / radius), axis_hat])

    # the node's lateral steps, in the rod's own cylindrical frame, and
    # the blueprint arm length toward each (the shared dummy site)
    _, node_arms = _slot_arms(etbe, n0)
    lateral_units, lateral_lengths = [], []
    for disp in (d for w, d in steps[n0] if w not in run_slots):
        unit = disp / np.linalg.norm(disp)
        arm = max(node_arms, key=lambda a: (a / np.linalg.norm(a)) @ unit)
        lateral_units.append(unit @ basis.T)
        lateral_lengths.append(float(np.linalg.norm(arm)))
    lateral_units = np.array(lateral_units)

    chemical = float(plus.period / plus.screw_order) * scale
    half = np.radians(plus.screw_angle) / 2.0
    metal = np.array([radius * scale, 0.0, 0.0])
    bridge = np.array(
        [
            radius * scale * 0.45 * np.cos(half),
            radius * scale * 0.45 * np.sin(half),
            chemical / 2,
        ]
    )
    positions = np.array(
        [metal, bridge, *(metal + arm_atom * u for u in lateral_units)]
    )
    rod = RodFragment(
        repeat=RodRepeat(
            symbols=["Zn", "O", "C", "C"],
            axial=positions[:, 2].copy(),
            radial=np.linalg.norm(positions[:, :2], axis=1),
            angular=np.arctan2(positions[:, 1], positions[:, 0]),
            repeat_length=chemical,
            screw_order=plus.screw_order,
            screw_angle=float(plus.screw_angle),
            n_connections=len(lateral_units),
        ),
        positions=positions,
        arms=[
            (2 + k, lateral_units[k] * (lateral_lengths[k] * scale - arm_atom))
            for k in range(len(lateral_units))
        ],
        # -Zn-O- helix, plus one arm-bearing carbon per lateral arm
        bonds=[(0, 1, 0), (1, 0, 1), (0, 2, 0), (0, 3, 0)],
        name="rod_etbe",
    )

    laterals = [s for s in range(len(etbe.slots)) if s not in run_slots]
    ditopic_slots = [s for s in laterals if counts[s] == 2]
    tetratopic_slots = [s for s in laterals if counts[s] == 4]
    arm_ditopic = float(np.linalg.norm(_slot_arms(etbe, ditopic_slots[0])[1][0]))
    arm_tetratopic = float(np.linalg.norm(_slot_arms(etbe, tetratopic_slots[0])[1][0]))
    ditopic = None
    if empty_decorations:
        # nothing between the rod and the tetratopic linker: the whole
        # node-to-linker span is the linker's own reach
        span_tetratopic = (
            (np.mean(lateral_lengths) + 2 * arm_ditopic + arm_tetratopic) * scale
            - 2 * radius_c
            - arm_atom
        )
    else:
        # bond budgets along the chain rod -> ditopic -> tetratopic
        span_ditopic = (
            (np.mean(lateral_lengths) + arm_ditopic) * scale - 2 * radius_c - arm_atom
        )
        span_tetratopic = (
            (arm_ditopic + arm_tetratopic) * scale - 2 * radius_c - span_ditopic
        )
        ditopic = Fragment(
            atoms=Molecule(
                ["X", "C", "C", "X"],
                [
                    [-arm_ditopic * scale, 0, 0],
                    [-span_ditopic, 0, 0],
                    [span_ditopic, 0, 0],
                    [arm_ditopic * scale, 0, 0],
                ],
                site_properties={"tags": [0, 0, 0, 0]},
            ),
            name="dit",
        )
    _, tetratopic_arms = _slot_arms(etbe, tetratopic_slots[0])
    units = tetratopic_arms / np.linalg.norm(tetratopic_arms, axis=1, keepdims=True)
    tetratopic = Fragment(
        atoms=Molecule(
            ["C"] * (len(units) + 1) + ["X"] * len(units),
            [np.zeros(3)]
            + [u * span_tetratopic for u in units]
            + [u * arm_tetratopic * scale for u in units],
            site_properties={"tags": [0] * (2 * len(units) + 1)},
        ),
        name="tet",
    )
    return rod, ditopic, tetratopic, ditopic_slots, tetratopic_slots


class TestPillarCanonicalization:
    def test_single_repeat(self, mofgen):
        repeat = _pillar_repeat(mofgen)
        assert repeat.formula == "OZn"
        assert repeat.repeat_length == pytest.approx(3.9)
        assert repeat.screw_order == 1
        assert repeat.screw_angle == pytest.approx(0.0)
        assert repeat.n_connections == 4

    def test_supercell_reduces_to_chemical_repeat(self, mofgen):
        # pitfall 3: a 2x cell has crystallographic repeat 7.8 but the
        # same chemical repeat; canonicalization must reduce it
        repeat = _pillar_repeat(mofgen, n_repeats=2)
        assert repeat.formula == "OZn"
        assert repeat.repeat_length == pytest.approx(3.9)
        assert repeat.n_connections == 4

    def test_supercell_matches_single(self, mofgen):
        assert _pillar_repeat(mofgen).matches(_pillar_repeat(mofgen, n_repeats=2))

    def test_metal_swap_does_not_match(self, mofgen):
        assert not _pillar_repeat(mofgen).matches(_pillar_repeat(mofgen, metal="Mg"))


class TestHelicalRods:
    def test_screw_detected(self):
        structure, rod = _helix()
        repeat = canonical_rod(structure, rod)
        assert repeat.screw_order == 4
        assert repeat.repeat_length == pytest.approx(2.0)
        assert abs(repeat.screw_angle) == pytest.approx(90.0)
        assert repeat.formula == "CN"
        assert repeat.n_connections == 1

    def test_rotated_translated_copy_matches(self):
        structure, rod = _helix()
        base = canonical_rod(structure, rod)
        # a rigid copy: rotate the whole helix about its axis and
        # slide it axially - the embedding freedoms identity ignores
        rotation = math.radians(35.0)
        cosr, sinr = math.cos(rotation), math.sin(rotation)
        shifted = []
        for site in structure:
            x, y, z = site.coords
            dx, dy = x - 10.0, y - 10.0
            shifted.append(
                [10.0 + cosr * dx - sinr * dy, 10.0 + sinr * dx + cosr * dy, z + 0.7]
            )
        moved = Structure(
            structure.lattice,
            [site.specie.symbol for site in structure],
            shifted,
            coords_are_cartesian=True,
        )
        assert base.matches(canonical_rod(moved, rod))

    def test_enantiomer_does_not_match(self):
        # proper flips preserve helicity: the mirror-image screw is a
        # different (chiral) building unit
        right = canonical_rod(*_helix(sense=1))
        left = canonical_rod(*_helix(sense=-1))
        assert not right.matches(left)
        # ...but each matches itself, including through the flip path
        assert right.matches(canonical_rod(*_helix(sense=1)))
        assert left.matches(canonical_rod(*_helix(sense=-1)))


class TestMergeRod:
    def test_same_rod_reuses_name(self, mofgen):
        library: dict[str, RodRepeat] = {}
        first = merge_rod(library, _pillar_repeat(mofgen), "rod_OZn")
        second = merge_rod(library, _pillar_repeat(mofgen, n_repeats=2), "rod_OZn")
        assert first == second == "rod_OZn"
        assert len(library) == 1

    def test_different_rod_gets_suffix(self):
        library: dict[str, RodRepeat] = {}
        merge_rod(library, canonical_rod(*_helix(sense=1)), "rod_CN")
        name = merge_rod(library, canonical_rod(*_helix(sense=-1)), "rod_CN")
        assert name == "rod_CN_2"
        assert len(library) == 2


class TestHarvestRods:
    def test_rod_families_deduped_with_provenance(self, mofgen):
        result = mofgen.harvest(
            [
                _rod_pillar_structure(1),
                _rod_pillar_structure(2),
            ]
        )
        assert result.n_processed == 2
        assert list(result.rods) == ["rod_OZn"]
        assert len(result.rod_provenance["rod_OZn"]) == 2
        # the finite linker (pyrazine) still harvests normally
        assert any(kind == "linker" for kind in result.kinds.values())
        assert "rod family" in result.report()

    def test_metal_variants_stay_distinct(self, mofgen):
        zinc = _rod_pillar_structure(1)
        magnesium = Structure(
            zinc.lattice,
            ["Mg" if s.specie.symbol == "Zn" else s.specie.symbol for s in zinc],
            zinc.frac_coords,
        )
        result = mofgen.harvest([zinc, magnesium])
        assert sorted(result.rods) == ["rod_MgO", "rod_OZn"]


class TestPoeNetsInLibrary:
    def test_rod_poe_nets_ship_in_the_bundled_library(self):

        from autografs.topology_io import default_library_path, load_topologies

        installed = default_library_path()
        if not installed.exists():
            pytest.skip("Requires the installed topology library")
        library = load_topologies(installed)
        for net in ("etb", "sra", "bnn"):
            assert net in library


class TestRodFragment:
    def test_pillar_arms(self, mofgen):
        from autografs.rods import rod_fragment

        result = mofgen.deconstruct(_rod_pillar_structure())
        fragment = rod_fragment(result.structure, result.rod_units[0])
        assert len(fragment.arms) == 4
        assert fragment.positions.shape == (2, 3)
        # the pyrazine arms leave the Zn perpendicular to the rod axis
        # (local frame: axis = +z)
        for row, vector in fragment.arms:
            assert fragment.repeat.symbols[row] == "Zn"
            assert abs(vector[2]) < 1e-6
            assert np.linalg.norm(vector[:2]) > 0.5
        # template geometry: Zn and O separated by the chain spacing
        dz = abs(fragment.positions[0, 2] - fragment.positions[1, 2])
        assert dz == pytest.approx(1.95, abs=1e-6)

    def test_supercell_fragment_reduces_arms(self, mofgen):
        from autografs.rods import rod_fragment

        result = mofgen.deconstruct(_rod_pillar_structure(2))
        fragment = rod_fragment(result.structure, result.rod_units[0])
        # 8 cuts per crystallographic repeat reduce to 4 per chemical
        assert len(fragment.arms) == 4
        assert fragment.repeat.repeat_length == pytest.approx(3.9)

    def test_manual_rod_without_cut_vectors_has_no_arms(self):
        from autografs.rods import rod_fragment

        structure, rod = _helix()
        fragment = rod_fragment(structure, rod)
        assert fragment.arms == []
        assert fragment.repeat.screw_order == 4

    def test_clash_penalty_is_one_sided(self, mofgen):
        """The covalent-contact bound must barely move a clean placement.

        Closure alone never forbids two units sharing space, so the
        objective gains a term that charges for non-bonded atoms closer
        than the sum of their Cordero radii. Being one-sided, it should
        leave a comfortable build where it was.

        Not *exactly* where it was, though, and the pillar shows why:
        its closest inter-unit approach is a Zn...N pair at 1.917 A
        against a covalent sum of 1.93, so the term is small but
        genuinely nonzero even here - a metal contact sits near its
        covalent sum by nature. The invariant worth asserting is that
        the placement does not meaningfully move, not that the
        arithmetic is bit-identical.
        """
        import copy

        from autografs.extract_topology import rod_topology_from_deconstruction
        from autografs.rod_build import _RodBuild, build_rod_framework

        result = mofgen.deconstruct(_rod_pillar_structure(1))
        topology, run, mapping, fragment = rod_topology_from_deconstruction(result)
        laterals = {
            index: copy.deepcopy(result.fragments[name])
            for index, name in mapping.items()
        }
        built = build_rod_framework(
            topology,
            fragment,
            laterals,
            run=run,
            min_distance=None,
            bond_tolerance=10.0,
            verify_net=False,
            initial_scale=1.0,
            scale_band=0.25,
        )
        assert built.min_contact() > 1.0  # comfortable to begin with
        original = _RodBuild.clash_weight
        _RodBuild.clash_weight = 1.0
        try:
            bounded = build_rod_framework(
                topology,
                fragment,
                {i: copy.deepcopy(f) for i, f in laterals.items()},
                run=run,
                min_distance=None,
                bond_tolerance=10.0,
                verify_net=False,
                initial_scale=1.0,
                scale_band=0.25,
            )
        finally:
            _RodBuild.clash_weight = original
        assert bounded.min_contact() == pytest.approx(built.min_contact(), abs=1e-3)
        np.testing.assert_allclose(
            bounded.structure.lattice.abc, built.structure.lattice.abc, rtol=1e-3
        )
        # and it never makes a clean build worse
        assert bounded.min_contact() >= built.min_contact() - 1e-3

    @pytest.mark.parametrize("n_repeats", [1, 2])
    def test_atom_repeats_partition_the_rod_evenly(self, mofgen, n_repeats):
        """The recorded decomposition must be the one the arms came from.

        ``atom_repeats`` says which chemical repeat each source atom
        fell into, and a caller (the self-template constructor) bins
        the rod's points of extension by it. That is only sound if it
        agrees with the reduction the arms went through, so: every
        repeat holds the same number of atoms, repeat 0 is exactly the
        template, and the cut-carrying atoms distribute one arm's worth
        per repeat.
        """
        from autografs.rods import rod_fragment

        result = mofgen.deconstruct(_rod_pillar_structure(n_repeats))
        rod = result.rod_units[0]
        fragment = rod_fragment(result.structure, rod)
        assignment = fragment.atom_repeats
        assert assignment is not None
        assert set(assignment) == set(rod.atom_indices)
        order = fragment.repeat.screw_order
        counts = Counter(index % max(order, 1) for index in assignment.values())
        assert set(counts) == set(range(max(order, 1)))
        assert len(set(counts.values())) == 1, counts
        assert counts[0] == len(fragment.positions)
        # the cuts follow the atoms: one repeat's worth of arms each
        per_repeat = Counter(
            assignment[site] % max(order, 1) for site, _vector in rod.cut_vectors
        )
        assert set(per_repeat.values()) == {len(fragment.arms)}

    def test_template_bonds_survive_an_unwrap_bridge(self):
        """Every recorded template bond must be a real bond length.

        ``bonds`` carries a repeat offset per bond, and the template is
        only buildable if evaluating the bond at that offset reproduces
        the contact. The offset used to be read from the bond's
        home-cell image against coordinates ``_local_positions`` had
        already image-corrected, so a bond whose atom the unwrap placed
        through a periodic image counted that image twice and landed a
        whole repeat away.

        The pendant below is what exposes it: it hangs off the metal
        across the c boundary, so it is unreachable through zero-offset
        bonds and the unwrap must bridge to it - exactly the branched
        metal-oxo geometry real rod MOFs have, and what a chain fixture
        (connected in the home gauge whatever the origin) cannot show.
        """
        from pymatgen.analysis.local_env import CovalentRadius

        from autografs.rods import rod_fragment

        repeat_length, bond = 3.76, 1.88
        lattice = Lattice.tetragonal(20.0, repeat_length)
        # metal mid-cell; the chain oxygen sits a bond below it, the
        # pendant a bond above - which wraps past c to the cell floor
        metal_z = 3.0
        pendant = np.array([1.2, 0.0, 1.45])  # |pendant| == bond
        coords = [
            [0.0, 0.0, metal_z],
            [0.0, 0.0, metal_z - bond],
            [pendant[0], 0.0, (metal_z + pendant[2]) % repeat_length],
        ]
        structure = Structure(
            lattice, ["Zn", "O", "O"], coords, coords_are_cartesian=True
        )
        rod = RodUnit(
            atom_indices=[0, 1, 2],
            axis=np.array([0.0, 0.0, 1.0]),
            repeat_length=repeat_length,
            generator=(0, 0, 1),
            poe_indices=[0],
            n_connections=1,
            internal_bonds=[(0, 1, (0, 0, 0)), (0, 2, (0, 0, 1))],
        )
        fragment = rod_fragment(structure, rod)
        assert fragment.bonds
        for a, b, m in fragment.bonds:
            shift = np.array([0.0, 0.0, m * fragment.repeat.repeat_length])
            distance = float(
                np.linalg.norm(fragment.positions[a] - shift - fragment.positions[b])
            )
            target = sum(
                CovalentRadius.radius[fragment.repeat.symbols[row]] for row in (a, b)
            )
            assert distance == pytest.approx(target, abs=0.6), (
                f"bond {a}-{b} at repeat offset {m} spans {distance:.2f} A "
                f"against a {target:.2f} A target"
            )


class TestRodSerialization:
    def test_round_trip(self, mofgen, tmp_path):
        from autografs.rods import load_rods, rod_fragment, save_rods

        result = mofgen.deconstruct(_rod_pillar_structure())
        fragment = rod_fragment(result.structure, result.rod_units[0], name="rod_OZn")
        path = save_rods({"rod_OZn": fragment}, tmp_path / "rods.json.gz")
        loaded = load_rods(path)
        assert list(loaded) == ["rod_OZn"]
        restored = loaded["rod_OZn"]
        assert restored.matches(fragment)
        np.testing.assert_allclose(restored.positions, fragment.positions, atol=1e-7)
        assert len(restored.arms) == len(fragment.arms)
        for (row_a, vec_a), (row_b, vec_b) in zip(
            restored.arms, fragment.arms, strict=True
        ):
            assert row_a == row_b
            np.testing.assert_allclose(vec_a, vec_b, atol=1e-7)

    def test_version_gate(self, tmp_path):
        import json

        from autografs.rods import load_rods

        bad = tmp_path / "rods.json"
        bad.write_text(json.dumps({"format_version": 99, "rods": {}}))
        with pytest.raises(ValueError, match="format version"):
            load_rods(bad)

    def test_harvest_write_rods(self, mofgen, tmp_path):
        from autografs.rods import load_rods

        result = mofgen.harvest([_rod_pillar_structure(1)])
        path = result.write_rods(tmp_path / "rods.json")
        loaded = load_rods(path)
        assert list(loaded) == ["rod_OZn"]
        assert len(loaded["rod_OZn"].arms) == 4


class TestAxialRuns:
    def test_pcu_has_three_straight_runs(self, mofgen):
        from autografs.net import axial_runs

        runs = axial_runs(mofgen.topologies["pcu"])
        assert len(runs) == 3
        assert sorted(r.direction for r in runs) == [
            (0, 0, 1),
            (0, 1, 0),
            (1, 0, 0),
        ]
        for run in runs:
            # one node slot + one axial edge-center slot per period
            assert len(run.slots) == 2
            assert run.period == pytest.approx(1.0)

    def test_zigzag_nets_have_none(self, mofgen):
        from autografs.net import axial_runs

        for name in ("dia", "hcb", "srs"):
            assert axial_runs(mofgen.topologies[name]) == []

    def test_runs_are_deduplicated(self, mofgen):
        from autografs.net import axial_runs

        runs = axial_runs(mofgen.topologies["sql"])
        keys = {(r.direction, r.slots) for r in runs}
        assert len(keys) == len(runs) == 2


@pytest.fixture(scope="module")
def bundled_topologies():
    """The full shipped topology library (etb lives here, not in the
    reduced test fixture)."""

    from autografs.topology_io import default_library_path, load_topologies

    installed = default_library_path()
    if not installed.exists():
        pytest.skip("Requires the installed topology library")
    return load_topologies(installed)


class TestHelicalRuns:
    """Rod Stage C: detecting the spiralling slot runs a helical rod
    (MOF-74 / etb class) occupies, where straight axial_runs finds none.
    The library nets are the oracles: etb carries a 3_1 metal-oxo screw
    and srs is the textbook 4_1 chiral net."""

    def test_etb_has_the_mof74_screw(self, bundled_topologies):
        from autografs.net import axial_runs, helical_runs

        etb = bundled_topologies["etb"]
        # etb's channels are helical: nothing straight, everything screw
        assert axial_runs(etb) == []
        runs = helical_runs(etb)
        assert runs
        # a rod axis is a single cell direction (etb's short c)
        assert all(sorted(map(abs, r.direction)) == [0, 0, 1] for r in runs)
        # the distinct screw is 3_1: three node slots per period, +-120
        distinct = {(r.screw_order, round(abs(r.screw_angle))) for r in runs}
        assert distinct == {(3, 120)}
        for run in runs:
            assert -180.0 < run.screw_angle <= 180.0
            # screw_order node slots (>2 X) sit on the run
            nodes = [
                s
                for s in run.slots
                if len(etb.slots[s].atoms.indices_from_symbol("X")) > 2
            ]
            assert len(nodes) == run.screw_order

    def test_srs_is_the_four_one_screw(self, mofgen):
        from autografs.net import helical_runs

        runs = helical_runs(mofgen.topologies["srs"])
        assert runs
        # srs (the (10,3)-a net) is chiral: a single 4_1 handedness
        distinct = {(r.screw_order, round(r.screw_angle)) for r in runs}
        assert distinct == {(4, 90)}

    def test_straight_nets_have_no_helical_runs(self, mofgen):
        from autografs.net import helical_runs

        # pcu/dia/sql are straight or zig-zag, never screw
        for name in ("pcu", "dia", "sql"):
            assert helical_runs(mofgen.topologies[name]) == []

    def test_layer_nets_are_skipped(self, mofgen):
        from autografs.net import helical_runs

        # a 2D net's c is frozen slab padding; an in-plane 2_1 zig-zag
        # is not a 3D channel a rod could occupy
        hcb = mofgen.topologies["hcb"]
        assert hcb.is_2d
        assert helical_runs(hcb) == []

    def test_screw_order_matches_a_harvested_helical_rod(
        self, mofgen, bundled_topologies
    ):
        # the blueprint-side screw is the mirror of a rod's own: the
        # synthetic 2_1 pillar is order 2 / 180, and no straight run
        # carries it - only a helical one would
        from autografs.net import helical_runs

        result = mofgen.harvest([_helical_rod_structure()])
        rod = next(iter(result.rods.values()))
        assert rod.repeat.screw_order == 2
        assert abs(abs(rod.repeat.screw_angle) - 180.0) < 5.0
        # etb's order-3 screw would not host an order-2 rod; a matching
        # host needs (screw_order, |screw_angle|) agreement
        etb_screws = {
            (r.screw_order, round(abs(r.screw_angle)))
            for r in helical_runs(bundled_topologies["etb"])
        }
        assert (rod.repeat.screw_order, 180) not in etb_screws


class TestRodForwardBuild:
    """Rod Stage C3: forward building of straight rod frameworks."""

    def _harvest(self, mofgen, n_repeats=1):
        result = mofgen.harvest([_rod_pillar_structure(n_repeats)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        return rod, linker

    def test_pillar_round_trip(self, mofgen):
        # the acceptance criterion: harvest the pillar, rebuild it from
        # its RodFragment + pyrazine, deconstruct, recover the same net
        # and the same rod identity
        from autografs.rod_build import build_rod_framework

        rod, linker = self._harvest(mofgen)
        built = build_rod_framework(mofgen.topologies["pcu"], rod, linker)
        assert built.min_contact() > 1.0
        # two chemical repeats along c, one linker per lateral slot per
        # repeat: Zn2 O2 + 4 pyrazine (C4H4N2)
        assert built.symbols.count("Zn") == 2
        assert built.symbols.count("O") == 2
        assert built.symbols.count("N") == 8
        # Framework invariants
        assert sorted(built.graph) == list(range(len(built)))
        assert all(d["tag"] == 0 for _, d in built.graph.nodes(data=True))

        result = mofgen.deconstruct(built.structure)
        assert result.net_candidates == ["pcu"]
        assert len(result.rod_units) == 1
        rebuilt = canonical_rod(result.structure, result.rod_units[0])
        assert rod.repeat.matches(rebuilt)

    def test_supercell_harvest_builds_identically(self, mofgen):
        # a rod canonicalized from a 2-repeat cell (screw_order 2,
        # angle 0) still builds - its template tiles by translation
        from autografs.rod_build import build_rod_framework

        rod1, linker = self._harvest(mofgen, 1)
        rod2, _ = self._harvest(mofgen, 2)
        assert rod2.repeat.screw_order == 2
        assert abs(rod2.repeat.screw_angle) < 1.0
        one = build_rod_framework(mofgen.topologies["pcu"], rod1, linker)
        two = build_rod_framework(mofgen.topologies["pcu"], rod2, linker)
        assert len(one) == len(two)
        assert one.symbols == two.symbols

    def test_build_rod_entry_point(self, mofgen):
        rod, linker = self._harvest(mofgen)
        built = mofgen.build_rod(mofgen.topologies["pcu"], rod, linker)
        assert built.min_contact() > 1.0
        assert built.name == "pcu_rod_OZn"

    def test_bonds_survive_serialization_round_trip(self, mofgen, tmp_path):
        # a rod saved and reloaded still builds (bonds persist)
        from autografs.rod_build import build_rod_framework
        from autografs.rods import load_rods, save_rods

        rod, linker = self._harvest(mofgen)
        path = save_rods({"rod_OZn": rod}, tmp_path / "rods.json.gz")
        reloaded = load_rods(path)["rod_OZn"]
        assert reloaded.bonds == rod.bonds
        built = build_rod_framework(mofgen.topologies["pcu"], reloaded, linker)
        assert built.min_contact() > 1.0

    def test_rod_without_bonds_rejected(self, mofgen):
        # a hand-built rod carrying no internal bond graph cannot be
        # built (there is nothing to wire the continuation from)
        from autografs.rod_build import build_rod_framework
        from autografs.rods import rod_fragment

        structure, unit = _helix()  # RodUnit with no internal_bonds
        helix = rod_fragment(structure, unit)
        assert helix.bonds == []
        _, linker = self._harvest(mofgen)
        with pytest.raises(Exception, match="internal bond graph"):
            build_rod_framework(mofgen.topologies["pcu"], helix, linker)

    def test_no_axial_run_rejected(self, mofgen):
        from autografs.rod_build import build_rod_framework

        rod, linker = self._harvest(mofgen)
        # dia has no straight axial run
        with pytest.raises(Exception, match="axial slot run"):
            build_rod_framework(mofgen.topologies["dia"], rod, linker)

    def test_linker_must_fit_its_slot(self, mofgen):
        # polytopic linkers are allowed since #168, but the connection
        # count still has to match the slot it is asked to fill
        from autografs.rod_build import build_rod_framework

        rod, _ = self._harvest(mofgen)
        node = mofgen.sbu["Zn_mof5_octahedral"]
        with pytest.raises(Exception, match="6 connection points"):
            build_rod_framework(mofgen.topologies["pcu"], rod, node)


class TestRodVerifyNet:
    """Rod net verification against the blueprint's PoE form (#158).

    A rod build records its continuation as direct point-of-extension
    edges and is an n_repeats supercell, so it is verified by a
    cell-choice-invariant signature comparison rather than the exact
    multiset the finite pipeline uses."""

    def _harvest(self, mofgen, n=1):
        result = mofgen.harvest([_rod_pillar_structure(n)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(name for name, k in result.kinds.items() if k == "linker")
        ]
        return rod, linker

    def test_correct_build_verifies(self, mofgen):
        from autografs.rod_build import build_rod_framework

        rod, linker = self._harvest(mofgen)
        built = build_rod_framework(mofgen.topologies["pcu"], rod, linker)
        # explicit and as a build-time gate: neither raises
        built.verify_net(mofgen.topologies["pcu"])
        build_rod_framework(mofgen.topologies["pcu"], rod, linker, verify_net=True)

    def test_supercell_rod_still_verifies(self, mofgen):
        # a rod canonicalized from a 2x cell (screw_order 2) builds an
        # n_repeats supercell; the gcd fold still matches the blueprint
        from autografs.rod_build import build_rod_framework

        rod2, linker = self._harvest(mofgen, 2)
        built = build_rod_framework(mofgen.topologies["pcu"], rod2, linker)
        built.verify_net(mofgen.topologies["pcu"])

    def test_dropped_inter_unit_bond_raises(self, mofgen):
        from autografs.exceptions import NetMismatchError
        from autografs.framework import Framework
        from autografs.rod_build import build_rod_framework

        rod, linker = self._harvest(mofgen)
        built = build_rod_framework(mofgen.topologies["pcu"], rod, linker)
        # mis-wire: drop one rod-linker bond; the coordination
        # sequences shift and no run's PoE form matches
        graph = built.graph.copy()
        u, v = next(
            (a, b)
            for a, b in graph.edges()
            if graph.nodes[a]["sbu"] != graph.nodes[b]["sbu"]
        )
        graph.remove_edge(u, v)
        with pytest.raises(NetMismatchError):
            Framework(graph, name="miswired").verify_net(mofgen.topologies["pcu"])

    def test_verify_against_runless_topology_raises(self, mofgen):
        from autografs.exceptions import NetMismatchError
        from autografs.rod_build import build_rod_framework

        rod, linker = self._harvest(mofgen)
        built = build_rod_framework(mofgen.topologies["pcu"], rod, linker)
        # dia has neither a straight nor a helical run to verify against
        with pytest.raises(NetMismatchError):
            built.verify_net(mofgen.topologies["dia"])

    def test_blueprint_poe_form_contracts_edge_centers(self, mofgen):
        # the PoE expansion turns pcu's node+axial-edge-center run into a
        # direct node self-loop continuation (one vertex, not two)
        from autografs.net import (
            axial_runs,
            topology_quotient_edges,
            topology_rod_quotient_edges,
        )

        pcu = mofgen.topologies["pcu"]
        run = axial_runs(pcu)[0]
        poe = topology_rod_quotient_edges(pcu, run)
        # a self-loop on the node slot carrying the run's generator
        node = next(
            s for s in run.slots if len(pcu.slots[s].atoms.indices_from_symbol("X")) > 2
        )
        assert any(a == b == node for a, b, _ in poe)
        # the axial edge-center slot is gone (contracted away)
        ec = next(s for s in run.slots if s != node)
        assert not any(ec in (a, b) for a, b, _ in poe)
        # and it is a strict reduction of the full quotient
        assert len(poe) < len(topology_quotient_edges(pcu))


class TestGeneralHelicalBuild:
    """Rod Stage C: forward building of a general (non-180 deg) helical
    rod on a spiralling blueprint. unc is a 4_1 single-helix net; the
    rod's four chemical repeats fill its four node slots by the screw."""

    def test_four_one_rod_builds_and_round_trips(self, bundled_topologies):
        from autografs.deconstruct import deconstruct
        from autografs.rod_build import build_rod_framework

        unc = bundled_topologies["unc"]
        rod, linker = _unc_helical_rod(unc)
        built = build_rod_framework(unc, rod, linker)
        # -Zn-O- helix (4 repeats) + one X-C-C-X linker per lateral slot
        assert built.symbols.count("Zn") == 4
        assert built.symbols.count("O") == 4
        assert built.symbols.count("C") == 8
        # a genuine helix: the default contact gate passes unrelaxed
        assert built.min_contact() > 1.0
        assert sorted(built.graph) == list(range(len(built)))
        # it realizes unc's net (PoE-form quotient), and round-trips to
        # the same 4_1 rod identity
        built.verify_net(unc)
        result = deconstruct(built.structure, topologies=bundled_topologies)
        assert result.net_candidates == ["unc"]
        assert len(result.rod_units) == 1
        rebuilt = canonical_rod(result.structure, result.rod_units[0])
        assert rebuilt.screw_order == 4
        assert abs(rebuilt.screw_angle - 90.0) < 5.0
        assert rod.repeat.matches(rebuilt)

    def test_the_build_is_actually_helical(self, bundled_topologies):
        # the four Zn sit at four distinct azimuths about the axis (a
        # 4_1 screw), not stacked straight above one another
        from autografs.rod_build import build_rod_framework

        unc = bundled_topologies["unc"]
        rod, linker = _unc_helical_rod(unc)
        built = build_rod_framework(unc, rod, linker)
        cell = built.cell
        axis = cell[2] / np.linalg.norm(cell[2])
        zn = np.array(
            [
                built.graph.nodes[n]["coord"]
                for n, d in built.graph.nodes(data=True)
                if d["symbol"] == "Zn"
            ]
        )
        perp = zn - np.outer(zn @ axis, axis)
        center = perp.mean(axis=0)
        radial = perp - center
        e1 = radial[0] / np.linalg.norm(radial[0])
        e2 = np.cross(axis, e1)
        azimuths = np.sort(np.degrees(np.arctan2(radial @ e2, radial @ e1)) % 360)
        gaps = np.diff(np.concatenate([azimuths, [azimuths[0] + 360]]))
        # four Zn evenly spread ~90 deg apart round the axis
        assert np.allclose(gaps, 90.0, atol=15.0)

    def test_rod_screw_must_match_a_run(self, bundled_topologies):
        # a 3_1 rod has no matching run on unc (only 4_1 / 2_1) -> rejected
        from autografs.rod_build import build_rod_framework

        unc = bundled_topologies["unc"]
        rod, linker = _unc_helical_rod(unc)
        rod.repeat.screw_order = 3
        rod.repeat.screw_angle = 120.0
        with pytest.raises(Exception, match="helical|run"):
            build_rod_framework(unc, rod, linker)


class TestCrossLinkedMultiRodBuild:
    """Rod Stage C: cross-linked multi-rod nets. etb (MOF-74's net) is
    six interleaved 3_1 helices per cell, three of each hand, joined by
    ditopic linkers that bridge helices of opposite hand - one rod per
    helix, with the enantiomer placed on the opposite-hand runs."""

    def test_etb_builds_six_cross_linked_rods(self, bundled_topologies):
        from autografs.rod_build import build_rod_framework

        etb = bundled_topologies["etb"]
        rod, linker = _etb_helical_rod(etb)
        # the synthetic fixture crowds etb's small cell (as the other
        # helical fixtures do); relax the contact gate - relax() cleans
        # it - and check the topology, which is what matters
        built = build_rod_framework(etb, rod, linker, min_distance=None)
        # six -Zn-O- rods (3 repeats each) + nine X-C-C-X cross-linkers
        assert built.symbols.count("Zn") == 18
        assert built.symbols.count("O") == 18
        assert built.symbols.count("C") == 18
        assert built.is_rod
        assert sorted(built.graph) == list(range(len(built)))
        # 18 rod-repeat slots (6 rods x 3) + 9 linker slots
        assert len(set(built.slots)) == 27
        # it realizes etb's cross-linked net (all six runs' PoE form)
        built.verify_net(etb)

    def test_etb_build_identifies_as_etb(self, bundled_topologies):
        from autografs.net import framework_quotient_edges, identify_net
        from autografs.rod_build import build_rod_framework

        etb = bundled_topologies["etb"]
        rod, linker = _etb_helical_rod(etb)
        built = build_rod_framework(etb, rod, linker, min_distance=None)
        # 18 three-connected nodes + 9 two-connected linkers: etb
        matches = identify_net(framework_quotient_edges(built), bundled_topologies)
        assert matches == ["etb"]

    def test_etb_places_both_handednesses(self, bundled_topologies):
        # etb is centrosymmetric: the six helices come in both hands. The
        # placement reflects the rod onto the opposite-hand runs, so the
        # built Zn helices split into +120 and -120 screws.
        from autografs.rod_build import _RodBuild, _select_runs

        etb = bundled_topologies["etb"]
        rod, linker = _etb_helical_rod(etb)
        build = _RodBuild(etb, rod, linker, _select_runs(etb, rod, True))
        assert build.n_rods == 6
        reflected = [spec["reflect"] for spec in build.rod_specs]
        # three helices of each hand -> three rods reflected, three not
        assert reflected.count(True) == 3
        assert reflected.count(False) == 3


class TestMixedRodMappings:
    """Mixed rod / finite mappings (#168). etb-e carries a rod run, a
    ditopic lateral orbit *and* a tetratopic one whose linkers bond to
    each other rather than to the rod - the shape every real rod MOF
    turned out to need (MOF-74's DOBDC is 4-connected, and no library
    net has polytopic laterals that touch only run nodes)."""

    @pytest.fixture(scope="class")
    def etbe_build(self, bundled_topologies):
        from autografs.rod_build import build_rod_framework

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        mapping = {s: ditopic for s in dit_slots} | {s: tetratopic for s in tet_slots}
        return etbe, build_rod_framework(etbe, rod, mapping)

    def test_builds_with_two_linker_species(self, etbe_build):
        etbe, built = etbe_build
        # six 3_1 -Zn-O(-C)2- rods of three repeats, 36 ditopic and 9
        # tetratopic linkers
        assert built.symbols.count("Zn") == 18
        assert built.symbols.count("O") == 18
        assert built.symbols.count("C") == 36 + 72 + 45
        assert len(built.slots) == 6 * 3 + 36 + 9
        assert set(built.slots.values()) == {"rod_etbe", "dit", "tet"}
        assert sorted(built.graph) == list(range(len(built)))
        # unlike the crowded etb fixture this one clears the default
        # contact gate as built, no relaxation needed
        assert built.min_contact() > 1.0

    def test_realizes_the_blueprint_net(self, etbe_build):
        from autografs.net import framework_quotient_edges, identify_net

        etbe, built = etbe_build
        built.verify_net(etbe)
        matches = identify_net(framework_quotient_edges(built), {"etb-e": etbe})
        assert matches == ["etb-e"]

    def test_linkers_bond_to_each_other(self, etbe_build):
        # the point of the generalized pairing: every ditopic linker
        # bridges a rod and a *tetratopic linker*, so 36 of the bonds
        # join two finite SBUs - bonds the old rod-to-linker bipartite
        # matching could not make at all
        _etbe, built = etbe_build
        sbu = {n: d["sbu"] for n, d in built.graph.nodes(data=True)}
        slot = {n: d["slot"] for n, d in built.graph.nodes(data=True)}
        inter = [
            frozenset((sbu[a], sbu[b]))
            for a, b in built.graph.edges()
            if slot[a] != slot[b]
        ]
        assert inter.count(frozenset({"dit", "tet"})) == 36
        assert inter.count(frozenset({"rod_etbe", "dit"})) == 36
        # the rod's own continuation is inter-slot too (repeat to repeat)
        assert inter.count(frozenset({"rod_etbe"})) == 6 * 3

    def test_mapping_can_be_keyed_by_slot_type(self, bundled_topologies):
        # the same build addressed by orbit rather than slot index, as
        # Autografs.build takes it
        from autografs.rod_build import build_rod_framework

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        by_type = {}
        for key, slots in etbe.mappings.items():
            if set(slots) <= set(dit_slots):
                by_type[key] = ditopic
            elif set(slots) <= set(tet_slots):
                by_type[key] = tetratopic
        assert len(by_type) == 2
        built = build_rod_framework(etbe, rod, by_type)
        built.verify_net(etbe)

    def test_uncovered_lateral_slot_rejected(self, bundled_topologies):
        from autografs.rod_build import build_rod_framework

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        partial = {s: ditopic for s in dit_slots[:-1]} | {
            s: tetratopic for s in tet_slots
        }
        with pytest.raises(Exception, match="No linker given for lateral slot"):
            build_rod_framework(etbe, rod, partial)

    def test_run_slot_cannot_be_mapped(self, bundled_topologies):
        from autografs.net import helical_runs
        from autografs.rod_build import build_rod_framework

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        on_a_run = helical_runs(etbe)[0].slots[0]
        mapping = (
            {s: ditopic for s in dit_slots}
            | {s: tetratopic for s in tet_slots}
            | {on_a_run: ditopic}
        )
        with pytest.raises(Exception, match="not a lateral slot"):
            build_rod_framework(etbe, rod, mapping)

    def test_rod_arm_count_comes_from_run_membership(self, bundled_topologies):
        # etb-e's node slots are 4-connected but the run consumes two of
        # those connections, so the rod needs exactly two arms - not
        # "degree - 2" by assumption but by counting the run's own edges
        from autografs.rod_build import build_rod_framework

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        mapping = {s: ditopic for s in dit_slots} | {s: tetratopic for s in tet_slots}
        rod.arms = rod.arms[:1]
        with pytest.raises(Exception, match="expects 2 lateral connections"):
            build_rod_framework(etbe, rod, mapping)


class TestMultiPoERuns:
    """Straight runs chaining several point-of-extension nodes per
    period (#168). 66 library nets do; their nodes hold one of the
    rod's chemical repeats each, so the blueprint period already holds
    k of them and the rod's own screw has to match the turn between
    consecutive nodes. cds is the smallest: two 4-connected nodes per
    period, 90 degrees apart."""

    @pytest.fixture(scope="class")
    def cds_build(self, bundled_topologies):
        from autografs.rod_build import build_rod_framework

        cds = bundled_topologies["cds"]
        rod, linker = _cds_multipoe_rod(cds)
        return cds, build_rod_framework(cds, rod, linker)

    def test_builds_and_realizes_cds(self, cds_build):
        from autografs.net import framework_quotient_edges, identify_net

        cds, built = cds_build
        # four repeats of a -Zn-O- 4_1 screw + one linker per lateral
        # slot per stacked period
        assert built.symbols.count("Zn") == 4
        assert built.symbols.count("O") == 4
        assert built.symbols.count("C") == 8
        assert len(built.slots) == 4 + 4
        assert sorted(built.graph) == list(range(len(built)))
        assert built.min_contact() > 1.0
        built.verify_net(cds)
        assert identify_net(framework_quotient_edges(built), {"cds": cds}) == ["cds"]

    def test_repeats_land_on_alternate_nodes(self, bundled_topologies):
        from autografs.rod_build import _RodBuild, _select_runs

        cds = bundled_topologies["cds"]
        rod, linker = _cds_multipoe_rod(cds)
        build = _RodBuild(cds, rod, linker, _select_runs(cds, rod, False)[0])
        assert build.nodes_per_period == 2
        # a 4_1 rod needs four repeats, so two periods are stacked
        assert (build.copies, build.n_repeats) == (2, 4)
        assert build.linker_copies == 2
        # repeat n fills the nth node along the axis, wrapping per period
        first, second = build.repeat_slot[0][:2]
        assert first != second
        assert build.repeat_slot == [[first, second, first, second]]

    def test_repeat_arithmetic(self):
        # one blueprint period holds nodes_per_period repeats; enough
        # periods are stacked to close the screw and reach two repeats
        from autografs.rod_build import _repeat_counts

        assert _repeat_counts(1, 1) == (2, 2)  # pcu: today's behaviour
        assert _repeat_counts(1, 2) == (2, 2)  # a 2_1 rod on pcu
        assert _repeat_counts(2, 1) == (1, 2)  # k=2: no supercell at all
        assert _repeat_counts(2, 4) == (2, 4)  # cds: a 4_1 rod over two
        assert _repeat_counts(3, 6) == (2, 6)
        assert _repeat_counts(4, 1) == (1, 4)
        assert _repeat_counts(3, 3) == (1, 3)  # a helical run's own period

    def test_run_node_detection(self, bundled_topologies):
        from autografs.rod_build import _run_nodes

        def analyse(name):
            topo = bundled_topologies[name]
            return _run_nodes(topo, _multipoe_run(topo))

        # cds turns 90 degrees per node, either sense (its arm pair is
        # centrosymmetric, so +90 and -90 both carry it over)
        assert analyse("cds").rotations == pytest.approx((90.0, 270.0))
        # kag's nodes keep their orientation: a screwless rod fits
        kag = analyse("kag")
        assert kag.even and 0.0 in kag.rotations
        # btu's nodes are not evenly spaced, cdl's do not share a turn
        assert not analyse("btu").even
        assert analyse("cdl").rotations == ()

    def test_uneven_nodes_rejected(self, bundled_topologies):
        # btu chains two nodes per period but not at equal spacing, and
        # a rod's chemical repeats only come at equal spacing
        from autografs.rod_build import build_rod_framework

        cds = bundled_topologies["cds"]
        rod, linker = _cds_multipoe_rod(cds)
        btu = bundled_topologies["btu"]
        with pytest.raises(Exception, match="not evenly spaced"):
            build_rod_framework(btu, rod, linker, run=_multipoe_run(btu))

    def test_unrelated_node_orientations_rejected(self, bundled_topologies):
        # cdl's four nodes per period turn 0, 90, 0, 90 degrees: no
        # single screw carries each onto the next
        from autografs.rod_build import build_rod_framework

        cds = bundled_topologies["cds"]
        rod, linker = _cds_multipoe_rod(cds)
        cdl = bundled_topologies["cdl"]
        with pytest.raises(Exception, match="constant rotation"):
            build_rod_framework(cdl, rod, linker, run=_multipoe_run(cdl))

    def test_rod_screw_must_match_the_runs_turn(self, bundled_topologies):
        # a screwless rod cannot fill nodes that turn 90 degrees apart
        from autografs.rod_build import build_rod_framework

        cds = bundled_topologies["cds"]
        rod, linker = _cds_multipoe_rod(cds)
        rod.repeat.screw_order = 1
        rod.repeat.screw_angle = 0.0
        with pytest.raises(Exception, match="per repeat but this run"):
            build_rod_framework(cds, rod, linker, run=_multipoe_run(cds))

    def test_a_screwless_rod_takes_another_run(self, bundled_topologies):
        # cds also carries two one-node runs; a rod that cannot fill the
        # two-node one is offered those instead of being refused
        from autografs.rod_build import _node_slots, _select_runs

        cds = bundled_topologies["cds"]
        rod, _linker = _cds_multipoe_rod(cds)
        rod.repeat.screw_order = 1
        rod.repeat.screw_angle = 0.0
        chosen = _select_runs(cds, rod, False)
        assert len(_node_slots(cds, chosen[0])) == 1

    def test_single_node_runs_are_unchanged(self, mofgen):
        # the pcu path keeps stacking two periods for two repeats
        from autografs.rod_build import _RodBuild, _select_runs

        result = mofgen.harvest([_rod_pillar_structure(1)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        pcu = mofgen.topologies["pcu"]
        build = _RodBuild(pcu, rod, linker, _select_runs(pcu, rod, False)[0])
        assert build.nodes_per_period == 1
        assert (build.copies, build.n_repeats, build.linker_copies) == (2, 2, 2)


class TestWovenMultiAxisBuild:
    """Woven (multi-axis) rod packings (#168 item 2). bmn spirals 4_1
    along all three cubic axes at once - six helices, two per axis,
    covering every node slot. Each axis is pinned by the same rod, so
    the cell is fully determined and the placement freedoms are per
    axis: one rotation and one axial phase each."""

    @pytest.fixture(scope="class")
    def woven(self, bundled_topologies):
        from autografs.rod_build import build_rod_framework

        bmn = bundled_topologies["bmn"]
        rod, linker = _bmn_woven_rod(bmn)
        return bmn, build_rod_framework(bmn, rod, linker)

    def test_rods_are_placed_on_every_axis(self, bundled_topologies):
        from autografs.rod_build import _RodBuild, _select_runs

        bmn = bundled_topologies["bmn"]
        rod, linker = _bmn_woven_rod(bmn)
        runs = _select_runs(bmn, rod, True)
        assert len(runs) == 6
        assert {run.direction for run in runs} == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}
        build = _RodBuild(bmn, rod, linker, runs)
        assert build.n_families == 3
        assert build.n_rods == 6
        # one rotation + one axial phase per axis, on top of the scale
        assert len(build.initial_guess()) == 1 + 2 * 3

    def test_every_axis_is_pinned_by_the_rod(self, woven):
        bmn, built = woven
        a, b, c = built.structure.lattice.abc
        # every axis carries n_repeats (4) chemical repeats of the same
        # rod, so the cubic cell is fully determined - nothing is left
        # for the in-plane scale of a single-axis build to vary
        assert a == pytest.approx(b) == pytest.approx(c)
        assert a == pytest.approx(bmn.cell.abc[0] * 6.53)

    def test_woven_build_realizes_bmn(self, woven):
        from autografs.net import framework_quotient_edges, identify_net

        bmn, built = woven
        # six -Zn-O- helices of four repeats + twelve ditopic linkers
        assert built.symbols.count("Zn") == 24
        assert built.symbols.count("O") == 24
        assert built.symbols.count("C") == 24
        assert len(built.slots) == 6 * 4 + 12
        assert sorted(built.graph) == list(range(len(built)))
        assert built.min_contact() > 1.0
        built.verify_net(bmn)
        assert identify_net(framework_quotient_edges(built), {"bmn": bmn}) == ["bmn"]

    def test_runs_of_different_periods_are_not_woven(self, bundled_topologies):
        # bbe spirals 2_1 along a and b, but with different periods; one
        # rod cannot pin both axes to the same length, so only the
        # matching set is taken and the rest stay lateral
        from autografs.net import helical_runs
        from autografs.rod_build import _select_runs

        bbe = bundled_topologies["bbe"]
        periods = {round(r.period, 4) for r in helical_runs(bbe)}
        assert len(periods) > 1
        rod, _linker = _etb_helical_rod(bundled_topologies["etb"])
        rod.repeat.screw_order = 2
        rod.repeat.screw_angle = 180.0
        chosen = _select_runs(bbe, rod, True)
        assert len({round(run.period, 4) for run in chosen}) == 1


class TestAxisMultipleRuns:
    """Runs that close only after several cells along their axis (#173).

    A helical channel whose screw does not bring it back onto itself in
    one cell closes on a direction like ``(0, 0, 2)``. It is still
    axis-parallel - nothing about the cell parametrization changes - but
    the pinned parameter is the run period *divided by* that multiple,
    because one cell holds several interleaved passes of the same rod
    rather than a single pass. Thirteen library nets carry such a run;
    for seven of them it is the channel's only description, and twt is
    the smallest (fnt, uom, uoo, fne, src and twt-e are the rest)."""

    @pytest.fixture(scope="class")
    def twt_build(self, bundled_topologies):
        from autografs.rod_build import build_rod_framework

        twt = bundled_topologies["twt"]
        rod, linker = _twt_axis_multiple_rod(twt)
        return twt, rod, build_rod_framework(twt, rod, linker)

    def test_run_axis_reads_the_multiple(self, bundled_topologies):
        from autografs.net import helical_runs
        from autografs.rod_build import _run_axis

        twt = bundled_topologies["twt"]
        run = next(r for r in helical_runs(twt) if r.screw_order == 6)
        assert run.direction == (0, 0, 2)
        assert _run_axis(run) == (2, 2)
        # the ordinary case is unchanged: multiple one along its axis
        etb = bundled_topologies["etb"]
        assert {_run_axis(r) for r in helical_runs(etb)} == {(2, 1)}
        # and mdf carries channels closing on three cells along c,
        # alongside separate single-cell ones
        mdf = bundled_topologies["mdf"]
        assert {_run_axis(r) for r in helical_runs(mdf)} == {(2, 1), (2, 3)}

    def test_a_diagonal_has_no_cell_axis(self, bundled_topologies):
        # the other #173 case: a diagonal run follows no cell row at all,
        # so it reports None and takes the stretched-cell path instead
        from autografs.rod_build import _run_axis

        bcu = bundled_topologies["bcu"]
        assert _run_axis(_diagonal_run(bcu)) == (None, 1)

    def test_builds_and_realizes_twt(self, twt_build):
        from autografs.net import framework_quotient_edges, identify_net

        twt, _rod, built = twt_build
        # six repeats of the -Zn-O- 6_1 helix + one linker per lateral slot
        assert built.symbols.count("Zn") == 6
        assert built.symbols.count("O") == 6
        assert built.symbols.count("C") == 6
        assert len(built.slots) == 6 + 3
        assert sorted(built.graph) == list(range(len(built)))
        assert built.min_contact() > 1.0
        built.verify_net(twt)
        assert identify_net(framework_quotient_edges(built), {"twt": twt}) == ["twt"]

    def test_axis_pin_is_divided_by_the_multiple(self, twt_build):
        twt, rod, built = twt_build
        c = built.structure.lattice.abc[2]
        # six chemical repeats span one *run period*, which is two cells
        assert c == pytest.approx(6 * rod.repeat.repeat_length / 2)
        # pinning the period straight onto the parameter (the pre-#173
        # arithmetic) would have doubled it
        assert c != pytest.approx(6 * rod.repeat.repeat_length)
        # and the pinned cell is the blueprint's, uniformly scaled
        assert c == pytest.approx(twt.cell.abc[2] * 6.0)

    def test_repeats_interleave_within_one_cell(self, twt_build):
        # the point of the divided pin: the six repeats are laid down
        # over two cells' worth of rod, so inside the single pinned cell
        # they show up as two passes of three, sharing heights but half a
        # turn apart - which is exactly why the run closes on 2c and not
        # on c, and why the two passes are not periodic images
        _twt, rod, built = twt_build
        cell = np.asarray(built.cell)
        c = built.structure.lattice.abc[2]
        axis_hat = cell[2] / np.linalg.norm(cell[2])
        centers = {}
        for _node, data in built.graph.nodes(data=True):
            if data["sbu"] == rod.name and data["symbol"] == "Zn":
                centers[data["slot"]] = np.asarray(data["coord"])
        assert sorted(centers) == list(range(6))
        positions = np.array([centers[s] for s in range(6)])
        heights = positions @ axis_hat

        # consecutive repeats step one chemical repeat up, six of them
        # spanning the whole two-cell run period
        assert np.diff(heights) == pytest.approx(rod.repeat.repeat_length, abs=1e-6)
        assert heights[-1] - heights[0] == pytest.approx(
            2 * c - rod.repeat.repeat_length
        )

        # three heights in the cell, each holding two repeats
        wrapped = np.round(heights % c, 6)
        assert len(set(wrapped)) == 3
        # the pair sharing a height is half a turn apart about the axis,
        # so neither is the other's periodic image. Azimuths are taken
        # about the helix's own axis line - the perpendicular centroid
        # of its repeats, which is where a screw's axis has to sit
        perpendicular = positions - np.outer(heights, axis_hat)
        perpendicular = perpendicular - perpendicular.mean(axis=0)
        e1 = perpendicular[0] / np.linalg.norm(perpendicular[0])
        e2 = np.cross(axis_hat, e1)
        azimuth = np.degrees(np.arctan2(perpendicular @ e2, perpendicular @ e1))
        for k in range(3):
            gap = abs(azimuth[k] - azimuth[k + 3]) % 360.0
            assert min(gap, 360.0 - gap) == pytest.approx(180.0, abs=1e-3)

    def test_straight_run_across_several_cells_refused(self, mofgen):
        # no library net has one (every axis-multiple run is helical),
        # and the straight path supercells whole blueprint periods, so
        # such a run is refused rather than silently mis-built
        import dataclasses

        from autografs.net import axial_runs
        from autografs.rod_build import build_rod_framework

        result = mofgen.harvest([_rod_pillar_structure(1)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        pcu = mofgen.topologies["pcu"]
        run = axial_runs(pcu)[0]
        doubled = dataclasses.replace(
            run,
            direction=tuple(2 * d for d in run.direction),
            period=2 * run.period,
        )
        with pytest.raises(Exception, match="closes on 2 cells"):
            build_rod_framework(pcu, rod, linker, run=doubled)


class TestDiagonalRuns:
    """Runs along a lattice diagonal (#173).

    A diagonal run's period is ``|direction @ cell|`` - a *combination*
    of cell parameters, not one of them - so the pin cannot be
    substituted into a cell row the way an axis-parallel one is.
    Instead the whole cell is stretched along the run's own direction to
    the pinned length, leaving one free scale perpendicular to it. That
    lowers the cell's symmetry, which is right: a rod running down one
    body diagonal of bcu genuinely singles that diagonal out.

    bcu is the smallest clean case - eight-connected nodes, two per run
    period so no supercell is needed, six ditopic laterals."""

    @pytest.fixture(scope="class")
    def bcu_build(self, bundled_topologies):
        from autografs.rod_build import build_rod_framework

        bcu = bundled_topologies["bcu"]
        rod, linker = _bcu_diagonal_rod(bcu)
        return bcu, rod, build_rod_framework(bcu, rod, linker)

    def test_builds_and_realizes_bcu(self, bcu_build):
        from autografs.net import framework_quotient_edges, identify_net

        bcu, _rod, built = bcu_build
        # two repeats of the -Zn-O- chain + one linker per lateral slot
        assert built.symbols.count("Zn") == 2
        assert built.symbols.count("O") == 2
        assert built.symbols.count("C") == 12
        assert len(built.slots) == 2 + 6
        assert sorted(built.graph) == list(range(len(built)))
        assert built.min_contact() > 1.0
        built.verify_net(bcu)
        assert identify_net(framework_quotient_edges(built), {"bcu": bcu}) == ["bcu"]

    def test_the_pin_holds_at_every_scale(self, bundled_topologies):
        # the defining property of the diagonal map: the free scale can
        # do what it likes perpendicular to the run, but |direction @
        # cell| stays exactly the rod's length, and the run direction
        # itself never moves (the transverse frame depends on it)
        from autografs.rod_build import _RodBuild, _run_direction

        bcu = bundled_topologies["bcu"]
        rod, linker = _bcu_diagonal_rod(bcu)
        run = _diagonal_run(bcu)
        build = _RodBuild(bcu, rod, linker, run)
        assert build.families[0]["axis_index"] is None
        direction = np.asarray(run.direction, dtype=float)
        for scale in (0.5, 1.0, 2.0, 7.5):
            cell = build.cell(scale)
            assert np.linalg.norm(direction @ cell) == pytest.approx(build.axis_length)
            assert _run_direction(run, cell) == pytest.approx(build.axis_hat)

    def test_the_cell_is_stretched_along_the_run(self, bcu_build):
        # bcu's blueprint is cubic; pinning one body diagonal to the
        # rod's length while the rest scales freely makes it
        # rhombohedral. A single isotropic scale could not have done it
        _bcu, rod, built = bcu_build
        angles = np.asarray(built.structure.lattice.angles)
        assert np.abs(angles - 90.0).max() > 0.1
        # and the pinned quantity is the rod's own length
        period = np.linalg.norm(
            np.asarray(_diagonal_run(_bcu).direction, dtype=float) @ built.cell
        )
        assert period == pytest.approx(2 * rod.repeat.repeat_length)

    def test_supercell_along_a_diagonal_refused(self, mofgen, bundled_topologies):
        # hxl's diagonal run carries a single node per period, so a rod
        # would need two periods stacked - a supercell *transformation*
        # along the diagonal, not the axis path's row scale
        from autografs.rod_build import build_rod_framework

        result = mofgen.harvest([_rod_pillar_structure(1)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        hxl = bundled_topologies["hxl"]
        with pytest.raises(Exception, match="supercell transformation"):
            build_rod_framework(hxl, rod, linker, run=_diagonal_run(hxl))

    def test_axis_and_diagonal_runs_cannot_be_mixed(self, bundled_topologies):
        # a diagonal pin stretches the whole cell along its own
        # direction, so it cannot also leave a cell row free for an
        # axis-parallel family to pin
        from autografs.net import axial_runs
        from autografs.rod_build import _RodBuild

        ccu = bundled_topologies["ccu"]
        runs = axial_runs(ccu)
        axis = next(r for r in runs if np.count_nonzero(r.direction) == 1)
        diagonal = next(r for r in runs if np.count_nonzero(r.direction) > 1)
        rod, linker = _bcu_diagonal_rod(bundled_topologies["bcu"])
        with pytest.raises(Exception, match="mix cell-axis and diagonal"):
            _RodBuild(ccu, rod, linker, [axis, diagonal])


class TestEmptyLateralSlots:
    """Contracted (empty) lateral slots (#168). A real MOF-74 bonds its
    metal-oxo rod straight onto the 4-connected DOBDC, while the
    blueprint (etb-e) decorates that edge with a 2-connected slot the
    structure has no unit for. Mapping such a slot to None leaves it
    empty and bonds its two neighbours directly."""

    @pytest.fixture(scope="class")
    def etbe_build(self, bundled_topologies):
        from autografs.rod_build import build_rod_framework

        etbe = bundled_topologies["etb-e"]
        rod, _none, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(
            etbe, scale=4.478, empty_decorations=True
        )
        mapping = dict.fromkeys(dit_slots) | {s: tetratopic for s in tet_slots}
        return etbe, dit_slots, build_rod_framework(etbe, rod, mapping)

    def test_builds_without_the_decorations(self, etbe_build):
        etbe, dit_slots, built = etbe_build
        # six rods of three repeats + nine tetratopic linkers, and
        # nothing at all on the 36 decoration slots
        assert set(built.slots.values()) == {"rod_etbe", "tet"}
        assert len(built.slots) == 6 * 3 + 9
        assert built.symbols.count("Zn") == 18
        assert sorted(built.graph) == list(range(len(built)))
        assert built.min_contact() > 1.0
        assert built.graph.graph["rod_empty_slots"] == sorted(dit_slots)

    def test_rod_bonds_the_polytopic_linker_directly(self, etbe_build):
        _etbe, _dit, built = etbe_build
        sbu = {n: d["sbu"] for n, d in built.graph.nodes(data=True)}
        slot = {n: d["slot"] for n, d in built.graph.nodes(data=True)}
        inter = [
            frozenset((sbu[a], sbu[b]))
            for a, b in built.graph.edges()
            if slot[a] != slot[b]
        ]
        # 18 node repeats x 2 lateral arms, straight onto the linkers
        assert inter.count(frozenset({"rod_etbe", "tet"})) == 36
        assert inter.count(frozenset({"tet"})) == 0

    def test_verification_contracts_the_empty_slots(self, etbe_build):
        etbe, _dit, built = etbe_build
        # the blueprint's own decorations are contracted away before the
        # comparison, so the build still verifies against etb-e
        built.verify_net(etbe)

    def test_empty_slots_survive_save_and_supercell(self, etbe_build, tmp_path):
        from autografs.framework import Framework

        etbe, dit_slots, built = etbe_build
        path = built.save(tmp_path / "rod.json")
        reloaded = Framework.load(path)
        assert reloaded.graph.graph["rod_empty_slots"] == sorted(dit_slots)
        assert reloaded.is_rod
        supercell = built.supercell((2, 1, 1))
        assert supercell.graph.graph["rod_empty_slots"] == sorted(dit_slots)

    def test_polytopic_slot_cannot_be_emptied(self, bundled_topologies):
        # emptying a slot bonds its two neighbours; a 4-connected slot
        # has no such pass-through
        from autografs.rod_build import build_rod_framework

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, _tet, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        mapping = {s: ditopic for s in dit_slots} | dict.fromkeys(tet_slots)
        with pytest.raises(Exception, match="only a 2-connected slot"):
            build_rod_framework(etbe, rod, mapping)


class TestRodEditingGuards:
    """Rod Stage C4: tag/anchor-based edits refuse rod frameworks."""

    @pytest.fixture(scope="class")
    def rod_framework(self, mofgen):
        from autografs.rod_build import build_rod_framework

        result = mofgen.harvest([_rod_pillar_structure(1)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        return build_rod_framework(mofgen.topologies["pcu"], rod, linker)

    def test_is_rod_flag(self, rod_framework, mofgen):
        assert rod_framework.is_rod is True
        # a normal finite build is not a rod
        pcu = mofgen.topologies["pcu"]
        mappings = {}
        for key in pcu.mappings:
            conn = len(key.atoms.indices_from_symbol("X"))
            mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
        assert mofgen.build(pcu, mappings=mappings).is_rod is False

    def test_defects_refused(self, rod_framework):
        with pytest.raises(ValueError, match="rod framework"):
            rod_framework.defects(fraction=0.1, seed=1)

    def test_rotate_refused(self, rod_framework):
        with pytest.raises(ValueError, match="rod framework"):
            rod_framework.rotate(0, 0.5)

    def test_flip_refused(self, rod_framework):
        with pytest.raises(ValueError, match="rod framework"):
            rod_framework.flip(0)

    def test_functionalize_refused_on_rod_atoms(self, rod_framework):
        # rod atoms stay refused; lateral linkers are allowed since
        # test_rod_postbuild (terminal-atom replacement needs no tags)
        with pytest.raises(ValueError, match="rod framework"):
            rod_framework.functionalize(0, "CH3")

    def test_supercell_allowed_and_marker_preserved(self, rod_framework):
        # supercell is a valid graph op on a rod (it extends the rod);
        # the marker must follow so the guards still apply afterwards
        sc = rod_framework.supercell((1, 1, 2))
        assert len(sc) == 2 * len(rod_framework)
        assert sc.min_contact() > 1.0
        assert sc.is_rod is True
        with pytest.raises(ValueError, match="rod framework"):
            sc.defects(fraction=0.1, seed=1)

    def test_marker_survives_save_load(self, rod_framework, tmp_path):
        from autografs.framework import Framework

        path = rod_framework.save(tmp_path / "rod.json.gz")
        loaded = Framework.load(path)
        assert loaded.is_rod is True
        with pytest.raises(ValueError, match="rod framework"):
            loaded.flip(0)


class TestHelicalRodFixture:
    """The synthetic 2_1-screw rod (MOF-74 class): full deconstruct path."""

    def _canonical(self, mofgen, n_repeats=2):
        result = mofgen.deconstruct(_helical_rod_structure(n_repeats))
        assert len(result.rod_units) == 1
        return canonical_rod(result.structure, result.rod_units[0])

    def test_screw_recovered(self, mofgen):
        rep = self._canonical(mofgen)
        assert rep.screw_order == 2
        assert abs(rep.screw_angle) == pytest.approx(180.0, abs=1.0)
        assert rep.formula == "OZn"

    def test_supercell_dedupes_with_base(self, mofgen):
        # a 4-repeat cell is a supercell of the 2-repeat helical rod;
        # both canonicalize to the same chemical repeat and match
        base = self._canonical(mofgen, 2)
        big = self._canonical(mofgen, 4)
        assert big.screw_order == 4
        assert base.matches(big)

    def test_forward_build_applies_the_screw(self, mofgen):
        # forward building places n_repeats = screw_order copies, each
        # rotated by n*screw about the axis, so the built framework is a
        # genuine 2_1 helix that round-trips to the same rod identity.
        # min_distance is relaxed: the synthetic fixture's two tilted
        # pyrazines crowd on the small pcu cell (a real helical MOF is
        # roomier; relax() cleans the geometry) - the topology is right.
        from autografs.rod_build import build_rod_framework

        result = mofgen.harvest([_helical_rod_structure()])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        built = build_rod_framework(
            mofgen.topologies["pcu"], rod, linker, min_distance=None
        )
        # two chemical repeats along c (screw order 2), Zn2 O2
        assert built.symbols.count("Zn") == 2
        assert built.symbols.count("O") == 2
        # the O atoms spiral: their transverse positions are on opposite
        # sides of the axis (a 180 degree screw), not stacked
        o_coords = built.cart_coords[
            [i for i, s in enumerate(built.symbols) if s == "O"]
        ]
        axis = built.cell[2] / np.linalg.norm(built.cell[2])
        perp = o_coords - np.outer(o_coords @ axis, axis)
        perp -= perp.mean(axis=0)
        assert float(perp[0] @ perp[1]) < 0  # opposite transverse sides

        deconstructed = mofgen.deconstruct(built.structure)
        assert deconstructed.net_candidates == ["pcu"]
        rebuilt = canonical_rod(deconstructed.structure, deconstructed.rod_units[0])
        assert rebuilt.screw_order == 2
        assert abs(rebuilt.screw_angle) == pytest.approx(180.0, abs=1.0)
        assert rod.repeat.matches(rebuilt)

    def test_straight_still_builds_cleanly(self, mofgen):
        # regression: the screw machinery leaves straight rods (screw 0
        # -> pure translation) untouched - they pass the default gate
        from autografs.rod_build import build_rod_framework

        result = mofgen.harvest([_rod_pillar_structure(1)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        built = build_rod_framework(mofgen.topologies["pcu"], rod, linker)
        assert built.min_contact() > 1.0

    def test_harvest_keeps_helical_and_straight_apart(self, mofgen):
        # the straight pillar and the helical screw rod are different
        # building units even though both are -Zn-O- (OZn)
        result = mofgen.harvest([_rod_pillar_structure(1), _helical_rod_structure()])
        assert sorted(result.rods) == ["rod_OZn", "rod_OZn_2"]
        straight, helical = (
            result.rods["rod_OZn"],
            result.rods["rod_OZn_2"],
        )
        # whichever is which, one is straight and one is the 2_1 screw
        angles = sorted(abs(r.repeat.screw_angle) for r in (straight, helical))
        assert angles[0] == pytest.approx(0.0, abs=1.0)
        assert angles[1] == pytest.approx(180.0, abs=1.0)
        assert not straight.repeat.matches(helical.repeat)


class TestForwardUnwrap:
    """The monotonic-forward unwrap in _local_positions underpins
    helical bond recording (rod Stage C / #158)."""

    def test_helix_lays_out_monotonically(self, mofgen):
        # a 2_1 screw rod's atoms unwrap in increasing axial order,
        # not folded back next to the anchor by min-image
        import numpy as np

        from autografs.rods import _local_positions

        result = mofgen.deconstruct(_helical_rod_structure())
        rod = result.rod_units[0]
        pos = _local_positions(
            result.structure, rod.atom_indices, rod.atom_indices[0], rod.internal_bonds
        )
        z = np.sort(pos[:, 2])
        assert np.allclose(z, [0.0, 1.95, 3.9, 5.85], atol=0.05)

    def test_helical_fragment_has_clean_bonds(self, mofgen):
        # the payoff: the helical rod's template bond graph is the
        # clean -Zn-O- chain, so the fragment is build-ready
        frag = self._fragment(mofgen)
        assert len(frag.bonds) == 2
        assert sorted(m for _, _, m in frag.bonds) == [-1, 0]

    def test_no_bond_graph_falls_back(self, mofgen):
        # without internal_bonds the unwrap reverts to min-image
        # (thin-rod behaviour) and still produces a usable frame
        import numpy as np

        from autografs.rods import _local_positions

        result = mofgen.deconstruct(_rod_pillar_structure())
        rod = result.rod_units[0]
        with_bonds = _local_positions(
            result.structure, rod.atom_indices, rod.atom_indices[0], rod.internal_bonds
        )
        without = _local_positions(
            result.structure, rod.atom_indices, rod.atom_indices[0], None
        )
        # the straight pillar is thin: both routes agree
        assert np.allclose(with_bonds, without, atol=1e-6)

    def _fragment(self, mofgen):
        from autografs.rods import rod_fragment

        result = mofgen.deconstruct(_helical_rod_structure())
        return rod_fragment(result.structure, result.rod_units[0])


class TestRodEmbeddingRelaxation:
    """Embedding relaxation for the rod path (#189 / #174).

    Only the *lateral* slots are freed, and that restriction is forced
    rather than chosen: a helical run's axis is a screw axis of the net,
    so it is a symmetry element and cannot move; a run node's remaining
    freedom is the helix radius, which a rigid harvested rod cannot
    follow (placement reads its azimuth and height only); and a run's
    edge centers are contracted into the rod. The laterals are what is
    left, and they are where #174 was measured wrong on MOF-74.
    """

    def test_only_lateral_orbits_are_freed(self, bundled_topologies):
        """etb-e's blueprint carries free run-node and run-edge orbits
        too; the rod build must expose only the lateral ones."""
        from autografs.rod_build import _RodBuild, _select_runs, _validate_linkers
        from autografs.symmetry import orbit_displacements

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        mapping = {s: ditopic for s in dit_slots} | {s: tetratopic for s in tet_slots}
        per_slot = _validate_linkers(
            etbe, mapping, sorted(dit_slots) + sorted(tet_slots)
        )
        runs = _select_runs(etbe, rod, True)

        build = _RodBuild(etbe, rod, per_slot, runs, relax_embedding=True)

        # the whole blueprint has more freedom than the rod path can use
        assert orbit_displacements(etbe).n_free > build.n_slot_free
        assert build.n_slot_free == 3
        # and the parameter vector grew by exactly that much
        assert len(build.initial_guess()) == 1 + 2 * build.n_families + 3

    def test_the_new_parameters_are_not_flat(self, bundled_topologies):
        """A freed parameter the objective cannot see would be a
        wandering direction for Nelder-Mead, not a degree of freedom."""
        from autografs.rod_build import _RodBuild, _select_runs, _validate_linkers

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        mapping = {s: ditopic for s in dit_slots} | {s: tetratopic for s in tet_slots}
        per_slot = _validate_linkers(
            etbe, mapping, sorted(dit_slots) + sorted(tet_slots)
        )
        build = _RodBuild(
            etbe, rod, per_slot, _select_runs(etbe, rod, True), relax_embedding=True
        )

        start = build.initial_guess()
        base = build.objective(start)
        for k in range(build.n_slot_free):
            moved = start.copy()
            moved[1 + 2 * build.n_families + k] += 0.3
            assert abs(build.objective(moved) - base) > 1e-6

    def test_relaxation_closes_a_mismatched_linker(self, bundled_topologies):
        """The #174 situation: a linker whose span does not suit the
        idealized node-to-linker proportion. Freeing the lateral slots
        must close the bonds better than the cell alone can."""
        import numpy as np
        from scipy.optimize import minimize

        from autografs.rod_build import _RodBuild, _select_runs, _validate_linkers

        etbe = bundled_topologies["etb-e"]
        rod, ditopic, tetratopic, dit_slots, tet_slots = _etbe_mixed_mapping(etbe)
        # stretch the ditopic linker so the ideal separation misfits it
        stretched = ditopic.copy()
        coords = np.asarray(stretched.atoms.cart_coords)
        center = coords.mean(axis=0)
        stretched.atoms = type(stretched.atoms)(
            stretched.atoms.species,
            center + (coords - center) * 1.25,
            site_properties=stretched.atoms.site_properties,
        )
        stretched._clear_geometry_caches()

        worst = {}
        for label, relax in (("default", False), ("relaxed", True)):
            mapping = {s: stretched for s in dit_slots} | {
                s: tetratopic for s in tet_slots
            }
            per_slot = _validate_linkers(
                etbe, mapping, sorted(dit_slots) + sorted(tet_slots)
            )
            build = _RodBuild(
                etbe,
                rod,
                per_slot,
                _select_runs(etbe, rod, True),
                relax_embedding=relax,
            )
            result = minimize(
                build.objective,
                build.initial_guess(),
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000},
            )
            scale, theta, z0 = build.unpack(result.x)
            placed = build.evaluate(
                scale, theta, z0, shifts=build.lateral_shifts(result.x)
            )
            worst[label] = float(placed["residuals"].max())

        assert worst["relaxed"] < 0.5 * worst["default"]

    def test_pinned_laterals_build_identically(self, bundled_topologies):
        """etb's laterals are symmetry-pinned (its free orbits are all
        run slots), so the flag must be a no-op there - the rod mirror
        of the finite pipeline's pinned-net guarantee."""
        import numpy as np

        from autografs.rod_build import build_rod_framework

        etb = bundled_topologies["etb"]
        rod, linker = _etb_helical_rod(etb)
        default = build_rod_framework(etb, rod, linker, min_distance=None)
        relaxed = build_rod_framework(
            etb, rod, linker, min_distance=None, relax_embedding=True
        )

        assert np.allclose(relaxed.cell, default.cell, atol=1e-9)
        for node in default.graph:
            np.testing.assert_allclose(
                relaxed.graph.nodes[node]["coord"],
                default.graph.nodes[node]["coord"],
                atol=1e-9,
            )


class TestSingleUnitContact:
    """A build can legitimately place exactly one unit: one rod on a
    net whose every lateral slot is emptied (#168/#179). There is then
    no inter-unit pair to measure, and the contact must report the
    "nothing within reach" convention rather than reducing over an
    empty array."""

    def test_no_inter_unit_pair_reports_inf(self, mofgen):
        from autografs.rod_build import _RodBuild, _select_runs

        result = mofgen.harvest([_rod_pillar_structure(1)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        pcu = mofgen.topologies["pcu"]
        build = _RodBuild(pcu, rod, linker, _select_runs(pcu, rod, False)[0])
        assert build.n_rods == 1
        placed = build.evaluate(*build.unpack(build.initial_guess()))
        # the all-lateral-slots-empty case: nothing but the rod is placed
        placed["placements"] = []
        assert build.min_inter_unit_contact(placed) == math.inf

    def test_two_units_still_measure_a_contact(self, mofgen):
        from autografs.rod_build import _RodBuild, _select_runs

        result = mofgen.harvest([_rod_pillar_structure(1)])
        rod = result.rods["rod_OZn"]
        linker = result.fragments[
            next(n for n, k in result.kinds.items() if k == "linker")
        ]
        pcu = mofgen.topologies["pcu"]
        build = _RodBuild(pcu, rod, linker, _select_runs(pcu, rod, False)[0])
        placed = build.evaluate(*build.unpack(build.initial_guess()))
        assert placed["placements"]
        assert math.isfinite(build.min_inter_unit_contact(placed))


class TestMergedPoeMaps:
    """The grouped points-of-extension convention (fallback tier).

    A paddlewheel-chain rod carries several cut atoms at one axial
    height; O'Keeffe counts them as one point of extension, the
    per-atom convention as several. The grouped maps must cluster by
    height, fold a cluster straddling the repeat boundary back one
    generator, and keep the chain-plus-wrap link structure.
    """

    @staticmethod
    def _maps(heights, repeat=10.0):
        from autografs.deconstruct import _merged_poe_maps

        lattice = np.diag([repeat, repeat, repeat])
        frac = np.array([[0.0, 0.0, z / repeat] for z in heights])
        order = sorted(range(len(heights)), key=lambda i: heights[i])
        rod = RodUnit(
            atom_indices=list(range(len(heights))),
            axis=np.array([0.0, 0.0, 1.0]),
            repeat_length=repeat,
            generator=(0, 0, 1),
            poe_indices=order,
            n_connections=len(heights),
            cut_vectors=[],
            internal_bonds=[],
        )
        unwraps = [{i: np.zeros(3) for i in range(len(heights))}]
        return _merged_poe_maps(frac, lattice, unwraps, [rod], [0], next_vertex=1)

    def test_same_height_atoms_share_a_vertex(self):
        vertex, _images, links = self._maps([1.0, 1.2, 6.0, 6.1])
        assert vertex[0] == vertex[1]
        assert vertex[2] == vertex[3]
        assert vertex[0] != vertex[2]
        # two groups: one intra-cell link plus the wrap link
        voltages = sorted(tuple(int(x) for x in v) for _a, _b, v in links)
        assert voltages == [(0, 0, 0), (0, 0, 1)]

    def test_wraparound_cluster_folds_back(self):
        vertex, _images, links = self._maps([0.1, 5.0, 9.8])
        # 9.8 sits within tolerance of 0.1 one repeat up: same vertex
        assert vertex[2] == vertex[0]
        assert vertex[1] != vertex[0]
        assert len(set(vertex.values())) == 2

    def test_single_group_becomes_a_self_loop(self):
        vertex, _images, links = self._maps([2.0, 2.3])
        assert len(set(vertex.values())) == 1
        (a, b, voltage) = links[0]
        assert a == b
        assert tuple(int(x) for x in voltage) == (0, 0, 1)


class TestRodNetCompatibility:
    """#214: identification must not offer nets a rod cannot occupy.

    A rod framework's quotient graph carries no blueprint edge centers,
    so it matches on the contracted points-of-extension tier, which
    compares connectivity alone. The rod's screw - the property that
    decides whether it fits a channel - is discarded before the
    comparison. Over CoRE MOF that put 17 of 21 structures assigned
    ``etb`` (3_1 channels) in space groups with no three-fold axis, one
    of them P1.
    """

    def test_straight_rod_is_refused_by_a_helical_net(self, bundled_topologies):
        """etb's channels are 3_1 helices; a screwless rod cannot fill
        one, and this is the check identification was missing."""
        from autografs.rod_build import rod_fits_topology

        etb = bundled_topologies["etb"]
        assert not rod_fits_topology(etb, screw_order=1, screw_angle=0.0)

    def test_matching_helical_rod_is_accepted(self, bundled_topologies):
        """The same net accepts the 3_1 rod it was built for."""
        from autografs.rod_build import rod_fits_topology

        etb = bundled_topologies["etb"]
        assert rod_fits_topology(etb, screw_order=3, screw_angle=120.0)
        # handedness is per rod, so the mirror-image screw fits too
        assert rod_fits_topology(etb, screw_order=3, screw_angle=-120.0)

    def test_wrong_screw_order_is_refused(self, bundled_topologies):
        """A 4_1 rod does not fit a 3_1 channel."""
        from autografs.rod_build import rod_fits_topology

        assert not rod_fits_topology(
            bundled_topologies["etb"], screw_order=4, screw_angle=90.0
        )

    def test_straight_rod_accepted_by_a_straight_net(self, bundled_topologies):
        """The filter must not reject what does fit: pcu carries
        straight axial runs and hosts a screwless rod."""
        from autografs.rod_build import rod_fits_topology

        assert rod_fits_topology(
            bundled_topologies["pcu"], screw_order=1, screw_angle=0.0
        )

    def test_turning_multinode_straight_run_accepts_matching_screw(
        self, bundled_topologies
    ):
        """The filter must agree with the builder on cds-class nets.

        cds carries no helical run (its nodes sit on the axis, so a
        positional screw fit is degenerate) but chains two 4-connected
        nodes per period turned 90 degrees apart, and _select_runs
        accepts - and validates - a 4_1 rod on that straight run. An
        earlier filter refused every straight run at screw order > 2,
        so a real 4_1-rod material correctly identified as cds would
        have been reported as having no rod-compatible net.
        """
        from autografs.rod_build import rod_fits_topology

        cds = bundled_topologies["cds"]
        assert rod_fits_topology(cds, screw_order=4, screw_angle=90.0)
        # the same run does not host a screw its node turn cannot match
        assert not rod_fits_topology(cds, screw_order=6, screw_angle=60.0)

    def test_single_node_straight_run_refuses_high_screw(self, bundled_topologies):
        """pcu's one-node runs cannot turn with a 4_1 screw; the
        builder's closure gate would reject that build, and the filter
        must predict the same outcome."""
        from autografs.rod_build import rod_fits_topology

        assert not rod_fits_topology(
            bundled_topologies["pcu"], screw_order=4, screw_angle=90.0
        )
