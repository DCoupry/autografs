"""Opt-in disorder resolution before deconstruction (autografs.disorder)."""

import os
from collections import Counter

import numpy as np
import pytest
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure

from autografs.deconstruct import _node_atoms, deconstruct
from autografs.disorder import resolve_disorder
from autografs.exceptions import DeconstructionError

FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)

L = 20.0  # a box large enough that periodic images never touch


def _box(species, cart):
    lattice = Lattice.cubic(L)
    return Structure(lattice, species, np.asarray(cart) / L)


# an ordered carbon anchor at the box centre; disorder hangs off it
ANCHOR = [10.0, 10.0, 10.0]


class TestResolver:
    def test_ordered_input_unchanged(self):
        structure = _box(["C", "C"], [ANCHOR, [11.5, 10.0, 10.0]])
        ordered, report = resolve_disorder(structure)
        assert len(ordered) == 2
        assert report.dropped == []
        assert report.kept_indices == [0, 1]

    def test_two_orientations_keep_majority(self):
        """Two bonded two-atom arms, 0.7 vs 0.3, clashing pairwise."""
        species = ["C", {"C": 0.7}, {"C": 0.7}, {"C": 0.3}, {"C": 0.3}]
        cart = [
            ANCHOR,
            [11.5, 10.0, 10.0],  # orientation A
            [12.9, 10.4, 10.0],
            [11.4, 10.6, 10.0],  # orientation B, ~0.6 A from A
            [12.5, 11.4, 10.0],
        ]
        ordered, report = resolve_disorder(_box(species, cart))
        assert report.kept_indices == [0, 1, 2]
        assert [d.index for d in report.dropped] == [3, 4]
        assert {d.reason for d in report.dropped} == {"alternative"}
        assert ordered.is_ordered
        assert len(ordered) == 3

    def test_tied_alternatives_refused(self):
        species = ["C", {"C": 0.5}, {"C": 0.5}]
        cart = [ANCHOR, [11.5, 10.0, 10.0], [11.4, 10.6, 10.0]]
        with pytest.raises(DeconstructionError, match="tie"):
            resolve_disorder(_box(species, cart))

    def test_partial_solvent_dropped(self):
        """A free water at 0.5 occupancy is solvent, whatever its occupancy."""
        species = ["C", "C", {"O": 0.5}, {"H": 0.5}, {"H": 0.5}]
        cart = [
            ANCHOR,
            [11.5, 10.0, 10.0],
            [4.0, 4.0, 4.0],
            [4.96, 4.0, 4.0],
            [3.76, 4.93, 4.0],
        ]
        ordered, report = resolve_disorder(_box(species, cart))
        assert len(ordered) == 2
        assert report.dropped_by_reason() == {"solvent": 3}

    def test_clash_with_ordered_site_dropped(self):
        species = ["C", "C", {"O": 0.8}]
        cart = [ANCHOR, [11.5, 10.0, 10.0], [11.6, 10.3, 10.0]]
        _, report = resolve_disorder(_box(species, cart))
        assert [(d.index, d.reason) for d in report.dropped] == [(2, "clash")]

    @pytest.mark.parametrize(
        ("occupancy", "kept"), [(0.7, True), (0.3, False)], ids=["major", "minor"]
    )
    def test_lone_partial_site_majority_rule(self, occupancy, kept):
        species = ["C", {"O": occupancy}]
        cart = [ANCHOR, [11.4, 10.0, 10.0]]
        ordered, report = resolve_disorder(_box(species, cart))
        assert (len(ordered) == 2) is kept
        if not kept:
            assert report.dropped[0].reason == "minority"

    def test_half_occupied_lone_site_refused(self):
        species = ["C", {"O": 0.5}]
        cart = [ANCHOR, [11.4, 10.0, 10.0]]
        with pytest.raises(DeconstructionError, match="half"):
            resolve_disorder(_box(species, cart))

    def test_substitution_takes_majority(self):
        species = [{"Zn": 0.75, "Co": 0.25}, "O"]
        cart = [ANCHOR, [11.95, 10.0, 10.0]]
        ordered, report = resolve_disorder(_box(species, cart))
        assert ordered[0].specie.symbol == "Zn"
        assert report.substitutions[0][0] == 0
        assert report.substitutions[0][2] == "Zn"

    def test_tied_substitution_refused(self):
        species = [{"Fe": 0.5, "Co": 0.5}]
        with pytest.raises(DeconstructionError, match="majority"):
            resolve_disorder(_box(species, [ANCHOR]))

    def test_methyl_rotamer_tie_refused(self):
        """Two staggered H3 sets at 0.5: equal alternatives, refused."""
        species = ["C", "C"] + [{"H": 0.5}] * 6
        cart = [ANCHOR, [11.5, 10.0, 10.0]]
        for k in range(6):
            angle = np.pi / 3 * k
            cart.append(
                [11.86, 10.0 + 1.03 * np.cos(angle), 10.0 + 1.03 * np.sin(angle)]
            )
        with pytest.raises(DeconstructionError, match="tie"):
            resolve_disorder(_box(species, cart))

    @staticmethod
    def _chain(with_d):
        """A 0.7 beats B 0.3; B also clashes C 0.2; C clashes D 0.1."""
        species = ["C", "C", {"C": 0.7}, {"C": 0.3}, {"C": 0.2}]
        cart = [
            ANCHOR,
            [11.9, 12.6, 10.0],
            [11.5, 10.0, 10.0],  # A
            [11.4, 10.6, 10.0],  # B: 0.61 from A, 0.71 from C
            [11.5, 11.3, 10.0],  # C: 1.30 from A (no clash)
        ]
        if with_d:
            species.append({"C": 0.1})
            cart.append([11.5, 11.3, 10.8])  # D: 0.80 from C only
        return _box(species, cart)

    def test_half_lost_part_not_promoted(self):
        """A part with one lost and one weaker conflict is not promoted.

        Before the fix C (0.2) won its round against D (0.1) and came out
        at full occupancy, while without D it was dropped as a minority:
        a discarded 0.1 site turned a dropped site into a framework atom.
        """
        for with_d in (True, False):
            ordered, report = resolve_disorder(self._chain(with_d))
            assert report.kept_indices == [0, 1, 2]
            reasons = {d.index: d.reason for d in report.dropped}
            assert reasons[3] == "alternative"
            assert reasons[4] == "minority"
            if with_d:
                assert reasons[5] == "minority"

    def test_freed_majority_parts_clashing_refused(self):
        """Two freed parts both above half occupancy that clash: refused."""
        species = ["C", "C", {"C": 0.9}, {"C": 0.1}, {"C": 0.6}, {"C": 0.6}]
        cart = [
            ANCHOR,
            [11.9, 12.6, 10.0],
            [11.5, 10.0, 10.0],  # A 0.9
            [11.4, 10.6, 10.0],  # B 0.1: clashes A and C
            [11.5, 11.3, 10.0],  # C 0.6
            [11.5, 11.3, 10.8],  # D 0.6: clashes C only
        ]
        with pytest.raises(DeconstructionError, match="above half occupancy"):
            resolve_disorder(_box(species, cart))


def _three_orientation_ring(occupancies):
    """Phenylene with its four CH carbons over three orientations 60 deg apart.

    The ipso carbons are ordered; adjacent orientations' ortho carbons
    sit 1.20 A apart - above the C/C clash distance, inside bond range.
    """
    species: list = ["C", "C"]
    cart = [[10.0, 10.0, 10.0 - 1.39], [10.0, 10.0, 10.0 + 1.39]]
    for occ, angle in zip(occupancies, (0.0, np.pi / 3, 2 * np.pi / 3), strict=True):
        for z in (-0.695, 0.695):
            for sign in (1.0, -1.0):
                species.append({"C": occ})
                cart.append(
                    [
                        10.0 + sign * 1.204 * np.cos(angle),
                        10.0 + sign * 1.204 * np.sin(angle),
                        10.0 + z,
                    ]
                )
    return _box(species, cart)


class TestReviewFindings:
    @pytest.mark.parametrize(
        "occupancies",
        [(1 / 3, 1 / 3, 1 / 3), (0.4, 0.3, 0.3)],
        ids=["tied", "0.4-0.3-0.3"],
    )
    def test_non_clashing_alternatives_refused_not_dropped(self, occupancies):
        """Alternatives beyond clash range must not be silently deleted."""
        with pytest.raises(DeconstructionError, match="bridges"):
            resolve_disorder(_three_orientation_ring(occupancies))

    def test_minority_flip_dropped_when_majority_bridges_same_sites(self):
        """A 90 deg ring flip at 0.6/0.4: the 0.4 copy is replaced, so dropped."""
        species: list = ["C", "C"]
        cart = [[10.0, 10.0, 10.0 - 1.39], [10.0, 10.0, 10.0 + 1.39]]
        for occ, angle in ((0.6, 0.0), (0.4, np.pi / 2)):
            for z in (-0.695, 0.695):
                for sign in (1.0, -1.0):
                    species.append({"C": occ})
                    cart.append(
                        [
                            10.0 + sign * 1.204 * np.cos(angle),
                            10.0 + sign * 1.204 * np.sin(angle),
                            10.0 + z,
                        ]
                    )
        ordered, report = resolve_disorder(_box(species, cart))
        assert len(ordered) == 6
        assert report.dropped_by_reason() == {"minority": 4}

    def test_low_occupancy_part_not_promoted_by_lost_neighbour(self):
        species = ["C", "C", {"C": 0.7}, {"C": 0.3}, {"C": 0.2}]
        cart = [
            ANCHOR,
            [11.9, 12.6, 10.0],
            [11.5, 10.0, 10.0],  # A
            [11.4, 10.6, 10.0],  # B clashes with A and C
            [11.5, 11.3, 10.0],  # C, no clash with A
        ]
        ordered, report = resolve_disorder(_box(species, cart))
        assert report.kept_indices == [0, 1, 2]
        reasons = {d.index: d.reason for d in report.dropped}
        assert reasons == {3: "alternative", 4: "minority"}

    def test_partial_site_clashing_with_own_image_refused(self):
        lattice = Lattice.orthorhombic(20.0, 20.0, 1.0)
        structure = Structure(
            lattice, ["C", {"C": 0.7}], [[0.5, 0.5, 0.0], [0.5, 0.575, 0.0]]
        )
        with pytest.raises(DeconstructionError, match="own periodic image"):
            resolve_disorder(structure)


class TestDeconstruct:
    def test_default_still_refuses(self):
        structure = _box(["C", {"C": 0.7}], [ANCHOR, [11.5, 10.0, 10.0]])
        with pytest.raises(DeconstructionError, match="resolve_disorder"):
            deconstruct(structure)

    def test_node_atoms_message_points_to_branch_point_path(self):
        import networkx

        structure = _box(["C"], [ANCHOR])
        graph = networkx.MultiGraph()
        graph.add_node(0)
        with pytest.raises(DeconstructionError, match="branch-point path"):
            _node_atoms(structure, graph)


@pytest.fixture(scope="module")
def mof5():
    from autografs import Autografs

    mofgen = Autografs(topofile=FIXTURE_PATH)
    topology = mofgen.topologies["pcu"]
    choices = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}
    mappings = {
        key: choices[len(key.atoms.indices_from_symbol("X"))]
        for key in topology.mappings
    }
    framework = mofgen.build(
        topology, mappings=mappings, max_rmsd=0.5, refine_cell=True
    )
    return mofgen, framework


def _rotate(points, origin, axis, angle):
    axis = axis / np.linalg.norm(axis)
    v = points - origin
    return (
        origin
        + v * np.cos(angle)
        + np.cross(axis, v) * np.sin(angle)
        + np.outer(v @ axis, axis) * (1 - np.cos(angle))
    )


def _disordered_mof5(framework):
    """MOF-5 with one ring flipped 0.6/0.4 and a 0.4 water in the pore."""
    structure = framework.structure
    graph = framework.graph
    slot = next(
        data["slot"]
        for _, data in graph.nodes(data=True)
        if data["sbu"] == "Benzene_linear"
    )
    ring = sorted(n for n, data in graph.nodes(data=True) if data["slot"] == slot)
    # min-image cartesian positions around the first ring atom
    ref = structure[ring[0]].frac_coords
    frac = np.array([structure[i].frac_coords for i in ring])
    frac = ref + (frac - ref - np.round(frac - ref))
    cart = structure.lattice.get_cartesian_coords(frac)
    symbols = [structure[i].specie.symbol for i in ring]
    hydrogens = [k for k, s in enumerate(symbols) if s == "H"]
    carbons = [k for k, s in enumerate(symbols) if s == "C"]
    ch = [
        k
        for k in carbons
        if min(np.linalg.norm(cart[k] - cart[h]) for h in hydrogens) < 1.2
    ]
    ipso = [k for k in carbons if k not in ch]
    assert len(ipso) == 2 and len(ch) == 4
    moving = ch + hydrogens
    rotated = _rotate(
        cart[moving], cart[ipso[0]], cart[ipso[1]] - cart[ipso[0]], np.radians(40)
    )
    species: list = []
    coords: list = []
    moved = {ring[k] for k in moving}
    for i, site in enumerate(structure):
        symbol = site.specie.symbol
        species.append({symbol: 0.6} if i in moved else symbol)
        coords.append(site.frac_coords)
    for k, xyz in zip(moving, rotated, strict=True):
        species.append({symbols[k]: 0.4})
        coords.append(structure.lattice.get_fractional_coords(xyz))
    # a partially occupied water at the pore centre
    centre = structure.lattice.get_cartesian_coords([0.5, 0.5, 0.5])
    for symbol, offset in (
        ("O", [0, 0, 0]),
        ("H", [0.96, 0, 0]),
        ("H", [-0.24, 0.93, 0]),
    ):
        species.append({symbol: 0.4})
        coords.append(structure.lattice.get_fractional_coords(centre + offset))
    return Structure(structure.lattice, species, coords), len(moving)


def test_mof5_ring_flip_and_solvent_round_trip(mof5):
    mofgen, framework = mof5
    disordered, n_moving = _disordered_mof5(framework)
    assert not disordered.is_ordered
    with pytest.raises(DeconstructionError, match="partially occupied"):
        mofgen.deconstruct(disordered)

    reference = mofgen.deconstruct(framework.structure)
    result = mofgen.deconstruct(disordered, resolve_disorder=True)
    assert reference.disorder is None
    assert result.disorder is not None
    assert result.disorder.dropped_by_reason() == {
        "alternative": n_moving,
        "solvent": 3,
    }
    assert len(result.structure) == len(framework.structure)
    assert result.structure.composition == framework.structure.composition
    assert result.net_candidates == reference.net_candidates == ["pcu"]
    assert Counter(f.atoms.composition.formula for f in result.fragments.values()) == (
        Counter(f.atoms.composition.formula for f in reference.fragments.values())
    )


def test_mof5_disordered_cif_from_file(mof5, tmp_path):
    """The resolver works on a partially occupied CIF read from disk."""
    mofgen, framework = mof5
    disordered, _ = _disordered_mof5(framework)
    path = tmp_path / "disordered.cif"
    disordered.to(filename=str(path))
    result = mofgen.deconstruct(path, resolve_disorder=True)
    assert result.structure.composition == framework.structure.composition
    assert result.net_candidates == ["pcu"]
