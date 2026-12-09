"""
Tests for multi-species rod builds (``build_rod_framework`` given several
RodFragments).

The single-species build places ONE harvested rod on every run it
selects. Here the ``rod`` argument may also be a list of species (each
takes the helical runs its screw fits) or an explicit ``{run | (run, ...):
rod}`` mapping. The oracles are the synthetic library fixtures shared with
``test_rods`` - etb (six 3_1 helices, three of each hand) and bmn (six
woven 4_1 helices) - with the second species a metal-swapped copy whose
local frame is rotated, so a build that shared one rotation across
species (or mirrored the hands wrongly) would not close.
"""

from dataclasses import replace

import numpy as np
import pytest

from .test_rods import _bmn_woven_rod, _etb_helical_rod, _unwrapped_walk


def _rod_for_run(topology, run, scale, metal, name, other_runs=()):
    """A -M-O- rod hand-matched to one helical run (the ``_etb_helical_rod``
    construction, for any run whose nodes carry one lateral arm): the
    metal on the run's cylinder at its first node, a bridging O half a
    screw step on, the arm along the node's one off-run connection."""
    from autografs.rods import RodFragment, RodRepeat

    cell = np.asarray(topology.cell.matrix)
    axis_hat = cell[2] / np.linalg.norm(cell[2])
    counts = [len(s.atoms.indices_from_symbol("X")) for s in topology.slots]
    pos, steps = _unwrapped_walk(topology, run)
    claimed = set(run.slots).union(*(set(r.slots) for r in other_runs))
    n0 = next(s for s in run.slots if counts[s] > 2)
    axis_point = np.asarray(run.axis_point)
    rel0 = (pos[n0] - axis_point) - ((pos[n0] - axis_point) @ axis_hat) * axis_hat
    radius = float(np.linalg.norm(rel0))
    e1 = rel0 / radius
    basis = np.array([e1, np.cross(axis_hat, e1), axis_hat])
    lateral = [d for w, d in steps[n0] if w not in claimed]
    assert len(lateral) == 1
    arm_dir = (lateral[0] @ basis.T) / np.linalg.norm(lateral[0])
    chemical = float(run.period / run.screw_order) * scale
    r_metal = radius * scale
    r_o = r_metal * 0.45
    half = np.radians(run.screw_angle) / 2.0
    positions = np.array(
        [[r_metal, 0.0, 0.0], [r_o * np.cos(half), r_o * np.sin(half), chemical / 2]]
    )
    repeat = RodRepeat(
        symbols=[metal, "O"],
        axial=positions[:, 2].copy(),
        radial=np.linalg.norm(positions[:, :2], axis=1),
        angular=np.arctan2(positions[:, 1], positions[:, 0]),
        repeat_length=chemical,
        screw_order=run.screw_order,
        screw_angle=float(run.screw_angle),
        n_connections=1,
    )
    return RodFragment(
        repeat=repeat,
        positions=positions,
        arms=[(0, arm_dir * 1.2)],
        bonds=[(0, 1, 0), (1, 0, 1)],
        name=name,
    )


def _variant(rod, metal, alpha_deg=0.0, name="rod_b", stretch=1.0):
    """A copy of ``rod`` with its metal swapped, its local frame rotated
    by ``alpha_deg`` about the axis and its repeat stretched axially -
    the same chemistry as far as the net is concerned, but a frame and
    phase convention of its own."""
    alpha = np.radians(alpha_deg)
    c, s = np.cos(alpha), np.sin(alpha)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    positions = rod.positions @ rotation.T
    positions[:, 2] *= stretch
    repeat = replace(
        rod.repeat,
        symbols=[metal if x == "Zn" else x for x in rod.repeat.symbols],
        angular=rod.repeat.angular + alpha,
        axial=rod.repeat.axial * stretch,
        repeat_length=rod.repeat.repeat_length * stretch,
    )
    return replace(
        rod,
        repeat=repeat,
        positions=positions,
        arms=[(row, rotation @ vec) for row, vec in rod.arms],
        name=name,
    )


@pytest.fixture(scope="module")
def library():
    from autografs.topology_io import default_library_path, load_topologies

    installed = default_library_path()
    if not installed.exists():
        pytest.skip("Requires the installed topology library")
    return load_topologies(installed)


@pytest.fixture(scope="module")
def etb_parts(library):
    from autografs.rod_build import _select_runs

    etb = library["etb"]
    rod, linker = _etb_helical_rod(etb)
    runs = _select_runs(etb, rod, True)
    plus = tuple(r for r in runs if r.screw_angle > 0)
    minus = tuple(r for r in runs if r.screw_angle < 0)
    assert len(plus) == len(minus) == 3
    return etb, rod, linker, plus, minus


class TestResolveSpecies:
    """Input handling that needs no library net."""

    def test_run_keyword_conflicts_with_a_mapping(self):
        from autografs.rod_build import build_rod_framework
        from autografs.topology import Topology

        with pytest.raises(ValueError, match="run="):
            build_rod_framework(Topology.__new__(Topology), {}, None, run=object())

    def test_mapping_keys_must_be_runs(self, mofgen):
        from autografs.rod_build import build_rod_framework

        rod = _pillar_repeat_fragment(mofgen)
        with pytest.raises(TypeError, match="keys must be runs"):
            build_rod_framework(mofgen.topologies["pcu"], {"a": rod, "b": rod}, None)

    def test_species_must_be_rods(self, mofgen):
        from autografs.net import axial_runs
        from autografs.rod_build import build_rod_framework

        pcu = mofgen.topologies["pcu"]
        run = axial_runs(pcu)[0]
        with pytest.raises(TypeError, match="RodFragment"):
            build_rod_framework(pcu, {run: "not a rod", (): "x"}, None)

    def test_screwless_species_cannot_be_assigned_by_screw(self, mofgen):
        from autografs.exceptions import AlignmentError
        from autografs.rod_build import build_rod_framework

        rod = _pillar_repeat_fragment(mofgen)
        other = replace(rod, name="other")
        with pytest.raises(AlignmentError, match="fits no helical run"):
            build_rod_framework(mofgen.topologies["pcu"], [rod, other], None)

    def test_rod_fits_run_matches_order_and_magnitude(self):
        from autografs.net import HelicalRun, SlotRun
        from autografs.rod_build import _rod_fits_run

        run = HelicalRun(
            direction=(0, 0, 1),
            slots=(0, 1, 2),
            period=6.0,
            screw_angle=-120.0,
            screw_order=3,
            axis_point=(0.0, 0.0, 0.0),
        )

        class _Repeat:
            def __init__(self, order, angle):
                self.screw_order, self.screw_angle = order, angle

        class _Rod:
            def __init__(self, order, angle):
                self.repeat = _Repeat(order, angle)

        # the hand is handled by reflection, so only the magnitude counts
        assert _rod_fits_run(run, _Rod(3, 120.0))
        assert not _rod_fits_run(run, _Rod(4, 90.0))
        assert not _rod_fits_run(run, _Rod(3, 60.0))
        # straight runs are left to the build's own checks
        assert _rod_fits_run(
            SlotRun(direction=(0, 0, 1), slots=(0,), period=3.0), _Rod(1, 0.0)
        )


@pytest.fixture(scope="module")
def mofgen():
    import os

    from autografs import Autografs

    fixture = os.path.join(os.path.dirname(__file__), "data", "topologies_fixture.json")
    return Autografs(topofile=fixture)


def _pillar_repeat_fragment(mofgen):
    """A screwless harvested rod fragment (the synthetic Zn-O pillar)."""
    from autografs.rods import rod_fragment

    from .test_deconstruct import _rod_pillar_structure

    result = mofgen.deconstruct(_rod_pillar_structure(1))
    return rod_fragment(result.structure, result.rod_units[0])


class TestTwoSpeciesOnEtb:
    """Two rod species sharing etb's six cross-linked 3_1 helices."""

    def test_one_species_per_hand(self, library, etb_parts):
        from autografs.net import framework_quotient_edges, identify_net
        from autografs.rod_build import build_rod_framework

        etb, rod, linker, plus, minus = etb_parts
        other = _variant(rod, "Mg", alpha_deg=40.0, name="rod_mg")
        built = build_rod_framework(
            etb, {plus: rod, minus: other}, linker, min_distance=None, verify_net=True
        )
        # three rods of three repeats each, per species
        assert built.symbols.count("Zn") == 9
        assert built.symbols.count("Mg") == 9
        assert built.symbols.count("O") == 18
        assert set(built.slots.values()) == {"rod_etb", "rod_mg", "cc"}
        assert sorted(built.graph) == list(range(len(built)))
        assert built.name == "etb_rod_etb+rod_mg"
        matches = identify_net(framework_quotient_edges(built), library)
        assert matches == ["etb"]

    def test_species_spanning_both_hands(self, etb_parts):
        # a run group may hold runs of both hands: the species is placed
        # reflected on the opposite-hand ones with its rotation mirrored,
        # so its own (rotated) frame convention does not matter
        from autografs.rod_build import build_rod_framework

        etb, rod, linker, plus, minus = etb_parts
        other = _variant(rod, "Mg", alpha_deg=40.0, name="rod_mg")
        built = build_rod_framework(
            etb,
            {(plus[0], minus[0]): other, (*plus[1:], *minus[1:]): rod},
            linker,
            min_distance=None,
            verify_net=True,
        )
        assert built.symbols.count("Mg") == 6
        assert built.symbols.count("Zn") == 12

    def test_rotated_frame_closes_through_the_mapping(self, etb_parts):
        # one species mapped onto all six runs takes the multi-species
        # placement, whose reflected copies mirror theta: a rod whose
        # local frame is turned 90 degrees closes there (the one-rod
        # path's shared +theta is frame-dependent; it is kept unchanged)
        from autografs.rod_build import build_rod_framework

        etb, rod, linker, plus, minus = etb_parts
        turned = _variant(rod, "Zn", alpha_deg=90.0, name="rod_turned")
        built = build_rod_framework(
            etb, {plus + minus: turned}, linker, min_distance=None, verify_net=True
        )
        assert built.symbols.count("Zn") == 18

    def test_one_element_list_is_the_plain_call(self, etb_parts):
        from autografs.rod_build import build_rod_framework

        etb, rod, linker, _plus, _minus = etb_parts
        plain = build_rod_framework(etb, rod, linker, min_distance=None)
        listed = build_rod_framework(etb, [rod], linker, min_distance=None)
        nodes = sorted(plain.graph)
        assert nodes == sorted(listed.graph)
        a = np.array([plain.graph.nodes[n]["coord"] for n in nodes])
        b = np.array([listed.graph.nodes[n]["coord"] for n in nodes])
        assert np.array_equal(a, b)
        assert sorted(plain.graph.edges) == sorted(listed.graph.edges)

    def test_species_pinning_different_lengths_is_refused(self, etb_parts):
        from autografs.exceptions import AlignmentError
        from autografs.rod_build import build_rod_framework

        etb, rod, linker, plus, minus = etb_parts
        longer = _variant(rod, "Mg", name="rod_long", stretch=1.1)
        with pytest.raises(AlignmentError, match="different lengths"):
            build_rod_framework(etb, {plus: rod, minus: longer}, linker)

    def test_species_within_pin_tolerance_build(self, etb_parts):
        from autografs.rod_build import MULTI_ROD_PIN_TOLERANCE, build_rod_framework

        etb, rod, linker, plus, minus = etb_parts
        # three repeats span the period: stay just inside the tolerance
        span = 3 * rod.repeat.repeat_length
        stretch = 1.0 + 0.5 * MULTI_ROD_PIN_TOLERANCE / span
        close = _variant(rod, "Mg", name="rod_close", stretch=stretch)
        built = build_rod_framework(
            etb, {plus: rod, minus: close}, linker, min_distance=None, verify_net=True
        )
        c = np.linalg.norm(np.asarray(built.graph.graph["cell"])[2])
        assert c == pytest.approx(span * (1.0 + stretch) / 2.0)

    def test_two_species_fitting_the_same_runs_is_ambiguous(self, etb_parts):
        from autografs.exceptions import AlignmentError
        from autografs.rod_build import build_rod_framework

        etb, rod, linker, _plus, _minus = etb_parts
        other = _variant(rod, "Mg", name="rod_mg")
        with pytest.raises(AlignmentError, match="ambiguous"):
            build_rod_framework(etb, [rod, other], linker)

    def test_a_run_given_twice_is_refused(self, etb_parts):
        from autografs.exceptions import AlignmentError
        from autografs.rod_build import build_rod_framework

        etb, rod, linker, plus, minus = etb_parts
        other = _variant(rod, "Mg", name="rod_mg")
        with pytest.raises(AlignmentError, match="two of the given rod runs"):
            build_rod_framework(etb, {plus + minus: rod, (plus[0],): other}, linker)

    def test_a_rod_whose_screw_does_not_fit_is_refused(self, etb_parts):
        from autografs.exceptions import AlignmentError
        from autografs.rod_build import build_rod_framework

        etb, rod, linker, plus, minus = etb_parts
        wrong = replace(
            rod,
            repeat=replace(rod.repeat, screw_order=4, screw_angle=90.0),
            name="rod_4_1",
        )
        with pytest.raises(AlignmentError, match="does not fit"):
            build_rod_framework(etb, {plus: rod, minus: wrong}, linker)


class TestAssignmentByScrew:
    """A list of species, each taking the runs its screw fits. noj
    carries two 2_1 channels and one 4_1 channel, disjoint, all along c:
    a 2_1 rod (two repeats per period) and a 4_1 rod (four) must pin c
    to the same length."""

    @pytest.fixture(scope="class")
    def noj_parts(self, library):
        from pymatgen.core.structure import Molecule

        from autografs.fragment import Fragment
        from autografs.net import helical_runs

        noj = library["noj"]
        runs = helical_runs(noj)
        two = next(r for r in runs if r.screw_order == 2)
        four = next(r for r in runs if r.screw_order == 4)
        rod2 = _rod_for_run(noj, two, 6.0, "Zn", "rod_2_1", other_runs=runs)
        rod4 = _rod_for_run(noj, four, 6.0, "Cu", "rod_4_1", other_runs=runs)
        linker = Fragment(
            atoms=Molecule(
                ["X", "C", "C", "X"],
                [[-1.8, 0, 0], [-0.7, 0, 0], [0.7, 0, 0], [1.8, 0, 0]],
                site_properties={"tags": [1, 0, 0, 2]},
            ),
            name="cc",
        )
        return noj, rod2, rod4, linker

    def test_each_species_takes_the_runs_its_screw_fits(self, noj_parts):
        from autografs.rod_build import _resolve_rod_species

        noj, rod2, rod4, _linker = noj_parts
        rods, runs, species = _resolve_rod_species(noj, [rod2, rod4])
        assert rods == [rod2, rod4]
        assert [r.screw_order for r in runs] == [2, 2, 4]
        assert species == [0, 0, 1]

    def test_two_screws_build_and_verify(self, library, noj_parts):
        from autografs.net import framework_quotient_edges, identify_net
        from autografs.rod_build import build_rod_framework

        noj, rod2, rod4, linker = noj_parts
        built = build_rod_framework(
            noj, [rod2, rod4], linker, min_distance=None, verify_net=True
        )
        # two 2_1 rods x 2 repeats, one 4_1 rod x 4 repeats
        assert built.symbols.count("Zn") == 4
        assert built.symbols.count("Cu") == 4
        assert built.symbols.count("C") == 8
        c = np.linalg.norm(np.asarray(built.graph.graph["cell"])[2])
        assert c == pytest.approx(2 * rod2.repeat.repeat_length)
        assert identify_net(framework_quotient_edges(built), library) == ["noj"]

    def test_disagreeing_periods_are_refused(self, noj_parts):
        from autografs.exceptions import AlignmentError
        from autografs.rod_build import build_rod_framework

        noj, rod2, rod4, linker = noj_parts
        longer = _variant(rod4, "Cu", name="rod_4_1_long", stretch=1.2)
        with pytest.raises(AlignmentError, match="different lengths"):
            build_rod_framework(noj, [rod2, longer], linker)


class TestWovenTwoSpecies:
    """bmn's woven 4_1 helices, one species per axis family."""

    def test_species_by_axis(self, library):
        from autografs.net import helical_runs
        from autografs.rod_build import _select_runs, build_rod_framework

        bmn = library["bmn"]
        rod, linker = _bmn_woven_rod(bmn)
        runs = _select_runs(bmn, rod, True)
        assert {r.direction for r in runs} == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}
        assert all(r in helical_runs(bmn) for r in runs)
        along_c = tuple(r for r in runs if r.direction == (0, 0, 1))
        others = tuple(r for r in runs if r.direction != (0, 0, 1))
        other = _variant(rod, "Cu", alpha_deg=30.0, name="rod_cu")
        built = build_rod_framework(
            bmn, {others: rod, along_c: other}, linker, verify_net=True
        )
        assert built.symbols.count("Cu") == 8
        assert built.symbols.count("Zn") == 16


def _cc_linker():
    from pymatgen.core.structure import Molecule

    from autografs.fragment import Fragment

    return Fragment(
        atoms=Molecule(
            ["X", "C", "C", "X"],
            [[-1.8, 0, 0], [-0.7, 0, 0], [0.7, 0, 0], [1.8, 0, 0]],
            site_properties={"tags": [1, 0, 0, 2]},
        ),
        name="cc",
    )


def _pillar_and_linker(mofgen):
    """The harvested Zn-O pillar rod and its pyrazine linker."""
    from .test_deconstruct import _rod_pillar_structure

    result = mofgen.harvest([_rod_pillar_structure(1)])
    rod = result.rods["rod_OZn"]
    linker = result.fragments[next(n for n, k in result.kinds.items() if k == "linker")]
    return rod, linker


def _same_build(a, b):
    nodes = sorted(a.graph)
    if nodes != sorted(b.graph):
        return False
    ca = np.array([a.graph.nodes[n]["coord"] for n in nodes])
    cb = np.array([b.graph.nodes[n]["coord"] for n in nodes])
    return (
        np.array_equal(ca, cb)
        and sorted(a.graph.edges) == sorted(b.graph.edges)
        and np.array_equal(
            np.asarray(a.graph.graph["cell"]), np.asarray(b.graph.graph["cell"])
        )
        and a.name == b.name
    )


class TestFixtureNets:
    """Multi-species builds on the six-net test fixture, so CI exercises
    them without the installed library. srs carries two disjoint 4_1
    helices along c; each takes its own species."""

    @pytest.fixture(scope="class")
    def srs_parts(self, mofgen):
        from autografs.net import helical_runs

        srs = mofgen.topologies["srs"]
        runs = [r for r in helical_runs(srs) if r.direction == (0, 0, 1)]
        assert len(runs) == 2
        assert not set(runs[0].slots) & set(runs[1].slots)
        zn = _rod_for_run(srs, runs[0], 4.0, "Zn", "rod_zn", other_runs=runs)
        cu = _variant(zn, "Cu", alpha_deg=40.0, name="rod_cu")
        return srs, runs, zn, cu

    def test_two_species_on_srs_verify_and_identify(self, mofgen, srs_parts):
        from autografs.net import framework_quotient_edges, identify_net
        from autografs.rod_build import build_rod_framework

        srs, runs, zn, cu = srs_parts
        built = build_rod_framework(
            srs, {runs[0]: zn, runs[1]: cu}, _cc_linker(), verify_net=True
        )
        # one 4_1 rod per helix, four repeats each, on one c period
        assert built.symbols.count("Zn") == 4
        assert built.symbols.count("Cu") == 4
        assert built.symbols.count("C") == 8
        assert set(built.slots.values()) == {"rod_zn", "rod_cu", "cc"}
        assert sorted(built.graph) == list(range(len(built)))
        assert built.name == "srs_rod_zn+rod_cu"
        c = np.linalg.norm(np.asarray(built.graph.graph["cell"])[2])
        assert c == pytest.approx(4 * zn.repeat.repeat_length)
        matches = identify_net(framework_quotient_edges(built), mofgen.topologies)
        assert matches == ["srs"]

    def test_same_named_species_are_still_checked_for_pinning(self, srs_parts):
        # species are told apart by identity: two rods sharing a name but
        # pinning c differently must still be refused
        from autografs.exceptions import AlignmentError
        from autografs.rod_build import build_rod_framework

        srs, runs, zn, _cu = srs_parts
        longer = _variant(zn, "Zn", name="rod_zn", stretch=1.2)
        with pytest.raises(AlignmentError, match="different lengths"):
            build_rod_framework(srs, {runs[0]: zn, runs[1]: longer}, _cc_linker())

    def test_runs_sharing_a_slot_are_refused(self, mofgen):
        # pcu's three straight runs all pass through its one node slot
        from autografs.exceptions import AlignmentError
        from autografs.net import axial_runs
        from autografs.rod_build import build_rod_framework

        pcu = mofgen.topologies["pcu"]
        rod, linker = _pillar_and_linker(mofgen)
        other = replace(rod, name="other")
        runs = axial_runs(pcu)
        with pytest.raises(AlignmentError, match="two of the given rod runs"):
            build_rod_framework(pcu, {runs[0]: rod, runs[1]: other}, linker)

    def test_single_species_forms_are_the_plain_call(self, mofgen):
        from autografs.rod_build import _select_runs, build_rod_framework

        pcu = mofgen.topologies["pcu"]
        rod, linker = _pillar_and_linker(mofgen)
        plain = build_rod_framework(pcu, rod, linker)
        chosen = _select_runs(pcu, rod, False)
        assert len(chosen) == 1
        for spec in ([rod], (rod,), {chosen[0]: rod}):
            assert _same_build(plain, build_rod_framework(pcu, spec, linker))

    def test_entry_point_accepts_species(self, mofgen, srs_parts):
        srs, runs, zn, cu = srs_parts
        built = mofgen.build_rod(srs, {runs[0]: zn, runs[1]: cu}, _cc_linker())
        assert built.name == "srs_rod_zn+rod_cu"


class TestMixedLateralsTwoSpecies:
    """etb-e (MOF-74 bonding: 4-c DOBDC + 2-c decorations) with one rod
    species per hand, with and without embedding relaxation."""

    @pytest.mark.parametrize("relax", [False, True])
    def test_etbe_two_species(self, library, relax):
        from autografs.rod_build import _select_runs, build_rod_framework

        from .test_rods import _etbe_mixed_mapping

        etbe = library["etb-e"]
        rod, ditopic, tetratopic, dslots, tslots = _etbe_mixed_mapping(etbe)
        runs = _select_runs(etbe, rod, True)
        plus = tuple(r for r in runs if r.screw_angle > 0)
        minus = tuple(r for r in runs if r.screw_angle < 0)
        other = _variant(rod, "Mg", alpha_deg=25.0, name="rod_mg")
        linkers = {
            **dict.fromkeys(dslots, ditopic),
            **dict.fromkeys(tslots, tetratopic),
        }
        built = build_rod_framework(
            etbe,
            {plus: rod, minus: other},
            linkers,
            min_distance=None,
            verify_net=True,
            relax_embedding=relax,
        )
        assert built.symbols.count("Mg") == 9
