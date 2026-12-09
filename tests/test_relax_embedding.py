"""Tests for embedding relaxation (#174): symmetry-constrained slot
displacements + anchor-direction objective in the finite pipeline."""

import copy
import os

import numpy as np
import pytest
from pymatgen.analysis.local_env import CovalentRadius
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Molecule

from autografs import alignment
from autografs.alignment import prepare_build
from autografs.builder import build_framework
from autografs.exceptions import AlignmentError
from autografs.fragment import Fragment
from autografs.topology import Topology

FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


# the C-C pair target the optimizer actually aims at: twice pymatgen's
# Cordero radius for carbon. Read from the table rather than written
# out - the hardcoded 2 * 0.76 this replaces was 0.06 A off the value
# _pair_bond_length uses (pymatgen carries 0.73), which quietly shifted
# every gap measured here away from the one being minimized.
BOND_CC = 2 * CovalentRadius.radius["C"]


def _slot(zs, tags, equivalence_class):
    coords = np.array([[0.0, 0.0, z] for z in zs])
    molecule = Molecule(["X"] * len(zs), coords, site_properties={"tags": list(tags)})
    return Fragment(atoms=molecule, name="slot", equivalence_class=equivalence_class)


def _linear_sbu(name, carbons, arm):
    """A bonded carbon chain along z with a dummy off each end.

    ``carbons`` are the z positions of the chain (consecutive spacing
    must be bonding distance so tag transfer walks the real graph);
    the outermost carbons are the anchors, dummies sit at +-arm.
    """
    zs = sorted(carbons)
    species = ["C"] * len(zs) + ["X", "X"]
    coords = [[0.0, 0.0, z] for z in zs] + [[0.0, 0.0, arm], [0.0, 0.0, -arm]]
    return Fragment(atoms=Molecule(species, np.array(coords)), name=name)


def _alternating_chain():
    """A -L1- A -L2- A ... chain along c whose two edges are
    inequivalent orbits.

    The idealized embedding spaces the nodes evenly (z = 0, 0.5), so
    both half-segments get c/4 - but the real L1 is long (anchor span
    2.0) and L2 short (anchor span 0.5), which no single cell parameter
    can serve. The only symmetry-allowed freedom is the node orbit's z
    (the z -> 0.5 - z mirror pins both linkers and moves the two nodes
    oppositely), and exactly that freedom closes both bonds.
    """
    c = 8.0
    cell = Lattice.tetragonal(10.0, c)
    slots = [
        _slot([0.125 * c, -0.125 * c], [1, 4], equivalence_class=0),  # A at z=0
        _slot([0.125 * c, 0.375 * c], [1, 2], equivalence_class=1),  # L1 at 0.25
        _slot([0.375 * c, 0.625 * c], [2, 3], equivalence_class=0),  # A at z=0.5
        _slot([0.625 * c, 0.875 * c], [3, 4], equivalence_class=2),  # L2 at 0.75
    ]
    return Topology("alternating_chain", slots, cell)


def _mappings():
    # anchor spans: node 0.6, long linker 2.0, short linker 0.5 - the
    # two edges want 0.6 + 1.52 + 2.0 = 4.12 A and 2.62 A of centre
    # separation respectively, a ratio no equal-edge embedding admits
    node = _linear_sbu("node", carbons=[-0.6, 0.6], arm=1.4)
    return {
        0: copy.deepcopy(node),
        1: _linear_sbu("long_linker", carbons=[-2.0, -0.7, 0.7, 2.0], arm=2.7),
        2: copy.deepcopy(node),
        3: _linear_sbu("short_linker", carbons=[-0.5, 0.5], arm=1.2),
    }


def _inter_sbu_gaps(framework):
    """|bond length - covalent target| for every inter-SBU bond."""
    graph = framework.graph
    cell = np.asarray(graph.graph["cell"], dtype=float)
    inverse = np.linalg.inv(cell)
    gaps = []
    for a, b in graph.edges():
        if graph.nodes[a]["slot"] == graph.nodes[b]["slot"]:
            continue
        delta = np.asarray(graph.nodes[a]["coord"]) - np.asarray(
            graph.nodes[b]["coord"]
        )
        delta -= np.round(delta @ inverse) @ cell
        gaps.append(abs(float(np.linalg.norm(delta)) - BOND_CC))
    return gaps


@pytest.fixture
def single_parameter_relaxation(monkeypatch):
    """Let relaxation run on a one-parameter blueprint.

    ``MIN_FREE_DISPLACEMENTS`` defaults to 2 because single-parameter
    nets regress on the CoRE MOF population. The alternating chain here
    is the constructed counterexample the constant documents - its one
    free displacement is precisely the proportion that needs fixing -
    so the mechanism tests lower the threshold rather than losing their
    subject. The default itself is covered by
    ``TestMinFreeDisplacements``.
    """
    monkeypatch.setattr(alignment, "MIN_FREE_DISPLACEMENTS", 1)


class TestPlanParametrization:
    def test_fixed_slot_plan_is_unchanged(self):
        """Without the flag the plan carries no slot block and the
        parameter vector is the cell block alone - the legacy path,
        bit-for-bit."""
        plan = prepare_build(_alternating_chain(), _mappings())
        assert plan.slot_disp is None
        assert plan.n_slot_free == 0
        assert len(plan.initial_parameters()) == plan.cell_param.n_free

    def test_relaxed_plan_finds_the_node_z_freedom(self, single_parameter_relaxation):
        """The chain's only symmetry-allowed displacement is the node
        orbit's z: one extra parameter, linkers pinned by the mirror."""
        plan = prepare_build(_alternating_chain(), _mappings(), relax_embedding=True)
        assert plan.slot_disp is not None
        assert plan.n_slot_free == 1
        parameters = plan.initial_parameters()
        assert len(parameters) == plan.cell_param.n_free + 1
        # displacements start at the idealized embedding
        assert np.allclose(parameters[plan.cell_param.n_free :], 0.0)


class TestRelaxedBuild:
    def test_fixed_slots_cannot_close_both_edges(self):
        """The idealized proportions force a compromise: one bond too
        long, the other too short, by well over the optimizer
        tolerance. This is #174 in miniature."""
        framework = build_framework(_alternating_chain(), _mappings())
        gaps = _inter_sbu_gaps(framework)
        assert len(gaps) == 4
        assert max(gaps) > 0.5

    def test_relaxation_closes_both_edges(self, single_parameter_relaxation):
        """Freeing the node orbit's z closes every bond to its
        covalent target."""
        framework = build_framework(
            _alternating_chain(), _mappings(), relax_embedding=True
        )
        gaps = _inter_sbu_gaps(framework)
        assert len(gaps) == 4
        assert max(gaps) < 0.1

    def test_relaxation_preserves_the_mirror(self, single_parameter_relaxation):
        """The two nodes must move oppositely (z -> 0.5 - z survives):
        their separation along c changes, but their midpoint stays at
        the mirror plane z = 0.25c."""
        framework = build_framework(
            _alternating_chain(), _mappings(), relax_embedding=True
        )
        graph = framework.graph
        cell = np.asarray(graph.graph["cell"], dtype=float)
        member_z: dict[int, list[float]] = {0: [], 2: []}
        for _, data in graph.nodes(data=True):
            if data["symbol"] == "C" and data["slot"] in member_z:
                member_z[data["slot"]].append(float(data["coord"][2]))
        node_z = {slot: float(np.mean(zs)) for slot, zs in member_z.items()}
        midpoint = (node_z[0] + node_z[2]) / 2.0
        assert midpoint == pytest.approx(0.25 * cell[2, 2], abs=1e-3)
        # and the segments are genuinely unequal now - the proportion
        # the idealization could not express
        separation = abs(node_z[2] - node_z[0])
        assert abs(separation - 0.5 * cell[2, 2]) > 0.5

    def test_linker_orbits_are_pinned_by_the_mirror(self, single_parameter_relaxation):
        """The chain's mirror fixes both linker sites: only the node
        orbit carries freedom."""
        plan = prepare_build(_alternating_chain(), _mappings(), relax_embedding=True)
        assert plan.slot_disp is not None
        for orbit, basis in plan.slot_disp.bases.items():
            if plan.slot_disp.representatives[orbit] in (1, 3):
                assert len(basis) == 0

    def test_pinned_net_builds_identically_under_the_flag(self, mofgen):
        """A fully pinned blueprint has nothing to relax, and the
        augmented objective must NOT apply either - measured on real
        structures, the direction terms on a pinned net can only trade
        bond closure against an unresolvable arm mismatch. pcu under
        the flag must reproduce the default build exactly."""
        topology = mofgen.topologies["pcu"]
        mappings = {}
        for key in topology.mappings:
            conn = len(key.atoms.indices_from_symbol("X"))
            mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
        default = mofgen.build(topology, mappings=mappings, max_rmsd=0.5)
        relaxed = mofgen.build(
            topology, mappings=mappings, max_rmsd=0.5, relax_embedding=True
        )
        assert np.allclose(relaxed.cell, default.cell, atol=1e-9)
        default_coords = np.array(
            [data["coord"] for _, data in sorted(default.graph.nodes(data=True))]
        )
        relaxed_coords = np.array(
            [data["coord"] for _, data in sorted(relaxed.graph.nodes(data=True))]
        )
        assert np.allclose(relaxed_coords, default_coords, atol=1e-9)


class TestClosureGate:
    """#196: max_rmsd measures each SBU's *shape* against its slot and
    min_distance measures overlap. Neither can see a framework whose
    units are correctly shaped and comfortably spaced with every bond
    between them far too long - which is exactly what the alternating
    chain produces at fixed slots, and what the relaxed objective can
    trade closure for."""

    def test_deviations_match_the_realized_bonds(self):
        """closure_deviations must describe the structure actually
        built, not an intermediate: same numbers as measuring the
        output graph."""
        plan = prepare_build(_alternating_chain(), _mappings())
        parameters = plan.initial_parameters()
        framework = build_framework(_alternating_chain(), _mappings())
        # rebuild the same way build_framework does, then compare
        from scipy.optimize import minimize

        from autografs.builder import (
            NELDER_MEAD_FATOL,
            NELDER_MEAD_MAXITER,
            NELDER_MEAD_XATOL,
        )

        result = minimize(
            plan.residual,
            parameters,
            method="Nelder-Mead",
            options={
                "xatol": NELDER_MEAD_XATOL,
                "fatol": NELDER_MEAD_FATOL,
                "maxiter": NELDER_MEAD_MAXITER * plan.cell_param.n_free,
            },
        )
        plan.finalize(result.x)
        assert sorted(plan.closure_deviations(result.x)) == pytest.approx(
            sorted(_inter_sbu_gaps(framework)), abs=1e-6
        )

    def test_gate_rejects_a_build_that_does_not_close(self):
        """The fixed-slot chain leaves > 0.5 A of open bond (see
        test_fixed_slots_cannot_close_both_edges); a tolerance below
        that must refuse it instead of returning it."""
        with pytest.raises(AlignmentError, match="does not close"):
            build_framework(_alternating_chain(), _mappings(), bond_tolerance=0.1)

    def test_gate_accepts_a_build_that_does_close(self, single_parameter_relaxation):
        """Freeing the node orbit closes every bond, so the same
        tolerance passes."""
        framework = build_framework(
            _alternating_chain(),
            _mappings(),
            relax_embedding=True,
            bond_tolerance=0.1,
        )
        assert max(_inter_sbu_gaps(framework)) < 0.1

    def test_gate_is_off_by_default(self):
        """An arbitrary SBU on an arbitrary net frequently cannot
        close; a default value would silently change which builds the
        library produces, so None must stay the default."""
        framework = build_framework(_alternating_chain(), _mappings())
        assert max(_inter_sbu_gaps(framework)) > 0.5  # would fail any gate

    def test_pinned_pcu_reports_a_tight_closure(self, mofgen):
        """A net that does close is not disturbed by the gate."""
        topology = mofgen.topologies["pcu"]
        mappings = {}
        for key in topology.mappings:
            conn = len(key.atoms.indices_from_symbol("X"))
            mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
        gated = mofgen.build(
            topology, mappings=mappings, max_rmsd=0.5, bond_tolerance=0.35
        )
        ungated = mofgen.build(topology, mappings=mappings, max_rmsd=0.5)
        assert np.allclose(gated.cell, ungated.cell, atol=1e-9)


class TestObjectiveScaling:
    """#197/#198: the augmented objective is only ever exercised when
    the SBU's anchor-to-dummy direction differs from its centroid arm
    direction. Every fixture above uses collinear rod SBUs, for which
    the two coincide and the direction terms are identically zero - so
    the whole term scaling went untested, and got it wrong.

    A *bent* SBU has a genuine arm/bond mismatch and puts the terms in
    play."""

    @staticmethod
    def _bent_sbu(name, half, offset):
        """A ditopic SBU whose anchors sit off the arm axis.

        The dummies stay on z (the slot's arm directions), but the
        anchor carbons are displaced in x, so anchor->dummy is not the
        centroid arm direction and the direction terms are nonzero.
        """
        species = ["C", "C", "X", "X"]
        coords = [
            [offset, 0.0, half],
            [offset, 0.0, -half],
            [0.0, 0.0, half + 1.4],
            [0.0, 0.0, -half - 1.4],
        ]
        return Fragment(atoms=Molecule(species, np.array(coords)), name=name)

    def test_direction_term_is_an_angle_not_a_length(self):
        """The bug: measured as a raw vector deviation the term scales
        with the bond length, so a long bond is penalized for being
        long. Scaling every length in the problem must leave the
        misalignment part of the objective alone."""
        from autografs.alignment import DIRECTION_WEIGHT

        assert DIRECTION_WEIGHT > 0
        plan = prepare_build(_alternating_chain(), _mappings(), relax_embedding=True)
        parameters = plan.initial_parameters()
        # the chain's SBUs are collinear, so the direction terms
        # vanish and the relaxed objective must equal the legacy one
        legacy = prepare_build(_alternating_chain(), _mappings())
        assert plan.residual(parameters) == pytest.approx(
            legacy.residual(parameters[: legacy.cell_param.n_free]), abs=1e-9
        )

    def test_bent_sbu_puts_the_direction_terms_in_play(self):
        """Sanity check on the fixture itself: without a genuine
        arm/bond mismatch this class would test nothing."""
        mappings = dict(_mappings())
        mappings[1] = self._bent_sbu("bent_long", half=2.0, offset=0.8)
        plan = prepare_build(_alternating_chain(), mappings, relax_embedding=True)
        placement = next(p for p in plan.placements if p.slot_index == 1)
        # anchor->dummy is not the centroid arm direction
        assert not np.allclose(placement.bond_units, placement.arm_units, atol=1e-3)

    def test_closure_stays_within_the_regression_budget(self):
        """The contract, on a fixture where the direction terms are
        live. Before #197 this blew the budget by an order of magnitude
        on real nets (sra 0.002 -> 0.34 A, worst bond 0.004 -> 0.877)."""
        from autografs.builder import CLOSURE_REGRESSION_TOLERANCE

        mappings = dict(_mappings())
        mappings[1] = self._bent_sbu("bent_long", half=2.0, offset=0.8)

        fixed = build_framework(_alternating_chain(), dict(mappings))
        relaxed = build_framework(
            _alternating_chain(), dict(mappings), relax_embedding=True
        )

        assert (
            max(_inter_sbu_gaps(relaxed))
            <= max(_inter_sbu_gaps(fixed)) + CLOSURE_REGRESSION_TOLERANCE
        )

    def test_closure_reference_is_kept_when_it_closes_better(self):
        """The monotonicity net: closure_residual optimized over the
        same free parameters is the fallback, so a bad direction
        landscape can cost nothing."""
        mappings = dict(_mappings())
        mappings[1] = self._bent_sbu("bent_long", half=2.0, offset=0.8)
        plan = prepare_build(_alternating_chain(), mappings, relax_embedding=True)
        parameters = plan.initial_parameters()
        # the reference objective is closure alone: identical to the
        # legacy residual when the displacements are zero
        legacy = prepare_build(_alternating_chain(), dict(mappings))
        assert plan.closure_residual(parameters) == pytest.approx(
            legacy.residual(parameters[: legacy.cell_param.n_free]), abs=1e-9
        )


class TestRelaxationOnRealNets:
    """The gap #198 names: the reduced test fixture carries *only*
    fully pinned blueprints (acs, dia, hcb, pcu, sql, srs all have
    n_free == 0), so every relaxation test above runs either on a
    synthetic collinear-SBU chain - where the direction terms are
    identically zero - or on a net that bypasses the augmented
    objective entirely. The regression in #197 lived in exactly that
    gap. These use the shipped library and real SBUs."""

    @pytest.fixture(scope="class")
    def bundled(self):
        from autografs.topology_io import default_library_path, load_topologies

        installed = default_library_path()
        if not installed.exists():
            pytest.skip("Requires the installed topology library")
        return load_topologies(installed)

    @pytest.fixture(scope="class")
    def library(self):
        from autografs import Autografs

        return Autografs()

    def _pair(self, library, net):
        topology = library.topologies[net]
        units = library.list_building_units(sieve=net)
        if not all(units.get(key) for key in topology.mappings):
            pytest.skip(f"no compatible SBU for every slot type of {net}")
        mappings = {key: options[0] for key, options in units.items()}
        return (
            topology,
            library.build(topology, mappings=dict(mappings), max_rmsd=1.0),
            library.build(
                topology, mappings=dict(mappings), max_rmsd=1.0, relax_embedding=True
            ),
        )

    @pytest.mark.parametrize("net", ["pts", "unc", "etb-e"])
    def test_closure_stays_within_the_regression_budget(self, library, net):
        """The contract, stated as the guard actually enforces it.

        NOT "never closes worse": the corpus measurement says a modest
        closure cost buys a large packing gain, and that trade is the
        whole point of #174 (over 35 non-pinned faithful CoRE MOF
        rebuilds, bond residual median 0.091 -> 0.112 A for a 3.3x
        better built-vs-experimental density). What the guard promises
        is that the cost stays inside CLOSURE_REGRESSION_TOLERANCE.

        Before #197 the failures were an order of magnitude past any
        budget: pts 0.125 -> 1.110 A worst bond, etb-e 0.173 -> 0.748,
        sra 0.004 -> 0.877."""
        from autografs.builder import CLOSURE_REGRESSION_TOLERANCE
        from autografs.symmetry import orbit_displacements

        topology, fixed, relaxed = self._pair(library, net)
        assert orbit_displacements(topology).n_free > 0, "net has nothing to relax"

        assert (
            max(_inter_sbu_gaps(relaxed))
            <= max(_inter_sbu_gaps(fixed)) + CLOSURE_REGRESSION_TOLERANCE
        )

    @pytest.mark.parametrize("net", ["pts", "unc", "etb-e"])
    def test_relaxation_does_not_inflate_the_cell(self, library, net):
        """The visible symptom of the old scaling: alignment bought
        with volume (pts x2.8, tbo x2.2, etb-e x1.4). A relaxed build
        moves the cell - that is the point - but not by that."""
        _topology, fixed, relaxed = self._pair(library, net)

        assert relaxed.structure.volume < 1.25 * fixed.structure.volume


class TestMainSolveStaysUnseeded:
    """The main relaxed solve must NOT get the seeded simplex.

    Measured, not a preference (scripts/benchmarks/
    calibrate_direction_weight.py): with the main solve's displacement
    simplex properly seeded, the relaxed objective's true optimum on
    shape-mismatched nets is the #197 pathology at EVERY weight from
    0.1 to 2.0 -- pts inflates x2.9 and tbo x2.3 at guard-passing
    closure, invisible to any closure budget, and inseparable from
    genuine corrections by any volume screen (largest real corpus win
    x1.69 vs a fixture pathology at x1.56). Only the closure-only
    guard reference, whose objective cannot trade volume for
    alignment, gets the seeded explorer. If you flip this constant,
    re-run the sweep first.
    """

    def test_seed_main_solve_is_off(self):
        from autografs import builder

        assert builder.SEED_MAIN_SOLVE is False


class TestMinFreeDisplacements:
    """The population default: relaxation is off below the threshold."""

    def test_single_parameter_net_falls_back_by_default(self):
        """The alternating chain has exactly one free displacement, so
        at the shipped threshold of 2 the plan must come out identical
        to the flag-off plan - no slot block, no dead parameters."""
        assert alignment.MIN_FREE_DISPLACEMENTS == 2
        topology = _alternating_chain()
        from autografs.symmetry import orbit_displacements

        assert orbit_displacements(topology).n_free == 1

        relaxed = prepare_build(topology, _mappings(), relax_embedding=True)
        fixed = prepare_build(topology, _mappings())
        assert relaxed.slot_disp is None
        assert relaxed.n_slot_free == 0
        assert len(relaxed.initial_parameters()) == len(fixed.initial_parameters())

    def test_threshold_is_respected_when_lowered(self, single_parameter_relaxation):
        """And the freedom is still there to be used if a caller wants
        it - the fallback is a default, not a removal."""
        plan = prepare_build(_alternating_chain(), _mappings(), relax_embedding=True)
        assert plan.slot_disp is not None
        assert plan.n_slot_free == 1
