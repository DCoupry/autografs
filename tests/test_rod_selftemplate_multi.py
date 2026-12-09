"""Rod self-blueprints holding several rods of one species.

``rod_topology_from_deconstruction_multi`` gives every rod of a
deconstruction its own node slots and its own run in one P1 blueprint.
The oracle is cell-choice invariance: a supercell of a one-rod crystal
holds several copies of the same rod, and its multi-rod blueprint must
describe the same net as the primitive cell's one-rod blueprint - the
signature of the rod-form quotient agrees, and a framework built on the
primitive blueprint verifies against the supercell's runs.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from .test_deconstruct import (
    FIXTURE_PATH,
    _helical_rod_structure,
    _rod_pillar_structure,
)

STRUCTURES = {
    "pillar": lambda: _rod_pillar_structure(1),
    "helical": lambda: _helical_rod_structure(2),
}


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


def _deconstruct(mofgen, label, supercell=(1, 1, 1)):
    structure = STRUCTURES[label]()
    structure.make_supercell(list(supercell))
    return mofgen.deconstruct(structure)


def _rod_form_signature(topology, runs):
    from autografs.net import net_signature, topology_rod_quotient_edges

    return net_signature(topology_rod_quotient_edges(topology, runs), contract=False)


def _slot_record(topology):
    return [
        (
            slot.name,
            [str(site.specie) for site in slot.atoms],
            slot.atoms.cart_coords.tolist(),
            list(slot.atoms.site_properties["tags"]),
        )
        for slot in topology.slots
    ]


@pytest.fixture(scope="module", params=sorted(STRUCTURES))
def primitive(request, mofgen):
    """(label, topology, run, laterals, fragment) of a one-rod crystal."""
    from autografs.extract_topology import rod_topology_from_deconstruction

    result = _deconstruct(mofgen, request.param)
    topology, run, lateral_mapping, fragment = rod_topology_from_deconstruction(result)
    laterals = {
        index: copy.deepcopy(result.fragments[name])
        for index, name in lateral_mapping.items()
    }
    return request.param, topology, run, laterals, fragment


class TestSingleRodUnchanged:
    @pytest.mark.parametrize("label", sorted(STRUCTURES))
    def test_multi_reduces_to_the_single_rod_path(self, mofgen, label):
        from autografs.extract_topology import (
            rod_topology_from_deconstruction,
            rod_topology_from_deconstruction_multi,
        )

        result = _deconstruct(mofgen, label)
        single = rod_topology_from_deconstruction(result)
        multi = rod_topology_from_deconstruction_multi(result)
        assert _slot_record(single[0]) == _slot_record(multi[0])
        assert multi[1] == [single[1]]
        assert multi[2] == single[2]
        assert multi[3].name == single[3].name

    def test_single_rod_entry_still_refuses_several_rods(self, mofgen):
        from autografs.exceptions import TopologyExtractionError
        from autografs.extract_topology import rod_topology_from_deconstruction

        result = _deconstruct(mofgen, "pillar", (2, 1, 1))
        with pytest.raises(TopologyExtractionError, match="exactly one rod"):
            rod_topology_from_deconstruction(result)


class TestSeveralRods:
    @pytest.mark.parametrize("supercell", [(2, 1, 1), (2, 2, 1)])
    def test_one_run_per_rod_on_disjoint_slots(self, mofgen, primitive, supercell):
        from autografs.extract_topology import rod_topology_from_deconstruction_multi

        label, _topology, run, _laterals, _fragment = primitive
        result = _deconstruct(mofgen, label, supercell)
        n_rods = supercell[0] * supercell[1]
        assert len(result.rod_units) == n_rods
        topology, runs, lateral_mapping, fragment = (
            rod_topology_from_deconstruction_multi(result)
        )
        assert len(runs) == n_rods
        assert all(type(a_run) is type(run) for a_run in runs)
        claimed = [s for a_run in runs for s in a_run.slots]
        assert len(claimed) == len(set(claimed))
        # laterals first, then each rod's repeats, each run its own prefix
        assert set(claimed) | set(lateral_mapping) == set(range(len(topology)))
        for r, a_run in enumerate(runs):
            assert all(
                topology.slots[s].name.startswith(f"rod{r}_repeat_")
                for s in a_run.slots
            )
            assert len(a_run.slots) == max(1, fragment.repeat.screw_order)
            assert a_run.direction == run.direction
        assert fragment.matches(_fragment)

    @pytest.mark.parametrize("supercell", [(2, 1, 1), (2, 2, 1)])
    def test_supercell_blueprint_is_the_primitive_net(
        self, mofgen, primitive, supercell
    ):
        from autografs.extract_topology import rod_topology_from_deconstruction_multi

        label, topology, run, _laterals, _fragment = primitive
        result = _deconstruct(mofgen, label, supercell)
        multi_topology, runs, _mapping, _fragment = (
            rod_topology_from_deconstruction_multi(result)
        )
        assert _rod_form_signature(multi_topology, runs) == _rod_form_signature(
            topology, run
        )

    def test_primitive_build_verifies_against_the_multi_rod_runs(
        self, mofgen, primitive
    ):
        from autografs.extract_topology import rod_topology_from_deconstruction_multi
        from autografs.rod_build import build_rod_framework

        label, topology, run, laterals, fragment = primitive
        built = build_rod_framework(
            topology,
            fragment,
            laterals,
            run=run,
            min_distance=None,
            bond_tolerance=10.0,
            initial_scale=1.0,
            scale_band=0.25,
        )
        result = _deconstruct(mofgen, label, (2, 1, 1))
        multi_topology, runs, _mapping, _fragment = (
            rod_topology_from_deconstruction_multi(result)
        )
        built.verify_net(multi_topology, runs=runs)

    def test_dropping_a_run_breaks_the_net(self, mofgen):
        # every rod must carry its continuation: a blueprint that
        # forgets one run describes a lower-periodic graph, not the net
        from autografs.extract_topology import rod_topology_from_deconstruction_multi

        result = _deconstruct(mofgen, "pillar", (2, 1, 1))
        topology, runs, _mapping, _fragment = rod_topology_from_deconstruction_multi(
            result
        )
        assert _rod_form_signature(topology, runs[:1]) != _rod_form_signature(
            topology, runs
        )


class TestSpecies:
    def _patched(self, monkeypatch, transform):
        """Make rod_fragment hand back a transformed fragment for rod 1."""
        import autografs.rods as rods

        original = rods.rod_fragment
        calls = []

        def patched(structure, rod_unit, **kwargs):
            fragment = original(structure, rod_unit, **kwargs)
            calls.append(fragment)
            if len(calls) == 2:
                fragment = replace(fragment, repeat=transform(fragment.repeat))
            return fragment

        monkeypatch.setattr(rods, "rod_fragment", patched)

    def test_different_species_are_refused(self, mofgen, monkeypatch):
        from autografs.exceptions import TopologyExtractionError
        from autografs.extract_topology import rod_topology_from_deconstruction_multi

        result = _deconstruct(mofgen, "helical", (2, 1, 1))
        self._patched(monkeypatch, lambda rep: replace(rep, screw_angle=90.0))
        with pytest.raises(TopologyExtractionError, match="one rod species"):
            rod_topology_from_deconstruction_multi(result)

    def test_enantiomers_are_one_species(self):
        # a centrosymmetric crystal holds both hands of a helix (etb);
        # identity keeps them apart, the self-blueprint does not need to
        import numpy as np

        from autografs.extract_topology import _mirrored_repeat, _one_rod_species
        from autografs.rods import RodRepeat

        right = RodRepeat(
            symbols=["Zn", "O", "O"],
            axial=np.array([0.0, 0.6, 1.4]),
            radial=np.array([1.0, 1.8, 2.3]),
            angular=np.array([0.0, 0.7, 2.1]),
            repeat_length=2.0,
            screw_order=4,
            screw_angle=90.0,
            n_connections=2,
        )
        left = _mirrored_repeat(right)
        assert left.screw_angle == -90.0
        assert not right.matches(left)
        assert _one_rod_species(right, left)
        assert _one_rod_species(right, right)
        other = replace(right, screw_angle=60.0)
        assert not _one_rod_species(right, other)

    def test_each_run_keeps_its_own_signed_screw(self, mofgen, monkeypatch):
        from autografs.extract_topology import (
            _mirrored_repeat,
            rod_topology_from_deconstruction_multi,
        )

        result = _deconstruct(mofgen, "helical", (2, 1, 1))
        self._patched(monkeypatch, _mirrored_repeat)
        _topology, runs, _mapping, fragment = rod_topology_from_deconstruction_multi(
            result
        )
        assert runs[0].screw_angle == fragment.repeat.screw_angle
        assert runs[1].screw_angle == -fragment.repeat.screw_angle


class TestRefusals:
    def test_interpenetrated_structures_are_refused(self, mofgen):
        from autografs.exceptions import TopologyExtractionError
        from autografs.extract_topology import rod_topology_from_deconstruction_multi

        result = replace(_deconstruct(mofgen, "pillar"), n_periodic_components=2)
        with pytest.raises(TopologyExtractionError, match="interpenetrated"):
            rod_topology_from_deconstruction_multi(result)

    def test_finite_structures_have_no_rod_recipe(self, mofgen):
        from autografs.exceptions import TopologyExtractionError
        from autografs.extract_topology import rod_topology_from_deconstruction_multi

        result = replace(_deconstruct(mofgen, "pillar"), blueprint=None)
        with pytest.raises(TopologyExtractionError, match="No rod recipe"):
            rod_topology_from_deconstruction_multi(result)
