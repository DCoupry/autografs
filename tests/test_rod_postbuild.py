"""Rod frameworks after the build: rod-aware fingerprints and
lateral-linker functionalization.

Fixtures are the synthetic Zn-O pillar rod MOF on pcu (shared with
test_rods / test_deconstruct) and the hand-built 4_1 helices of
test_rods, whose enantiomers must stay distinct.
"""

import os

import networkx
import numpy as np
import pytest
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure

from autografs import fingerprint, rod_fingerprint
from autografs.deconstruct import Deconstruction
from autografs.framework import Framework
from autografs.rod_fingerprint import RodAssemblyFingerprint, match_rod

from .test_deconstruct import _rod_pillar_structure
from .test_rods import _helix


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    fixture = os.path.join(os.path.dirname(__file__), "data", "topologies_fixture.json")
    return Autografs(topofile=fixture)


@pytest.fixture(scope="module")
def pillar(mofgen):
    """(harvest, deconstruction, built rod framework) of the pillar."""
    from autografs.rod_build import build_rod_framework

    structure = _rod_pillar_structure(1)
    harvest = mofgen.harvest([structure])
    rod = harvest.rods["rod_OZn"]
    linker = harvest.fragments[
        next(n for n, k in harvest.kinds.items() if k == "linker")
    ]
    built = build_rod_framework(mofgen.topologies["pcu"], rod, linker)
    return harvest, mofgen.deconstruct(structure), built


def _rod_only(structure, rod):
    """A minimal Deconstruction holding one rod and no finite units."""
    from collections import Counter

    return Deconstruction(
        structure=structure,
        fragments={},
        units=[],
        quotient_edges=Counter(),
        net_candidates=["x"],
        rod_units=[rod],
    )


class TestRodFingerprint:
    def test_experimental_meets_built(self, pillar):
        harvest, decon, built = pillar
        experimental = rod_fingerprint.from_deconstruction(
            decon, rods=harvest.rods, library=harvest.fragments
        )
        hypothetical = rod_fingerprint.from_framework(built)
        assert experimental == hypothetical
        assert hash(experimental) == hash(hypothetical)
        assert experimental.nets == ("pcu",)
        assert experimental.rods == (("rod_OZn", 1),)
        assert experimental.blocks == (("linker_C4H4N2_2X", 2),)
        assert experimental.is_buildable_vocabulary
        assert str(experimental) == "pcu: rod_OZn + 2xlinker_C4H4N2_2X"

    def test_round_trip_through_the_built_structure(self, mofgen, pillar):
        harvest, decon, built = pillar
        again = mofgen.deconstruct(built.structure)
        assert rod_fingerprint.from_deconstruction(
            again, rods=harvest.rods, library=harvest.fragments
        ) == rod_fingerprint.from_framework(built)

    def test_supercells_fingerprint_identically(self, mofgen, pillar):
        harvest, decon, built = pillar
        reference = rod_fingerprint.from_framework(built)
        # a two-repeat cell of the same structure (rod screw order 2)
        doubled = mofgen.deconstruct(_rod_pillar_structure(2))
        assert (
            rod_fingerprint.from_deconstruction(
                doubled, rods=harvest.rods, library=harvest.fragments
            )
            == reference
        )
        # a supercell of the built framework, nets read through the
        # supercell's name suffix
        assert rod_fingerprint.from_framework(built.supercell((2, 1, 1))) == reference

    def test_local_naming_without_vocabulary(self, pillar):
        harvest, decon, _built = pillar
        # without vocabularies, the names a one-structure harvest gives
        local = rod_fingerprint.from_deconstruction(decon)
        assert local.rods == (("rod_OZn", 1),)

    def test_metal_swap_is_unmatched(self, mofgen, pillar):
        harvest, _decon, _built = pillar
        structure = _rod_pillar_structure(1)
        swapped = Structure(
            structure.lattice,
            ["Cd" if s.specie.symbol == "Zn" else s.specie.symbol for s in structure],
            structure.frac_coords,
        )
        fp = rod_fingerprint.from_deconstruction(
            mofgen.deconstruct(swapped), rods=harvest.rods, library=harvest.fragments
        )
        assert fp.rods == (("unmatched:rod_CdO", 1),)
        assert not fp.is_buildable_vocabulary

    def test_enantiomeric_helices_differ(self):
        right, right_rod = _helix(sense=1)
        left, left_rod = _helix(sense=-1)
        vocabulary = {}
        from autografs.rods import merge_rod, rod_fragment

        merge_rod(vocabulary, rod_fragment(right, right_rod), "rod_CN")
        assert match_rod(vocabulary, rod_fragment(right, right_rod), "rod_CN") == (
            "rod_CN"
        )
        assert match_rod(vocabulary, rod_fragment(left, left_rod), "rod_CN") is None

        same = rod_fingerprint.from_deconstruction(
            _rod_only(right, right_rod), rods=vocabulary
        )
        mirrored = rod_fingerprint.from_deconstruction(
            _rod_only(left, left_rod), rods=vocabulary
        )
        # 4 chemical repeats per cell, no finite blocks: gcd-reduced to 1
        assert same.rods == (("rod_CN", 1),)
        assert mirrored.rods == (("unmatched:rod_CN", 1),)
        assert same != mirrored

    def test_without_vocabulary_enantiomers_get_distinct_local_names(self):
        # two hand-built helices of opposite hand in ONE deconstruction
        right, right_rod = _helix(sense=1)
        left, left_rod = _helix(sense=-1)
        lattice = Lattice.tetragonal(50.0, 8.0)
        species = [s.specie.symbol for s in right] + [s.specie.symbol for s in left]
        coords = np.vstack([right.cart_coords, left.cart_coords + [25.0, 0.0, 0.0]])
        combined = Structure(lattice, species, coords, coords_are_cartesian=True)
        n = len(right)
        left_shifted = type(left_rod)(
            atom_indices=[i + n for i in left_rod.atom_indices],
            axis=left_rod.axis,
            repeat_length=left_rod.repeat_length,
            generator=left_rod.generator,
            poe_indices=[i + n for i in left_rod.poe_indices],
            n_connections=left_rod.n_connections,
        )
        decon = _rod_only(combined, right_rod)
        decon.rod_units.append(left_shifted)
        fp = rod_fingerprint.from_deconstruction(decon)
        assert fp.rods == (("rod_CN", 1), ("rod_CN_2", 1))

    def test_finite_inputs_refused(self, mofgen):
        pcu = mofgen.topologies["pcu"]
        mappings = {}
        for key in pcu.mappings:
            conn = len(key.atoms.indices_from_symbol("X"))
            mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
        finite = mofgen.build(pcu, mappings=mappings)
        with pytest.raises(ValueError, match="Not a rod"):
            rod_fingerprint.from_framework(finite)
        with pytest.raises(ValueError, match="No rod units"):
            rod_fingerprint.from_deconstruction(mofgen.deconstruct(finite.structure))

    def test_finite_fingerprint_unchanged(self, pillar):
        _harvest, decon, _built = pillar
        # the finite fingerprint still refuses rod deconstructions, and a
        # rod fingerprint is a different type that never equals a finite one
        with pytest.raises(ValueError, match="Rod units"):
            fingerprint.from_deconstruction(decon)
        finite = fingerprint.AssemblyFingerprint(
            nets=("pcu",), blocks=(("linker_C4H4N2_2X", 2), ("rod_OZn", 1))
        )
        assert finite != rod_fingerprint.from_deconstruction(decon)
        assert isinstance(
            rod_fingerprint.from_deconstruction(decon), RodAssemblyFingerprint
        )


class TestRodLateralFunctionalization:
    def test_sites_are_lateral_hydrogens_only(self, pillar):
        _harvest, _decon, built = pillar
        rod_atoms = {
            n for n, d in built.graph.nodes(data=True) if d["sbu"] == "rod_OZn"
        }
        sites = built.functionalizable_sites()
        assert sites
        assert not set(sites) & rod_atoms
        assert all(built.graph.nodes[s]["symbol"] == "H" for s in sites)

    def test_functionalize_lateral_hydrogen(self, pillar, tmp_path):
        _harvest, _decon, built = pillar
        site = built.functionalizable_sites()[0]
        parent = next(iter(built.graph[site]))
        slot = built.graph.nodes[parent]["slot"]
        out = built.functionalize(site, "methyl")
        assert len(out) == len(built) + 3  # H -> CH3
        assert out.is_rod
        assert out.graph.graph["rod_build"] is True
        assert sorted(out.graph) == list(range(len(out)))
        # provenance: the new atoms join the lateral's slot, rod untouched
        assert out.slots == built.slots
        assert sum(1 for _, d in out.graph.nodes(data=True) if d["slot"] == slot) == (
            sum(1 for _, d in built.graph.nodes(data=True) if d["slot"] == slot) + 3
        )
        assert out.symbols.count("Zn") == built.symbols.count("Zn")
        assert networkx.number_connected_components(out.graph) == (
            networkx.number_connected_components(built.graph)
        )
        # the methyl carbon sits on the old C-H direction at the
        # tabulated C-C length (no contact assertion: the synthetic
        # pillar cell is 6.65 A wide, too crowded for any methyl)
        from pymatgen.core.bonds import get_bond_length

        heads = [
            n
            for n in out.graph
            if out.graph.nodes[n]["symbol"] == "C"
            and out.graph.nodes[n]["slot"] == slot
            and sum(out.graph.nodes[m]["symbol"] == "H" for m in out.graph[n]) == 3
        ]
        assert len(heads) == 1
        (carbon_parent,) = (
            m for m in out.graph[heads[0]] if out.graph.nodes[m]["symbol"] != "H"
        )
        bond = np.linalg.norm(
            out.graph.nodes[heads[0]]["coord"] - out.graph.nodes[carbon_parent]["coord"]
        )
        assert bond == pytest.approx(float(get_bond_length("C", "C", bond_order=1)))
        # the assembly fingerprint reads provenance, so it is unchanged
        assert rod_fingerprint.from_framework(out) == rod_fingerprint.from_framework(
            built
        )
        # the marker survives save/load, and the guards with it
        loaded = Framework.load(out.save(tmp_path / "fn.json"))
        assert loaded.is_rod
        with pytest.raises(ValueError, match="rod framework"):
            loaded.defects(fraction=0.1, seed=1)

    def test_rod_atoms_refused(self, pillar):
        _harvest, _decon, built = pillar
        rod_atom = next(n for n, d in built.graph.nodes(data=True) if d["slot"] == 0)
        with pytest.raises(ValueError, match="rod atoms"):
            built.functionalize(rod_atom, "methyl")

    def test_connection_points_refused(self, pillar):
        _harvest, _decon, built = pillar
        # the pyrazine N bonds the rod through an explicit edge (no tags)
        anchor = next(
            n
            for n, d in built.graph.nodes(data=True)
            if d["symbol"] == "N"
            and any(built.graph.nodes[m]["sbu"] == "rod_OZn" for m in built.graph[n])
        )
        with pytest.raises(ValueError, match="connection point"):
            built.functionalize(anchor, "methyl")

    def test_one_bad_site_refuses_the_whole_call(self, pillar):
        _harvest, _decon, built = pillar
        site = built.functionalizable_sites()[0]
        with pytest.raises(ValueError, match="rod atoms"):
            built.functionalize([0, site], "methyl")

    def test_other_edits_still_refused(self, pillar):
        _harvest, _decon, built = pillar
        lateral = max(built.slots)
        with pytest.raises(ValueError, match="rod framework"):
            built.rotate(lateral, 0.5)
        with pytest.raises(ValueError, match="rod framework"):
            built.flip(lateral)
        with pytest.raises(ValueError, match="rod framework"):
            built.defects(slots=[lateral])

    def test_empty_slot_marker_survives(self, pillar):
        _harvest, _decon, built = pillar
        # the marker is graph-level; functionalize must carry it like
        # every other graph marker (synthetic value, propagation only)
        graph = built.graph.copy()
        graph.graph["rod_empty_slots"] = [7, 9]
        marked = Framework(graph, name=built.name)
        out = marked.functionalize(marked.functionalizable_sites()[0], "methyl")
        assert out.graph.graph["rod_empty_slots"] == [7, 9]
        assert out.graph.graph["rod_build"] is True
