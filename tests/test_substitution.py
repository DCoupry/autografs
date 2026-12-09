"""
Tests for post-build substitution (autografs.substitution):
Framework.substitute (mixed-linker / mixed-node swaps) and
Framework.exchange_metal (mixed-metal element swaps).

Built on the same MOF-5 (pcu) build as test_editing, so every edit is
exercised on a real periodic bond graph with boundary-crossing bonds.
"""

import os
from collections import Counter

import networkx
import numpy as np
import pytest

from autografs.exceptions import AlignmentError

FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)
LINKER = "Benzene_linear"
NODE = "Zn_mof5_octahedral"


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


@pytest.fixture(scope="module")
def mof5(mofgen):
    """One shared MOF-5 build; tests must not mutate it."""
    topology = mofgen.topologies["pcu"]
    mappings = {}
    for key in topology.mappings:
        conn = len(key.atoms.indices_from_symbol("X"))
        mappings[key] = {6: NODE, 2: LINKER}[conn]
    return mofgen.build(topology, mappings=mappings, refine_cell=True, max_rmsd=0.5)


@pytest.fixture(scope="module")
def amino_linker(mofgen):
    """NH2-BDC core: the classic multivariate partner of BDC."""
    linker = mofgen.sbu[LINKER].copy()
    hydrogen = next(i for i, s in enumerate(linker.atoms) if s.specie.symbol == "H")
    linker.functionalize(index=hydrogen, functional_group="amine")
    linker.name = "Aminobenzene_linear"
    return linker


def slot_of(framework, name):
    return next(s for s, n in framework.slots.items() if n == name)


def slot_coords(framework, slot):
    return np.array(
        [d["coord"] for _, d in framework.graph.nodes(data=True) if d["slot"] == slot]
    )


def inter_unit_bonds(framework):
    graph = framework.graph
    return [
        (u, v)
        for u, v in graph.edges
        if graph.nodes[u]["slot"] != graph.nodes[v]["slot"]
    ]


def max_nearest_displacement(a, b):
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(distances.min(axis=1).max())


class TestSelfSubstitution:
    """Replacing a unit by itself restores it (exactly for symmetric units)."""

    @pytest.mark.parametrize("name", [LINKER, NODE])
    def test_identity(self, mofgen, mof5, name):
        slot = slot_of(mof5, name)
        out = mof5.substitute(name, mofgen.sbu[name], slots=[slot])
        assert len(out) == len(mof5)
        assert out.graph.number_of_edges() == mof5.graph.number_of_edges()
        assert out.formula == mof5.formula
        assert Counter(out.mmtypes) == Counter(mof5.mmtypes)
        assert out.slots == mof5.slots
        # same atoms, same places (the node's Zn4O core has two
        # arm-equivalent orientations; the overlay tie-break keeps it)
        assert (
            max_nearest_displacement(slot_coords(mof5, slot), slot_coords(out, slot))
            < 1e-6
        )
        assert out.min_contact() == pytest.approx(mof5.min_contact())

    def test_identity_bent_linker(self, mofgen):
        """A ditopic linker without an axial C2 (benzil): its spin about
        the connection axis must not be folded modulo a half turn."""
        topology = mofgen.topologies["pcu"]
        mappings = {}
        for key in topology.mappings:
            conn = len(key.atoms.indices_from_symbol("X"))
            mappings[key] = {6: NODE, 2: "Benzil_linear"}[conn]
        built = mofgen.build(
            topology, mappings=mappings, refine_cell=True, max_rmsd=0.5
        )
        for slot in [s for s, n in built.slots.items() if n == "Benzil_linear"]:
            out = built.substitute(
                "Benzil_linear", mofgen.sbu["Benzil_linear"], slots=[slot]
            )
            assert (
                max_nearest_displacement(
                    slot_coords(built, slot), slot_coords(out, slot)
                )
                < 0.3
            ), slot

    def test_empty_selection_keeps_charges(self, mofgen, mof5):
        from autografs.framework import Framework

        graph = mof5.graph.copy()
        for _, data in graph.nodes(data=True):
            data["charge"] = 0.0
        graph.graph["charge_method"] = "test"
        charged = Framework(graph)
        out = charged.substitute(LINKER, mofgen.sbu[LINKER], slots=[])
        assert out.graph.graph["charge_method"] == "test"
        out = charged.substitute(LINKER, mofgen.sbu[LINKER], fraction=0.0)
        assert all("charge" in d for _, d in out.graph.nodes(data=True))
        out = charged.exchange_metal("Zn", "Cu", fraction=0.0)
        assert out.graph.graph["charge_method"] == "test"

    def test_input_untouched(self, mofgen, mof5):
        before = (len(mof5), mof5.graph.number_of_edges(), dict(mof5.slots))
        mof5.substitute(LINKER, mofgen.sbu[LINKER], fraction=1.0, seed=0)
        assert before == (len(mof5), mof5.graph.number_of_edges(), dict(mof5.slots))


@pytest.fixture(scope="module")
def mtv(mof5, amino_linker):
    """2x2x2 MOF-5 supercell with half its linkers aminated."""
    return mof5.supercell(2).substitute(LINKER, amino_linker, fraction=0.5, seed=7)


class TestMixedLinker:
    def test_counts_and_formula(self, mof5, mtv):
        names = Counter(mtv.slots.values())
        assert names[NODE] == 8
        assert names[LINKER] == 12
        assert names["Aminobenzene_linear"] == 12
        # one H replaced by NH2 per substituted linker
        composition = mtv.structure.composition
        assert composition["N"] == 12
        assert composition["H"] == 8 * 12 - 12 + 12 * 2

    def test_bonds_to_neighbours_kept(self, mof5, mtv):
        # every substituted linker remakes its two bonds to the nodes
        assert len(inter_unit_bonds(mtv)) == 8 * len(inter_unit_bonds(mof5))
        for slot, name in mtv.slots.items():
            if name != "Aminobenzene_linear":
                continue
            atoms = [n for n, d in mtv.graph.nodes(data=True) if d["slot"] == slot]
            partners = {
                mtv.graph.nodes[p]["sbu"]
                for a in atoms
                for p in mtv.graph.neighbors(a)
                if mtv.graph.nodes[p]["slot"] != slot
            }
            assert partners == {NODE}

    def test_tags_pair_across_new_bonds(self, mtv):
        graph = mtv.graph
        for u, v in inter_unit_bonds(mtv):
            assert graph.nodes[u]["tag"] > 0
            assert graph.nodes[u]["tag"] == graph.nodes[v]["tag"]

    def test_contiguous_ids_and_one_component(self, mtv):
        assert sorted(mtv.graph) == list(range(len(mtv)))
        assert networkx.is_connected(mtv.graph)

    def test_validates(self, mtv):
        report = mtv.validate()
        assert report.ok, report

    def test_seeded(self, mof5, amino_linker):
        big = mof5.supercell(2)
        a = big.substitute(LINKER, amino_linker, fraction=0.5, seed=3).slots
        b = big.substitute(LINKER, amino_linker, fraction=0.5, seed=3).slots
        assert a == b

    def test_supercell_after_substitution_exact(self, mof5, amino_linker):
        sub = mof5.substitute(LINKER, amino_linker, slots=[slot_of(mof5, LINKER)])
        big = sub.supercell(2)
        assert len(big) == 8 * len(sub)
        assert big.graph.number_of_edges() == 8 * sub.graph.number_of_edges()
        assert networkx.is_connected(big.graph)

    def test_save_load_round_trip(self, mtv, tmp_path):
        from autografs.framework import Framework

        path = tmp_path / "mtv.json"
        mtv.save(path)
        back = Framework.load(path)
        assert back.slots == mtv.slots
        assert back.mmtypes == mtv.mmtypes
        assert back.graph.number_of_edges() == mtv.graph.number_of_edges()

    def test_new_atoms_typed(self, mtv):
        nitrogens = [d for _, d in mtv.graph.nodes(data=True) if d["symbol"] == "N"]
        assert nitrogens
        assert all(d["ufftype"].startswith("N_") for d in nitrogens)


class TestSubstituteErrors:
    def test_unknown_name(self, mofgen, mof5):
        with pytest.raises(ValueError, match="No placed SBU"):
            mof5.substitute("nope", mofgen.sbu[LINKER], fraction=0.5)

    def test_fraction_xor_slots(self, mofgen, mof5):
        with pytest.raises(ValueError, match="exactly one"):
            mof5.substitute(LINKER, mofgen.sbu[LINKER])

    def test_slot_of_wrong_name(self, mofgen, mof5):
        with pytest.raises(ValueError, match="do not hold"):
            mof5.substitute(LINKER, mofgen.sbu[LINKER], slots=[slot_of(mof5, NODE)])

    def test_connection_count_mismatch(self, mofgen, mof5):
        with pytest.raises(ValueError, match="connection points"):
            mof5.substitute(NODE, mofgen.sbu[LINKER], slots=[slot_of(mof5, NODE)])

    def test_shape_mismatch(self, mofgen, mof5):
        hexagonal = mofgen.sbu["Benzene_hexagonal"]
        with pytest.raises(AlignmentError, match="does not fit"):
            mof5.substitute(NODE, hexagonal, slots=[slot_of(mof5, NODE)])

    def test_bond_tolerance(self, mofgen, mof5):
        # a much longer linker cannot close onto the same two nodes
        long = mofgen.sbu["Triphenyl_linear"]
        slot = slot_of(mof5, LINKER)
        with pytest.raises(AlignmentError, match="bond_tolerance"):
            mof5.substitute(LINKER, long, slots=[slot], bond_tolerance=0.5)
        mof5.substitute(LINKER, long, slots=[slot])  # ungated: allowed

    def test_needs_fragment(self, mof5):
        with pytest.raises(TypeError):
            mof5.substitute(LINKER, "Benzene_linear", fraction=0.5)

    def test_own_image_refused(self, mofgen, mof5):
        from autografs.substitution import _connections

        graph = mof5.graph
        node = slot_of(mof5, NODE)
        nodes = {n for n, d in graph.nodes(data=True) if d["slot"] == node}
        # synthetic: fuse a linker into the node's slot so the merged
        # unit bonds to its own periodic image
        linker = slot_of(mof5, LINKER)
        merged = graph.copy()
        for _, d in merged.nodes(data=True):
            if d["slot"] == linker:
                d["slot"] = node
        merged_nodes = nodes | {
            n for n, d in graph.nodes(data=True) if d["slot"] == linker
        }
        with pytest.raises(ValueError, match="own periodic image"):
            _connections(merged, merged_nodes, mof5.cell, node)

    def test_rod_refused(self, mofgen, mof5):
        from autografs.framework import Framework

        graph = mof5.graph.copy()
        graph.graph["rod_build"] = True
        rod = Framework(graph)
        with pytest.raises(ValueError, match="rod framework"):
            rod.substitute(LINKER, mofgen.sbu[LINKER], fraction=0.5)
        with pytest.raises(ValueError, match="rod framework"):
            rod.exchange_metal("Zn", "Cu")


class TestExchangeMetal:
    def test_all_sites(self, mof5):
        cu = mof5.exchange_metal("Zn", "Cu")
        composition = cu.structure.composition
        assert composition["Cu"] == 4
        assert composition["Zn"] == 0
        assert len(cu) == len(mof5)
        assert cu.graph.number_of_edges() == mof5.graph.number_of_edges()
        np.testing.assert_allclose(cu.cart_coords, mof5.cart_coords)
        for symbol, mmtype in zip(cu.symbols, cu.mmtypes, strict=True):
            if symbol == "Cu":
                assert mmtype.startswith("Cu")
        # non-metal types untouched
        assert [t for t in cu.mmtypes if not t.startswith("Cu")] == [
            t for t in mof5.mmtypes if not t.startswith("Zn")
        ]

    def test_retyping_matches_build_rule(self, mof5):
        # exchanging Zn -> Zn re-derives exactly the build's types
        same = mof5.exchange_metal("Zn", "Zn")
        assert same.mmtypes == mof5.mmtypes

    def test_fraction_seeded(self, mof5):
        big = mof5.supercell(2)
        a = big.exchange_metal("Zn", "Co", fraction=0.25, seed=1)
        b = big.exchange_metal("Zn", "Co", fraction=0.25, seed=1)
        assert a.structure.composition["Co"] == 8
        assert a.structure.composition["Zn"] == 24
        assert a.symbols == b.symbols

    def test_charges_dropped(self, mof5):
        graph = mof5.graph.copy()
        for _, data in graph.nodes(data=True):
            data["charge"] = 0.0
        graph.graph["charge_method"] = "test"
        from autografs.framework import Framework

        out = Framework(graph).exchange_metal("Zn", "Cu")
        assert "charge_method" not in out.graph.graph
        assert all("charge" not in d for _, d in out.graph.nodes(data=True))

    @pytest.mark.parametrize(
        ("old", "new", "match"),
        [
            ("C", "Cu", "not a metal"),
            ("Zn", "O", "not a metal"),
            ("Zn", "Xx", "not an element"),
            ("Cu", "Zn", "No 'Cu' atom"),
        ],
    )
    def test_errors(self, mof5, old, new, match):
        with pytest.raises(ValueError, match=match):
            mof5.exchange_metal(old, new)
