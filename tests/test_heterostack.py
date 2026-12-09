"""
Tests for heterostructure stacking (autografs.heterostack).

The common-supercell search is checked against hand-solvable lattice
pairs (square 2 Å / 3 Å share a 6 Å cell exactly; a 5.0 / 5.1 Å pair
coincides only under 2% strain), the bilayer builder on small synthetic
layers (atom/bond counts, tag/slot uniqueness, the strain actually
applied to the top layer's bonds, save/load of the record), and the
real use case on two honeycomb COF layers built from linkers of
different lengths.
"""

import math
import os

import networkx
import numpy as np
import pytest

from autografs.exceptions import StackingError
from autografs.framework import Framework
from autografs.heterostack import common_supercell, heterostructure_bilayer


def _square_layer(a, symbol="C", pad=10.0, z=0.0, name="sq"):
    graph = networkx.Graph(cell=np.diag([a, a, pad]))
    graph.add_node(
        0, symbol=symbol, coord=np.array([0.0, 0.0, z]), tag=0, ufftype="C_R"
    )
    return Framework(graph, name=name)


def _pair_layer(a, name="pair", pad=10.0):
    """A bonded two-atom square layer with tags and slot provenance."""
    graph = networkx.Graph(cell=np.diag([a, a, pad]))
    graph.add_node(
        0,
        symbol="C",
        coord=np.array([0.0, 0.0, 0.0]),
        tag=1,
        ufftype="C_R",
        slot=0,
        sbu="A",
    )
    graph.add_node(
        1,
        symbol="O",
        coord=np.array([1.4, 0.0, 0.0]),
        tag=2,
        ufftype="O_R",
        slot=1,
        sbu="B",
    )
    graph.add_edge(0, 1, bond_order=1.0)
    return Framework(graph, name=name)


def _hexagonal_cell(a, pad=10.0):
    return np.array(
        [[a, 0.0, 0.0], [a / 2.0, a * math.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, pad]]
    )


def _min_image_bonds(framework):
    cell = np.asarray(framework.cell)
    inverse = np.linalg.inv(cell)
    lengths = []
    for i, j in framework.graph.edges():
        delta = np.asarray(framework.graph.nodes[j]["coord"]) - np.asarray(
            framework.graph.nodes[i]["coord"]
        )
        delta = delta - np.round(delta @ inverse) @ cell
        lengths.append(float(np.linalg.norm(delta)))
    return np.array(lengths)


class TestCommonSupercell:
    def test_exact_square_pair(self):
        cand = common_supercell(np.diag([2.0, 2.0, 10.0]), np.diag([3.0, 3.0, 10.0]))
        assert cand is not None
        assert (cand.n_cells_a, cand.n_cells_b) == (9, 4)
        assert cand.strain == pytest.approx(0.0, abs=1e-12)
        assert cand.angle == pytest.approx(0.0, abs=1e-9)
        common = cand.supercell_a @ np.diag([2.0, 2.0])
        np.testing.assert_allclose(np.abs(np.linalg.det(common)), 36.0)
        # right-handed, first vector in the +x half-plane
        assert np.linalg.det(common) > 0
        assert common[0, 0] > 0

    def test_both_supercells_tile_the_same_cell(self):
        cell_a = _hexagonal_cell(4.0)
        cell_b = _hexagonal_cell(6.0)
        cand = common_supercell(cell_a, cell_b)
        assert cand is not None
        common = cand.supercell_a @ cell_a[:2, :2]
        top = cand.supercell_b @ cell_b[:2, :2] @ cand.transform
        np.testing.assert_allclose(common, top, atol=1e-9)
        assert (cand.n_cells_a, cand.n_cells_b) == (9, 4)

    def test_mismatch_needs_strain(self):
        cell_a = np.diag([5.0, 5.0, 10.0])
        cell_b = np.diag([5.1, 5.1, 10.0])
        # 50 x 5.1 = 51 x 5.0 is past max_index: no exact coincidence
        assert common_supercell(cell_a, cell_b, max_index=8) is None
        cand = common_supercell(cell_a, cell_b, max_strain=0.03)
        assert cand is not None
        assert (cand.n_cells_a, cand.n_cells_b) == (1, 1)
        assert cand.strain == pytest.approx(0.1 / 5.1, rel=1e-9)
        assert cand.strain <= 0.03

    def test_strain_cap_respected(self):
        cell_a = np.diag([5.0, 5.0, 10.0])
        cell_b = np.diag([5.1, 5.1, 10.0])
        assert common_supercell(cell_a, cell_b, max_strain=0.01, max_index=4) is None

    def test_rotation_angle_reported(self):
        cell = np.diag([4.0, 4.0, 10.0])
        cand = common_supercell(cell, cell, angle=90.0)
        assert cand is not None
        assert cand.strain == pytest.approx(0.0, abs=1e-12)
        assert cand.angle == pytest.approx(90.0, abs=1e-9)
        assert (cand.n_cells_a, cand.n_cells_b) == (1, 1)


class TestHeterostructureBilayer:
    def test_exact_square_counts(self):
        bottom = _square_layer(2.0, name="small")
        top = _square_layer(3.0, symbol="N", z=5.0, name="large")
        hetero = bottom.stack_with(top, interlayer=3.4)
        assert len(hetero) == 9 + 4
        assert hetero.graph.graph["heterostack_cells"] == [9, 4]
        assert hetero.graph.graph["heterostack_strain"] == pytest.approx(0.0, abs=1e-12)
        assert float(hetero.cell[2, 2]) == pytest.approx(6.8)
        np.testing.assert_allclose(abs(np.linalg.det(hetero.cell[:2, :2])), 36.0)
        # the top layer's mean plane sits interlayer above the bottom's,
        # whatever height each layer was built at
        z = hetero.cart_coords[:, 2]
        assert (np.abs(z - 0.0) < 1e-9).sum() == 9
        assert (np.abs(z - 3.4) < 1e-9).sum() == 4
        assert sorted(hetero.symbols) == ["C"] * 9 + ["N"] * 4

    def test_self_stack_with_offset_matches_staggered(self):
        layer = _pair_layer(5.0)
        hetero = layer.stack_with(layer, offset=(0.5, 0.5), interlayer=3.35)
        staggered = layer.stack(mode="staggered", interlayer=3.35)
        np.testing.assert_allclose(hetero.cell, staggered.cell, atol=1e-12)
        np.testing.assert_allclose(
            np.sort(hetero.cart_coords, axis=0),
            np.sort(staggered.cart_coords, axis=0),
            atol=1e-9,
        )
        assert hetero.graph.number_of_edges() == staggered.graph.number_of_edges()

    def test_strain_applied_to_top_only_and_provenance_unique(self):
        bottom = _pair_layer(5.0, name="bottom")
        top = _pair_layer(5.1, name="top")
        hetero = bottom.stack_with(top, max_strain=0.03)
        strain = hetero.graph.graph["heterostack_strain"]
        assert strain == pytest.approx(0.1 / 5.1, rel=1e-9)
        assert len(hetero) == 4
        assert hetero.graph.number_of_edges() == 2
        assert sorted(hetero.graph) == list(range(4))
        tags = [d["tag"] for _, d in hetero.graph.nodes(data=True) if d["tag"] > 0]
        assert len(tags) == len(set(tags)) == 4
        slots = {d["slot"] for _, d in hetero.graph.nodes(data=True)}
        assert len(slots) == 4
        z = hetero.cart_coords[:, 2]
        for i, j in hetero.graph.edges():
            length = np.linalg.norm(
                hetero.graph.nodes[i]["coord"] - hetero.graph.nodes[j]["coord"]
            )
            if z[i] < 1.0:
                assert length == pytest.approx(1.4, abs=1e-12)
            else:
                # the top layer's bond is compressed by exactly the strain
                assert length == pytest.approx(1.4 * (1.0 - strain), abs=1e-9)

    def test_record_survives_save_load_and_supercell(self, tmp_path):
        hetero = _pair_layer(5.0).stack_with(_pair_layer(5.1), max_strain=0.03)
        path = hetero.save(tmp_path / "hetero.json")
        loaded = Framework.load(path)
        for key in ("heterostack_strain", "heterostack_angle", "heterostack_cells"):
            assert loaded.graph.graph[key] == pytest.approx(hetero.graph.graph[key])
        bigger = hetero.supercell(2)
        assert bigger.graph.graph["heterostack_strain"] == pytest.approx(
            hetero.graph.graph["heterostack_strain"]
        )

    def test_no_coincidence_raises(self):
        with pytest.raises(StackingError, match="No common supercell"):
            _pair_layer(5.0).stack_with(_pair_layer(5.1), max_index=4)

    def test_atom_guardrail(self):
        with pytest.raises(StackingError, match="max_atoms"):
            _square_layer(2.0).stack_with(_square_layer(3.0), max_atoms=10)

    def test_not_a_layer_rejected(self):
        graph = networkx.Graph(cell=np.diag([5.0, 5.0, 5.0]))
        for k in range(2):
            graph.add_node(
                k, symbol="C", coord=np.array([0.0, 0.0, 2.6 * k]), tag=0, ufftype="C_R"
            )
        tall = Framework(graph, name="notalayer")
        with pytest.raises(StackingError, match="not a 2D layer"):
            _square_layer(5.0).stack_with(tall)
        with pytest.raises(StackingError, match="not a 2D layer"):
            tall.stack_with(_square_layer(5.0))

    def test_bad_interlayer(self):
        with pytest.raises(ValueError, match="positive"):
            _square_layer(2.0).stack_with(_square_layer(3.0), interlayer=0.0)

    def test_inputs_unchanged_and_direct_call(self):
        bottom = _pair_layer(5.0)
        top = _pair_layer(5.1)
        before = top.cart_coords.copy()
        direct = heterostructure_bilayer(bottom, top, interlayer=3.35, max_strain=0.03)
        np.testing.assert_allclose(top.cart_coords, before)
        np.testing.assert_allclose(top.cell, np.diag([5.1, 5.1, 10.0]))
        via = bottom.stack_with(top, max_strain=0.03)
        np.testing.assert_allclose(direct.cart_coords, via.cart_coords)

    def test_rotated_top_layer(self):
        bottom = _pair_layer(5.0)
        hetero = bottom.stack_with(_pair_layer(5.0), angle=90.0)
        assert hetero.graph.graph["heterostack_angle"] == pytest.approx(90.0)
        top_nodes = [n for n, d in hetero.graph.nodes(data=True) if d["coord"][2] > 1]
        o_atom = next(n for n in top_nodes if hetero.graph.nodes[n]["symbol"] == "O")
        c_atom = next(n for n in top_nodes if hetero.graph.nodes[n]["symbol"] == "C")
        bond = hetero.graph.nodes[o_atom]["coord"] - hetero.graph.nodes[c_atom]["coord"]
        np.testing.assert_allclose(bond[:2], [0.0, 1.4], atol=1e-9)


def test_built_hcb_layers_with_different_linkers():
    """Two honeycomb COF layers whose cells differ by 24% (benzene vs
    acetylene linkers) stack in a 4x4 / 5x5 common cell under 0.5%
    strain, with every bond realised at a covalent length."""
    from autografs import Autografs

    fixture = os.path.join(os.path.dirname(__file__), "data", "topologies_fixture.json")
    mofgen = Autografs(topofile=fixture)
    hcb = mofgen.topologies["hcb"]

    def build(linker):
        mappings = {}
        for key in hcb.mappings:
            conn = len(key.atoms.indices_from_symbol("X"))
            mappings[key] = {3: "Boroxine_triangle", 2: linker}[conn]
        return mofgen.build(hcb, mappings=mappings, max_rmsd=0.5)

    bottom = build("Benzene_linear")
    top = build("Acetylene_linear")
    hetero = bottom.stack_with(top, max_strain=0.02, max_atoms=5000)
    n_a, n_b = hetero.graph.graph["heterostack_cells"]
    assert (n_a, n_b) == (16, 25)
    assert hetero.graph.graph["heterostack_strain"] < 0.005
    assert len(hetero) == n_a * len(bottom) + n_b * len(top)
    assert hetero.graph.number_of_edges() == (
        n_a * bottom.graph.number_of_edges() + n_b * top.graph.number_of_edges()
    )
    assert _min_image_bonds(hetero).max() < 2.0
    # no interlayer clash beyond the layers' own closest contacts
    own = min(bottom.min_contact(), top.min_contact())
    assert hetero.min_contact() >= own * (1.0 - 0.005) - 1e-6
