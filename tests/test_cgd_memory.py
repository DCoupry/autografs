"""The converter's memory-bounded paths give the same nets.

pymatgen's ``merge_sites`` and a full site-by-site distance matrix are
quadratic in a net's size: converting RCSR's largest net (fav, 26,304
generated sites) peaked at 26 GB and got the whole library build killed
on a 16 GB machine. Large nets now take a sparse duplicate merge, and
every net computes its centre-to-dummy distances in blocks.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from autografs import cgd
from autografs.net import net_signature, topology_quotient_edges

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def _with_duplicates() -> Structure:
    lattice = Lattice.from_parameters(4.0, 5.0, 6.0, 90, 100, 90)
    coords = [
        [0.1, 0.2, 0.3],
        [0.5, 0.5, 0.5],
        [0.1, 0.2, 0.3 + 1e-5],  # duplicate of site 0
        [0.99999, 0.0, 0.0],
        [0.00001, 1.0, 0.0],  # duplicate of site 3 across the boundary
        [0.7, 0.1, 0.9],
    ]
    return Structure(lattice, ["C", "N", "C", "O", "O", "H"], coords)


class TestSparseMerge:
    def test_same_survivors_as_merge_sites(self):
        reference, sparse = _with_duplicates(), _with_duplicates()
        reference.merge_sites(tol=1e-3, mode="delete")
        cgd._merge_duplicate_sites(sparse, tol=1e-3)
        assert len(sparse) == len(reference) == 4

        def key(structure):
            return sorted(
                (site.specie.symbol, *np.round(np.mod(site.frac_coords, 1.0), 3) % 1.0)
                for site in structure
            )

        assert key(sparse) == key(reference)

    def test_keeps_generation_order_and_first_of_each_cluster(self):
        sparse = _with_duplicates()
        cgd._merge_duplicate_sites(sparse, tol=1e-3)
        assert [site.specie.symbol for site in sparse] == ["C", "N", "O", "H"]
        assert np.allclose(sparse[0].frac_coords, [0.1, 0.2, 0.3])

    def test_no_duplicates_is_a_no_op(self):
        structure = _with_duplicates()
        structure.remove_sites([2, 4])
        before = structure.frac_coords.copy()
        cgd._merge_duplicate_sites(structure, tol=1e-3)
        assert np.array_equal(structure.frac_coords, before)


class TestBoundedPathsGiveTheSameNets:
    @pytest.fixture(scope="class")
    def fixture_cgd(self):
        import make_test_fixture

        return make_test_fixture.FIXTURE_CGD

    def test_sparse_merge_path(self, fixture_cgd, monkeypatch):
        reference = cgd.read_cgd_data(fixture_cgd)
        monkeypatch.setattr(cgd, "LARGE_NET_SITES", 0)
        bounded = cgd.read_cgd_data(fixture_cgd)
        assert set(bounded) == set(reference)
        for name, topology in reference.items():
            assert len(bounded[name]) == len(topology)
            assert net_signature(topology_quotient_edges(bounded[name])) == (
                net_signature(topology_quotient_edges(topology))
            )

    def test_single_row_blocks_change_nothing(self, fixture_cgd, monkeypatch):
        reference = cgd.read_cgd_data(fixture_cgd)
        monkeypatch.setattr(cgd, "_DISTANCE_BLOCK_ELEMENTS", 1)
        blocked = cgd.read_cgd_data(fixture_cgd)
        for name, topology in reference.items():
            for ours, theirs in zip(blocked[name].slots, topology.slots, strict=True):
                assert np.array_equal(ours.atoms.cart_coords, theirs.atoms.cart_coords)
