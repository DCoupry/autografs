"""Opt-in deconstruction of 2-periodic (layer) building units."""

import os

import numpy as np
import pytest
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure

from autografs.deconstruct import LayerUnit, deconstruct
from autografs.exceptions import DeconstructionError, TopologyExtractionError
from autografs.layer_units import integer_lattice_basis, layer_lattice

FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)


@pytest.fixture(scope="module")
def topologies():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH).topologies


def _metal_poe_pillared_layer() -> Structure:
    """Square Zn-O-Zn sheet in ab, pillared along c by N#C-C#N.

    The sheet is one 2-periodic metal-oxo unit; each Zn carries two
    Zn-N cuts (up and down), so the Zn atoms are the layer's points of
    extension and the bridging oxygens are finite interior components.
    Contracted, the quotient is the 6-c Zn vertex of pcu.
    """
    a = 3.9
    c = 7.70
    species = ["Zn", "O", "O", "N", "C", "C", "N"]
    coords = [
        [0.0, 0.0, 0.0],
        [a / 2, 0.0, 0.0],
        [0.0, a / 2, 0.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 3.16],
        [0.0, 0.0, 4.54],
        [0.0, 0.0, 5.70],
    ]
    return Structure(
        Lattice.tetragonal(a, c), species, coords, coords_are_cartesian=True
    )


def _carboxylate_poe_pillared_layer() -> Structure:
    """Square Zn-O-Zn sheet pillared by acetylenedicarboxylate.

    Each Zn binds one carboxylate oxygen above and one below
    (monodentate). The carboxylates are absorbed into the metal-oxo
    unit, so the layer's points of extension are the carboxylate
    carbons (cut at the C-C backbone bond) and the interior - the
    Zn-O sheet once those carbons are removed - is itself 2-periodic.
    """
    a = 4.5
    zc = 2.635  # carboxylate C height; O1 sits 2.0 above Zn
    species = ["Zn", "O", "O"]
    coords = [[0.0, 0.0, 0.0], [a / 2, 0.0, 0.0], [0.0, a / 2, 0.0]]
    lower = [
        ("O", 0.0, 2.0),
        ("O", 2.20, 2.0),
        ("C", 1.10, zc),
        ("C", 1.10, zc + 1.48),
    ]
    mid = zc + 1.48 + 0.60  # midpoint of the C#C bond
    for symbol, x, height in lower:
        species.append(symbol)
        coords.append([x, 0.0, height])
    for symbol, x, height in reversed(lower):
        species.append(symbol)
        coords.append([x, 0.0, 2 * mid - height])
    c = 2 * mid
    return Structure(
        Lattice.tetragonal(a, c), species, coords, coords_are_cartesian=True
    )


class TestLatticeHelpers:
    def test_integer_basis_generates_the_subgroup_not_just_the_span(self):
        # 2a and 3a together generate a, not 2a
        basis = integer_lattice_basis(
            [np.array([2, 0, 0]), np.array([3, 0, 0]), np.array([0, -1, 0])]
        )
        assert len(basis) == 2
        assert sorted(tuple(abs(int(x)) for x in row) for row in basis) == [
            (0, 1, 0),
            (1, 0, 0),
        ]

    def test_layer_lattice_reduces_to_short_generators(self):
        matrix = np.diag([4.0, 4.0, 10.0])
        generators, normal = layer_lattice(
            [np.array([1, 1, 0]), np.array([2, 1, 0])], matrix
        )
        lengths = sorted(float(np.linalg.norm(g @ matrix)) for g in generators)
        assert lengths == pytest.approx([4.0, 4.0])
        assert abs(normal[2]) == pytest.approx(1.0)

    def test_layer_lattice_rejects_other_ranks(self):
        with pytest.raises(DeconstructionError, match="rank-2"):
            layer_lattice([np.array([1, 0, 0])], np.eye(3))


class TestDefaultUnchanged:
    def test_layer_still_raises_by_default(self):
        with pytest.raises(DeconstructionError, match="2-periodic"):
            deconstruct(_metal_poe_pillared_layer())


class TestMetalPointsOfExtension:
    def test_reports_layer_unit(self):
        result = deconstruct(_metal_poe_pillared_layer(), allow_layers=True)
        assert len(result.layer_units) == 1
        layer = result.layer_units[0]
        assert isinstance(layer, LayerUnit)
        assert not result.rod_units
        # the sheet: Zn + two bridging O; the pillar is the one finite unit
        assert len(layer.atom_indices) == 3
        assert [unit.kind for unit in result.units] == ["linker"]
        assert abs(layer.normal[2]) == pytest.approx(1.0)
        assert layer.area == pytest.approx(3.9 * 3.9)
        assert layer.poe_indices == [0]  # the Zn carries both cuts
        assert layer.n_connections == 2
        assert len(layer.cut_vectors) == 2
        # Zn-N cut midpoints sit 1 A above and below the Zn
        heights = sorted(vec[2] for _, vec in layer.cut_vectors)
        assert heights == pytest.approx([-1.0, 1.0], abs=1e-6)
        assert not layer.periodic_interior
        assert layer.n_interior_vertices == 2
        assert "1 layer(s)" in repr(result)

    def test_identifies_pcu(self, topologies):
        result = deconstruct(
            _metal_poe_pillared_layer(), topologies=topologies, allow_layers=True
        )
        assert result.net_candidates == ["pcu"]

    def test_supercell_identifies_the_same_net(self, topologies):
        structure = _metal_poe_pillared_layer()
        structure.make_supercell([2, 3, 1])
        result = deconstruct(structure, topologies=topologies, allow_layers=True)
        assert result.net_candidates == ["pcu"]
        assert len(result.layer_units) == 1
        assert len(result.layer_units[0].poe_indices) == 6
        assert result.layer_units[0].area == pytest.approx(6 * 3.9 * 3.9)

    def test_bridge_fusion_tolerates_layers(self, topologies):
        result = deconstruct(
            _metal_poe_pillared_layer(),
            topologies=topologies,
            allow_layers=True,
            fuse_parallel_bridges=True,
        )
        assert result.net_candidates == ["pcu"]

    def test_autografs_delegate(self):
        from autografs import Autografs

        mofgen = Autografs(topofile=FIXTURE_PATH)
        result = mofgen.deconstruct(_metal_poe_pillared_layer(), allow_layers=True)
        assert result.net_candidates == ["pcu"]

    def test_combines_with_disorder_resolver(self, topologies):
        # an ordered input passes through the resolver untouched
        result = deconstruct(
            _metal_poe_pillared_layer(),
            topologies=topologies,
            allow_layers=True,
            resolve_disorder=True,
        )
        assert result.disorder is None
        assert len(result.layer_units) == 1
        assert result.net_candidates == ["pcu"]


class TestPeriodicInterior:
    def test_carboxylate_points_of_extension(self, topologies):
        result = deconstruct(
            _carboxylate_poe_pillared_layer(),
            topologies=topologies,
            allow_layers=True,
        )
        layer = result.layer_units[0]
        symbols = [result.structure[i].specie.symbol for i in layer.poe_indices]
        assert symbols == ["C", "C"]
        assert layer.periodic_interior
        assert result.net_candidates == ["pcu"]


class TestDownstreamGuards:
    def test_no_self_template(self):
        from autografs.extract_topology import topology_from_deconstruction

        result = deconstruct(_metal_poe_pillared_layer(), allow_layers=True)
        with pytest.raises(TopologyExtractionError, match="Layer"):
            topology_from_deconstruction(result)

    def test_no_fingerprint(self):
        from autografs.fingerprint import from_deconstruction

        result = deconstruct(_metal_poe_pillared_layer(), allow_layers=True)
        with pytest.raises(ValueError, match="Layer"):
            from_deconstruction(result)
