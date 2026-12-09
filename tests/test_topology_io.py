"""
Tests for the JSON topology serialization in autografs.topology_io.
"""

import numpy as np
import pytest
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Molecule

from autografs import topology_io
from autografs.fragment import Fragment
from autografs.topology import Topology


@pytest.fixture
def binodal_topology():
    """A two-orbit topology with tagged slots, like cgd2pkl produces."""
    lin = Molecule(["C", "X", "X"], [[0, 0, 0], [0.25, 0, 0], [-0.25, 0, 0]])
    lin.add_site_property("tags", [0, 1, 2])
    tri = Molecule(
        ["N", "X", "X", "X"],
        [[0, 0, 0], [0.25, 0, 0], [-0.125, 0.2165, 0], [-0.125, -0.2165, 0]],
    )
    tri.add_site_property("tags", [0, 3, 4, 5])
    slots = [
        Fragment(atoms=lin.copy(), name="slot"),
        Fragment(atoms=lin.copy(), name="slot"),
        Fragment(atoms=tri.copy(), name="slot"),
    ]
    return Topology(
        name="test_net",
        slots=slots,
        cell=Lattice.cubic(1.0),
        equivalence_classes=[0, 0, 1],
        spacegroup_number=221,
    )


class TestRoundtrip:
    """save -> load must reproduce the topology."""

    @pytest.mark.parametrize("filename", ["topos.json", "topos.json.gz"])
    def test_roundtrip(self, binodal_topology, tmp_path, filename):
        path = tmp_path / filename
        topology_io.save_topologies({"test_net": binodal_topology}, path)
        loaded = topology_io.load_topologies(path)

        assert list(loaded) == ["test_net"]
        topo = loaded["test_net"]
        np.testing.assert_array_almost_equal(
            topo.cell.matrix, binodal_topology.cell.matrix
        )
        assert topo.spacegroup_number == 221
        assert len(topo.slots) == 3
        for original, restored in zip(binodal_topology.slots, topo.slots, strict=True):
            assert restored.pointgroup == original.pointgroup
            assert restored.equivalence_class == original.equivalence_class
            assert (
                restored.atoms.site_properties["tags"]
                == original.atoms.site_properties["tags"]
            )
            np.testing.assert_array_almost_equal(
                restored.atoms.cart_coords, original.atoms.cart_coords
            )
            assert [s.specie.symbol for s in restored.atoms] == [
                s.specie.symbol for s in original.atoms
            ]

    def test_roundtrip_is_2d(self, binodal_topology, tmp_path):
        """is_2d survives the round trip; 3D entries stay untouched."""
        layer = Topology(
            name="layer_net",
            slots=[slot.copy() for slot in binodal_topology.slots],
            cell=binodal_topology.cell,
            spacegroup_number=17,
            is_2d=True,
        )
        path = tmp_path / "topos.json"
        topology_io.save_topologies(
            {"test_net": binodal_topology, "layer_net": layer}, path
        )
        loaded = topology_io.load_topologies(path)
        assert loaded["layer_net"].is_2d
        assert loaded["layer_net"].spacegroup_number == 17
        assert not loaded["test_net"].is_2d
        # the key is only written for 2D entries: format-version-1
        # files without it keep loading (and stay byte-identical)
        text = path.read_text(encoding="utf-8")
        assert text.count('"is_2d"') == 1

    def test_roundtrip_preserves_slot_grouping(self, binodal_topology, tmp_path):
        path = tmp_path / "topos.json"
        topology_io.save_topologies({"test_net": binodal_topology}, path)
        topo = topology_io.load_topologies(path)["test_net"]

        original_groups = sorted(sorted(v) for v in binodal_topology.mappings.values())
        restored_groups = sorted(sorted(v) for v in topo.mappings.values())
        assert restored_groups == original_groups == [[0, 1], [2]]

    def test_no_pointgroup_analysis_on_load(self, binodal_topology, tmp_path):
        """Loading must not trigger the expensive symmetry analysis."""
        path = tmp_path / "topos.json"
        topology_io.save_topologies({"test_net": binodal_topology}, path)
        topo = topology_io.load_topologies(path)["test_net"]
        for slot in topo.slots:
            assert slot._symmetry is None
            assert slot.pointgroup  # symbol available regardless


class TestLazyLibrary:
    """load_topologies materializes entries only on access."""

    def test_lazy_materialization(self, binodal_topology, tmp_path):
        path = tmp_path / "topos.json"
        topology_io.save_topologies(
            {"net_a": binodal_topology, "net_b": binodal_topology}, path
        )
        library = topology_io.load_topologies(path)

        assert len(library) == 2
        assert len(library._cache) == 0
        # iteration and membership do not materialize
        assert sorted(library) == ["net_a", "net_b"]
        assert "net_a" in library
        assert len(library._cache) == 0
        # access materializes exactly one, and caches it
        first = library["net_a"]
        assert len(library._cache) == 1
        assert library["net_a"] is first


class TestFormatVersion:
    def test_unsupported_version_raises(self, tmp_path):
        path = tmp_path / "topos.json"
        path.write_text('{"format_version": 999, "topologies": {}}')
        with pytest.raises(ValueError, match="format version"):
            topology_io.load_topologies(path)

    def test_missing_version_raises(self, tmp_path):
        path = tmp_path / "topos.json"
        path.write_text('{"topologies": {}}')
        with pytest.raises(ValueError, match="format version"):
            topology_io.load_topologies(path)


class TestAliases:
    def test_aliases_resolve_but_never_enumerate(self, binodal_topology, tmp_path):
        path = tmp_path / "topos.json"
        topology_io.save_topologies({"test_net": binodal_topology}, path)
        library = topology_io.load_topologies(path)
        attached = library.attach_aliases(
            {
                "TEST": "test_net",  # valid
                "GHOST": "missing",  # target absent: dropped
                "test_net": "test_net",  # shadows a real entry: dropped
            }
        )
        assert attached == 1
        assert library.aliases == {"TEST": "test_net"}
        assert "TEST" in library
        assert "GHOST" not in library
        # same cached object either way
        assert library["TEST"] is library["test_net"]
        # lookup-only: enumeration-based consumers never see it
        assert list(library) == ["test_net"]
        assert len(library) == 1

    def test_shipped_iza_codes_resolve_to_zeolite_nets(self):
        """The default library accepts IZA framework codes, and the
        aliased net is the real framework: SOD must carry sodalite's
        textbook coordination sequence."""
        import json
        from pathlib import Path

        import autografs.data
        from autografs.net import net_signature, topology_quotient_edges

        data_dir = Path(autografs.data.__path__[0])
        installed = topology_io.default_library_path()
        if not installed.exists():
            pytest.skip("Requires the installed topology library")
        library = topology_io.load_topologies(installed)
        aliases = json.loads((data_dir / "iza_aliases.json").read_text())
        assert library.attach_aliases(aliases) == len(aliases)
        for code in ("FAU", "LTA", "CHA", "SOD", "RHO"):
            assert code in library
        sodalite = net_signature(topology_quotient_edges(library["SOD"]))
        assert sodalite == (((4, 10, 20, 34, 52, 74, 100, 130, 164, 202), 1),)


class TestBuilderIntegration:
    def test_autografs_loads_json_library(self, binodal_topology, tmp_path):
        """Autografs accepts a JSON topology library via topofile."""
        from autografs import Autografs

        path = tmp_path / "topos.json.gz"
        topology_io.save_topologies({"test_net": binodal_topology}, path)
        mofgen = Autografs(topofile=str(path))
        assert "test_net" in mofgen.topologies
        assert len(mofgen.topologies["test_net"].slots) == 3

    def test_iza_aliases_attach_only_when_targets_exist(
        self, binodal_topology, tmp_path
    ):
        """A custom library without zeolite nets gets no aliases."""
        from autografs import Autografs

        path = tmp_path / "topos.json.gz"
        topology_io.save_topologies({"test_net": binodal_topology}, path)
        mofgen = Autografs(topofile=str(path))
        assert mofgen.topologies.aliases == {}
        assert "FAU" not in mofgen.topologies
