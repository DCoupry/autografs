"""Tests for autografs.sbu_import: building units from dummy-free molecules."""

import os
import sys

import numpy as np
import pytest
from pymatgen.analysis.local_env import CovalentRadius
from pymatgen.core.structure import Molecule

from autografs.fragment import Fragment
from autografs.sbu_import import (
    BINDING_GROUPS,
    find_binding_sites,
    fragment_from_file,
    fragment_from_molecule,
    fragment_from_smiles,
)
from autografs.utils import xyz_to_sbu

FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)
DEFAULTS = os.path.join(
    os.path.dirname(__file__), "..", "src", "autografs", "data", "defaults.xyz"
)

R_C = CovalentRadius.radius["C"]
R_N = CovalentRadius.radius["N"]
RING = 1.39  # aromatic C-C


def _ring():
    """Benzene ring in the xy plane with para carbons on +-y."""
    species, coords = [], []
    for k in range(6):
        angle = np.pi / 2 + k * np.pi / 3
        species.append("C")
        coords.append([RING * np.cos(angle), RING * np.sin(angle), 0.0])
    return species, coords


def _ring_hydrogens(species, coords, positions):
    for k in positions:
        c = np.array(coords[k])
        species.append("H")
        coords.append(list(c + 1.08 * c / np.linalg.norm(c)))


def terephthalic(acid=True):
    """Terephthalic acid (or the dianion), planar, long axis along y."""
    species, coords = _ring()
    _ring_hydrogens(species, coords, [1, 2, 4, 5])
    for sign in (1.0, -1.0):
        c = np.array([0.0, sign * (RING + 1.49), 0.0])
        species.append("C")
        coords.append(list(c))
        for side in (1.0, -1.0):
            o = c + 1.26 * np.array([side * np.sin(np.pi / 3), sign * 0.5, 0.0])
            species.append("O")
            coords.append(list(o))
            if acid and side > 0:
                species.append("H")
                coords.append(list(o + 0.97 * np.array([0.0, sign, 0.0])))
    return Molecule(species, coords)


def dicyanobenzene():
    species, coords = _ring()
    _ring_hydrogens(species, coords, [1, 2, 4, 5])
    for sign in (1.0, -1.0):
        species += ["C", "N"]
        coords += [[0.0, sign * (RING + 1.44), 0.0], [0.0, sign * (RING + 2.60), 0.0]]
    return Molecule(species, coords)


def benzene():
    species, coords = _ring()
    _ring_hydrogens(species, coords, range(6))
    return Molecule(species, coords)


@pytest.fixture(scope="module")
def library():
    return xyz_to_sbu(DEFAULTS)


def _dummies(fragment):
    idx = list(fragment.atoms.indices_from_symbol("X"))
    return np.asarray(fragment.atoms.cart_coords)[idx]


def _formula(fragment):
    return fragment.atoms.composition.formula


class TestCarboxylate:
    @pytest.mark.parametrize("acid", [True, False])
    def test_terephthalate_strips_to_benzene_linear(self, acid, library):
        fragment = fragment_from_molecule(terephthalic(acid), name="bdc")
        assert fragment.name == "bdc"
        assert _formula(fragment) == "X2 H4 C6"
        # dummies one C covalent radius beyond the para carbons, on the
        # former C(ring)-C(carboxyl) bond; centroid at the origin
        dummies = _dummies(fragment)
        expected = RING + R_C
        np.testing.assert_allclose(
            sorted(dummies[:, 1]), [-expected, expected], atol=1e-9
        )
        np.testing.assert_allclose(dummies[:, [0, 2]], 0.0, atol=1e-9)
        # same connection geometry as the shipped bare-ring linker
        assert fragment.match_rmsd(library["Benzene_linear"]) == pytest.approx(
            0.0, abs=1e-6
        )
        assert fragment.has_compatible_symmetry(library["Benzene_linear"])

    def test_ester_is_not_a_binding_group(self):
        mol = terephthalic(acid=True)
        # methylate one acid O (replace its H by a C): no longer a binder
        species = [s.specie.symbol for s in mol]
        h_on_o = [
            i
            for i, s in enumerate(species)
            if s == "H"
            and min(
                mol.get_distance(i, j) for j in range(len(mol)) if species[j] == "O"
            )
            < 1.0
        ]
        mol[h_on_o[0]] = "C"
        sites = find_binding_sites(mol)
        assert [s.kind for s in sites] == ["carboxylate"]


class TestNitrogenGroups:
    def test_bipyridine_matches_shipped_dummies(self, library):
        shipped = library["Bipyridine_linear"]
        real = [i for i, s in enumerate(shipped.atoms) if s.specie.symbol != "X"]
        mol = Molecule(
            [shipped.atoms[i].specie.symbol for i in real],
            [shipped.atoms[i].coords for i in real],
        )
        fragment = fragment_from_molecule(mol, name="bpy")
        sites = find_binding_sites(mol)
        assert [s.kind for s in sites] == ["pyridyl", "pyridyl"]
        # same arm directions as the hand-made library unit
        assert fragment.match_rmsd(shipped) == pytest.approx(0.0, abs=1e-3)
        for site in sites:
            n = mol[site.anchor].coords
            assert abs(float(np.dot(site.direction, n / np.linalg.norm(n)))) > 0.999

    def test_nitrile(self):
        fragment = fragment_from_molecule(dicyanobenzene())
        assert _formula(fragment) == "X2 H4 C8 N2"
        dummies = _dummies(fragment)
        np.testing.assert_allclose(
            sorted(dummies[:, 1]), [-(RING + 2.60 + R_N), RING + 2.60 + R_N], atol=1e-9
        )

    def test_group_selection(self):
        assert (
            find_binding_sites(dicyanobenzene(), binding_groups=("carboxylate",)) == []
        )
        with pytest.raises(ValueError, match="unknown binding group"):
            find_binding_sites(dicyanobenzene(), binding_groups=("amine",))
        assert set(BINDING_GROUPS) == {"carboxylate", "pyridyl", "nitrile"}


class TestExplicit:
    def test_anchor_replaces_hydrogen(self):
        mol = benzene()
        fragment = fragment_from_molecule(mol, anchors=[0, 3])
        assert _formula(fragment) == "X2 H4 C6"
        dummies = _dummies(fragment)
        np.testing.assert_allclose(
            sorted(dummies[:, 1]), [-(RING + R_C), RING + R_C], atol=1e-9
        )

    def test_anchor_without_hydrogen_uses_open_valence(self):
        mol = dicyanobenzene()
        n_index = [i for i, s in enumerate(mol) if s.specie.symbol == "N"]
        auto = fragment_from_molecule(mol)
        manual = fragment_from_molecule(mol, binding_groups=(), anchors=n_index)
        np.testing.assert_allclose(
            np.sort(_dummies(auto), axis=0), np.sort(_dummies(manual), axis=0)
        )

    def test_dummies_in_place(self):
        mol = benzene()
        h = [i for i, s in enumerate(mol) if s.specie.symbol == "H"]
        fragment = fragment_from_molecule(mol, binding_groups=(), dummies=h[:3])
        assert _formula(fragment) == "X3 H3 C6"

    def test_errors(self):
        with pytest.raises(ValueError, match="no binding group"):
            fragment_from_molecule(benzene())
        with pytest.raises(ValueError, match="out of range"):
            fragment_from_molecule(benzene(), anchors=[99])
        with pytest.raises(ValueError, match="duplicate"):
            fragment_from_molecule(benzene(), anchors=[0, 0])
        with pytest.raises(ValueError, match="overlap"):
            # anchoring the carboxyl carbon that the detector removes
            mol = terephthalic()
            carboxyl = [
                i
                for i, s in enumerate(mol)
                if s.specie.symbol == "C" and abs(s.coords[1]) > RING + 1
            ]
            fragment_from_molecule(mol, anchors=carboxyl[:1])
        with pytest.raises(ValueError, match="already has X"):
            fragment_from_molecule(Molecule(["C", "X"], [[0, 0, 0], [1, 0, 0]]))
        isolated = Molecule(["C", "C"], [[0, 0, 0], [5, 0, 0]])
        with pytest.raises(ValueError, match="no bonded neighbours"):
            fragment_from_molecule(isolated, anchors=[0])


class TestFilesAndSmiles:
    def test_from_file(self, tmp_path):
        path = tmp_path / "terephthalic_acid.xyz"
        terephthalic().to(filename=str(path))
        fragment = fragment_from_file(path)
        assert fragment.name == "terephthalic_acid"
        assert _formula(fragment) == "X2 H4 C6"
        via_class = Fragment.from_file(path, name="bdc")
        assert via_class.name == "bdc"

    def test_classmethods_delegate(self):
        fragment = Fragment.from_molecule(terephthalic(), name="bdc")
        assert isinstance(fragment, Fragment)
        assert len(fragment.atoms.indices_from_symbol("X")) == 2

    def test_smiles_without_rdkit_raises_with_hint(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "rdkit", None)
        with pytest.raises(ImportError, match=r"autografs\[smiles\]"):
            fragment_from_smiles("OC(=O)c1ccc(cc1)C(=O)O")

    def test_smiles_with_rdkit(self):
        pytest.importorskip("rdkit")
        fragment = Fragment.from_smiles("OC(=O)c1ccc(cc1)C(=O)O", name="bdc")
        assert _formula(fragment) == "X2 H4 C6"
        pyridine = fragment_from_smiles("c1cc(ccn1)-c1ccncc1")
        assert len(pyridine.atoms.indices_from_symbol("X")) == 2
        with pytest.raises(ValueError, match="could not parse"):
            fragment_from_smiles("C1CC")


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


class TestBuild:
    def test_add_building_unit(self, mofgen):
        fragment = fragment_from_molecule(terephthalic(), name="imported_bdc")
        key = mofgen.add_building_unit(fragment)
        assert key == "imported_bdc"
        assert mofgen.sbu[key] is not fragment
        with pytest.raises(ValueError, match="already exists"):
            mofgen.add_building_unit(fragment)
        assert mofgen.add_building_unit(fragment, overwrite=True) == key
        with pytest.raises(ValueError, match="non-empty name"):
            mofgen.add_building_unit(fragment_from_molecule(terephthalic()))
        with pytest.raises(ValueError, match="no X dummy"):
            mofgen.add_building_unit(
                Fragment(Molecule(["C"], [[0, 0, 0]]), name="bare")
            )
        by_slot = mofgen.list_building_units(sieve="pcu")
        assert any(key in names for names in by_slot.values())

    def test_imported_terephthalate_builds_mof5(self, mofgen):
        fragment = fragment_from_molecule(terephthalic(), name="imported_bdc2")
        key = mofgen.add_building_unit(fragment)
        topology = mofgen.topologies["pcu"]
        mappings = {
            slot_type: (
                "Zn_mof5_octahedral"
                if len(slot_type.atoms.indices_from_symbol("X")) == 6
                else key
            )
            for slot_type in topology.mappings
        }
        framework = mofgen.build(topology, mappings, max_rmsd=0.5, verify_net=True)
        abc = framework.structure.lattice.abc
        np.testing.assert_allclose(abc, abc[0], rtol=1e-3)
        # the MOF-5 cell (experimental a = 12.9 A), like Benzene_linear
        assert 12.8 < abc[0] < 13.0
        assert framework.structure.composition.formula == "Zn4 H12 C24 O13"
        assert framework.validate().ok


def _bipyridine(library):
    shipped = library["Bipyridine_linear"]
    real = [i for i, s in enumerate(shipped.atoms) if s.specie.symbol != "X"]
    return Molecule(
        [shipped.atoms[i].specie.symbol for i in real],
        [shipped.atoms[i].coords for i in real],
    )


class TestSiteConsistency:
    """Review findings on PR #245: overlapping or duplicate sites raise."""

    def test_explicit_anchor_on_detected_site_is_rejected(self, library):
        mol = _bipyridine(library)
        n_index = [i for i, s in enumerate(mol) if s.specie.symbol == "N"][0]
        with pytest.raises(ValueError, match="already a detected binding site"):
            fragment_from_molecule(mol, anchors=[n_index])
        # without the detector the same anchor is legitimate
        fragment = fragment_from_molecule(mol, binding_groups=(), anchors=[n_index])
        assert len(_dummies(fragment)) == 1

    @pytest.mark.parametrize("order", [[0, 6], [6, 0]])
    def test_overlap_is_order_independent(self, order):
        # C0 is bonded to H6: anchoring both must fail whichever comes first
        mol = benzene()
        assert mol[6].specie.symbol == "H"
        assert mol.get_distance(0, 6) < 1.2
        with pytest.raises(ValueError):
            fragment_from_molecule(mol, binding_groups=(), anchors=order)

    def test_hydrogen_anchor_is_rejected(self):
        with pytest.raises(ValueError, match="hydrogen"):
            fragment_from_molecule(benzene(), binding_groups=(), anchors=[6])

    def test_malonate_two_dummies_on_one_anchor(self):
        # CH2(COO)2: both carboxylates hang off one backbone carbon
        species = ["C", "H", "H"]
        coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.09], [0.0, 0.0, -1.09]]
        for sign in (1.0, -1.0):
            species.append("C")
            coords.append([sign * 1.25, -0.85, 0.0])
            for o in ([sign * 2.45, -0.5, 0.0], [sign * 1.5, -2.07, 0.0]):
                species.append("O")
                coords.append(o)
        mol = Molecule(species, coords)
        sites = find_binding_sites(mol)
        assert [s.kind for s in sites] == ["carboxylate", "carboxylate"]
        assert sites[0].anchor == sites[1].anchor == 0
        fragment = fragment_from_molecule(mol)
        assert _formula(fragment) == "X2 H2 C1"
        dummies = _dummies(fragment)
        assert np.linalg.norm(dummies[0] - dummies[1]) > 1.0
