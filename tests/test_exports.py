"""Tests for the extra file exports (autografs.exports).

Round trips go through an independent reader wherever one exists:
ASE reads extended XYZ and LAMMPS data files, pymatgen's CifFile reads
the symmetrized CIF's charge column. mol2 has no reader among the
dependencies, so its test parses the records directly and checks the
one thing that makes the format non-trivial here - that every bond,
reconstructed from the wrapped coordinates and its recorded periodic
image, has the length it has in the bond graph.
"""

import logging
import os

import numpy as np
import pytest

from autografs.framework import Framework

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FIXTURE_PATH = os.path.join(DATA_DIR, "topologies_fixture.json")

#: synthetic per-element charges (the cell is not neutral; tests do not need it)
ELEMENT_CHARGE = {"Zn": 1.5, "O": -0.9, "C": 0.1, "H": 0.15}


@pytest.fixture(scope="module")
def mof5():
    from autografs import Autografs

    mofgen = Autografs(topofile=FIXTURE_PATH)
    topology = mofgen.topologies["pcu"]
    mappings = {}
    for key in topology.mappings:
        conn = len(key.atoms.indices_from_symbol("X"))
        mappings[key] = "Zn_mof5_octahedral" if conn == 6 else "Benzene_linear"
    return mofgen.build(topology, mappings=mappings)


def _with_charges(framework, noise=0.0, seed=0):
    graph = framework.graph.copy()
    rng = np.random.default_rng(seed)
    for node in graph:
        symbol = graph.nodes[node]["symbol"]
        graph.nodes[node]["charge"] = ELEMENT_CHARGE[symbol] + noise * rng.normal()
    return Framework(graph, name=framework.name)


def _bond_length(framework, i, j):
    """Graph bond length by min-image on the unwrapped coordinates."""
    cart = framework.cart_coords
    inverse = np.linalg.inv(framework.cell)
    delta = (cart[j] - cart[i]) @ inverse
    delta -= np.rint(delta)
    return float(np.linalg.norm(delta @ framework.cell))


class TestBondImages:
    def test_images_reproduce_graph_bond_lengths(self, mof5):
        from autografs.exports import bond_images

        frac = mof5.structure.frac_coords
        images = bond_images(mof5)
        assert len(images) == len(mof5.bonds)
        assert any(np.any(image) for *_, image in images)
        for i, j, _order, image in images:
            vector = (frac[j] + image - frac[i]) @ mof5.cell
            assert np.linalg.norm(vector) == pytest.approx(
                _bond_length(mof5, i, j), abs=1e-6
            )


class TestExtxyz:
    def test_round_trip_through_ase(self, mof5, tmp_path):
        import ase.io

        charged = _with_charges(mof5, noise=0.01)
        path = charged.write_extxyz(tmp_path / "mof5.extxyz")
        atoms = ase.io.read(str(path), format="extxyz")
        assert atoms.get_chemical_symbols() == charged.symbols
        np.testing.assert_allclose(atoms.cell[:], charged.cell, atol=1e-6)
        assert all(atoms.pbc)
        np.testing.assert_allclose(
            atoms.get_scaled_positions(wrap=False),
            charged.structure.frac_coords,
            atol=1e-6,
        )
        assert list(atoms.arrays["mmtype"]) == charged.mmtypes
        np.testing.assert_allclose(
            atoms.get_initial_charges(), charged.charges, atol=1e-6
        )

    def test_uncharged_framework_writes_no_charges(self, mof5, tmp_path):
        import ase.io

        path = mof5.write_extxyz(tmp_path / "plain.extxyz")
        atoms = ase.io.read(str(path), format="extxyz")
        assert not np.any(atoms.get_initial_charges())
        assert list(atoms.arrays["mmtype"]) == mof5.mmtypes


def _parse_mol2(path):
    records: dict[str, list[str]] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@<TRIPOS>"):
            current = line[len("@<TRIPOS>") :]
            records[current] = []
        elif current is not None:
            records[current].append(line)
    return records


class TestMol2:
    def test_records_and_periodic_bonds(self, mof5, tmp_path):
        from pymatgen.core.lattice import Lattice

        charged = _with_charges(mof5)
        path = charged.write_mol2(tmp_path / "mof5.mol2")
        records = _parse_mol2(path)
        n_atoms, n_bonds = map(int, records["MOLECULE"][1].split()[:2])
        assert n_atoms == len(charged)
        assert n_bonds == len(charged.bonds)
        assert records["MOLECULE"][3] == "USER_CHARGES"

        atoms = [line.split() for line in records["ATOM"]]
        assert len(atoms) == n_atoms
        cart = np.array([[float(x) for x in row[2:5]] for row in atoms])
        np.testing.assert_allclose(
            [float(row[8]) for row in atoms], charged.charges, atol=1e-6
        )
        types = {row[5] for row in atoms}
        assert {"C.ar", "H", "Zn"} <= types

        crysin = records["CRYSIN"][0].split()
        lattice = Lattice.from_parameters(*map(float, crysin[:6]))
        np.testing.assert_allclose(lattice.abc, charged.lattice.abc, atol=1e-5)
        frac = lattice.get_fractional_coords(cart)

        images = {}
        for line in records["COMMENT"][1:]:
            fields = line.split()
            assert fields[0] == "periodic_bond"
            images[int(fields[1])] = np.array(list(map(int, fields[4:7])))
        assert images  # MOF-5's linkers cross the cell boundary

        bonds = [line.split() for line in records["BOND"]]
        assert len(bonds) == n_bonds
        for row in bonds:
            bond_id, i, j = int(row[0]), int(row[1]) - 1, int(row[2]) - 1
            image = images.get(bond_id, np.zeros(3))
            length = np.linalg.norm((frac[j] + image - frac[i]) @ lattice.matrix)
            assert length == pytest.approx(_bond_length(charged, i, j), abs=1e-4)

    def test_omit_drops_only_periodic_bonds(self, mof5, tmp_path):
        path = mof5.write_mol2(tmp_path / "omit.mol2", periodic_bonds="omit")
        records = _parse_mol2(path)
        n_bonds = int(records["MOLECULE"][1].split()[1])
        omitted = [line for line in records["COMMENT"][1:] if line.split()[1] == "0"]
        assert omitted
        assert n_bonds + len(omitted) == len(mof5.bonds)
        assert len(records["BOND"]) == n_bonds
        assert records["MOLECULE"][3] == "NO_CHARGES"

    def test_rejects_unknown_periodic_mode(self, mof5, tmp_path):
        with pytest.raises(ValueError, match="periodic_bonds"):
            mof5.write_mol2(tmp_path / "x.mol2", periodic_bonds="unwrap")

    def test_sybyl_types(self):
        from autografs.exports import _sybyl_bond_type, _sybyl_type

        assert _sybyl_type("C", "C_R") == "C.ar"
        assert _sybyl_type("C", "C_3") == "C.3"
        assert _sybyl_type("N", "N_2") == "N.2"
        assert _sybyl_type("O", "O_3_f") == "O.3"
        assert _sybyl_type("O", "O_R") == "O.2"
        assert _sybyl_type("Zn", "Zn3+2") == "Zn"
        assert _sybyl_type("H", "H_") == "H"
        assert _sybyl_bond_type(1.5) == "ar"
        assert _sybyl_bond_type(2.0) == "2"
        assert _sybyl_bond_type(0.5) == "un"


class TestXrd:
    def test_cubic_peaks_obey_bragg(self, mof5):
        pattern = mof5.xrd(two_theta_range=(2.0, 25.0))
        assert len(pattern.x) > 3
        assert max(pattern.y) == pytest.approx(100.0)
        wavelength = 1.54184  # pymatgen's CuKa
        a = mof5.lattice.a
        for two_theta, families in zip(pattern.x, pattern.hkls, strict=True):
            h, k, ell = families[0]["hkl"]
            d = a / np.sqrt(h * h + k * k + ell * ell)
            expected = 2.0 * np.degrees(np.arcsin(wavelength / (2.0 * d)))
            assert two_theta == pytest.approx(expected, abs=1e-3)

    def test_matches_pymatgen_directly(self, mof5):
        from pymatgen.analysis.diffraction.xrd import XRDCalculator

        ours = mof5.xrd(wavelength="MoKa", two_theta_range=(2.0, 15.0), scaled=False)
        theirs = XRDCalculator(wavelength="MoKa").get_pattern(
            mof5.structure, scaled=False, two_theta_range=(2.0, 15.0)
        )
        np.testing.assert_allclose(ours.x, theirs.x)
        np.testing.assert_allclose(ours.y, theirs.y)


class TestSymmetrizedCifCharges:
    SYMPREC = 0.1

    def _cif_charges(self, path):
        from pymatgen.io.cif import CifFile

        block = next(iter(CifFile.from_file(str(path)).data.values()))
        return (
            [float(q) for q in block.data["_atom_site_charge"]],
            [int(m) for m in block.data["_atom_site_symmetry_multiplicity"]],
            list(block.data["_atom_site_type_symbol"]),
        )

    def test_default_still_drops_charges(self, mof5, tmp_path, caplog):
        charged = _with_charges(mof5)
        with caplog.at_level(logging.WARNING, logger="autografs.framework"):
            path = charged.write_cif(tmp_path / "sym.cif", symprec=self.SYMPREC)
        assert "_atom_site_charge" not in path.read_text()
        assert "Charges are not written" in caplog.text

    def test_opt_in_keeps_other_content_identical(self, mof5, tmp_path):
        charged = _with_charges(mof5)
        plain = charged.write_cif(tmp_path / "plain.cif", symprec=self.SYMPREC)
        kept = charged.write_cif(
            tmp_path / "kept.cif", symprec=self.SYMPREC, symmetrized_charges=True
        )
        plain_lines = plain.read_text().splitlines()
        kept_lines = [
            line
            for line in kept.read_text().splitlines()
            if line.strip() != "_atom_site_charge"
        ]
        assert len(kept_lines) == len(plain_lines)
        for a, b in zip(plain_lines, kept_lines, strict=True):
            assert b.startswith(a)

    def test_orbit_charges_round_trip(self, mof5, tmp_path):
        charged = _with_charges(mof5)
        path = charged.write_cif(
            tmp_path / "sym.cif", symprec=self.SYMPREC, symmetrized_charges=True
        )
        charges, multiplicities, symbols = self._cif_charges(path)
        for q, symbol in zip(charges, symbols, strict=True):
            assert q == pytest.approx(ELEMENT_CHARGE[symbol], abs=1e-6)
        # the total charge scales exactly with the atoms written
        total = sum(q * m for q, m in zip(charges, multiplicities, strict=True))
        expected = charged.charges.sum() * sum(multiplicities) / len(charged)
        assert total == pytest.approx(expected, abs=1e-4)

    def test_orbit_average_and_spread_warning(self, mof5, tmp_path, caplog):
        from autografs.exports import orbit_charges

        noisy = _with_charges(mof5, noise=0.05, seed=3)
        mean, spread = orbit_charges(noisy, self.SYMPREC)
        assert mean.sum() == pytest.approx(noisy.charges.sum(), abs=1e-9)
        assert spread.max() > 0.01
        with caplog.at_level(logging.WARNING, logger="autografs.exports"):
            path = noisy.write_cif(
                tmp_path / "noisy.cif", symprec=self.SYMPREC, symmetrized_charges=True
            )
        assert "inside one symmetry orbit" in caplog.text
        charges, multiplicities, _ = self._cif_charges(path)
        total = sum(q * m for q, m in zip(charges, multiplicities, strict=True))
        n_written = sum(multiplicities)
        assert total == pytest.approx(
            noisy.charges.sum() * n_written / len(noisy), abs=1e-4
        )

    @pytest.mark.parametrize("copies", [1, 2])
    def test_expanded_cif_carries_each_atoms_orbit_mean(self, mof5, tmp_path, copies):
        """Independent check of the row -> orbit mapping.

        pymatgen's CifParser expands the asymmetric unit with the CIF's
        own symmetry operations and labels every generated site with
        its row; each generated site must land on an atom of the
        framework whose orbit mean is that row's charge, and every
        orbit must be reached. ``copies=2`` writes a 2x2x2 supercell,
        whose refined cell is the original one: a non-identity
        standardization (P = I/2), with the rows mapped back into a
        cell eight times larger.
        """
        from pymatgen.io.cif import CifFile, CifParser
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        from autografs.exports import orbit_charges

        source = mof5 if copies == 1 else mof5.supercell(copies)
        noisy = _with_charges(source, noise=0.05, seed=7)
        mean, _ = orbit_charges(noisy, self.SYMPREC)
        path = noisy.write_cif(
            tmp_path / "noisy.cif", symprec=self.SYMPREC, symmetrized_charges=True
        )
        charges, _, _ = self._cif_charges(path)
        block = next(iter(CifFile.from_file(str(path)).data.values()))
        charge_of = dict(zip(block.data["_atom_site_label"], charges, strict=True))
        expanded = CifParser(str(path)).parse_structures(primitive=False)[0]
        assert len(expanded) * copies**3 == len(noisy)
        # the refined cell's origin and setting are spglib's: x_std = P x + p
        analyzer = SpacegroupAnalyzer(noisy.structure, symprec=self.SYMPREC)
        dataset = analyzer.get_symmetry_dataset()
        orbit = np.asarray(dataset.equivalent_atoms)
        inverse = np.linalg.inv(dataset.transformation_matrix)
        frac = noisy.structure.frac_coords
        reached = set()
        for site in expanded:
            delta = frac - inverse @ (site.frac_coords - dataset.origin_shift)
            delta -= np.rint(delta)
            distance = np.linalg.norm(delta @ noisy.cell, axis=1)
            atom = int(np.argmin(distance))
            assert distance[atom] < 3 * self.SYMPREC
            assert noisy.symbols[atom] == site.specie.symbol
            assert charge_of[site.label] == pytest.approx(mean[atom], abs=1e-6)
            reached.add(int(orbit[atom]))
        assert reached == set(orbit.tolist())

    def test_quiet_when_symmetric(self, mof5, tmp_path, caplog):
        charged = _with_charges(mof5)
        with caplog.at_level(logging.WARNING, logger="autografs.exports"):
            charged.write_cif(
                tmp_path / "q.cif", symprec=self.SYMPREC, symmetrized_charges=True
            )
        assert "inside one symmetry orbit" not in caplog.text

    def test_flag_ignored_for_p1(self, mof5, tmp_path):
        charged = _with_charges(mof5)
        a = charged.write_cif(tmp_path / "a.cif").read_text()
        b = charged.write_cif(tmp_path / "b.cif", symmetrized_charges=True).read_text()
        assert a == b


def _has_tables() -> bool:
    try:
        import lammps_interface.uff4mof  # noqa: F401

        return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _has_tables(), reason="UFF parameter tables (lammps-interface) not installed"
)
class TestLammps:
    def test_matches_writer_and_reads_back_in_ase(self, mof5, tmp_path):
        import ase.io

        from autografs.lammps_data import write_lammps_data

        charged = _with_charges(mof5)
        path = tmp_path / "mof5.data"
        data = charged.write_lammps(path)
        assert path.read_text() == data.text
        assert data.text == write_lammps_data(charged).text
        assert data.n_bonds == len(charged.bonds)

        atoms = ase.io.read(
            str(path), format="lammps-data", atom_style="full", units="real"
        )
        assert len(atoms) == len(charged)
        assert atoms.cell.volume == pytest.approx(charged.lattice.volume, rel=1e-6)
        np.testing.assert_allclose(
            sorted(atoms.cell.cellpar()[:3]), sorted(charged.lattice.abc), atol=1e-4
        )
        np.testing.assert_allclose(
            np.sort(atoms.get_initial_charges()), np.sort(charged.charges), atol=1e-5
        )
