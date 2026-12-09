"""File exports beyond CIF/ASE/GULP/JSON, behind thin ``Framework`` delegates.

* ``write_lammps`` - a LAMMPS data file from the framework's own bond
  graph (``lammps_data.write_lammps_data``: UFF/UFF4MOF coefficients,
  no topology re-perception).
* ``write_extxyz`` - extended XYZ carrying the lattice, the UFF4MOF atom
  types (``mmtype`` column) and, when assigned, the partial charges.
* ``write_mol2`` - Tripos mol2 carrying the bond graph and the cell
  (``CRYSIN``). Periodic bonds are handled explicitly: every bond is
  classified by the lattice translation that joins its two wrapped atoms,
  boundary-crossing bonds are listed with that translation in the
  ``COMMENT`` record, and ``periodic_bonds="omit"`` drops them for
  molecular viewers that would otherwise draw them across the cell.
* ``xrd`` - the simulated powder pattern (pymatgen ``XRDCalculator``).
* ``write_symmetrized_cif_charges`` - the opt-in path of
  ``Framework.write_cif(symprec=..., symmetrized_charges=True)``: partial
  charges averaged over each crystallographic orbit and written per
  asymmetric-unit site, instead of being dropped.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pymatgen.core.lattice import Lattice

if TYPE_CHECKING:
    from pymatgen.analysis.diffraction.core import DiffractionPattern

    from autografs.framework import Framework
    from autografs.lammps_data import LammpsData

logger = logging.getLogger(__name__)

__all__ = [
    "bond_images",
    "orbit_charges",
    "write_extxyz",
    "write_lammps",
    "write_mol2",
    "write_symmetrized_cif_charges",
    "xrd",
]

#: Default worst acceptable charge spread (e) inside one orbit before
#: ``write_symmetrized_cif_charges`` warns that averaging is hiding a
#: genuinely asymmetric charge distribution.
CHARGE_ORBIT_TOLERANCE = 0.01


# --------------------------------------------------------------------
# shared: periodic bond images
# --------------------------------------------------------------------


def bond_images(framework: Framework) -> list[tuple[int, int, float, np.ndarray]]:
    """Every bond with the lattice translation that realizes it.

    Returns ``(i, j, bond_order, image)`` in structure (sorted node)
    order, where ``image`` is the integer translation such that atom
    ``j`` at wrapped fractional position ``frac[j] + image`` is the
    bonded partner of atom ``i`` at ``frac[i]``. A zero image is a bond
    inside the cell. This is the same min-image convention the CIF
    ``_geom_bond_`` loop uses (``write_cif(write_bonds=True)``).
    """
    graph = framework.graph
    order = sorted(graph.nodes)
    index_of = {node: i for i, node in enumerate(order)}
    frac = np.asarray(framework.structure.frac_coords, dtype=float)
    result = []
    for u, v, data in graph.edges(data=True):
        i, j = index_of[u], index_of[v]
        image = np.rint(frac[i] - frac[j]).astype(int)
        result.append((i, j, float(data.get("bond_order", 1.0)), image))
    return result


# --------------------------------------------------------------------
# LAMMPS
# --------------------------------------------------------------------


def write_lammps(
    framework: Framework,
    path: str | Path,
    force_field: str = "UFF4MOF",
) -> LammpsData:
    """Write a LAMMPS data file (``atom_style full``) for the framework.

    Parameters
    ----------
    framework : Framework
        The framework; its bond graph is taken as authoritative.
    path : str or Path
        Output path.
    force_field : str, optional
        "UFF4MOF" (default) or "UFF" - the parameter table.

    Returns
    -------
    LammpsData
        The file text, section counts and the LAMMPS styles the file's
        coefficients need (``bond_style``, ``angle_style``, ...) - an
        input script must declare those before ``read_data``.

    Raises
    ------
    RelaxationError
        If the parameter tables (``autografs[relax]``) are missing, an
        atom type has no parameters, or a bond exceeds half the box.
    """
    from autografs.lammps_data import write_lammps_data

    path = Path(path)
    data = write_lammps_data(framework, force_field=force_field, path=str(path))
    logger.info(f"Wrote {framework!r} to {path} ({data})")
    return data


# --------------------------------------------------------------------
# extended XYZ
# --------------------------------------------------------------------


def write_extxyz(framework: Framework, path: str | Path) -> Path:
    """Write extended XYZ with the lattice, atom types and charges.

    Positions are wrapped into the cell; the full 3x3 lattice is in the
    comment line (``Lattice=...``, ``pbc="T T T"``), the UFF4MOF atom
    types in a per-atom ``mmtype`` string column, and partial charges
    (when assigned) in ASE's ``initial_charges`` column, so
    ``ase.io.read`` returns them as the atoms' initial charges.

    Bonds are not part of the format; use ``write_mol2``, the CIF
    ``_geom_bond_`` loop or ``Framework.save`` to keep them.
    """
    import ase.io

    path = Path(path)
    atoms = framework.to_ase()
    atoms.new_array("mmtype", np.array(framework.mmtypes, dtype=str))
    ase.io.write(str(path), atoms, format="extxyz")
    logger.info(f"Wrote {framework!r} to {path}")
    return path


# --------------------------------------------------------------------
# mol2
# --------------------------------------------------------------------

#: UFF hybridisation character (third character of the type) -> SYBYL
#: suffix, for the elements SYBYL types by hybridisation; SYBYL has no
#: aromatic O/S or non-sp3 P, so those collapse onto the nearest type.
#: Every other element (metals included) is typed by its symbol.
_SYBYL_SUFFIX = {
    "C": {"1": "1", "2": "2", "3": "3", "R": "ar"},
    "N": {"1": "1", "2": "2", "3": "3", "R": "ar"},
    "O": {"1": "2", "2": "2", "3": "3", "R": "2"},
    "S": {"2": "2", "3": "3", "R": "2"},
    "P": {"3": "3"},
}


def _sybyl_type(symbol: str, uff_type: str | None) -> str:
    """A SYBYL atom type from an element and its UFF(4MOF) type."""
    table = _SYBYL_SUFFIX.get(symbol)
    if table is not None and uff_type and len(uff_type) > 2:
        suffix = table.get(uff_type[2])
        if suffix is not None:
            return f"{symbol}.{suffix}"
    return symbol


def _sybyl_bond_type(order: float) -> str:
    rounded = round(order, 2)
    if rounded == 1.5:
        return "ar"
    if rounded in (1.0, 2.0, 3.0):
        return str(int(rounded))
    return "un"


def write_mol2(
    framework: Framework,
    path: str | Path,
    periodic_bonds: str = "include",
) -> Path:
    """Write a Tripos mol2 file carrying the bond graph and the cell.

    Atoms are written wrapped into the cell, in the standard orientation
    the ``CRYSIN`` record implies (a along x, b in the xy plane) - a
    reader only receives the six cell parameters, so coordinates in any
    other frame would not match the cell it reconstructs. Atom types
    are SYBYL, derived from the UFF4MOF types (metals keep their element
    symbol); charges are written when assigned (``USER_CHARGES``).

    Periodic bonds - those joining two wrapped atoms through a lattice
    translation - are explicit. mol2 bonds carry no image, so with
    ``periodic_bonds="include"`` (default) every bond is written and
    each boundary-crossing one is also listed in the ``COMMENT`` record
    as ``periodic_bond <bond id> <atom 1> <atom 2> <na> <nb> <nc>``:
    atom 2 translated by (na, nb, nc) is the bonded partner of atom 1.
    ``periodic_bonds="omit"`` drops those bonds from the ``BOND``
    record instead (and still lists them in the comment, with bond id
    0), for molecular viewers that would draw them across the cell.

    Parameters
    ----------
    framework : Framework
        The framework to write.
    path : str or Path
        Output path.
    periodic_bonds : {"include", "omit"}, optional
        Whether boundary-crossing bonds go into the ``BOND`` record.

    Returns
    -------
    Path
        The written path.
    """
    if periodic_bonds not in ("include", "omit"):
        raise ValueError(
            f"periodic_bonds must be 'include' or 'omit', not {periodic_bonds!r}."
        )
    path = Path(path)
    structure = framework.structure
    a, b, c = structure.lattice.abc
    alpha, beta, gamma = structure.lattice.angles
    standard = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    frac = np.asarray(structure.frac_coords, dtype=float)
    cart = frac @ np.asarray(standard.matrix, dtype=float)
    symbols = framework.symbols
    mmtypes = framework.mmtypes
    charges = framework.charges

    bond_rows: list[str] = []
    periodic_rows: list[str] = []
    for i, j, order, image in bond_images(framework):
        crossing = bool(np.any(image))
        if crossing and periodic_bonds == "omit":
            periodic_rows.append(
                f"periodic_bond 0 {i + 1} {j + 1} {image[0]} {image[1]} {image[2]}"
            )
            continue
        bond_id = len(bond_rows) + 1
        bond_rows.append(
            f"{bond_id:>6d} {i + 1:>6d} {j + 1:>6d} {_sybyl_bond_type(order)}"
        )
        if crossing:
            periodic_rows.append(
                f"periodic_bond {bond_id} {i + 1} {j + 1} "
                f"{image[0]} {image[1]} {image[2]}"
            )

    lines = [
        "@<TRIPOS>MOLECULE",
        framework.name,
        f"{len(symbols)} {len(bond_rows)} 1 0 0",
        "SMALL",
        "USER_CHARGES" if charges is not None else "NO_CHARGES",
        "",
        "@<TRIPOS>ATOM",
    ]
    for k, (symbol, uff_type) in enumerate(zip(symbols, mmtypes, strict=True)):
        charge = float(charges[k]) if charges is not None else 0.0
        x, y, z = cart[k]
        lines.append(
            f"{k + 1:>7d} {symbol}{k + 1:<6d} {x:>12.6f} {y:>12.6f} {z:>12.6f} "
            f"{_sybyl_type(symbol, uff_type):<6s} 1 FRAME {charge:>10.6f}"
        )
    lines.append("@<TRIPOS>BOND")
    lines.extend(bond_rows)
    lines.extend(
        [
            "@<TRIPOS>SUBSTRUCTURE",
            "     1 FRAME      1 GROUP     0 ****  ****    0",
            "@<TRIPOS>CRYSIN",
            f"{a:.6f} {b:.6f} {c:.6f} {alpha:.6f} {beta:.6f} {gamma:.6f} 1 1",
            "@<TRIPOS>COMMENT",
            "Written by autografs. periodic_bond <bond id> <atom 1> <atom 2> "
            "<na> <nb> <nc>: atom 2 translated by (na, nb, nc) cell vectors is "
            "bonded to atom 1; bond id 0 = omitted from the BOND record.",
            *periodic_rows,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Wrote {framework!r} to {path}")
    return path


# --------------------------------------------------------------------
# powder XRD
# --------------------------------------------------------------------


def xrd(
    framework: Framework,
    wavelength: str | float = "CuKa",
    two_theta_range: tuple[float, float] | None = (0.0, 90.0),
    scaled: bool = True,
    symprec: float = 0.0,
    debye_waller_factors: dict[str, float] | None = None,
) -> DiffractionPattern:
    """The simulated powder X-ray pattern of the framework.

    A thin wrapper around pymatgen's ``XRDCalculator`` (kinematic
    diffraction with atomic scattering factors and Lorentz-polarization
    correction); every keyword is passed through unchanged.

    Parameters
    ----------
    framework : Framework
        The framework.
    wavelength : str or float, optional
        An anode name known to pymatgen ("CuKa", "MoKa", ...) or a
        wavelength in Angstrom; by default "CuKa".
    two_theta_range : tuple of float or None, optional
        The 2-theta window in degrees, by default (0, 90); None computes
        every reflection the wavelength allows.
    scaled : bool, optional
        Normalize intensities to a maximum of 100, by default True.
    symprec : float, optional
        Refine the structure to its symmetry first (0, default, uses
        the structure as built).
    debye_waller_factors : dict, optional
        Per-element Debye-Waller factors.

    Returns
    -------
    pymatgen.analysis.diffraction.core.DiffractionPattern
        ``x`` (2-theta), ``y`` (intensity), ``hkls`` and ``d_hkls``.
    """
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    calculator = XRDCalculator(
        wavelength=wavelength,
        symprec=symprec,
        debye_waller_factors=debye_waller_factors,
    )
    pattern: DiffractionPattern = calculator.get_pattern(
        framework.structure, scaled=scaled, two_theta_range=two_theta_range
    )
    return pattern


# --------------------------------------------------------------------
# symmetrized CIF with charges
# --------------------------------------------------------------------


def _site_rows(lines: list[str], where: str) -> list[tuple[int, str, np.ndarray]]:
    """(line index, element, fractional coords) of each ``_atom_site_`` row."""
    from autografs.framework import _atom_site_loop

    headers, rows = _atom_site_loop(lines, where)
    names = [lines[h].strip() for h in headers]
    column = {name: k for k, name in enumerate(names)}
    try:
        cx = column["_atom_site_fract_x"]
        cy = column["_atom_site_fract_y"]
        cz = column["_atom_site_fract_z"]
        cs = column["_atom_site_type_symbol"]
    except KeyError as exc:
        raise ValueError(f"Unexpected _atom_site_ loop layout in {where}.") from exc
    result = []
    for i in rows:
        fields = lines[i].split()
        coords = np.array([float(fields[cx]), float(fields[cy]), float(fields[cz])])
        result.append((i, fields[cs], coords))
    return result


def orbit_charges(
    framework: Framework,
    symprec: float,
    angle_tolerance: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Charges averaged over each crystallographic orbit, and the spreads.

    Orbits are spglib's ``equivalent_atoms`` at ``symprec`` in the
    framework's own cell. Returns per-atom (node order) arrays: the
    orbit-mean charge and the orbit's max - min spread. Averaging within
    an orbit conserves the cell's total charge exactly.
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    charges = framework.charges
    if charges is None:
        raise ValueError("The framework carries no charges; call assign_charges.")
    analyzer = SpacegroupAnalyzer(
        framework.structure, symprec=symprec, angle_tolerance=angle_tolerance
    )
    orbit = np.asarray(analyzer.get_symmetry_dataset().equivalent_atoms, dtype=int)
    mean = np.empty_like(charges)
    spread = np.empty_like(charges)
    for label in np.unique(orbit):
        members = orbit == label
        mean[members] = charges[members].mean()
        spread[members] = charges[members].max() - charges[members].min()
    return mean, spread


def write_symmetrized_cif_charges(
    framework: Framework,
    path: Path,
    symprec: float,
    tolerance: float = CHARGE_ORBIT_TOLERANCE,
    angle_tolerance: float = 5.0,
) -> np.ndarray:
    """Append orbit-averaged ``_atom_site_charge`` to a symmetrized CIF.

    ``path`` must be the CIF pymatgen's ``CifWriter`` just wrote for
    ``framework.structure`` at the same ``symprec`` and
    ``angle_tolerance`` (its default, 5 degrees): a refined
    conventional cell listing one row per asymmetric-unit site. Each
    row is mapped back into the framework's own cell through spglib's
    standardization ``x_std = P x + p``, matched to the nearest atom of
    the same element, and given that atom's orbit-mean charge.

    Returns the per-row charges. Warns when any orbit's charge spread
    exceeds ``tolerance`` (e): averaging is then hiding a charge
    distribution that does not share the symmetry the CIF claims.

    Raises
    ------
    ValueError
        If the framework has no charges, or a CIF row matches no atom
        of its element within ``3 * symprec + 1e-3`` Angstrom.
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    from autografs.framework import _append_cif_charges

    mean, spread = orbit_charges(framework, symprec, angle_tolerance)
    worst = float(spread.max()) if len(spread) else 0.0
    if worst > tolerance:
        logger.warning(
            f"Charges of {framework.name!r} differ by up to {worst:.4f} e inside "
            f"one symmetry orbit at symprec={symprec} (tolerance {tolerance}); "
            "the symmetrized CIF carries orbit averages."
        )
    structure = framework.structure
    dataset = SpacegroupAnalyzer(
        structure, symprec=symprec, angle_tolerance=angle_tolerance
    ).get_symmetry_dataset()
    transform = np.asarray(dataset.transformation_matrix, dtype=float)
    shift = np.asarray(dataset.origin_shift, dtype=float)
    inverse = np.linalg.inv(transform)
    frac = np.asarray(structure.frac_coords, dtype=float)
    matrix = np.asarray(structure.lattice.matrix, dtype=float)
    symbols = np.array(framework.symbols)
    limit = 3.0 * symprec + 1e-3

    lines = path.read_text(encoding="utf-8").splitlines()
    row_charges = []
    for _, element, coords in _site_rows(lines, str(path)):
        original = inverse @ (coords - shift)
        candidates = np.flatnonzero(symbols == element)
        delta = frac[candidates] - original
        delta -= np.rint(delta)
        distance = np.linalg.norm(delta @ matrix, axis=1)
        best = int(np.argmin(distance)) if len(distance) else -1
        if best < 0 or distance[best] > limit:
            raise ValueError(
                f"Symmetrized CIF site {element} at {coords} matches no atom of "
                f"{framework.name!r} within {limit:.3f} A."
            )
        row_charges.append(mean[candidates[best]])
    charges = np.array(row_charges, dtype=float)
    _append_cif_charges(path, charges)
    return charges
