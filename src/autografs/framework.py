"""
Framework: the result object of a build.

Wraps the bond graph produced by the builder together with convenient
crystallographic views of it: a pymatgen Structure (wrapped into the
cell), an ASE Atoms object, CIF export, and the GULP input generator
for UFF4MOF optimization. The graph remains the source of truth for
bonds, tags, and force-field types.

Examples
--------
>>> mof = mofgen.build(topology, mappings)
>>> mof.formula
'Zn8 O26 C48 H12'
>>> mof.write_cif("mof5.cif")
>>> atoms = mof.to_ase()
>>> gulp_input = mof.to_gulp(write_to_file=False)
"""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import networkx
import numpy as np
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure

import autografs.utils
from autografs.exceptions import StackingError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import ase
    from pymatgen.analysis.diffraction.core import DiffractionPattern
    from pymatgen.core.structure import Molecule

    from autografs.elastic import ElasticProperties
    from autografs.fragment import Fragment
    from autografs.lammps_data import LammpsData
    from autografs.net import HelicalRun, SlotRun
    from autografs.porosity import (
        PoreSizeDistribution,
        PoreVolumes,
        PorosityReport,
        SurfaceArea,
    )
    from autografs.topology import Topology
    from autografs.validation import ValidationReport

__all__ = [
    "Framework",
]

logger = logging.getLogger(__name__)


#: CIF bond-type codes, the subset every consumer agrees on. Anything
#: else falls back to a single bond, which is what a reader does anyway.
_CIF_BOND_TYPES = {1.0: "S", 1.5: "A", 2.0: "D", 3.0: "T", 4.0: "Q"}


def _append_cif_bonds(path: Path, framework: Framework) -> None:
    """Add a ``_geom_bond_*`` loop carrying the framework's own bonds.

    A built framework knows its bonds exactly - they come from the
    blueprint's dummy correspondences, not from a distance criterion -
    and a CIF can carry them, so it should. Without the loop every
    consumer re-perceives bonding from geometry and has to guess, which
    goes wrong precisely where the chemistry is unusual: multi-metal rod
    nodes, and any structure whose atoms sit closer than a perception
    cutoff expects.

    Periodic bonds are what make this non-trivial. The bonded image of
    the second atom is recorded in ``_geom_bond_site_symmetry_2`` using
    the standard ``1_555`` encoding (each digit 5 + the lattice
    translation), with ``.`` for a bond that stays inside the cell -
    the same convention pymatgen, the CCDC and lammps-interface read.
    """
    graph = framework.graph
    if graph.number_of_edges() == 0:
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    labels = _cif_site_labels(lines)
    order = sorted(graph.nodes)
    if len(labels) != len(order):
        raise ValueError(
            f"CIF site count ({len(labels)}) does not match the framework's "
            f"atom count ({len(order)}) in {path}."
        )
    label_of = dict(zip(order, labels, strict=True))
    # wrapped fractional coordinates: the CIF's own frame, so the image
    # offsets below are the ones a reader will reconstruct
    structure = framework.structure
    frac = np.asarray(structure.frac_coords, dtype=float)
    index_of = {node: i for i, node in enumerate(order)}
    lattice = structure.lattice
    rows: list[str] = []
    for u, v, data in graph.edges(data=True):
        iu, iv = index_of[u], index_of[v]
        delta = frac[iu] - frac[iv]
        image = np.rint(delta).astype(int)
        distance = float(
            np.linalg.norm((delta - image) @ np.asarray(lattice.matrix, dtype=float))
        )
        if np.any(np.abs(image) > 4):  # unrepresentable in the 1_555 form
            continue
        flag = (
            "." if not np.any(image) else "1_{}{}{}".format(*(5 + image))  # noqa: UP032 - clearer here
        )
        code = _CIF_BOND_TYPES.get(round(float(data.get("bond_order", 1.0)), 2), "S")
        rows.append(f"  {label_of[u]}  {label_of[v]}  {distance:.5f}  {flag}  {code}")
    if not rows:
        return
    lines.extend(
        [
            "",
            "loop_",
            " _geom_bond_atom_site_label_1",
            " _geom_bond_atom_site_label_2",
            " _geom_bond_distance",
            " _geom_bond_site_symmetry_2",
            " _ccdc_geom_bond_type",
            *rows,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _atom_site_loop(lines: list[str], where: str) -> tuple[list[int], list[int]]:
    """Header and site-row line indices of a P1 CIF's ``_atom_site_`` loop."""
    headers = [
        i for i, line in enumerate(lines) if line.strip().startswith("_atom_site_")
    ]
    if not headers:
        raise ValueError(f"No _atom_site_ loop found in {where}.")
    rows = []
    for i in range(headers[-1] + 1, len(lines)):
        if not lines[i].strip() or lines[i].strip().startswith(("loop_", "_", "#")):
            break
        rows.append(i)
    return headers, rows


def _cif_site_labels(lines: list[str]) -> list[str]:
    """The ``_atom_site_label`` column of a P1 CIF, in file order."""
    headers, rows = _atom_site_loop(lines, "the CIF")
    column = next(
        i
        for i, header in enumerate(headers)
        if lines[header].strip() == "_atom_site_label"
    )
    return [lines[i].split()[column] for i in rows]


def _append_cif_charges(path: Path, charges: np.ndarray) -> None:
    """Add an ``_atom_site_charge`` column to a P1 CIF pymatgen wrote.

    GCMC codes (RASPA and friends) read framework charges from this
    non-standard but conventional tag. pymatgen's writer cannot emit
    it, so the column is appended after the fact: the header goes at
    the end of the ``_atom_site_*`` loop declarations, and one value
    is appended to each site row - P1 site order is structure (node)
    order, so charges line up by position.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    headers, rows = _atom_site_loop(lines, str(path))
    last_header = headers[-1]
    if len(rows) != len(charges):
        raise ValueError(
            f"CIF site count ({len(rows)}) does not match the number of "
            f"charges ({len(charges)}) in {path}."
        )
    for i, charge in zip(rows, charges, strict=True):
        lines[i] = f"{lines[i]}  {charge:.6f}"
    lines.insert(last_header + 1, "  _atom_site_charge")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# graphite-like default; typical COF interlayer range is 3.3-3.6 A
DEFAULT_INTERLAYER = 3.35

# in-plane fractional offset of the second layer per stacking mode
STACKING_OFFSETS: dict[str, tuple[float, float] | None] = {
    "AA": None,
    "AB": (1.0 / 3.0, 2.0 / 3.0),
    "serrated": (0.5, 0.0),
    "staggered": (0.5, 0.5),
}


class Framework:
    """A built periodic framework.

    Attributes
    ----------
    graph : networkx.Graph
        Bond graph with node attributes ``symbol``, ``coord``
        (unwrapped cartesian), ``tag``, ``ufftype`` and edge attribute
        ``bond_order``. Source of truth for connectivity.
    name : str
        Human-readable identifier, usually the topology name.
    energy : float or None
        Force-field energy per unit cell in kcal/mol; set by
        ``relax()``, None for as-built frameworks.

    Notes
    -----
    The graph is the source of truth, but the crystallographic views
    derived from it cache: ``structure`` (and everything built on it -
    ``formula``, ``min_contact``, exports, porosity descriptors) is
    computed once on first access. Mutating the graph of a Framework
    whose views have already been read leaves those views stale. The
    editing methods (``supercell``, ``defects``, ``functionalize``,
    ...) sidestep this by always returning a new Framework; direct
    graph surgery should construct a new ``Framework(graph)`` too.
    """

    def __init__(self, graph: networkx.Graph, name: str = "framework") -> None:
        """
        Parameters
        ----------
        graph : networkx.Graph
            The bond graph produced by the builder; must carry a
            ``cell`` graph attribute (3x3 matrix).
        name : str, optional
            Identifier used in exports and repr.
        """
        self.graph = graph
        self.name = name
        self.energy: float | None = None

    # ------------------------------------------------------------------
    # basic views
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return int(self.graph.number_of_nodes())

    def __repr__(self) -> str:
        abc = tuple(round(float(x), 2) for x in self.lattice.abc)
        return (
            f"Framework({self.name!r}, {self.structure.composition.formula!r}, "
            f"abc={abc})"
        )

    @property
    def cell(self) -> np.ndarray:
        """The 3x3 cell matrix."""
        return np.asarray(self.graph.graph["cell"], dtype=float)

    @property
    def lattice(self) -> Lattice:
        """The cell as a pymatgen Lattice."""
        return Lattice(self.cell)

    def _column(self, key: str) -> list:
        """One node attribute in sorted node order."""
        return [self.graph.nodes[n][key] for n in sorted(self.graph)]

    @property
    def symbols(self) -> list[str]:
        """Element symbols in node order."""
        return self._column("symbol")

    @property
    def cart_coords(self) -> np.ndarray:
        """Unwrapped cartesian coordinates in node order."""
        return np.array(self._column("coord"))

    @property
    def mmtypes(self) -> list[str]:
        """UFF4MOF atom types in node order."""
        return self._column("ufftype")

    @property
    def bonds(self) -> list[tuple[int, int, float]]:
        """Bonds as (i, j, bond_order) triples in node order."""
        return [
            (min(i, j), max(i, j), data.get("bond_order", 1.0))
            for i, j, data in self.graph.edges(data=True)
        ]

    @property
    def formula(self) -> str:
        """Chemical formula of the unit cell."""
        return self.structure.composition.formula

    @property
    def slots(self) -> dict[int, str]:
        """SBU name per placed slot, keyed by slot index.

        The slot index identifies one placed SBU: pass it to
        ``rotate``, ``flip`` or ``defects`` to edit that unit.
        Slot ids of a supercell or stacked framework are offset
        per copy, so every placed unit stays individually
        addressable.
        """
        return dict(
            sorted(
                (data["slot"], data["sbu"])
                for _, data in self.graph.nodes(data=True)
                if "slot" in data
            )
        )

    def min_contact(self, cutoff: float = 3.0) -> float:
        """Smallest periodic distance between non-bonded atoms.

        Screens for overlapping or interpenetrating output: every
        periodic image is considered, so an atom sitting too close to
        its own image in a collapsed cell is caught too. Pairs bonded
        in the graph are exempt (at every image - a bonded pair is
        never reported, even through a boundary).

        Blind spot: because the exemption ignores the image, a bonded
        pair whose atoms *also* approach each other through a different
        periodic image (possible in a strongly collapsed cell) is not
        reported either. Contacts between non-bonded pairs, including
        self-image contacts, are always seen.

        Parameters
        ----------
        cutoff : float, optional
            Search radius in Angstrom, by default 3.0. Contacts beyond
            it are not examined.

        Returns
        -------
        float
            The smallest non-bonded contact distance found, or
            ``math.inf`` when none is within ``cutoff``.
        """
        centers, points, _, distances = self.structure.get_neighbor_list(r=cutoff)
        if len(distances) == 0:
            return math.inf
        # pair key = lo * n + hi; self-image contacts (i == i) can
        # never collide with a bond key since the graph has no loops
        n = len(self)
        lo = np.minimum(centers, points).astype(np.int64)
        hi = np.maximum(centers, points).astype(np.int64)
        bonded = np.array(
            sorted({min(i, j) * n + max(i, j) for i, j in self.graph.edges()}),
            dtype=np.int64,
        )
        unbonded = ~np.isin(lo * n + hi, bonded)
        if not unbonded.any():
            return math.inf
        return float(distances[unbonded].min())

    def validate(
        self,
        bond_tolerance: float | None = 0.5,
        min_distance: float | None = 1.5,
        require_connected: bool = True,
    ) -> ValidationReport:
        """Every post-build check in one verdict.

        Answers "is this a structure that makes sense?" without the
        caller having to know which gate lives where. Closure (do the
        inter-unit bonds reach their covalent targets), overlap (do the
        atoms clear each other), connectivity (are there free molecules
        floating in the cell) and coincident atoms are measured
        together, each reporting its value beside the threshold it was
        judged against.

        This only reports. To have the build itself refuse, pass
        ``strict=True`` to ``build``.

        Parameters
        ----------
        bond_tolerance : float or None, optional
            Worst acceptable inter-unit bond deviation in Angstrom, by
            default 0.5. None skips the closure check.
        min_distance : float or None, optional
            Closest acceptable non-bonded contact in Angstrom, by
            default 1.5. None skips the overlap check.
        require_connected : bool, optional
            Fail on free (0-periodic) molecules, by default True.

        Returns
        -------
        ValidationReport
            ``report.ok`` is the single verdict; ``report.failures``
            names what went wrong, and ``report.descriptors`` carries
            the measured quantities either way.

        Examples
        --------
        >>> report = mof.validate()
        >>> report.ok
        True
        >>> report["contact"].value
        2.037
        """
        from autografs.validation import validate_framework

        return validate_framework(
            self,
            bond_tolerance=bond_tolerance,
            min_distance=min_distance,
            require_connected=require_connected,
        )

    def verify_net(
        self,
        topology: Topology,
        runs: Sequence[SlotRun | HelicalRun] | None = None,
    ) -> None:
        """Check that this as-built framework realizes its blueprint.

        Compares the labeled quotient graphs (one node per slot, one
        edge per inter-SBU bond with its periodic image voltage) as
        exact multisets - the check that catches mis-paired anchors or
        a bond through the wrong image, which the geometric gates
        cannot see. Also available at build time via
        ``build(..., verify_net=True)``.

        Only meaningful for as-built frameworks: supercells, stacks
        and defective frameworks intentionally change the quotient
        graph. Rod frameworks (``is_rod``) are verified against the
        blueprint's points-of-extension form instead of by exact
        multiset (their slots are rod repeats, not blueprint slots);
        this too is available at build time via
        ``build_rod(..., verify_net=True)``.

        Parameters
        ----------
        topology : Topology
            The blueprint this framework was built on.
        runs : sequence of SlotRun or HelicalRun, optional
            Rod frameworks only: the run(s) the rod was laid down on.
            Verification is then against exactly that rod form rather
            than every run detection finds - required for a
            structure's own self-blueprint, which detection cannot
            read. Ignored for finite builds.

        Raises
        ------
        NetMismatchError
            If the framework does not realize the blueprint's net.
        """
        from autografs.net import verify_net

        verify_net(self, topology, runs)

    # ------------------------------------------------------------------
    # porosity descriptors (implementations in autografs.porosity)
    # ------------------------------------------------------------------

    @property
    def density(self) -> float:
        """Crystal density in g/cm3."""
        return float(self.structure.density)

    def void_fraction(self, probe_radius: float = 0.0, spacing: float = 0.4) -> float:
        """Fraction of the cell volume where a probe sphere fits.

        Parameters
        ----------
        probe_radius : float, optional
            Probe radius in Angstrom; 0.0 (default) gives the
            geometric void fraction outside the vdW surfaces. 1.2
            approximates a helium probe, 1.86 nitrogen.
        spacing : float, optional
            Grid resolution in Angstrom; smaller is more accurate and
            slower.

        Returns
        -------
        float
            Accessible-volume fraction, in [0, 1].
        """
        from autografs.porosity import void_fraction

        return void_fraction(self, probe_radius=probe_radius, spacing=spacing)

    def largest_cavity_diameter(self, spacing: float = 0.4) -> float:
        """Diameter of the largest sphere fitting in the structure (LCD).

        Parameters
        ----------
        spacing : float, optional
            Grid resolution in Angstrom.

        Returns
        -------
        float
            The LCD in Angstrom; 0.0 for a dense structure.
        """
        from autografs.porosity import largest_cavity_diameter

        return largest_cavity_diameter(self, spacing=spacing)

    def pore_limiting_diameter(self, spacing: float = 0.4) -> float:
        """Diameter of the largest sphere that can percolate through (PLD).

        The limiting bottleneck of the pore network: the widest probe
        that can travel through the periodic structure in any
        direction. Always <= the largest cavity diameter.

        Parameters
        ----------
        spacing : float, optional
            Grid resolution in Angstrom.

        Returns
        -------
        float
            The PLD in Angstrom; 0.0 when no channel percolates.
        """
        from autografs.porosity import pore_limiting_diameter

        return pore_limiting_diameter(self, spacing=spacing)

    def accessible_surface_area(
        self,
        probe_radius: float = 1.82,
        accessible_only: bool = False,
        samples_per_atom: int = 1000,
        spacing: float = 0.4,
    ) -> SurfaceArea:
        """Probe-centre surface area (m^2/g and m^2/cm^3 on the result).

        Thin delegate of ``autografs.porosity.accessible_surface_area``;
        ``accessible_only=True`` drops surface facing closed pockets.
        """
        from autografs.porosity import accessible_surface_area

        return accessible_surface_area(
            self,
            probe_radius=probe_radius,
            accessible_only=accessible_only,
            samples_per_atom=samples_per_atom,
            spacing=spacing,
        )

    def accessible_volume(
        self, probe_radius: float = 1.82, spacing: float = 0.4
    ) -> PoreVolumes:
        """Probe-centre volume split into percolating channels and pockets.

        Thin delegate of ``autografs.porosity.accessible_volume``.
        """
        from autografs.porosity import accessible_volume

        return accessible_volume(self, probe_radius=probe_radius, spacing=spacing)

    def pore_size_distribution(
        self, spacing: float = 0.4, bin_width: float | None = None
    ) -> PoreSizeDistribution:
        """Geometric (largest-containing-sphere) pore size distribution.

        Thin delegate of ``autografs.porosity.pore_size_distribution``.
        """
        from autografs.porosity import pore_size_distribution

        return pore_size_distribution(self, spacing=spacing, bin_width=bin_width)

    def porosity_report(
        self,
        probe_radius: float = 0.0,
        spacing: float = 0.4,
        *,
        extended: bool = False,
        accessibility_probe_radius: float | None = None,
        samples_per_atom: int | None = None,
        bin_width: float | None = None,
    ) -> PorosityReport:
        """Every porosity descriptor from one shared distance grid.

        Thin delegate of ``autografs.porosity.porosity_report``; pass
        ``extended=True`` for surface areas, pocket volume and the PSD.
        """
        from autografs.porosity import porosity_report

        return porosity_report(
            self,
            probe_radius=probe_radius,
            spacing=spacing,
            extended=extended,
            accessibility_probe_radius=accessibility_probe_radius,
            samples_per_atom=samples_per_atom,
            bin_width=bin_width,
        )

    @property
    def is_rod(self) -> bool:
        """True for a framework built by ``Autografs.build_rod``.

        Rod frameworks hold their inter-unit bonds as explicit edges
        and carry no anchor tags, so the tag/anchor-based editing
        operations (``defects``, ``flip``, ``rotate``,
        ``functionalize``) refuse them.
        """
        return bool(self.graph.graph.get("rod_build", False))

    @property
    def charges(self) -> np.ndarray | None:
        """Per-atom partial charges in node order, or None if unset.

        Populated by ``assign_charges``; charges live on the bond
        graph, so they survive save/load and every editing operation.
        """
        nodes = sorted(self.graph)
        if not nodes or any("charge" not in self.graph.nodes[n] for n in nodes):
            return None
        return np.array([self.graph.nodes[n]["charge"] for n in nodes], dtype=float)

    def assign_charges(self, method: str = "eqeq", **kwargs) -> Framework:
        """A new framework with per-atom partial charges assigned.

        The scheme is looked up in ``autografs.charges.CHARGE_METHODS``
        — "eqeq" (the extended charge equilibration of Wilmer et al.,
        periodic, no DFT required) ships built in; DDEC or ML schemes
        can be registered with ``register_charge_method``. Charges are
        stored on the bond graph and flow into the exports that can
        carry them: CIF (``_atom_site_charge``, as GCMC codes like
        RASPA expect), ASE initial charges, and GULP.

        Parameters
        ----------
        method : str, optional
            Registered scheme name, by default "eqeq".
        **kwargs
            Scheme-specific options (for EQeq: ``scaling``,
            ``hydrogen_affinity``, ``total_charge``, ...).

        Returns
        -------
        Framework
            A copy carrying the charges; this framework is unchanged.

        Raises
        ------
        ValueError
            If the scheme is unknown or an element has no EQeq data.
        """
        from autografs.charges import assign_charges

        return assign_charges(self, method=method, **kwargs)

    # ------------------------------------------------------------------
    # crystallographic exports
    # ------------------------------------------------------------------

    @functools.cached_property
    def structure(self) -> Structure:
        """The framework as a pymatgen Structure, wrapped into the cell.

        Site order matches graph node order; ``tags`` and ``ufftype``
        are carried as site properties. Bonds are not part of a
        Structure - use .graph for connectivity.

        Cached on first access: mutating ``graph`` afterwards leaves
        this view (and everything derived from it) stale - build a new
        Framework instead (see the class Notes).
        """
        lattice = self.lattice
        frac = self.cart_coords @ np.linalg.inv(self.cell) % 1.0
        # x % 1.0 returns exactly 1.0 for tiny negative x
        frac[frac >= 1.0] -= 1.0
        tags = self._column("tag")
        site_properties: dict = {"tags": tags, "ufftype": self.mmtypes}
        charges = self.charges
        if charges is not None:
            site_properties["charge"] = charges.tolist()
        return Structure(
            lattice,
            self.symbols,
            frac,
            coords_are_cartesian=False,
            site_properties=site_properties,
        )

    def write_cif(
        self,
        path: str | Path,
        symprec: float | None = None,
        write_bonds: bool = False,
        symmetrized_charges: bool = False,
        charge_tolerance: float = 0.01,
    ) -> Path:
        """Write the framework to a CIF file.

        Parameters
        ----------
        path : str or Path
            Output file path.
        symprec : float or None, optional
            If given, pymatgen attempts to detect symmetry with this
            tolerance and writes a symmetrized CIF; None (default)
            writes P1.
        write_bonds : bool, optional
            Append a ``_geom_bond_*`` loop carrying the framework's own
            bonds, with periodic images in the standard ``1_555``
            encoding. Off by default because it changes what consumers
            of these files see; on, it spares them re-perceiving a
            bonding we already know exactly. P1 only - the loop indexes
            sites, and a symmetrized CIF does not write them all.
        symmetrized_charges : bool, optional
            With ``symprec`` set and charges assigned, write
            ``_atom_site_charge`` per asymmetric-unit site, averaged
            over each symmetry orbit, instead of dropping the charges
            (``autografs.exports.write_symmetrized_cif_charges``). Off
            by default; ignored for P1, which always carries charges.
        charge_tolerance : float, optional
            Largest charge spread (e) inside one orbit before
            ``symmetrized_charges`` warns, by default 0.01.

        Returns
        -------
        Path
            The written path.
        """
        from pymatgen.io.cif import CifWriter

        path = Path(path)
        CifWriter(self.structure, symprec=symprec).write_file(path)
        if write_bonds:
            if symprec is None:
                _append_cif_bonds(path, self)
            else:
                logger.warning(
                    "Bonds are not written to symmetrized CIFs; use "
                    "symprec=None to export the _geom_bond_ loop."
                )
        charges = self.charges
        if charges is not None:
            if symprec is None:
                _append_cif_charges(path, charges)
            elif symmetrized_charges:
                from autografs.exports import write_symmetrized_cif_charges

                write_symmetrized_cif_charges(
                    self, path, symprec, tolerance=charge_tolerance
                )
            else:
                logger.warning(
                    "Charges are not written to symmetrized CIFs; use "
                    "symprec=None to export _atom_site_charge."
                )
        logger.info(f"Wrote {self!r} to {path}")
        return path

    def save(self, path: str | Path) -> Path:
        """Save the framework to a versioned JSON file.

        Unlike CIF export, this persists everything a Framework is:
        the bond graph with bond orders, UFF4MOF types, anchor tags,
        and the per-atom slot/SBU provenance - so a framework saved in
        one session can be reloaded with ``Framework.load`` and edited
        (supercell, defects, functionalize, ...) in another.

        Parameters
        ----------
        path : str or Path
            Output path; gzip-compressed and compact when it ends in
            ``.gz``, pretty-printed JSON otherwise.

        Returns
        -------
        Path
            The written path.
        """
        from autografs.framework_io import save_framework

        return save_framework(self, path)

    @classmethod
    def load(cls, path: str | Path) -> Framework:
        """Load a framework saved with ``save``.

        Parameters
        ----------
        path : str or Path
            Input path (.json or .json.gz).

        Returns
        -------
        Framework
            The loaded framework, editable exactly like the saved one.
        """
        from autografs.framework_io import load_framework

        return load_framework(path)

    def to_ase(self) -> ase.Atoms:
        """The framework as an ASE Atoms object (wrapped, periodic).

        Assigned partial charges (``assign_charges``) become the ASE
        initial charges.
        """
        from ase import Atoms

        atoms = Atoms(
            symbols=self.symbols,
            scaled_positions=self.structure.frac_coords,
            cell=self.cell,
            pbc=True,
        )
        charges = self.charges
        if charges is not None:
            atoms.set_initial_charges(charges)
        return atoms

    def to_gulp(self, write_to_file: bool = False) -> str:
        """GULP input for UFF4MOF optimization of this framework.

        Parameters
        ----------
        write_to_file : bool, optional
            If True, writes ``{name}.gin`` in the current directory.

        Returns
        -------
        str
            The GULP input file content.
        """
        return autografs.utils.networkx_to_gulp(
            self.graph, name=self.name, write_to_file=write_to_file
        )

    def write_lammps(
        self, path: str | Path, force_field: str = "UFF4MOF"
    ) -> LammpsData:
        """Write a LAMMPS data file with UFF/UFF4MOF coefficients.

        Delegates to ``autografs.exports.write_lammps``; the returned
        ``LammpsData`` carries the styles an input script must declare.
        """
        from autografs.exports import write_lammps

        return write_lammps(self, path, force_field=force_field)

    def write_extxyz(self, path: str | Path) -> Path:
        """Write extended XYZ: lattice, ``mmtype`` column, charges.

        Delegates to ``autografs.exports.write_extxyz``.
        """
        from autografs.exports import write_extxyz

        return write_extxyz(self, path)

    def write_mol2(self, path: str | Path, periodic_bonds: str = "include") -> Path:
        """Write Tripos mol2 with the bond graph, cell and periodic bonds.

        Delegates to ``autografs.exports.write_mol2``.
        """
        from autografs.exports import write_mol2

        return write_mol2(self, path, periodic_bonds=periodic_bonds)

    def xrd(
        self,
        wavelength: str | float = "CuKa",
        two_theta_range: tuple[float, float] | None = (0.0, 90.0),
        **kwargs,
    ) -> DiffractionPattern:
        """Simulated powder XRD pattern (pymatgen ``XRDCalculator``).

        Delegates to ``autografs.exports.xrd``; extra keywords
        (``scaled``, ``symprec``, ``debye_waller_factors``) pass through.
        """
        from autografs.exports import xrd

        return xrd(
            self, wavelength=wavelength, two_theta_range=two_theta_range, **kwargs
        )

    def view(self) -> None:
        """Open the framework in ASE's interactive viewer."""
        from ase.visualize import view

        view(self.to_ase())

    def relax(
        self,
        force_field: str = "UFF4MOF",
        cutoff: float = 12.5,
        verbose: bool = False,
        *,
        calculator: object | None = None,
        relax_cell: bool | None = None,
        fmax: float | None = None,
        steps: int | None = None,
    ) -> Framework:
        """Relax geometry and cell (LAMMPS/UFF4MOF or any ASE backend).

        With no ``calculator`` (the default) this is the in-process
        LAMMPS path: ``pip install "autografs[relax]"`` (on Windows the
        LAMMPS wheel also needs the Microsoft MPI runtime), running the
        lammps-interface minimization protocol (alternating cell
        box-relax and FIRE).

        Passing ``calculator`` switches to the ASE bridge — the higher
        rungs of the multi-fidelity funnel. It accepts any ASE
        calculator instance, or a name: "gfn-ff" (periodic GFN-FF via
        xtb-python), "gfn1" (GFN1-xTB via tblite), "dftb" (DFTB+).
        "gfn2" is rejected — GFN2-xTB has no periodic implementation.
        Either way the bond graph is preserved: only coordinates, cell
        and energy change.

        Parameters
        ----------
        force_field : str, optional
            LAMMPS path only: force field known to lammps-interface,
            by default "UFF4MOF"; "UFF" and "Dreiding" also work.
        cutoff : float, optional
            LAMMPS path only: non-bonded cutoff in Angstrom, by
            default 12.5. Cells too small for it are relaxed as an
            internal supercell and folded back.
        verbose : bool, optional
            Pass the backend output through instead of suppressing it.
        calculator : ase Calculator or str, optional
            Selects the ASE bridge; None (default) keeps LAMMPS.
        relax_cell : bool, optional
            ASE path only: relax the cell too (needs stress), by
            default True.
        fmax : float, optional
            ASE path only: force convergence threshold (eV/A), by
            default 0.05.
        steps : int, optional
            ASE path only: maximum optimizer steps, by default 500.
            The LAMMPS backend runs lammps-interface's own minimization
            protocol and exposes no step or force control, so passing
            any of these three without a ``calculator`` warns rather
            than silently doing nothing - a budget that is quietly
            ignored reads as a converged result.

        Returns
        -------
        Framework
            A new Framework with identical connectivity, relaxed
            coordinates and cell, and the energy per unit cell
            (kcal/mol, converted from eV on the ASE path) in
            ``.energy``. This framework is unchanged.

        Raises
        ------
        RelaxationError
            If the backends are missing or the structure cannot be
            relaxed and mapped back.
        """
        if calculator is not None:
            from autografs.ase_relax import relax_framework_ase

            return relax_framework_ase(
                self,
                calculator,  # type: ignore[arg-type]
                relax_cell=True if relax_cell is None else relax_cell,
                fmax=0.05 if fmax is None else fmax,
                steps=500 if steps is None else steps,
                verbose=verbose,
            )
        ignored = [
            name
            for name, value in (
                ("relax_cell", relax_cell),
                ("fmax", fmax),
                ("steps", steps),
            )
            if value is not None
        ]
        if ignored:
            logger.warning(
                f"{', '.join(ignored)} only apply to the ASE bridge; the "
                "LAMMPS backend runs lammps-interface's own minimization "
                "protocol, which exposes no step or force control. Pass a "
                "calculator= to control convergence."
            )
        from autografs.relax import relax_framework

        return relax_framework(
            self, force_field=force_field, cutoff=cutoff, verbose=verbose
        )

    def elastic_properties(
        self,
        force_field: str = "UFF4MOF",
        cutoff: float = 12.5,
        strain: float = 2e-3,
        symprec: float = 0.01,
        verbose: bool = False,
    ) -> ElasticProperties:
        """Elastic stiffness tensor and moduli at the force-field level.

        Requires the same optional backends as ``relax``. Relaxes cell
        and geometry, then computes the 6x6 stiffness tensor by
        central finite differences of the LAMMPS stress under the six
        Voigt strains, projects it onto the framework's crystal
        system, and derives Voigt/Reuss/Hill bulk, shear and Young's
        moduli plus directional Young's modulus extrema.

        Parameters
        ----------
        force_field : str, optional
            Force field known to lammps-interface, by default
            "UFF4MOF".
        cutoff : float, optional
            Non-bonded cutoff in Angstrom, by default 12.5.
        strain : float, optional
            Finite-difference strain amplitude, by default 2e-3.
        symprec : float, optional
            Symmetry tolerance for the crystal-system projection.
        verbose : bool, optional
            Pass the backend output through instead of suppressing it.

        Returns
        -------
        ElasticProperties
            The symmetrized stiffness (GPa) and derived moduli. This
            is the screening level of the property funnel — expect
            force-field accuracy, not DFT accuracy.

        Raises
        ------
        RelaxationError
            If the backends are missing or the computation fails.
        """
        from autografs.elastic import elastic_properties

        return elastic_properties(
            self,
            force_field=force_field,
            cutoff=cutoff,
            strain=strain,
            symprec=symprec,
            verbose=verbose,
        )

    # ------------------------------------------------------------------
    # post-build editing (implementations in autografs.editing)
    # ------------------------------------------------------------------

    def rotate(self, slot: int, theta: float) -> Framework:
        """Rotate one placed 2-connected SBU around its bond axis.

        The alignment of a 2-connected SBU (a linker) is
        underdetermined: any rotation around the axis through its two
        connection points fits the slot equally well. This picks a
        different one after the fact, e.g. to relieve a steric clash
        or break an artificial symmetry.

        Parameters
        ----------
        slot : int
            The placed SBU to rotate; see ``slots`` for the available
            indices and their SBU names.
        theta : float
            Rotation angle in radians, around the axis through the
            SBU's two connection (anchor) atoms. The anchors do not
            move, so all framework bonds are preserved exactly.

        Returns
        -------
        Framework
            A new Framework; this one is unchanged.

        Raises
        ------
        ValueError
            If the slot is unknown or the SBU is not 2-connected.
        """
        from autografs.editing import rotate_sbu

        return rotate_sbu(self, slot=slot, theta=theta)

    def flip(self, slot: int) -> Framework:
        """Mirror one placed SBU while keeping its connection points.

        Applies a reflection that fixes the SBU's anchor atoms: for a
        2-connected SBU, through a plane containing the anchor axis;
        for a higher-connected SBU whose anchors are coplanar, through
        the anchor plane. The result is the mirror image of the placed
        unit (chirality inverted), still bonded exactly as before.

        Parameters
        ----------
        slot : int
            The placed SBU to flip; see ``slots``.

        Returns
        -------
        Framework
            A new Framework; this one is unchanged.

        Raises
        ------
        ValueError
            If the slot is unknown, or no anchor-preserving mirror
            exists (non-coplanar anchors, or a strictly linear unit).
        """
        from autografs.editing import flip_sbu

        return flip_sbu(self, slot=slot)

    def interpenetrate(
        self,
        n: int = 2,
        offset: tuple[float, float, float] | str = "auto",
    ) -> Framework:
        """Generate an n-fold interpenetrated (catenated) framework.

        Places n displaced copies of this framework in the same cell -
        the classic catenation of open nets (IRMOF-9/-11, dia-c,
        pcu-c). Copy k is displaced by ``k * offset`` (fractional);
        copies are van-der-Waals interlocked, never bonded, and their
        tags and slot ids stay unique so every placed SBU remains
        addressable.

        Parameters
        ----------
        n : int, optional
            Number of interpenetrated nets, by default 2.
        offset : tuple[float, float, float] or "auto", optional
            Fractional displacement between successive nets. "auto"
            (default) tries the high-symmetry candidates (body center
            first, then face and edge centers) and keeps the one whose
            closest inter-net contact is largest.

        Returns
        -------
        Framework
            A new Framework; this one is unchanged. Check the result
            with ``min_contact()`` - a dense parent framework cannot
            host another net without clashes.

        Examples
        --------
        >>> catenated = mof.interpenetrate()                  # auto offset
        >>> catenated = mof.interpenetrate(2, (0.5, 0.5, 0.5))
        >>> catenated.min_contact()
        """
        from autografs.editing import interpenetrate

        return interpenetrate(self, n=n, offset=offset)

    def supercell(self, scale: int | tuple[int, int, int]) -> Framework:
        """Replicate the framework into a supercell.

        Bonds crossing the original cell boundary are remapped onto
        the correct periodic image, so the supercell's bond graph is
        exact - a prerequisite for statistical defects, which need
        whole SBUs removable without breaking the network bookkeeping.

        Parameters
        ----------
        scale : int or tuple[int, int, int]
            Multiplier along each cell vector; an int applies to all
            three.

        Returns
        -------
        Framework
            A new Framework; this one is unchanged. Slot indices are
            offset per copy (see ``slots``), tags stay pair-unique.
        """
        from autografs.editing import make_supercell

        return make_supercell(self, scale=scale)

    def defects(
        self,
        fraction: float | None = None,
        slots: Iterable[int] | None = None,
        sbu: str | None = None,
        cap: str | None = "H",
        seed: int | None = None,
    ) -> Framework:
        """Remove whole placed SBUs (missing-linker/node defects).

        Removes either an explicit list of slots or a seeded random
        fraction of them, and caps the dangling connection points left
        on the surviving neighbors. Combine with ``supercell`` for
        statistically defective crystals::

            defective = mof.supercell(2).defects(
                fraction=0.25, sbu="Benzene_linear", seed=42
            )

        Parameters
        ----------
        fraction : float or None, optional
            Fraction of the candidate slots to remove; the count is
            rounded to the nearest integer and the slots are drawn
            without replacement from a seeded generator.
        slots : Iterable[int] or None, optional
            Explicit slot indices to remove instead of sampling.
            Exactly one of ``fraction`` and ``slots`` must be given.
        sbu : str or None, optional
            Restrict the candidates to placed SBUs with this name
            (e.g. remove only linkers, only nodes...).
        cap : str or None, optional
            Element used to cap each dangling anchor, placed along
            the removed bond direction at the Cordero covalent
            distance; by default "H". None leaves open coordination
            sites (no capping).
        seed : int or None, optional
            Seed for the sampling generator.

        Returns
        -------
        Framework
            A new Framework; this one is unchanged.

        Raises
        ------
        ValueError
            On unknown slots, an sbu filter matching nothing, or an
            invalid fraction.
        """
        from autografs.editing import make_defects

        return make_defects(
            self, fraction=fraction, slots=slots, sbu=sbu, cap=cap, seed=seed
        )

    def functionalizable_sites(
        self, symbol: str = "H", sbu: str | None = None
    ) -> list[int]:
        """Atom indices where ``functionalize`` can graft a group.

        A site is functionalizable when it is a terminal atom of the
        requested element: single-bonded to exactly one neighbor and
        not itself a framework connection point.

        Parameters
        ----------
        symbol : str, optional
            Element to look for, by default "H".
        sbu : str or None, optional
            Only list sites on placed SBUs with this name.

        Returns
        -------
        list[int]
            Sorted atom indices, usable directly as ``index`` in
            ``functionalize``.
        """
        from autografs.editing import functionalizable_sites

        return functionalizable_sites(self, symbol=symbol, sbu=sbu)

    def functionalize(
        self,
        index: int | Iterable[int],
        functional_group: str | Molecule,
    ) -> Framework:
        """Replace terminal atoms with a functional group.

        The post-build counterpart of ``Fragment.functionalize``:
        grafts the group onto the framework itself, so one built
        structure can be decorated site by site (including sites made
        inequivalent by a supercell). The group is aligned along the
        existing bond direction and placed at the tabulated
        parent-to-group bond length.

        Parameters
        ----------
        index : int or Iterable[int]
            Atom indices to replace, from ``functionalizable_sites``.
            Each must be a terminal atom (exactly one bond) that is
            not a framework connection point.
        functional_group : str or Molecule
            A key of ``pymatgen.core.structure.FunctionalGroups``
            (e.g. "amine", "methyl", "nitro"), or a custom pymatgen
            Molecule containing exactly one dummy atom ("X") marking
            the attachment point.

        Returns
        -------
        Framework
            A new Framework; this one is unchanged.

        Raises
        ------
        ValueError
            If a site is not terminal, is a connection point, or the
            functional group has no unique attachment dummy.
        """
        from autografs.editing import functionalize

        return functionalize(self, index=index, functional_group=functional_group)

    def substitute(
        self,
        old: str,
        new: Fragment,
        fraction: float | None = None,
        slots: Iterable[int] | None = None,
        seed: int | None = None,
        max_rmsd: float = 0.35,
        bond_tolerance: float | None = None,
    ) -> Framework:
        """Replace placed SBUs of one name by another Fragment.

        The multivariate (mixed-linker) edit: swaps a seeded random
        fraction, or an explicit list, of the placed ``old`` units for
        ``new``, rigidly fitted onto the bonds the old unit made, so
        every bond to the neighbours is kept. Combine with
        ``supercell`` for statistical mixtures::

            mtv = mof.supercell(2).substitute(
                "Benzene_linear", amino_linker, fraction=0.5, seed=42
            )

        Neighbours and the cell do not move: a replacement whose arm
        span differs from the old unit's leaves strained bonds (logged;
        gate them with ``bond_tolerance``) for ``relax`` to settle.
        Implementation and placement details: ``autografs.substitution``.

        Parameters
        ----------
        old : str
            Name of the placed SBU to replace (see ``slots``).
        new : Fragment
            The replacement, e.g. ``mofgen.sbu[name]`` or an edited
            copy; must have one connection point per bond the old unit
            makes, and a name (it becomes the atoms' ``sbu``).
        fraction : float or None, optional
            Fraction of the ``old`` units to replace, rounded and drawn
            without replacement from a seeded generator.
        slots : Iterable[int] or None, optional
            Explicit slot indices instead. Exactly one of ``fraction``
            and ``slots`` must be given.
        seed : int or None, optional
            Seed for the sampling generator.
        max_rmsd : float, optional
            Directional RMSD gate between the old connections and the
            replacement's arms (the sieve's default, 0.35).
        bond_tolerance : float or None, optional
            Raise AlignmentError if any re-made bond deviates more than
            this (Angstrom) from its covalent length. None (default)
            only logs the worst deviation.

        Returns
        -------
        Framework
            A new Framework (partial charges dropped); this one is
            unchanged. Substituted atoms are appended after the rest.

        Raises
        ------
        ValueError
            On rod frameworks, unknown names/slots, a connection count
            mismatch, or a slot bonded to its own periodic image.
        AlignmentError
            When the replacement's arms do not fit (``max_rmsd``) or a
            bond misses ``bond_tolerance``.
        """
        from autografs.substitution import substitute_sbu

        return substitute_sbu(
            self,
            old,
            new,
            fraction=fraction,
            slots=slots,
            seed=seed,
            max_rmsd=max_rmsd,
            bond_tolerance=bond_tolerance,
        )

    def exchange_metal(
        self,
        old: str,
        new: str,
        fraction: float | None = None,
        seed: int | None = None,
    ) -> Framework:
        """Swap the element of metal sites (mixed-metal frameworks).

        Every ``old`` atom, or a seeded random fraction of them, becomes
        ``new``; their UFF4MOF types are re-derived from their bonded
        neighbours with the builder's typing rule (coordination, then
        bond angle). Geometry is unchanged - relax afterwards to adapt
        the metal-ligand distances. Atom ``sbu`` provenance keeps the
        library name the unit was built from. Sites are selected by
        element symbol across the whole framework, atoms added by
        ``functionalize`` or defect capping included.

        Parameters
        ----------
        old, new : str
            Metal element symbols.
        fraction : float or None, optional
            Fraction of the ``old`` sites to exchange; None exchanges
            all of them.
        seed : int or None, optional
            Seed for the sampling generator.

        Returns
        -------
        Framework
            A new Framework (partial charges dropped); this one is
            unchanged.

        Raises
        ------
        ValueError
            On rod frameworks, non-metal or unknown elements, an
            element with no UFF4MOF type, or no ``old`` atom present.
        """
        from autografs.substitution import exchange_metal

        return exchange_metal(self, old, new, fraction=fraction, seed=seed)

    # ------------------------------------------------------------------
    # layer stacking
    # ------------------------------------------------------------------

    def stack(
        self,
        mode: str = "AA",
        interlayer: float = DEFAULT_INTERLAYER,
        offset: tuple[float, float] | None = None,
        sequence: Iterable[tuple[float, float]] | None = None,
        n_layers: int | None = None,
        seed: int | None = None,
        *,
        angle: float | None = None,
        angle_tolerance: float = 1.0,
        max_strain: float = 0.0,
        max_index: int = 8,
        max_atoms: int = 20000,
    ) -> Framework:
        """Stack this 2D layer into a COF crystal.

        A framework built on a layer net has c set to the slab padding,
        not a physical spacing: the interlayer geometry is dispersion-
        driven, a user variable, not a topology property. This replaces
        the padding with a real stacking:

        - ``AA``: eclipsed; the cell keeps one layer and c becomes
          ``interlayer``.
        - ``AB``, ``serrated``, ``staggered``: a two-layer cell with c
          = ``2 * interlayer`` and a second, in-plane-offset copy of
          the layer. Default fractional offsets: AB (1/3, 2/3),
          serrated (1/2, 0), staggered (1/2, 1/2).
        - ``random``: ``n_layers`` copies with seeded uniform in-plane
          offsets - a turbostratic (stacking-disorder) model.
        - ``twisted``: a commensurate twisted bilayer. The requested
          ``angle`` is snapped to the nearest coincidence-site-lattice
          angle of the layer's lattice (an arbitrary angle breaks
          periodicity) and a moiré supercell is built; the exact angle
          and residual strain are recorded on the result's graph
          (``twist_angle``/``twist_strain``). Supercell size grows as
          ~1/angle² — the ``max_atoms`` guardrail refuses runaway
          cells. See ``autografs.twist`` for the angle search itself.
        - an explicit ``sequence`` of per-layer offsets for anything
          else (ABC and beyond).

        Layers are van-der-Waals stacked: intra-layer bonds are
        duplicated per layer and no inter-layer bonds are created.

        Parameters
        ----------
        mode : str, optional
            One of ``AA``, ``AB``, ``serrated``, ``staggered``,
            ``random``. Ignored when ``sequence`` is given.
        interlayer : float, optional
            Spacing between successive layer planes in Angstrom, by
            default 3.35 (graphite-like; typical COFs are 3.3-3.6).
        offset : tuple[float, float] or None, optional
            Fractional in-plane offset of the second layer, overriding
            the mode default. Only for the two-layer modes.
        sequence : iterable of (float, float), optional
            One fractional in-plane offset per layer; layer k sits at
            height ``k * interlayer`` and c becomes
            ``len(sequence) * interlayer``. Mutually exclusive with
            ``offset`` and non-default ``mode``.
        n_layers : int or None, optional
            Number of layers for ``mode="random"`` (>= 2); not
            applicable to the preset modes.
        seed : int or None, optional
            Seed for the random offsets; a fixed seed reproduces the
            same disorder model.
        angle : float or None, optional
            ``twisted`` only: requested twist angle in degrees.
        angle_tolerance : float, optional
            ``twisted`` only: largest acceptable snap distance in
            degrees, by default 1.0.
        max_strain : float, optional
            ``twisted`` only: admit approximately commensurate angles
            whose mismatch (absorbed as top-layer strain) stays below
            this, by default 0 — exactly commensurate only. Oblique
            lattices usually need a small non-zero value.
        max_index : int, optional
            ``twisted`` only: integer search bound for coincidence
            vectors, by default 8. Larger finds smaller angles.
        max_atoms : int, optional
            ``twisted`` only: refuse moiré supercells larger than
            this, by default 20000.

        Returns
        -------
        Framework
            A new Framework; this one is unchanged.

        Raises
        ------
        StackingError
            If the framework is not a flat layer with c perpendicular
            to it (e.g. a 3D net, or bonds crossing the slab); for
            ``twisted``, also when no commensurate angle lies within
            the tolerance or the supercell exceeds ``max_atoms``.

        Examples
        --------
        >>> layer = mofgen.build(hcb, mappings)     # c = pad value
        >>> cof = layer.stack(mode="AA", interlayer=3.35)
        >>> cof = layer.stack(mode="serrated", offset=(0.5, 0))
        >>> abc = layer.stack(sequence=[(0, 0), (1/3, 2/3), (2/3, 1/3)])
        >>> disordered = layer.stack(mode="random", n_layers=6, seed=42)
        >>> moire = layer.stack(mode="twisted", angle=22.0)  # snaps to 21.79
        """
        if interlayer <= 0:
            raise ValueError(f"Interlayer spacing must be positive, got {interlayer}.")
        if mode == "twisted":
            if angle is None:
                raise ValueError("twisted stacking needs an angle.")
            if offset is not None or sequence is not None or n_layers is not None:
                raise ValueError(
                    "twisted stacking takes angle parameters only; "
                    "offset/sequence/n_layers do not apply."
                )
            self._require_layer_slab(interlayer)
            from autografs.twist import twisted_bilayer

            return twisted_bilayer(
                self,
                angle,
                interlayer=interlayer,
                angle_tolerance=angle_tolerance,
                max_strain=max_strain,
                max_index=max_index,
                max_atoms=max_atoms,
            )
        if angle is not None:
            raise ValueError("angle only applies to mode='twisted'.")
        offsets = self._stacking_offsets(mode, offset, sequence, n_layers, seed)
        cell = self.cell
        self._require_layer_slab(interlayer)
        from autografs.editing import replicated_graph

        count = len(offsets)
        new_cell = cell.copy()
        new_cell[2] = [0.0, 0.0, count * interlayer]
        # per-layer tag and slot uniqueness is replicated_graph's
        # invariant, shared with supercells and interpenetration
        shifts = []
        for k, (fx, fy) in enumerate(offsets):
            shift = fx * cell[0] + fy * cell[1]
            shift[2] += k * interlayer
            shifts.append(shift)
        stacked = replicated_graph(self, shifts, cell=new_cell)
        label = mode if sequence is None else f"stack{count}"
        return Framework(stacked, name=f"{self.name}_{label}")

    def stack_with(
        self,
        other: Framework,
        interlayer: float = DEFAULT_INTERLAYER,
        offset: tuple[float, float] = (0.0, 0.0),
        *,
        angle: float = 0.0,
        max_strain: float = 0.0,
        max_index: int = 8,
        max_atoms: int = 20000,
    ) -> Framework:
        """Stack a DIFFERENT 2D layer on top of this one (heterobilayer).

        Finds the smallest common in-plane supercell of the two layer
        lattices (top layer optionally rotated by ``angle``), keeps this
        layer exact and absorbs the mismatch as a strain of ``other``,
        recorded with the built angle and cells per layer as the
        ``heterostack_strain``/``heterostack_angle``/``heterostack_cells``
        graph attributes. See ``autografs.heterostack``.

        Raises
        ------
        StackingError
            If either framework is not a flat layer slab, no common
            supercell exists within ``max_index``/``max_strain``, or the
            cell exceeds ``max_atoms``.

        Examples
        --------
        >>> hetero = sql_layer.stack_with(hcb_layer, max_strain=0.03)
        >>> hetero.graph.graph["heterostack_strain"]
        """
        if interlayer <= 0:
            raise ValueError(f"Interlayer spacing must be positive, got {interlayer}.")
        self._require_layer_slab(interlayer)
        other._require_layer_slab(interlayer)
        from autografs.heterostack import heterostructure_bilayer

        return heterostructure_bilayer(
            self,
            other,
            interlayer=interlayer,
            angle=angle,
            offset=offset,
            max_strain=max_strain,
            max_index=max_index,
            max_atoms=max_atoms,
        )

    def _require_layer_slab(self, interlayer: float) -> None:
        """Validate the padded-slab layer convention before stacking.

        Raises StackingError unless c is perpendicular to the a-b
        plane and all atoms (hence, with unwrapped coordinates, all
        bonds) sit in a thin z-window; warns when the layer is thicker
        than the requested spacing (stacked copies would
        interpenetrate).
        """
        cell = self.cell
        pad_c = float(cell[2, 2])
        # the padded-slab convention puts c along z, perpendicular to
        # the layer plane spanned by a and b
        if np.abs(cell[:2, 2]).max() > 1e-6 * self.lattice.a or np.abs(
            cell[2, :2]
        ).max() > 1e-6 * abs(pad_c):
            raise StackingError(
                f"Framework {self.name!r} has no c-axis perpendicular to "
                "the a-b plane; not a layer slab."
            )
        # a layer keeps all atoms in a thin z-window; coords are
        # unwrapped, so this also bounds every bond's z-span - a tag
        # pair bonded through a c-image cannot hide below it
        z = self.cart_coords[:, 2]
        thickness = float(z.max() - z.min())
        if thickness > 0.5 * pad_c:
            raise StackingError(
                f"Framework {self.name!r} spans {thickness:.2f} A along c "
                f"(cell {pad_c:.2f} A); not a 2D layer."
            )
        # a puckered layer thicker than the spacing overlaps its own
        # stacked images; legal (interdigitated stackings exist) but
        # rarely intended, so say so instead of failing silently later
        if thickness > interlayer:
            logger.warning(
                f"Layer {self.name!r} is {thickness:.2f} A thick but the "
                f"interlayer spacing is {interlayer:.2f} A; stacked layers "
                "will interpenetrate. Check the result with min_contact()."
            )

    @staticmethod
    def _stacking_offsets(
        mode: str,
        offset: tuple[float, float] | None,
        sequence: Iterable[tuple[float, float]] | None,
        n_layers: int | None,
        seed: int | None,
    ) -> list[tuple[float, float]]:
        """Resolve the stacking arguments into one offset per layer."""
        if sequence is not None:
            if mode != "AA" or offset is not None:
                raise ValueError(
                    "Give either an explicit sequence or mode/offset, not both."
                )
            if n_layers is not None:
                raise ValueError("sequence fixes the layer count; drop n_layers.")
            offsets = [(float(fx), float(fy)) for fx, fy in sequence]
            if not offsets:
                raise ValueError("sequence needs at least one layer offset.")
            return offsets
        if mode == "random":
            if n_layers is None or n_layers < 2:
                raise ValueError("random stacking needs n_layers >= 2.")
            if offset is not None:
                raise ValueError("random stacking draws its own offsets.")
            rng = np.random.default_rng(seed)
            return [(0.0, 0.0)] + [
                (float(fx), float(fy)) for fx, fy in rng.random((n_layers - 1, 2))
            ]
        if mode not in STACKING_OFFSETS:
            raise ValueError(
                f"Unknown stacking mode {mode!r}; expected one of "
                f"{sorted(STACKING_OFFSETS)} or 'random'."
            )
        if n_layers is not None:
            raise ValueError(
                "n_layers only applies to mode='random'; repeat preset "
                "stackings by passing an explicit sequence."
            )
        if mode == "AA":
            if offset is not None:
                raise ValueError("AA stacking takes no in-plane offset.")
            return [(0.0, 0.0)]
        second = offset if offset is not None else STACKING_OFFSETS[mode]
        assert second is not None  # every non-AA preset has a default
        return [(0.0, 0.0), (float(second[0]), float(second[1]))]
