"""
Framework deconstruction: an experimental structure back to SBUs + net.

The inverse of the build pipeline. A periodic structure (CIF file or
pymatgen Structure) is reduced to library-ready building blocks and
the labeled quotient graph of its underlying net:

1. bond detection with the same EconNN strategy the builder uses;
2. free guests (0-periodic components) removed;
3. atoms clustered into building units - the *metal-oxo* convention
   for MOFs (metal clusters keep their inorganic coordination sphere
   and oxo-acid binding groups: carboxylate, phosphonate, sulfonate,
   so bonds are cut at the carboxylate-to-backbone carbon-carbon bond
   and at metal-to-donor bonds), or *branch-point* analysis for
   metal-free frameworks (see below);
4. every cut bond becomes a dummy atom ("X") at the bond midpoint on
   both sides, yielding Fragments the builder can consume directly;
5. building units collapse to quotient graph vertices, cut bonds to
   voltage-labeled edges, and the net is identified against the
   topology library by coordination-sequence signature
   (autografs.net.identify_net).

>>> result = mofgen.deconstruct("IRMOF-1.cif")
>>> result.net_candidates
['pcu']
>>> result.fragments
{'node_C6O13Zn4_6X': ..., 'linker_C6H4_2X': ...}
>>> result.write_xyz("harvested_sbus.xyz")   # feed back into Autografs

Metal-free frameworks (COFs) take a branch-point path instead of
metal-oxo clustering: rigid ring systems and non-ring atoms collapse
to super-vertices, and a super-vertex's external connection count
decides its role (>=3 a node, 2 a linker body, 1 a cap). Ring
perception runs as a bounded zero-voltage cycle search on the periodic
graph, so it needs no global unwrap. This is the *single-node*
convention; a node bundled differently in the original SBU library
(e.g. a triphenylamine core split at its central atom) may come back
more finely divided, but the recovered net is the same.

Interpenetrated (catenated) structures are handled: each periodic
subframework is a separate connected component, identified on its own,
with the fold reported as ``n_periodic_components`` and the per-net
results in ``subframework_nets``.

Rod MOFs (1-periodic building units, e.g. the MOF-74 family) are
detected and reported as ``rod_units``: a rod has no finite fragment,
so in the quotient graph it is replaced by its points of extension
(the atoms carrying cut bonds) joined along the rod axis - the
O'Keeffe PoE convention - and net identification proceeds on that
graph (typically matching on the contracted tier). 2-periodic (layer)
building units raise DeconstructionError unless ``allow_layers=True``,
which reports them as ``layer_units`` and enters them in the quotient
through their points of extension (see autografs.layer_units).
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import networkx
import numpy as np
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import EconNN
from pymatgen.core.structure import Molecule, Structure

from autografs.disorder import DisorderResolution
from autografs.disorder import resolve_disorder as _resolve_disorder
from autografs.exceptions import AutografsError, DeconstructionError
from autografs.fragment import Fragment
from autografs.layer_units import LayerUnit, layer_lattice, layer_quotient_maps

# _canonical and _split_image are net's gauge conventions; the unit
# quotient graph below must share them exactly, so it uses the same
# helpers rather than re-deriving them
from autografs.net import (
    Edge,
    NetMatches,
    _canonical,
    _negate,
    _split_image,
    identify_net,
)
from autografs.utils import (
    BOND_CUTOFF,
    BOND_TOLERANCE,
    find_element_cutoffs,
    load_uff_lib,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from autografs.topology import Topology

__all__ = [
    "BlueprintRecipe",
    "BuildingUnit",
    "Deconstruction",
    "LayerUnit",
    "RodUnit",
    "deconstruct",
    "match_fragment",
    "merge_fragment",
    "write_fragments_xyz",
]

logger = logging.getLogger(__name__)

# bonds detected by EconNN are kept only up to this multiple of the
# UFF radius sum: the sum estimates the bond length itself, so real
# bonds sit within a few percent of it, while EconNN's spurious picks
# (isolated guests grabbing the nearest atom, long metal-metal
# contacts) overshoot it by half an angstrom or more
BOND_LENGTH_SLACK = 1.25

# arm-direction RMSD under which two extracted units of equal formula
# and connectivity are treated as the same building block. Stricter
# than the sieve's COMPATIBILITY_MAX_RMSD: this asserts identity, not
# buildability
DEDUPLICATION_MAX_RMSD = 0.1


@dataclass
class BuildingUnit:
    """One placed building unit of a deconstructed structure.

    Attributes
    ----------
    name : str
        Name of the Fragment type this unit is an instance of (a key
        of Deconstruction.fragments).
    kind : str
        "node" (metal cluster), "linker" (organic unit with 2+
        connections) or "cap" (organic unit with a single connection,
        e.g. a bound solvent molecule or modulator residue).
    atom_indices : list[int]
        Site indices into Deconstruction.structure.
    n_connections : int
        Number of cut bonds (dummies of the fragment).
    """

    name: str
    kind: str
    atom_indices: list[int]
    n_connections: int


@dataclass
class BlueprintRecipe:
    """The geometric recipe a self-templated blueprint is built from.

    Everything ``extract_topology.topology_from_deconstruction`` needs
    to erect the structure's OWN blueprint - one slot per building
    unit at its real position, one shared connection point per cut
    bond - without re-perceiving anything. Fractional coordinates are
    in each unit's home-cell gauge (the ``_unit_images`` convention
    shared with autografs.net), so the fractional difference between a
    cut's two midpoint expressions is exactly the cut's integer
    voltage.

    Attributes
    ----------
    centers : list[tuple[float, float, float] or None]
        Home-cell fractional centroid per finite unit, indexed like
        ``Deconstruction.units`` when the structure is rod-free. When
        rods are present the indexing follows the raw unit partition
        (rods included), and a rod unit's entry is None - an infinite
        unit has no centroid; its geometry lives in ``rod_poe``.
    cuts : list[tuple[int, int, tuple, tuple]]
        One entry per cut bond: ``(unit_a, unit_b, midpoint_in_a,
        midpoint_in_b)``, the same physical bond midpoint expressed in
        each end's home gauge (fractional). For a rod end the gauge is
        that PoE atom's own home image (the ``_unit_quotient``
        convention), so voltages still fall out of fractional
        differences.
    rod_poe : dict[int, list[tuple[int, tuple]]] or None
        Per rod unit index: the points of extension as
        ``(atom index, home-gauge fractional position)`` in axial
        order - the node-slot chain a self-derived run is built from.
        None for rod-free structures.
    """

    centers: list[tuple[float, float, float] | None]
    cuts: list[tuple[int, int, tuple, tuple]]
    rod_poe: dict[int, list[tuple[int, tuple]]] | None = None


@dataclass
class RodUnit:
    """One 1-periodic (rod) building unit of a deconstructed structure.

    A rod has no finite molecular fragment - it is bonded to its own
    periodic image along one lattice direction - so it is reported
    structurally instead of joining ``Deconstruction.fragments``. In
    the quotient graph the rod is replaced by its points of extension
    (the atoms carrying cut bonds), joined in the order they occur
    along the rod axis - the O'Keeffe PoE convention, under which
    MOF-74 identifies as etb. Because the PoE expansion carries no
    blueprint edge centers, rod nets typically match on the
    contracted tier (see autografs.net.NetMatches.tier).

    Attributes
    ----------
    atom_indices : list[int]
        Site indices into Deconstruction.structure.
    axis : np.ndarray
        Unit vector (cartesian) along the rod.
    repeat_length : float
        Crystallographic repeat along the axis, in Angstrom.
    generator : tuple[int, int, int]
        The lattice translation realizing the repeat.
    poe_indices : list[int]
        Points of extension (atoms with cut bonds), sorted by their
        position along the axis; one crystallographic repeat's worth.
    n_connections : int
        Cut bonds per crystallographic repeat (a single PoE atom can
        carry several).
    cut_vectors : list[tuple[int, tuple[float, float, float]]]
        One entry per cut bond: the carrying rod atom's site index and
        the cartesian vector from that atom to the cut-bond midpoint
        (the position deconstruction would give the dummy). This is
        the rod's connection geometry, consumed by
        ``autografs.rods.rod_fragment`` for forward building.
    internal_bonds : list[tuple[int, int, tuple[int, int, int]]]
        The rod's own bond graph: (site index, site index, image
        offset) per bond between rod atoms, offsets in the stored
        bond-graph convention. Includes the continuation bonds to the
        rod's periodic images; forward building rebuilds the rod's
        connectivity from these.
    """

    atom_indices: list[int]
    axis: np.ndarray
    repeat_length: float
    generator: tuple[int, int, int]
    poe_indices: list[int]
    n_connections: int
    cut_vectors: list[tuple[int, tuple[float, float, float]]] = field(
        default_factory=list
    )
    internal_bonds: list[tuple[int, int, tuple[int, int, int]]] = field(
        default_factory=list
    )


@dataclass
class Deconstruction:
    """Result of deconstructing a periodic structure.

    Attributes
    ----------
    structure : Structure
        The analyzed structure, free guests removed.
    fragments : dict[str, Fragment]
        Deduplicated building blocks, dummy-capped and library-ready.
    units : list[BuildingUnit]
        Every placed unit, referencing its fragment type by name.
    quotient_edges : Counter[Edge]
        Labeled quotient graph of the framework: one vertex per unit
        (indexed as in ``units``), one voltage-labeled edge per cut
        bond. Rod units are replaced by their points of extension
        (vertex ids continue past the unit count; see RodUnit).
    net_candidates : list[str]
        Library nets realized by the framework: the consensus (shared
        candidates) across all interpenetrated subframeworks. Empty
        when identification was skipped, found nothing, or the
        subframeworks disagree (their individual results are then in
        ``subframework_nets``).
    n_periodic_components : int
        Number of catenated (interpenetrated) subframeworks - the fold
        of the interpenetration (1 for a non-catenated framework).
    subframework_nets : list[NetMatches]
        Net candidates for each periodic subframework independently,
        one list per component. For genuine n-fold interpenetration
        every entry is the same net; differing entries flag distinct
        interpenetrating nets. Each entry is an
        autografs.net.NetMatches whose ``tier`` attribute records
        whether the match was exact or contraction-blind
        ("contracted": correct underlying net, but blind to how its
        edges are subdivided).
    guest_formulas : list[str]
        Compositions of the removed 0-periodic components.
    rod_units : list[RodUnit]
        1-periodic building units (rod MOFs). Rods have no finite
        fragment, so they appear here instead of ``fragments`` /
        ``units``; in ``quotient_edges`` each rod is replaced by its
        points of extension (see RodUnit).
    topological_candidates : list[str]
        The identification consensus BEFORE the rod-compatibility
        filter (#215). Identical to ``net_candidates`` for finite
        frameworks; for rod frameworks it may name nets whose channels
        the harvested rod cannot occupy - a statement about the
        quotient graph alone, kept so "matched but rod-incompatible"
        is distinguishable from "matched nothing".
    poe_merged : bool
        True when the candidates came from the grouped
        points-of-extension convention: cut endpoints of one rod at
        the same axial height merged into a single PoE vertex
        (O'Keeffe's convention for e.g. paddlewheel chains). Tried
        only as a fallback when the per-atom convention identifies
        nothing that survives the rod filter, so existing assignments
        never silently move.
    fused_bridges : int
        Number of parallel-bridge bundles fused into composite units
        (0 unless ``fuse_parallel_bridges`` was requested and parallel
        ditopic bridges were found; see ``_fuse_parallel_bridges``).
    blueprint : BlueprintRecipe or None
        The geometric recipe for the structure's own blueprint
        (self-templated round trips, coverage plan stage 3). Always
        recorded; rod units contribute their points of extension
        (``rod_poe``) instead of a centroid. The point-slot
        constructor (``topology_from_deconstruction``) consumes the
        rod-free case; the rod case awaits the slot-run constructor.
        Layer units (``allow_layers=True``) get a None centroid like
        rods and no recipe entry of their own.
    layer_units : list[LayerUnit]
        2-periodic building units, reported only under
        ``deconstruct(..., allow_layers=True)`` (otherwise a layer
        raises). Like rods they have no finite fragment; in
        ``quotient_edges`` each layer is replaced by its points of
        extension joined through its own bond graph (see
        autografs.layer_units).
    disorder : DisorderResolution or None
        What the opt-in disorder resolver dropped and substituted
        (``deconstruct(..., resolve_disorder=True)`` on a partially
        occupied input); None when the input was ordered.
    """

    structure: Structure
    fragments: dict[str, Fragment]
    units: list[BuildingUnit]
    quotient_edges: Counter[Edge]
    net_candidates: list[str] = field(default_factory=list)
    n_periodic_components: int = 1
    subframework_nets: list[NetMatches] = field(default_factory=list)
    guest_formulas: list[str] = field(default_factory=list)
    rod_units: list[RodUnit] = field(default_factory=list)
    topological_candidates: list[str] = field(default_factory=list)
    poe_merged: bool = False
    fused_bridges: int = 0
    blueprint: BlueprintRecipe | None = None
    layer_units: list[LayerUnit] = field(default_factory=list)
    disorder: DisorderResolution | None = None

    @property
    def is_catenated(self) -> bool:
        """True when the structure has more than one interpenetrated net."""
        return self.n_periodic_components > 1

    def write_xyz(self, path: str | Path) -> Path:
        """Write the fragments as a multi-structure XYZ SBU library.

        The output follows the shipped library convention (an atom
        count line, a comment line carrying ``name=``, dummies as
        ``X``) and loads back with Autografs(xyzfile=...) or
        autografs.utils.xyz_to_sbu.
        """
        return write_fragments_xyz(self.fragments, path)

    def __repr__(self) -> str:
        kinds = Counter(unit.kind for unit in self.units)
        if self.rod_units:
            kinds["rod"] = len(self.rod_units)
        if self.layer_units:
            kinds["layer"] = len(self.layer_units)
        summary = ", ".join(
            f"{count} {kind}(s)" for kind, count in sorted(kinds.items())
        )
        net = ", ".join(self.net_candidates) if self.net_candidates else "unidentified"
        fold = f"; {self.n_periodic_components}-fold" if self.is_catenated else ""
        return f"Deconstruction({summary}; net: {net}{fold})"


def write_fragments_xyz(fragments: dict[str, Fragment], path: str | Path) -> Path:
    """Write a fragment library as a multi-structure XYZ file.

    The output follows the shipped library convention (an atom count
    line, a comment line carrying ``name=``, dummies as ``X``) and
    loads back with Autografs(xyzfile=...) or autografs.utils.xyz_to_sbu.
    """
    lines: list[str] = []
    for name, fragment in fragments.items():
        atoms = fragment.atoms
        lines.append(str(len(atoms)))
        lines.append(f'name={name} pbc="F F F"')
        for site in atoms:
            x, y, z = site.coords
            lines.append(f"{site.specie.symbol:<2} {x:>15.8f} {y:>15.8f} {z:>15.8f}")
    out_path = Path(path)
    out_path.write_text("\n".join(lines) + "\n")
    logger.info(f"\t[x] wrote {len(fragments)} fragments to {out_path}")
    return out_path


def merge_fragment(
    library: dict[str, Fragment], instance: Fragment, base_name: str
) -> str:
    """Add ``instance`` to ``library`` under a deduplicated name.

    An instance geometrically identical (arm-direction RMSD within
    DEDUPLICATION_MAX_RMSD) to an existing entry of the same base name
    reuses that entry's name; a genuinely different shape sharing the
    base name gets a numeric suffix. The library is mutated in place;
    the resolved name is returned. Used both within one deconstruction
    and to merge fragments harvested across many structures.

    Identity here is composition + connection count + arm directions,
    which is what buildability depends on - it is NOT full chemical
    identity: positional isomers with the same formula and
    near-identical arm geometry merge into one entry. Provenance of a
    merged fragment therefore reads "same building block for the
    builder", not "same molecule".
    """
    matched, name = _resolve_name(library, instance, base_name)
    if matched is not None:
        return matched
    typed = instance.copy()
    typed.name = name
    library[name] = typed
    return name


def _resolve_name(
    library: Mapping[str, Fragment], instance: Fragment, base_name: str
) -> tuple[str | None, str]:
    """Walk ``base_name`` and its numeric suffixes for a geometric match.

    The one walk both merge_fragment and match_fragment take: returns
    the matching entry's name (None when no occupied name matches) and
    the first free name, so the identity test - arm-direction RMSD
    within DEDUPLICATION_MAX_RMSD - lives in exactly one place.
    """
    name = base_name
    suffix = 1
    while name in library:
        if library[name].has_compatible_symmetry(
            instance, max_rmsd=DEDUPLICATION_MAX_RMSD
        ):
            return name, name
        suffix += 1
        name = f"{base_name}_{suffix}"
    return None, name


def match_fragment(
    library: Mapping[str, Fragment], instance: Fragment, base_name: str
) -> str | None:
    """Name of the library entry ``instance`` would merge into, or None.

    The read-only counterpart of merge_fragment: the same walk over the
    base name and its numeric suffixes, the same identity test, no
    mutation. Lets a fragment extracted from one structure be
    re-expressed in another harvest's vocabulary - the operation
    assembly fingerprints (autografs.fingerprint) are built on.
    """
    return _resolve_name(library, instance, base_name)[0]


def _hill_formula(symbols: Iterable[str]) -> str:
    """Hill-order formula string without separators (C6H4O2Zn)."""
    counts = Counter(symbols)
    ordered = [s for s in ("C", "H") if s in counts]
    ordered += sorted(set(counts) - {"C", "H"})
    return "".join(f"{s}{counts[s]}" if counts[s] > 1 else s for s in ordered)


def _structure_bond_graph(structure: Structure) -> networkx.MultiGraph:
    """Periodic bond graph of a structure, EconNN + UFF fictive radii.

    Nodes are site indices; edges carry ``to_jimage``, the periodic
    image offset from u to v, matching pymatgen's StructureGraph
    convention. The strategy mirrors the builder's molecular bond
    detection so a round-tripped framework reconnects identically.
    """
    strategy = EconNN(tol=BOND_TOLERANCE, use_fictive_radius=True, cutoff=BOND_CUTOFF)
    graph = StructureGraph.from_local_env_strategy(structure, strategy)
    # EconNN is adaptive: an isolated guest atom bonds to whatever is
    # nearest, however far away. Capping detected bonds at the UFF
    # radius sums (the builder's own cutoffs) drops those, along with
    # spurious long metal-metal contacts
    cutoffs = find_element_cutoffs(*load_uff_lib(structure))
    frac = structure.frac_coords
    matrix = structure.lattice.matrix
    symbols = [site.specie.symbol for site in structure]
    bonds = networkx.MultiGraph()
    bonds.add_nodes_from(range(len(structure)))
    detected = [
        (u, v, tuple(int(x) for x in data["to_jimage"]))
        for u, v, data in graph.graph.edges(data=True)
    ]
    if not detected:
        return bonds
    # all bond lengths in one pass instead of two pymatgen coordinate
    # calls per edge (this runs once per guest-removal iteration)
    us = np.fromiter((u for u, _, _ in detected), dtype=int, count=len(detected))
    vs = np.fromiter((v for _, v, _ in detected), dtype=int, count=len(detected))
    jimages = np.array([j for _, _, j in detected], dtype=float)
    distances = np.linalg.norm(
        (frac[vs] + jimages) @ matrix - frac[us] @ matrix, axis=1
    )
    limits = np.array(
        [BOND_LENGTH_SLACK * cutoffs[(symbols[u], symbols[v])] for u, v, _ in detected]
    )
    for (u, v, jimage), keep in zip(detected, distances <= limits, strict=True):
        if not keep:
            continue
        # canonical orientation low-index -> high-index: an undirected
        # networkx edge yields its data from either end, so the image
        # offset must have one agreed-upon direction (see _jimage_from)
        if u > v:
            u, v = v, u
            jimage = (-jimage[0], -jimage[1], -jimage[2])
        bonds.add_edge(u, v, to_jimage=jimage)
    return bonds


def _jimage_from(u: int, v: int, jimage: tuple[int, int, int]) -> np.ndarray:
    """Image offset of v relative to u for a canonically stored edge."""
    offset = np.asarray(jimage, dtype=int)
    return offset if u <= v else -offset


def _component_periodicity(
    bonds: networkx.MultiGraph, component: set[int]
) -> tuple[int, dict[int, np.ndarray], list[np.ndarray]]:
    """Periodic rank of a connected component, plus unwrap images.

    A spanning breadth-first search assigns every atom the periodic
    image that keeps it bonded to its tree parent; the rank of the
    image mismatches over the remaining edges is the component's
    dimensionality (0 = molecular guest, 3 = full framework). The
    image assignment doubles as the unwrap used to build molecular
    fragments from wrapped coordinates - for periodic components it is
    the BFS-tree gauge, still consistent for voltage bookkeeping. The
    raw mismatch vectors are returned too: they generate the
    component's translation lattice (a rod's axis falls out of them).
    """
    start = min(component)
    images: dict[int, np.ndarray] = {start: np.zeros(3, dtype=int)}
    frontier = [start]
    mismatches: list[np.ndarray] = []
    seen_edges: set[tuple[int, int, int]] = set()
    while frontier:
        new_frontier = []
        for u in frontier:
            for _, v, key, data in bonds.edges(u, keys=True, data=True):
                edge_id = (min(u, v), max(u, v), key)
                if edge_id in seen_edges:
                    continue
                seen_edges.add(edge_id)
                image_v = images[u] + _jimage_from(u, v, data["to_jimage"])
                if v in images:
                    mismatch = image_v - images[v]
                    if mismatch.any():
                        mismatches.append(mismatch)
                else:
                    images[v] = image_v
                    new_frontier.append(v)
        frontier = new_frontier
    rank = 0
    if mismatches:
        rank = int(np.linalg.matrix_rank(np.array(mismatches)))
    return rank, images, mismatches


def _is_metal(structure: Structure, index: int) -> bool:
    element = structure[index].specie
    return bool(getattr(element, "is_metal", False))


def _node_atoms(structure: Structure, bonds: networkx.MultiGraph) -> set[int]:
    """Atoms belonging to metal-oxo nodes.

    The metal-oxo convention, matching the shipped SBU library:

    - metal atoms;
    - non-carbon atoms bonded to a metal but to no carbon (oxo,
      hydroxo, aqua oxygens, bridging halides, ammine nitrogens);
    - oxo-acid binding groups: a C, S or P bonded to two or more
      oxygens of which at least one touches a metal is absorbed with
      all its oxygens (carboxylate, sulfonate, phosphonate) - for
      carbon only when it has at most one carbon neighbor, which is
      the bond to the linker backbone where the cut happens;
    - hydrogens all of whose neighbors are node atoms (mu-OH, water).

    Donor atoms with a carbon neighbor (pyridine N, thiolate S,
    phenolate O) stay with the organic unit: those cuts happen at the
    metal-donor bond.
    """
    symbols = [site.specie.symbol for site in structure]
    neighbors: dict[int, set[int]] = {i: set(bonds.neighbors(i)) for i in bonds.nodes}
    node_atoms = {i for i in bonds.nodes if _is_metal(structure, i)}
    if not node_atoms:
        raise DeconstructionError(
            "No metal atoms found: metal-oxo deconstruction needs at "
            "least one metal. Metal-free frameworks (COFs) take the "
            "branch-point path, which deconstruct() "
            "selects automatically when no metal is present."
        )
    # inorganic coordination sphere
    for i in bonds.nodes:
        if i in node_atoms or symbols[i] in ("C", "H"):
            continue
        bonded_symbols = {symbols[j] for j in neighbors[i]}
        if "C" not in bonded_symbols and neighbors[i] & node_atoms:
            node_atoms.add(i)
    # oxo-acid binding groups
    for i in bonds.nodes:
        if i in node_atoms or symbols[i] not in ("C", "S", "P"):
            continue
        oxygens = {j for j in neighbors[i] if symbols[j] == "O"}
        if len(oxygens) < 2:
            continue
        if symbols[i] == "C":
            carbons = [j for j in neighbors[i] if symbols[j] == "C"]
            if len(carbons) > 1:
                continue
        metal_bound = any(
            any(_is_metal(structure, k) for k in neighbors[j]) for j in oxygens
        )
        if metal_bound:
            node_atoms.add(i)
            node_atoms |= oxygens
    # hydrogen mop-up (mu-OH, aqua, carboxylic acid protons)
    for i in bonds.nodes:
        if symbols[i] == "H" and neighbors[i] and neighbors[i] <= node_atoms:
            node_atoms.add(i)
    return node_atoms


def _unit_partition(bonds: networkx.MultiGraph, node_atoms: set[int]) -> list[set[int]]:
    """Building units: metal clusters, then organic components."""
    units: list[set[int]] = []
    for atom_set in (node_atoms, set(bonds.nodes) - node_atoms):
        subgraph = bonds.subgraph(atom_set)
        units.extend(
            set(component) for component in networkx.connected_components(subgraph)
        )
    return units


# longest molecular ring the branch-point analysis perceives; 6-rings
# (benzene, triazine, boroxine) and their fused/bridged relatives all
# fall well under this, and the bound keeps the per-bond cycle search
# cheap on the periodic graph
BOND_RING_MAX = 8

_Voltage = tuple[int, int, int]


def _ring_bonds(
    bonds: networkx.MultiGraph, heavy: set[int], max_ring: int = BOND_RING_MAX
) -> set[tuple[int, int, _Voltage]]:
    """Heavy-atom bonds that lie on a molecular (zero-voltage) ring.

    A bond is a ring bond when its endpoints are joined by an
    alternate path of at most ``max_ring`` - 1 further hops whose
    voltages sum to the bond's own voltage - i.e. a small cycle that
    closes within one unit cell rather than wrapping the lattice. The
    search runs in the periodic graph's infinite unfolding (states are
    (atom, image) pairs), so it needs no global unwrap and never
    splits a ring that straddles a cell boundary.
    """
    adjacency: dict[int, list[tuple[int, _Voltage]]] = defaultdict(list)
    edges: list[tuple[int, int, _Voltage]] = []
    for u, v, data in bonds.edges(data=True):
        if u not in heavy or v not in heavy:
            continue
        offset = _jimage_from(u, v, data["to_jimage"])
        voltage = (int(offset[0]), int(offset[1]), int(offset[2]))
        adjacency[u].append((v, voltage))
        adjacency[v].append((u, _negate(voltage)))
        edges.append((u, v, voltage))
    ring_bonds: set[tuple[int, int, _Voltage]] = set()
    for u, v, voltage in edges:
        back = _negate(voltage)
        target = (v, voltage)
        seen = {(u, (0, 0, 0))}
        frontier: deque[tuple[tuple[int, _Voltage], int]] = deque([((u, (0, 0, 0)), 0)])
        found = False
        while frontier and not found:
            (atom, image), depth = frontier.popleft()
            if depth >= max_ring - 1:
                continue
            for neighbor, step in adjacency[atom]:
                # remove the bond under test (and any parallel copy) so
                # only a genuine detour can reach the target
                if (atom == u and neighbor == v and step == voltage) or (
                    atom == v and neighbor == u and step == back
                ):
                    continue
                new_image = (
                    image[0] + step[0],
                    image[1] + step[1],
                    image[2] + step[2],
                )
                state = (neighbor, new_image)
                if state == target:
                    found = True
                    break
                if state not in seen:
                    seen.add(state)
                    frontier.append((state, depth + 1))
        if found:
            ring_bonds.add((u, v, voltage))
    return ring_bonds


def _organic_units(
    structure: Structure, bonds: networkx.MultiGraph
) -> tuple[list[set[int]], set[int]]:
    """Branch-point clustering for metal-free frameworks (COFs).

    The single-node convention: rigid ring systems and non-ring atoms
    are collapsed to super-vertices, and a super-vertex's external
    connection count decides its role - three or more make it a *node*
    (a branch point of the underlying net), two make it part of a
    *linker* strut, one a terminal *cap*. Cuts fall on the bonds
    leaving a node, so a linker keeps every 2-connected fragment along
    its length (a biphenyl bridge stays one unit).

    Returns the atom partition and the set of atoms belonging to nodes
    (kept parallel to the metal-oxo path so the rest of the pipeline is
    shared).
    """
    symbols = [site.specie.symbol for site in structure]
    heavy = {i for i in bonds.nodes if symbols[i] != "H"}
    if not heavy:
        raise DeconstructionError(
            "The framework has no heavy atoms to cluster into building units."
        )

    # rigid ring systems become single super-vertices; every other
    # heavy atom is its own super-vertex
    ring_graph = networkx.Graph()
    ring_graph.add_nodes_from(heavy)
    for u, v, _ in _ring_bonds(bonds, heavy):
        ring_graph.add_edge(u, v)
    super_of: dict[int, int] = {}
    super_atoms: dict[int, set[int]] = {}
    for super_id, component in enumerate(networkx.connected_components(ring_graph)):
        super_atoms[super_id] = set(component)
        for atom in component:
            super_of[atom] = super_id

    # external connections per super-vertex (bonds crossing super-vertices)
    super_degree: Counter[int] = Counter()
    for u, v, _ in bonds.edges(data=True):
        if u in heavy and v in heavy and super_of[u] != super_of[v]:
            super_degree[super_of[u]] += 1
            super_degree[super_of[v]] += 1
    node_supers = {sid for sid in super_atoms if super_degree[sid] >= 3}

    units: list[set[int]] = []
    node_unit_indices: set[int] = set()
    for sid in node_supers:
        node_unit_indices.add(len(units))
        units.append(set(super_atoms[sid]))
    # linkers/caps: connected runs of non-node super-vertices, joined by
    # the super-edges that do not touch a node
    linker_graph = networkx.Graph()
    linker_graph.add_nodes_from(sid for sid in super_atoms if sid not in node_supers)
    for u, v, _ in bonds.edges(data=True):
        if u in heavy and v in heavy:
            su, sv = super_of[u], super_of[v]
            if su != sv and su not in node_supers and sv not in node_supers:
                linker_graph.add_edge(su, sv)
    for component in networkx.connected_components(linker_graph):
        atoms: set[int] = set()
        for sid in component:
            atoms |= super_atoms[sid]
        units.append(atoms)

    # hydrogens ride with their heavy neighbour's unit
    atom_unit = {atom: k for k, unit in enumerate(units) for atom in unit}
    for i in bonds.nodes:
        if symbols[i] != "H":
            continue
        heavy_neighbours = [j for j in bonds.neighbors(i) if j in heavy]
        if heavy_neighbours:
            units[atom_unit[heavy_neighbours[0]]].add(i)
        else:
            units.append({i})

    node_atoms: set[int] = set()
    for k in node_unit_indices:
        node_atoms |= units[k]
    return units, node_atoms


def _rod_generator(mismatches: list[np.ndarray]) -> np.ndarray:
    """Primitive generator of a rank-1 image-mismatch lattice.

    A rod's non-tree bond mismatches are all integer multiples of one
    lattice translation; the generator of the subgroup they span is
    that translation times the gcd of the multiples.
    """
    first = next(m for m in mismatches if m.any())
    direction = first // math.gcd(*(int(abs(x)) for x in first if x))
    pivot = next(i for i in range(3) if direction[i])
    factors = []
    for mismatch in mismatches:
        factor = int(mismatch[pivot]) // int(direction[pivot])
        if not np.array_equal(mismatch, factor * direction):
            raise DeconstructionError(
                "Inconsistent rod translation lattice; the bond graph "
                "does not describe a clean 1-periodic unit."
            )
        factors.append(abs(factor))
    return math.gcd(*factors) * direction


def _load_structure(
    source: Structure | str | Path, resolve_disorder: bool = False
) -> tuple[Structure, DisorderResolution | None]:
    """Parse and sanity-check the input structure.

    With ``resolve_disorder`` a partially occupied structure is ordered
    by ``autografs.disorder.resolve_disorder`` and its record returned;
    the record is None when the input was already ordered.
    """
    if isinstance(source, (str, Path)):
        structure = Structure.from_file(str(source))
    else:
        structure = source.copy()
    disorder: DisorderResolution | None = None
    if not structure.is_ordered:
        if not resolve_disorder:
            raise DeconstructionError(
                "The structure has partially occupied sites; deconstruction "
                "needs an ordered structure. Resolve the disorder first "
                "(or pass resolve_disorder=True)."
            )
        structure, disorder = _resolve_disorder(structure)
        logger.info(f"\t[x] disorder resolved: {disorder!r}.")
    structure.remove_oxidation_states()
    if "X" in {site.specie.symbol for site in structure}:
        raise DeconstructionError(
            "The structure contains dummy atoms ('X'); deconstruction "
            "expects a real crystal structure."
        )
    return structure, disorder


def _remove_guests(
    structure: Structure,
) -> tuple[Structure, networkx.MultiGraph, list[set[int]], list[str]]:
    """Strip 0-periodic components, iterated to a guest-free bond graph.

    EconNN adapts bond detection to each atom's environment, so
    removing guests can change the bonds detected among the remaining
    atoms; looping until no 0-periodic component is left guarantees
    the interpenetration fold and the per-subframework split both come
    from the one final graph. Isolated atoms are stripped before each
    bond pass because EconNN crashes on an atom with no neighbor in
    reach (and such atoms are 0-periodic guests by definition).

    Returns
    -------
    tuple
        The guest-free structure, its bond graph, that graph's
        (periodic) connected components, and the removed guest
        formulas.
    """
    guest_formulas: list[str] = []
    while True:
        isolated = [
            i for i, nn in enumerate(structure.get_all_neighbors(BOND_CUTOFF)) if not nn
        ]
        if len(isolated) == len(structure):
            raise DeconstructionError(
                "No periodic component found: the structure is a molecular "
                "crystal, not a framework."
            )
        if isolated:
            guest_formulas += [structure[i].specie.symbol for i in isolated]
            structure.remove_sites(isolated)
        bonds = _structure_bond_graph(structure)
        components = [set(c) for c in networkx.connected_components(bonds)]
        guest_components = [
            c
            for c in components
            if _component_periodicity(bonds, c)[0] == 0  # rank
        ]
        if not guest_components:
            return structure, bonds, components, guest_formulas
        guest_atoms = set().union(*guest_components)
        if len(guest_atoms) == len(structure):
            raise DeconstructionError(
                "No periodic component found: the structure is a molecular "
                "crystal, not a framework."
            )
        guest_formulas += [
            _hill_formula(structure[i].specie.symbol for i in c)
            for c in guest_components
        ]
        logger.info(
            f"\t[x] removed {len(guest_atoms)} guest atoms "
            f"({', '.join(sorted(set(guest_formulas)))})."
        )
        keep = sorted(set(range(len(structure))) - guest_atoms)
        structure = Structure.from_sites([structure[i] for i in keep])


def _cut_bonds(
    bonds: networkx.MultiGraph, atom_to_unit: dict[int, int]
) -> list[tuple[int, int, tuple[int, int, int]]]:
    """Bonds joining two different units, with their image offsets."""
    cuts: list[tuple[int, int, tuple[int, int, int]]] = []
    for u, v, data in bonds.edges(data=True):
        if atom_to_unit[u] != atom_to_unit[v]:
            offset = _jimage_from(u, v, data["to_jimage"])
            cuts.append((u, v, (int(offset[0]), int(offset[1]), int(offset[2]))))
    return cuts


def _extract_fragments(
    structure: Structure,
    units: list[set[int]],
    node_atoms: set[int],
    cuts: list[tuple[int, int, tuple[int, int, int]]],
    atom_to_unit: dict[int, int],
    unwraps: list[dict[int, np.ndarray]],
    rod_indices: frozenset[int] | set[int] = frozenset(),
) -> tuple[dict[str, Fragment], list[BuildingUnit]]:
    """Dummy-capped fragments and their placed instances.

    Every cut bond becomes an X dummy at the bond midpoint on both
    sides, expressed in each unit's own unwrap frame; the per-unit
    instances are then deduplicated into named fragment types. Rod
    units (``rod_indices``) have no finite fragment and are skipped -
    they are reported through Deconstruction.rod_units instead.
    """
    frac = structure.frac_coords
    lattice = structure.lattice
    # dummy positions per unit: midpoint of every cut bond, expressed
    # in the unit's own unwrap frame
    unit_dummies: dict[int, list[np.ndarray]] = defaultdict(list)
    for u, v, jimage in cuts:
        shift = np.asarray(jimage, dtype=int)
        for atom, partner, partner_shift in ((u, v, shift), (v, u, -shift)):
            unit_index = atom_to_unit[atom]
            if unit_index in rod_indices:
                continue
            atom_frac = frac[atom] + unwraps[unit_index][atom]
            # the partner sits one bond away from this atom's unwrapped
            # position: its cell coordinate shifted by the bond's image
            # plus this atom's unwrap
            partner_frac = frac[partner] + partner_shift + unwraps[unit_index][atom]
            midpoint = lattice.get_cartesian_coords((atom_frac + partner_frac) / 2.0)
            unit_dummies[unit_index].append(midpoint)

    # molecular fragments, one per finite unit instance
    instances: dict[int, Fragment] = {}
    for k, unit in enumerate(units):
        if k in rod_indices:
            continue
        ordered = sorted(unit)
        species = [structure[i].specie.symbol for i in ordered]
        coords = [
            lattice.get_cartesian_coords(frac[i] + unwraps[k][i]) for i in ordered
        ]
        species += ["X"] * len(unit_dummies[k])
        coords += list(unit_dummies[k])
        instances[k] = Fragment(atoms=Molecule(species, coords), name=f"unit_{k}")

    # deduplicate instances into named fragment types
    fragments: dict[str, Fragment] = {}
    built_units: list[BuildingUnit] = []
    for k, instance in sorted(instances.items()):
        unit = units[k]
        n_connections = len(unit_dummies[k])
        # units are entirely node atoms or entirely organic by construction
        if unit <= node_atoms:
            kind = "node"
        elif n_connections >= 2:
            kind = "linker"
        else:
            kind = "cap"
        real_formula = _hill_formula(structure[i].specie.symbol for i in unit)
        base_name = f"{kind}_{real_formula}_{n_connections}X"
        name = merge_fragment(fragments, instance, base_name)
        built_units.append(
            BuildingUnit(
                name=name,
                kind=kind,
                atom_indices=sorted(unit),
                n_connections=n_connections,
            )
        )
    return fragments, built_units


def _cut_voltage(
    cut: tuple[int, int, tuple[int, int, int]],
    atom_to_unit: dict[int, int],
    unwraps: list[dict[int, np.ndarray]],
    unit_images: dict[int, np.ndarray],
) -> np.ndarray:
    """Voltage of one cut, oriented u -> v, in the _unit_quotient gauge."""
    u, v, jimage = cut
    shift = np.asarray(jimage, dtype=int) + (
        unwraps[atom_to_unit[u]][u] - unwraps[atom_to_unit[v]][v]
    )
    return np.asarray(
        unit_images[atom_to_unit[v]] + shift - unit_images[atom_to_unit[u]]
    )


def _fuse_parallel_bridges(
    structure: Structure,
    units: list[set[int]],
    cuts: list[tuple[int, int, tuple[int, int, int]]],
    atom_to_unit: dict[int, int],
    unwraps: list[dict[int, np.ndarray]],
    rod_indices: set[int],
    generators: dict[int, np.ndarray],
) -> tuple[
    list[set[int]],
    list[tuple[int, int, tuple[int, int, int]]],
    dict[int, int],
    list[dict[int, np.ndarray]],
    set[int],
    dict[int, np.ndarray],
    int,
]:
    """Fuse parallel ditopic bridges into composite building units.

    A pair of identical ditopic linkers bridging the same two units
    through the same net voltage is one edge of the crystal's net -
    identification's coordination-sequence walk counts it once - but
    the mapper counts every dummy on the doubled node, so the structure
    falls between the two conventions (measured on the census: the
    dominant ``no_mapping`` mechanism, 133 structures failing at
    exactly twice every blocked slot's arm count). Fusing the bundle
    into one composite unit with one connection per end restores
    agreement: the node's fragment carries one arm per bundle, the
    composite carries both molecules (so composition stays exact), and
    the rebuilt framework realizes one bond per merged end - a
    documented convention, not an oversight.

    Only metal-free, exactly-ditopic units of identical composition
    bridging the same finite unit pair at the same contracted voltage
    are fused. Everything else - including rod-adjacent bridges - is
    left alone. Returns the rewritten
    ``(units, cuts, atom_to_unit, unwraps, rod_indices, generators,
    n_bundles)``; when no bundle exists the inputs come back unchanged
    with ``n_bundles = 0``.
    """
    frac = structure.frac_coords
    unit_images = _unit_images(frac, units, unwraps, rod_indices)

    # per-unit cut inventory
    unit_cuts: dict[int, list[int]] = defaultdict(list)
    for index, (u, v, _jimage) in enumerate(cuts):
        unit_cuts[atom_to_unit[u]].append(index)
        unit_cuts[atom_to_unit[v]].append(index)

    def linker_end(cut_index: int, linker: int) -> tuple[int, int, int, np.ndarray]:
        """(linker atom, partner atom, partner unit, voltage linker->partner)."""
        u, v, jimage = cuts[cut_index]
        if atom_to_unit[u] == linker:
            voltage = _cut_voltage(cuts[cut_index], atom_to_unit, unwraps, unit_images)
            return u, v, atom_to_unit[v], voltage
        voltage = -_cut_voltage(cuts[cut_index], atom_to_unit, unwraps, unit_images)
        return v, u, atom_to_unit[u], voltage

    def partner_of(cut_index: int, linker: int) -> int:
        u, v, _jimage = cuts[cut_index]
        return atom_to_unit[v] if atom_to_unit[u] == linker else atom_to_unit[u]

    bundles: dict[tuple, list[int]] = defaultdict(list)
    for k, unit in enumerate(units):
        if k in rod_indices or len(unit_cuts[k]) != 2:
            continue
        if any(_is_metal(structure, atom) for atom in unit):
            continue
        # rod partners carry per-atom images, not a unit home image, so
        # the voltage bookkeeping below does not apply to them
        if any(partner_of(index, k) in rod_indices for index in unit_cuts[k]):
            continue
        ends = [linker_end(index, k) for index in unit_cuts[k]]
        # contracted edge this linker decorates, canonicalized so the
        # two traversal directions give one key; composition joins the
        # key so only identical molecules fuse
        (_, _, unit_a, voltage_a), (_, _, unit_b, voltage_b) = ends
        edge = _canonical(unit_a, unit_b, voltage_b - voltage_a)
        formula = tuple(
            sorted(Counter(structure[i].specie.symbol for i in unit).items())
        )
        bundles[(edge, formula)].append(k)

    fused = {key: members for key, members in bundles.items() if len(members) > 1}
    if not fused:
        return units, cuts, atom_to_unit, unwraps, rod_indices, generators, 0

    removed: set[int] = set()
    dropped_cuts: set[int] = set()
    new_units = [set(unit) for unit in units]
    new_unwraps = [dict(unwrap) for unwrap in unwraps]

    def anchor_shift(linker: int, anchor_unit: int) -> np.ndarray:
        """Gauge shift taking the linker's unwrap into the anchor's."""
        for index in unit_cuts[linker]:
            atom, partner, partner_unit, _voltage = linker_end(index, linker)
            if partner_unit == anchor_unit:
                u, _v, jimage = cuts[index]
                step = np.asarray(jimage, dtype=int)
                # pymatgen bond semantics: v at image (X + jimage)
                # bonds u at image X, so anchoring on the partner's
                # unwrapped image places the linker atom one step
                # against (or along) the stored offset
                if atom == u:
                    image = new_unwraps[partner_unit][partner] - step
                else:
                    image = new_unwraps[partner_unit][partner] + step
                return np.asarray(image - unwraps[linker][atom])
        raise DeconstructionError(
            "parallel-bridge fusion lost its anchor cut"
        )  # pragma: no cover - bundle members bridge the anchor by construction

    for (edge, _formula), members in sorted(fused.items(), key=lambda kv: kv[1]):
        survivor, *merged = sorted(members)
        anchor_unit = edge[0]
        base = anchor_shift(survivor, anchor_unit)
        for linker in merged:
            shift = anchor_shift(linker, anchor_unit) - base
            for atom in units[linker]:
                new_units[survivor].add(atom)
                new_unwraps[survivor][atom] = unwraps[linker][atom] + shift
            removed.add(linker)
            dropped_cuts.update(unit_cuts[linker])
        logger.info(
            f"\t[x] fused {len(members)} parallel ditopic bridges into one "
            f"composite unit ({len(new_units[survivor])} atoms)."
        )

    keep = [k for k in range(len(new_units)) if k not in removed]
    remap = {old: new for new, old in enumerate(keep)}
    units_out = [new_units[k] for k in keep]
    unwraps_out = [new_unwraps[k] for k in keep]
    atom_to_unit_out = {
        atom: remap[k]
        for k, unit in enumerate(new_units)
        if k in remap
        for atom in unit
    }
    cuts_out = [cut for index, cut in enumerate(cuts) if index not in dropped_cuts]
    rod_out = {remap[k] for k in rod_indices}
    generators_out = {remap[k]: g for k, g in generators.items()}
    return (
        units_out,
        cuts_out,
        atom_to_unit_out,
        unwraps_out,
        rod_out,
        generators_out,
        len(fused),
    )


def _unit_images(
    frac: np.ndarray,
    units: list[set[int]],
    unwraps: list[dict[int, np.ndarray]],
    rod_indices: frozenset[int] | set[int] = frozenset(),
) -> dict[int, np.ndarray]:
    """Home-cell image of every finite unit's unwrapped centroid.

    This is the gauge shared with autografs.net: a unit's image is the
    integer split of its unwrapped centroid. Rods are skipped - an
    infinite unit has no centroid; their points of extension carry
    per-atom images instead (see deconstruct()).
    """
    images: dict[int, np.ndarray] = {}
    for k, unit in enumerate(units):
        if k in rod_indices:
            continue
        centroid = np.mean([frac[i] + unwraps[k][i] for i in sorted(unit)], axis=0)
        images[k], _ = _split_image(centroid)
    return images


def _unit_quotient(
    cuts: list[tuple[int, int, tuple[int, int, int]]],
    atom_to_unit: dict[int, int],
    unwraps: list[dict[int, np.ndarray]],
    unit_images: dict[int, np.ndarray],
    poe_vertex: dict[int, int] | None = None,
    poe_images: dict[int, np.ndarray] | None = None,
    rod_links: list[tuple[int, int, np.ndarray]] | None = None,
    atoms: set[int] | None = None,
) -> Counter[Edge]:
    """Unit-level labeled quotient graph, built directly from the cut
    list: one vertex per unit, one voltage-labeled edge per cut bond.

    Building it as a simple unit graph would collapse parallel cuts
    joining the same atom pair through different periodic images (a
    one-atom bridge between a unit and its partner's own image),
    silently dropping quotient edges. The gauge matches autografs.net
    (see _unit_images), and the cut's voltage follows exactly from its
    image offset and the two endpoint unwraps. With ``atoms`` given,
    only cuts inside that periodic component contribute.

    Rod units do not appear as vertices: a cut endpoint listed in
    ``poe_vertex`` maps to its point-of-extension vertex with its own
    per-atom home image (``poe_images``), and ``rod_links`` adds the
    rod-internal PoE-to-PoE edges (consecutive along the axis; the
    wrap-around link carries the rod's lattice generator as an extra
    shift) - the O'Keeffe points-of-extension convention.
    """
    poe_vertex = poe_vertex or {}
    poe_images = poe_images or {}

    def endpoint(atom: int) -> tuple[int, np.ndarray]:
        if atom in poe_vertex:
            return poe_vertex[atom], poe_images[atom]
        unit = atom_to_unit[atom]
        return unit, unit_images[unit]

    edges: Counter[Edge] = Counter()
    for u, v, jimage in cuts:
        # a cut joins two bonded units, so both endpoints share a
        # periodic component: one endpoint decides the restriction
        if atoms is not None and u not in atoms:
            continue
        vertex_u, image_u = endpoint(u)
        vertex_v, image_v = endpoint(v)
        shift = np.asarray(jimage, dtype=int) + (
            unwraps[atom_to_unit[u]][u] - unwraps[atom_to_unit[v]][v]
        )
        voltage = image_v + shift - image_u
        edges[_canonical(vertex_u, vertex_v, voltage)] += 1
    for a, b, extra in rod_links or ():
        if atoms is not None and a not in atoms:
            continue
        voltage = poe_images[b] + extra - poe_images[a]
        edges[_canonical(poe_vertex[a], poe_vertex[b], voltage)] += 1
    return edges


def _rod_compatible_nets(
    structure: Structure,
    rods: list[RodUnit],
    candidates: list[str],
    topologies: Mapping[str, Topology],
) -> list[str]:
    """Drop candidate nets whose channels this structure's rods cannot fill.

    A rod framework's quotient graph carries no blueprint edge centers,
    so it matches on the contracted points-of-extension tier, which
    compares **connectivity alone**. The rod's screw - the property that
    decides whether it can occupy a channel - is discarded before the
    comparison, and the identifier therefore proposes geometrically
    impossible blueprints. Measured over CoRE MOF 2014 before this
    filter: of 21 structures assigned ``etb``, whose channels are 3_1
    helices, **17 had no three-fold axis in their space group**, one of
    them P1. ``build_rod`` then correctly refused them; the assignment
    was the error (#214).

    Filtering is conservative. A rod whose canonical form cannot be
    derived does not veto anything, and a candidate survives if *any*
    harvested rod fits it: this removes impossible assignments without
    inventing confidence about the rest.
    """
    if not candidates:
        return candidates
    from autografs.rod_build import rod_fits_topology
    from autografs.rods import canonical_rod

    screws: list[tuple[int, float]] = []
    for rod in rods:
        try:
            repeat = canonical_rod(structure, rod)
        except (AutografsError, ValueError, IndexError) as exc:
            logger.debug(f"rod screw undetermined, not filtering nets: {exc}")
            return candidates
        screws.append((repeat.screw_order, repeat.screw_angle))

    kept = []
    for name in candidates:
        topology = topologies[name]
        try:
            fits = any(
                rod_fits_topology(topology, order, angle) for order, angle in screws
            )
        except (AutografsError, ValueError, IndexError) as exc:
            logger.debug(f"run analysis failed on {name!r}, keeping it: {exc}")
            fits = True
        if fits:
            kept.append(name)
        else:
            logger.info(
                f"\t[x] dropping net {name!r}: no slot run can host a rod with "
                f"screw order {screws[0][0]} ({screws[0][1]:.0f} deg)."
            )
    if not kept:
        logger.info(
            "\t[x] every candidate net was incompatible with the harvested "
            "rod(s); reporting unidentified rather than an impossible net."
        )
    return kept


# Cut endpoints on one rod within this axial distance (Angstroms) are
# one point of extension under the grouped convention: a paddlewheel
# ring's four carboxylate carbons sit at one height and O'Keeffe counts
# them as one PoE, while the per-atom convention gives them four
# vertices and a quotient no library net matches. Measured on a sample
# of unidentified rod structures, grouping is insensitive between 0.5
# and 1.0 A; the value keeps genuinely consecutive PoE (>1 A apart on
# every rod inspected) distinct.
POE_MERGE_TOLERANCE = 0.5


def _merged_poe_maps(
    frac: np.ndarray,
    lattice_matrix: np.ndarray,
    unwraps: list[dict[int, np.ndarray]],
    rods: list[RodUnit],
    rod_unit_indices: list[int],
    next_vertex: int,
) -> tuple[dict[int, int], dict[int, np.ndarray], list[tuple[int, int, np.ndarray]]]:
    """Per-atom PoE maps under the grouped (same-axial-height) convention.

    Returns ``(poe_vertex, poe_images, rod_links)`` in the exact shape
    ``_unit_quotient`` consumes. Groups are clustered along the axis at
    ``POE_MERGE_TOLERANCE``; a cluster straddling the repeat boundary is
    folded onto the first group one lattice generator back, so the wrap
    link never counts one chemical position twice.
    """
    poe_vertex: dict[int, int] = {}
    poe_images: dict[int, np.ndarray] = {}
    rod_links: list[tuple[int, int, np.ndarray]] = []
    for k, rod in zip(rod_unit_indices, rods, strict=True):
        generator = np.asarray(rod.generator, dtype=int)
        axis_hat = np.asarray(rod.axis, dtype=float)
        heights = [
            float(((frac[atom] + unwraps[k][atom]) @ lattice_matrix) @ axis_hat)
            for atom in rod.poe_indices
        ]
        groups: list[dict] = []
        for atom, z in zip(rod.poe_indices, heights, strict=True):
            if groups and z - groups[-1]["z"] <= POE_MERGE_TOLERANCE:
                groups[-1]["atoms"].append((atom, False))
            else:
                groups.append({"z": z, "atoms": [(atom, False)]})
        if (
            len(groups) > 1
            and (heights[0] + rod.repeat_length) - groups[-1]["z"]
            <= POE_MERGE_TOLERANCE
        ):
            for atom, _ in groups[-1]["atoms"]:
                groups[0]["atoms"].append((atom, True))
            groups.pop()
        representatives = []
        for group in groups:
            positions = []
            for atom, wrapped in group["atoms"]:
                position = frac[atom] + unwraps[k][atom]
                if wrapped:
                    position = position - generator
                positions.append(position)
            image, _ = _split_image(np.mean(positions, axis=0))
            for atom, _wrapped in group["atoms"]:
                poe_vertex[atom] = next_vertex
                poe_images[atom] = image
            next_vertex += 1
            representatives.append(group["atoms"][0][0])
        if len(representatives) == 1:
            rod_links.append((representatives[0], representatives[0], generator))
        else:
            for a, b in zip(representatives, representatives[1:], strict=False):
                rod_links.append((a, b, np.zeros(3, dtype=int)))
            rod_links.append((representatives[-1], representatives[0], generator))
    return poe_vertex, poe_images, rod_links


def _identify_subframeworks(
    subframework_edges: list[Counter[Edge]],
    topologies: Mapping[str, Topology],
) -> tuple[list[NetMatches], list[str]]:
    """Per-subframework net candidates and their consensus.

    The consensus is the candidates common to every interpenetrated
    subframework; empty (with a warning) when they disagree.
    """
    subframework_nets = [
        identify_net(edges, topologies) for edges in subframework_edges
    ]
    common = set(subframework_nets[0])
    for nets in subframework_nets[1:]:
        common &= set(nets)
    net_candidates = sorted(common)
    n_periodic = len(subframework_nets)
    if n_periodic > 1 and not net_candidates:
        logger.warning(
            f"interpenetrated subframeworks identify different nets "
            f"({subframework_nets}); no consensus net."
        )
    logger.info(
        f"\t[x] net candidates: {', '.join(net_candidates) or 'none found'}"
        f"{f' ({n_periodic}-fold)' if n_periodic > 1 else ''}."
    )
    return subframework_nets, net_candidates


def deconstruct(
    source: Structure | str | Path,
    topologies: Mapping[str, Topology] | None = None,
    fuse_parallel_bridges: bool = False,
    filter_rod_nets: bool = True,
    allow_layers: bool = False,
    resolve_disorder: bool = False,
) -> Deconstruction:
    """Deconstruct a periodic structure into SBUs and its net.

    Parameters
    ----------
    source : Structure or str or Path
        A pymatgen Structure, or the path of any structure file
        pymatgen reads (CIF included).
    topologies : Mapping[str, Topology] or None, optional
        Topology library to identify the net against (e.g.
        Autografs.topologies). When None, net identification is
        skipped and ``net_candidates`` stays empty.
    fuse_parallel_bridges : bool, optional
        Fuse parallel ditopic bridges - identical linkers joining the
        same unit pair through the same net voltage - into one
        composite building unit with one connection per end (see
        ``_fuse_parallel_bridges``). Off by default: it changes what a
        building unit is, so callers opt in (the round-trip census uses
        it as a fallback when the standard units admit no mapping).
    filter_rod_nets : bool, optional
        Drop candidate nets whose slot runs none of the harvested rods
        can occupy (``_rod_compatible_nets``, #214). On by default -
        the contracted points-of-extension tier compares connectivity
        alone and discards the rod's screw, so unfiltered it assigns
        nets the structure cannot realise. ``False`` reproduces the
        pre-filter assignments (``net_candidates`` then equals
        ``topological_candidates``); a measurement switch, not a
        setting to build with.
    allow_layers : bool, optional
        Report 2-periodic (layer) building units as ``layer_units``
        and identify the net through their points of extension (see
        autografs.layer_units) instead of raising. Off by default, so
        a layer raises DeconstructionError exactly as before. Inverse
        side only: layer units cannot be built forward.
    resolve_disorder : bool, optional
        Order a partially occupied input with
        ``autografs.disorder.resolve_disorder`` instead of refusing it:
        alternatives resolved to the highest-occupancy one, partially
        occupied solvent dropped, ties refused. What was dropped is
        recorded in ``Deconstruction.disorder``. Off by default (a
        disordered input raises DeconstructionError).

    Returns
    -------
    Deconstruction
        Building blocks, placed units, quotient graph and net
        candidates. See the class documentation.

    Raises
    ------
    DeconstructionError
        For disordered input, structures with no periodic component,
        2-periodic (layer) building units (unless ``allow_layers``),
        3-periodic building units, or a bare rod or layer with no
        framework connections.

    Examples
    --------
    >>> result = deconstruct("IRMOF-1.cif", topologies=mofgen.topologies)
    >>> result.net_candidates
    ['pcu']
    """
    structure, disorder = _load_structure(source, resolve_disorder)
    structure, bonds, periodic_components, guest_formulas = _remove_guests(structure)
    # every remaining component is a periodic subframework; more than
    # one means interpenetration, each identified independently below
    n_periodic = len(periodic_components)
    if n_periodic > 1:
        logger.info(f"\t[x] {n_periodic} interpenetrated subframeworks detected.")

    # metal-oxo clustering for MOFs; branch-point analysis for
    # metal-free frameworks (COFs), which have no metal to anchor cuts
    if any(_is_metal(structure, i) for i in bonds.nodes):
        node_atoms = _node_atoms(structure, bonds)
        units = _unit_partition(bonds, node_atoms)
    else:
        units, node_atoms = _organic_units(structure, bonds)
    atom_to_unit = {atom: k for k, unit in enumerate(units) for atom in unit}

    # cut bonds join two different units by construction
    cuts = _cut_bonds(bonds, atom_to_unit)

    # per-unit periodicity: finite units unwrap to molecules; a
    # 1-periodic unit takes the rod path (its BFS-tree gauge still
    # serves the voltage bookkeeping); layers have no support
    unwraps: list[dict[int, np.ndarray]] = []
    rod_indices: set[int] = set()
    generators: dict[int, np.ndarray] = {}
    for k, unit in enumerate(units):
        rank, images, mismatches = _component_periodicity(bonds.subgraph(unit), unit)
        unwraps.append(images)
        if rank == 1:
            rod_indices.add(k)
            generators[k] = _rod_generator(mismatches)
        elif rank == 2 and allow_layers:
            # opt-in layer path: a (2, 3) integer basis marks the unit
            # as a layer; it rides through bridge fusion with the rods
            # (both are infinite units) and is split back out below
            rod_indices.add(k)
            generators[k] = layer_lattice(mismatches, structure.lattice.matrix)[0]
        elif rank >= 2:
            symbols = Counter(structure[i].specie.symbol for i in sorted(unit)[:50])
            raise DeconstructionError(
                f"Building unit {dict(symbols)} is {rank}-periodic (a "
                "layer); only molecular and rod (1-periodic) building "
                "units are supported."
            )

    fused_bridges = 0
    if fuse_parallel_bridges:
        (
            units,
            cuts,
            atom_to_unit,
            unwraps,
            rod_indices,
            generators,
            fused_bridges,
        ) = _fuse_parallel_bridges(
            structure, units, cuts, atom_to_unit, unwraps, rod_indices, generators
        )

    fragments, built_units = _extract_fragments(
        structure, units, node_atoms, cuts, atom_to_unit, unwraps, rod_indices
    )
    # infinite units with a 2-row generator are layers (allow_layers);
    # rod_indices keeps only the rods from here on, and infinite_indices
    # stands for both wherever an infinite unit has no centroid
    infinite_indices = set(rod_indices)
    layer_generators = {
        k: generators.pop(k) for k in sorted(rod_indices) if generators[k].ndim == 2
    }
    rod_indices -= set(layer_generators)

    # rods enter the quotient through their points of extension: each
    # cut endpoint on a rod becomes its own vertex with a per-atom home
    # image, and consecutive PoE along the axis are linked (the last
    # wraps to the first, one lattice generator over)
    frac = structure.frac_coords
    rods: list[RodUnit] = []
    poe_vertex: dict[int, int] = {}
    poe_images: dict[int, np.ndarray] = {}
    rod_links: list[tuple[int, int, np.ndarray]] = []
    next_vertex = len(units)
    rod_poe: dict[int, list[int]] = defaultdict(list)
    rod_cuts: Counter[int] = Counter()
    rod_arms: dict[int, list[tuple[int, tuple[float, float, float]]]] = defaultdict(
        list
    )
    for u, v, offset in cuts:
        for atom, partner, sign in ((u, v, 1), (v, u, -1)):
            unit_index = atom_to_unit[atom]
            if unit_index in rod_indices:
                rod_cuts[unit_index] += 1
                if atom not in rod_poe[unit_index]:
                    rod_poe[unit_index].append(atom)
                # the dummy convention: X sits at the cut-bond
                # midpoint; store the vector from the rod atom to it
                delta = (frac[partner] + sign * np.asarray(offset, dtype=float)) - frac[
                    atom
                ]
                midpoint = 0.5 * (delta @ structure.lattice.matrix)
                rod_arms[unit_index].append(
                    (atom, (float(midpoint[0]), float(midpoint[1]), float(midpoint[2])))
                )
    rod_bonds: dict[int, list[tuple[int, int, tuple[int, int, int]]]] = defaultdict(
        list
    )
    if rod_indices:
        for u, v, data in bonds.edges(data=True):
            unit_index = atom_to_unit[u]
            if unit_index in rod_indices and atom_to_unit[v] == unit_index:
                off = _jimage_from(u, v, data["to_jimage"])
                rod_bonds[unit_index].append(
                    (u, v, (int(off[0]), int(off[1]), int(off[2])))
                )
    for k in sorted(rod_indices):
        generator = generators[k]
        axis = generator @ structure.lattice.matrix
        repeat = float(np.linalg.norm(axis))
        axis_hat = axis / repeat
        along_axis = sorted(
            (
                float(
                    ((frac[atom] + unwraps[k][atom]) @ structure.lattice.matrix)
                    @ axis_hat
                ),
                atom,
            )
            for atom in rod_poe[k]
        )
        poe = [atom for _, atom in along_axis]
        if not poe:
            symbols = Counter(structure[i].specie.symbol for i in sorted(units[k])[:50])
            raise DeconstructionError(
                f"Building unit {dict(symbols)} is a rod with no framework "
                "connections: a bare 1-periodic polymer, not a framework."
            )
        for atom in poe:
            poe_vertex[atom] = next_vertex
            next_vertex += 1
            poe_images[atom], _ = _split_image(frac[atom] + unwraps[k][atom])
        for a, b in zip(poe, poe[1:], strict=False):
            rod_links.append((a, b, np.zeros(3, dtype=int)))
        rod_links.append((poe[-1], poe[0], generator))
        rods.append(
            RodUnit(
                atom_indices=sorted(units[k]),
                axis=axis_hat,
                repeat_length=repeat,
                generator=(int(generator[0]), int(generator[1]), int(generator[2])),
                poe_indices=poe,
                n_connections=rod_cuts[k],
                cut_vectors=sorted(rod_arms[k]),
                internal_bonds=sorted(rod_bonds[k]),
            )
        )
    if rods:
        logger.info(
            f"\t[x] {len(rods)} rod unit(s) detected; quotient uses "
            "points of extension."
        )

    # layers (allow_layers only): points of extension joined through
    # the layer's own bond graph. Their vertex ids start past every rod
    # PoE, so they never collide with the grouped-PoE fallback's ids
    layers: list[LayerUnit] = []
    layer_vertex: dict[int, int] = {}
    layer_images: dict[int, np.ndarray] = {}
    layer_links: list[tuple[int, int, np.ndarray]] = []
    if layer_generators:
        layers, layer_vertex, layer_images, layer_links = layer_quotient_maps(
            structure,
            bonds,
            units,
            unwraps,
            layer_generators,
            cuts,
            atom_to_unit,
            next_vertex,
        )
        poe_vertex.update(layer_vertex)
        poe_images.update(layer_images)
        rod_links += layer_links
        logger.info(
            f"\t[x] {len(layers)} layer unit(s) detected; quotient uses "
            "points of extension joined within the layer."
        )

    unit_images = _unit_images(frac, units, unwraps, infinite_indices)
    quotient_edges = _unit_quotient(
        cuts, atom_to_unit, unwraps, unit_images, poe_vertex, poe_images, rod_links
    )

    # the self-templated blueprint recipe (coverage plan stage 3): unit
    # centroids and cut midpoints in each end's home gauge, so the
    # structure's own blueprint can be erected without re-perception.
    # Rod units contribute their points of extension instead of a
    # centroid, in the per-atom PoE gauge the quotient already uses.
    def _end_image(atom: int) -> np.ndarray:
        if atom in poe_images:
            return poe_images[atom]
        return unit_images[atom_to_unit[atom]]

    recipe_centers: list[tuple[float, float, float] | None] = []
    for k, unit in enumerate(units):
        if k in infinite_indices:
            recipe_centers.append(None)
            continue
        centroid = np.mean([frac[i] + unwraps[k][i] for i in sorted(unit)], axis=0)
        home = centroid - unit_images[k]
        recipe_centers.append((float(home[0]), float(home[1]), float(home[2])))
    recipe_cuts = []
    for u, v, jimage in cuts:
        shift = np.asarray(jimage, dtype=float)
        ka, kb = atom_to_unit[u], atom_to_unit[v]
        mid_a = (frac[u] + frac[v] + shift) / 2.0 + unwraps[ka][u] - _end_image(u)
        mid_b = (frac[u] + frac[v] - shift) / 2.0 + unwraps[kb][v] - _end_image(v)
        recipe_cuts.append(
            (
                ka,
                kb,
                (float(mid_a[0]), float(mid_a[1]), float(mid_a[2])),
                (float(mid_b[0]), float(mid_b[1]), float(mid_b[2])),
            )
        )
    recipe_rod_poe: dict[int, list[tuple[int, tuple]]] | None = None
    if rods:
        recipe_rod_poe = {}
        for k in sorted(rod_indices):
            entries = []
            for atom in rod_poe[k]:
                home_frac = frac[atom] + unwraps[k][atom] - poe_images[atom]
                entries.append(
                    (
                        atom,
                        (
                            float(home_frac[0]),
                            float(home_frac[1]),
                            float(home_frac[2]),
                        ),
                    )
                )
            recipe_rod_poe[k] = entries
    blueprint_recipe = BlueprintRecipe(
        centers=recipe_centers, cuts=recipe_cuts, rod_poe=recipe_rod_poe
    )

    subframework_nets: list[NetMatches] = []
    net_candidates: list[str] = []
    topological_candidates: list[str] = []
    poe_merged = False
    if topologies is not None:

        def _identify_with(
            vertex_map: dict[int, int],
            image_map: dict[int, np.ndarray],
            links: list[tuple[int, int, np.ndarray]],
        ) -> tuple[list[NetMatches], list[str]]:
            return _identify_subframeworks(
                [
                    _unit_quotient(
                        cuts,
                        atom_to_unit,
                        unwraps,
                        unit_images,
                        vertex_map,
                        image_map,
                        links,
                        atoms=component,
                    )
                    for component in periodic_components
                ],
                topologies,
            )

        subframework_nets, net_candidates = _identify_with(
            poe_vertex, poe_images, rod_links
        )
        topological_candidates = list(net_candidates)
        if rods and filter_rod_nets:
            net_candidates = _rod_compatible_nets(
                structure, rods, net_candidates, topologies
            )
        if rods and not net_candidates:
            # fallback tier: the per-atom PoE convention found nothing
            # (or nothing the rod filter accepts), so retry with cut
            # endpoints grouped by axial height (a paddlewheel ring's
            # four carboxylate carbons become ONE point of extension,
            # which is how O'Keeffe counts them). Fallback only - a
            # structure the primary convention answers, buildably,
            # never moves.
            merged_maps = _merged_poe_maps(
                frac,
                structure.lattice.matrix,
                unwraps,
                rods,
                sorted(rod_indices),
                len(units),
            )
            if len(merged_maps[0]) > len(set(merged_maps[0].values())):
                if layer_generators:
                    # layers keep their own (non-colliding) vertices
                    merged_maps[0].update(layer_vertex)
                    merged_maps[1].update(layer_images)
                    merged_maps[2].extend(layer_links)
                merged_nets, merged_candidates = _identify_with(*merged_maps)
                if merged_candidates:
                    subframework_nets = merged_nets
                    topological_candidates = list(merged_candidates)
                    poe_merged = True
                    logger.info(
                        "\t[x] grouped points-of-extension tier "
                        f"matched: {', '.join(merged_candidates)}."
                    )
                    net_candidates = (
                        _rod_compatible_nets(
                            structure, rods, merged_candidates, topologies
                        )
                        if filter_rod_nets
                        else list(merged_candidates)
                    )

    return Deconstruction(
        structure=structure,
        fragments=fragments,
        units=built_units,
        quotient_edges=quotient_edges,
        net_candidates=net_candidates,
        rod_units=rods,
        n_periodic_components=n_periodic,
        subframework_nets=subframework_nets,
        guest_formulas=sorted(guest_formulas),
        topological_candidates=topological_candidates,
        poe_merged=poe_merged,
        fused_bridges=fused_bridges,
        blueprint=blueprint_recipe,
        layer_units=layers,
        disorder=disorder,
    )
