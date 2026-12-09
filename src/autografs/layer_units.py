"""
Layer (2-periodic) building units on the inverse side.

The deconstruction pipeline (autografs.deconstruct) partitions a
framework into building units and classifies each by the rank of its
own translation lattice: 0 is a molecule, 1 a rod. This module adds
the rank-2 case - an inorganic sheet pillared by organic linkers, the
pillared-layer family - as an **opt-in** extension
(``deconstruct(..., allow_layers=True)``); by default a layer still
raises DeconstructionError exactly as before.

A layer, like a rod, has no finite fragment, so it is reported
structurally as a LayerUnit and replaced in the quotient graph by a
finite description of its repeat:

- every **point of extension** (a layer atom carrying a cut bond to
  another unit) is a vertex of its own, as for rods;
- the rest of the layer's heavy atoms (hydrogens are dropped: they
  cap, never bridge) splits into connected components; a **finite**
  component collapses to one vertex (a bridging oxo, a ring, a small
  cluster inside the sheet), a **periodic** one - the sheet's interior
  is itself infinite once the points of extension are removed, as in a
  metal-hydroxide layer whose points of extension are carboxylate
  carbons - keeps one vertex per atom;
- layer bonds between different vertices become voltage-labelled
  edges.

So the points of extension are joined *within the layer* through the
layer's own bond graph. Identification's contracted tier then prunes
caps and contracts 2-coordinated vertices (a mu-2 oxo between two
metals is an edge of the net), which is where layer structures are
expected to match - the expansion carries no blueprint edge centers.
This is a convention, not a theorem: a vertex of the layer's interior
with three or more connections survives contraction and is counted as
a branch point of the net, which may or may not be how a given
crystallographer would describe that sheet. The ``periodic_interior``
flag records when the atom-level fallback was needed.

Forward building of layer units is out of scope: nothing in the build
pipeline places a 2-periodic unit.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import networkx
import numpy as np
from pymatgen.core.structure import Structure

from autografs.exceptions import DeconstructionError
from autografs.net import _split_image

__all__ = ["LayerUnit", "integer_lattice_basis", "layer_lattice"]


@dataclass
class LayerUnit:
    """One 2-periodic (layer) building unit of a deconstructed structure.

    Reported only under ``deconstruct(..., allow_layers=True)``. See the
    module documentation for how the layer enters the quotient graph.

    Attributes
    ----------
    atom_indices : list[int]
        Site indices into Deconstruction.structure.
    normal : np.ndarray
        Unit vector (cartesian) normal to the layer plane.
    generators : tuple[tuple[int, int, int], tuple[int, int, int]]
        Integer basis of the layer's translation lattice (the rank-2
        lattice spanned by the unit's bond-image mismatches), reduced
        to a short pair in the cartesian metric.
    in_plane_lattice : np.ndarray
        The two generators in cartesian coordinates, shape (2, 3).
    area : float
        Area of the layer's 2D cell, in square Angstrom.
    poe_indices : list[int]
        Points of extension: layer atoms carrying cut bonds, sorted by
        site index.
    n_connections : int
        Cut bonds per repeat of the layer (a single point of extension
        can carry several).
    cut_vectors : list[tuple[int, tuple[float, float, float]]]
        One entry per cut bond: the carrying layer atom's site index
        and the cartesian vector from it to the cut-bond midpoint (the
        position deconstruction would give a dummy).
    internal_bonds : list[tuple[int, int, tuple[int, int, int]]]
        The layer's own bond graph: (site index, site index, image
        offset) per bond between layer atoms, offsets in the stored
        bond-graph convention.
    n_interior_vertices : int
        Quotient vertices the layer's interior contributed besides its
        points of extension.
    periodic_interior : bool
        True when the interior (the layer minus its points of
        extension) is itself periodic, so it entered the quotient atom
        by atom instead of as collapsed finite components.
    """

    atom_indices: list[int]
    normal: np.ndarray
    generators: tuple[tuple[int, int, int], tuple[int, int, int]]
    in_plane_lattice: np.ndarray
    area: float
    poe_indices: list[int]
    n_connections: int
    cut_vectors: list[tuple[int, tuple[float, float, float]]] = field(
        default_factory=list
    )
    internal_bonds: list[tuple[int, int, tuple[int, int, int]]] = field(
        default_factory=list
    )
    n_interior_vertices: int = 0
    periodic_interior: bool = False


def _bond_offset(u: int, v: int, jimage: tuple[int, int, int]) -> np.ndarray:
    """Image offset of v relative to u for a canonically stored edge.

    The deconstruction bond graph stores each edge's ``to_jimage`` for
    the (min, max) orientation; this mirrors deconstruct._jimage_from.
    """
    offset = np.asarray(jimage, dtype=int)
    return offset if u <= v else -offset


def integer_lattice_basis(vectors: list[np.ndarray]) -> list[np.ndarray]:
    """Integer basis of the lattice generated by integer vectors.

    Row echelon reduction over the integers (Euclid on each pivot
    column), so the returned rows generate exactly the same subgroup
    of Z^3 as the input - not merely the same real span. Its length is
    the rank.
    """
    rows = [np.asarray(v, dtype=int) for v in vectors if np.any(v)]
    basis: list[np.ndarray] = []
    for col in range(3):
        if not rows:
            break
        nonzero = [r for r in rows if r[col] != 0]
        rest = [r for r in rows if r[col] == 0]
        if not nonzero:
            continue
        while len(nonzero) > 1:
            nonzero.sort(key=lambda r: abs(int(r[col])))
            pivot = nonzero[0]
            survivors = [pivot]
            for row in nonzero[1:]:
                reduced = row - (int(row[col]) // int(pivot[col])) * pivot
                if reduced[col] != 0:
                    survivors.append(reduced)
                elif reduced.any():
                    rest.append(reduced)
            nonzero = survivors
        basis.append(nonzero[0])
        rows = rest
    return basis


def layer_lattice(
    mismatches: list[np.ndarray], lattice_matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reduced integer generators and unit normal of a rank-2 unit.

    Returns ``(generators, normal)``: a (2, 3) integer array whose rows
    are a Lagrange-Gauss-reduced basis of the mismatch lattice in the
    cartesian metric, and the unit normal of the plane they span.
    """
    basis = integer_lattice_basis(mismatches)
    if len(basis) != 2:
        raise DeconstructionError(
            f"Expected a rank-2 translation lattice for a layer, got rank {len(basis)}."
        )
    a, b = basis
    metric = lattice_matrix @ lattice_matrix.T

    def norm2(v: np.ndarray) -> float:
        return float(v @ metric @ v)

    # Lagrange-Gauss reduction: integer steps keep the lattice
    while True:
        if norm2(a) > norm2(b):
            a, b = b, a
        mu = round(float(a @ metric @ b) / norm2(a))
        if mu == 0:
            break
        b = b - mu * a
    cart = np.array([a, b]) @ lattice_matrix
    normal = np.cross(cart[0], cart[1])
    normal = normal / np.linalg.norm(normal)
    return np.array([a, b], dtype=int), normal


def layer_quotient_maps(
    structure: Structure,
    bonds: networkx.MultiGraph,
    units: list[set[int]],
    unwraps: list[dict[int, np.ndarray]],
    layer_generators: dict[int, np.ndarray],  # unit index -> (2, 3) basis
    cuts: list[tuple[int, int, tuple[int, int, int]]],
    atom_to_unit: dict[int, int],
    next_vertex: int,
) -> tuple[
    list[LayerUnit],
    dict[int, int],
    dict[int, np.ndarray],
    list[tuple[int, int, np.ndarray]],
]:
    """LayerUnits plus their quotient maps, in ``_unit_quotient``'s shape.

    Returns ``(layers, vertex_of, images, links)``: ``vertex_of`` maps
    each represented layer atom to its quotient vertex (points of
    extension included, so cut endpoints resolve through it),
    ``images`` maps it to that vertex's home image, and ``links`` are
    ``(atom_a, atom_b, extra)`` in-layer edges whose voltage is
    ``images[b] + extra - images[a]``. Vertex ids start at
    ``next_vertex``.

    Gauge: a point of extension or an atom-level interior atom keeps
    the layer's BFS-tree unwrap (the one cut voltages are computed
    with); a finite interior component is re-unwrapped as a molecule
    from its lowest-index atom, and its vertex image is the integer
    split of its centroid - the ``_unit_images`` convention.
    """
    frac = structure.frac_coords
    lattice_matrix = structure.lattice.matrix
    symbols = [site.specie.symbol for site in structure]

    poe_by_layer: dict[int, set[int]] = defaultdict(set)
    arms: dict[int, list[tuple[int, tuple[float, float, float]]]] = defaultdict(list)
    n_cuts: dict[int, int] = defaultdict(int)
    for u, v, offset in cuts:
        for atom, partner, sign in ((u, v, 1), (v, u, -1)):
            k = atom_to_unit[atom]
            if k not in layer_generators:
                continue
            poe_by_layer[k].add(atom)
            n_cuts[k] += 1
            delta = (frac[partner] + sign * np.asarray(offset, dtype=float)) - frac[
                atom
            ]
            midpoint = 0.5 * (delta @ lattice_matrix)
            arms[k].append(
                (atom, (float(midpoint[0]), float(midpoint[1]), float(midpoint[2])))
            )

    layers: list[LayerUnit] = []
    vertex_of: dict[int, int] = {}
    images: dict[int, np.ndarray] = {}
    positions: dict[int, np.ndarray] = {}  # atom -> unwrap used for links
    links: list[tuple[int, int, np.ndarray]] = []
    for k in sorted(layer_generators):
        unit = units[k]
        poe = sorted(poe_by_layer[k])
        if not poe:
            formula = {s: symbols.count(s) for s in sorted({symbols[i] for i in unit})}
            raise DeconstructionError(
                f"Building unit {formula} is a layer with no framework "
                "connections: a bare 2-periodic sheet, not a framework."
            )
        for atom in poe:
            vertex_of[atom] = next_vertex
            images[atom], _ = _split_image(frac[atom] + unwraps[k][atom])
            positions[atom] = unwraps[k][atom]
            next_vertex += 1

        interior = {i for i in unit if i not in poe_by_layer[k] and symbols[i] != "H"}
        sub = bonds.subgraph(interior)
        periodic_interior = False
        n_interior = 0
        for component in networkx.connected_components(sub):
            start = min(component)
            local = {start: np.asarray(unwraps[k][start], dtype=int)}
            stack = [start]
            finite = True
            while stack:
                a = stack.pop()
                for _, b, data in sub.edges(a, data=True):
                    image_b = local[a] + _bond_offset(a, b, data["to_jimage"])
                    if b not in local:
                        local[b] = image_b
                        stack.append(b)
                    elif not np.array_equal(local[b], image_b):
                        finite = False
            if finite:
                centroid = np.mean([frac[i] + local[i] for i in component], axis=0)
                image, _ = _split_image(centroid)
                for atom in component:
                    vertex_of[atom] = next_vertex
                    images[atom] = image
                    positions[atom] = local[atom]
                next_vertex += 1
                n_interior += 1
            else:
                periodic_interior = True
                for atom in sorted(component):
                    vertex_of[atom] = next_vertex
                    images[atom], _ = _split_image(frac[atom] + unwraps[k][atom])
                    positions[atom] = unwraps[k][atom]
                    next_vertex += 1
                    n_interior += 1

        internal: list[tuple[int, int, tuple[int, int, int]]] = []
        for u, v, data in bonds.subgraph(unit).edges(data=True):
            step = _bond_offset(u, v, data["to_jimage"])
            internal.append((u, v, (int(step[0]), int(step[1]), int(step[2]))))
            if u not in vertex_of or v not in vertex_of:
                continue  # a dropped (non-PoE) hydrogen
            extra = step + positions[u] - positions[v]
            voltage = images[v] + extra - images[u]
            if vertex_of[u] == vertex_of[v] and not voltage.any():
                continue  # inside one collapsed component
            links.append((u, v, extra))

        generators = np.asarray(layer_generators[k], dtype=int)
        in_plane = generators @ lattice_matrix
        normal = np.cross(in_plane[0], in_plane[1])
        normal = normal / np.linalg.norm(normal)
        g0, g1 = (tuple(int(x) for x in row) for row in generators)
        layers.append(
            LayerUnit(
                atom_indices=sorted(unit),
                normal=normal,
                generators=(g0, g1),  # type: ignore[arg-type]
                in_plane_lattice=in_plane,
                area=float(np.linalg.norm(np.cross(in_plane[0], in_plane[1]))),
                poe_indices=poe,
                n_connections=n_cuts[k],
                cut_vectors=sorted(arms[k]),
                internal_bonds=sorted(internal),
                n_interior_vertices=n_interior,
                periodic_interior=periodic_interior,
            )
        )
    return layers, vertex_of, images, links
