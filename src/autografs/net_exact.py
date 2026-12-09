"""
Exact isomorphism of periodic nets given as labelled quotient graphs.

``autografs.net.identify_net`` matches nets by coordination-sequence
signatures, which are an invariant, not a proof: two different nets
sharing every coordination sequence would collide. This module decides
the question exactly for *stable* nets, by the method behind Systre
(Delgado-Friedrichs & O'Keeffe, Acta Cryst. A59, 351-360 (2003)):

1. **Reduction to a connected d-periodic net.** The quotient graph's
   vertices are gauged along a spanning tree so tree edges carry zero
   voltage; the remaining voltages generate the cycle lattice, whose
   integer basis (rank d = 1, 2 or 3) re-expresses every voltage in
   Z^d. The result describes one connected component of the periodic
   graph, whatever cell, basis or gauge the input used - so a layer net
   written in a 3D cell is a 2-periodic net, and a k-fold interpenetrated
   quotient is compared as its (single, repeated) component.
2. **Barycentric placement.** Every vertex is placed at the centroid of
   its neighbours (exact rational arithmetic; the placement is unique up
   to an affine map). If two vertices of the periodic graph land on the
   same point the net is *unstable* and no conclusion is drawn: such a
   pair is reported as undecided (None), never as a match.
3. **Affine search.** For stable nets every isomorphism is induced by
   an affine map of the placements (the placement is canonical up to
   affine maps, and a stable vertex is identified by its position). A
   base vertex and a small tree of edges spanning R^d are mapped onto
   every compatible image in the other net (pruned by coordination
   sequences); each image fixes one candidate map x -> Mx + c, which is
   then verified exactly: every vertex must land on a vertex and its
   edge vectors, pushed through M, must equal the image vertex's edge
   vectors. Checking this over one representative per coset of the
   translations M carries onto translations covers the whole infinite
   graph, and an injective, neighbourhood-preserving map of a connected
   net onto a connected net is a bijection - so a verified candidate is
   a proof of isomorphism, and exhausting the candidates proves there
   is none.

Nothing here depends on the cell either side is written in: the map M
need not be unimodular, so a net and any of its supercells (a
conventional against a primitive blueprint, or a deconstruction in its
CIF's P1 cell) compare correctly.

>>> nets_isomorphic(topology_quotient_edges(a), topology_quotient_edges(b))
True                      # or False, or None when either net is unstable

1-coordinated vertices sit on their neighbour in any barycentric
placement, so graphs carrying caps are unstable as given; prune them
first with ``autografs.net.contract_quotient_edges`` (which
``identify_net(..., exact=True)`` does at each matching tier).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from autografs.net import SIGNATURE_SHELLS, coordination_sequences

if TYPE_CHECKING:
    from autografs.net import Edge

__all__ = [
    "PeriodicNet",
    "periodic_net",
    "nets_isomorphic",
]

Vec = tuple[Fraction, ...]
IntVec = tuple[int, ...]

# float placements are rationalised with denominators up to this bound
# and then checked exactly; a failed check falls back to exact
# elimination, so the bound affects speed only, never the answer
_RATIONALISE_DENOMINATOR = 10**6


class _Undecided(Exception):
    """The net cannot be compared exactly (unstable, not periodic...)."""


@dataclass(frozen=True)
class PeriodicNet:
    """A connected d-periodic net with its barycentric placement.

    Attributes
    ----------
    dimension : int
        Periodicity d of the connected component (rank of the cycle
        lattice).
    vertices : tuple[int, ...]
        Quotient vertex ids (those of the input edge multiset).
    adjacency : dict[int, list[tuple[int, IntVec]]]
        Half-edges in the reduced basis: vertex -> (neighbour, voltage
        in Z^d) once per edge end.
    positions : dict[int, Vec]
        Exact barycentric position of each vertex's representative,
        in lattice coordinates of the reduced basis (Z^d translations).
    stable : bool
        True when no two vertices of the periodic graph share a
        position.
    """

    dimension: int
    vertices: tuple[int, ...]
    adjacency: dict[int, list[tuple[int, IntVec]]]
    positions: dict[int, Vec]
    stable: bool


# ---------------------------------------------------------------------
# exact integer / rational linear algebra helpers
# ---------------------------------------------------------------------


def _row_echelon_basis(rows: list[list[int]]) -> list[list[int]]:
    """Integer row-echelon basis of the lattice spanned by ``rows``.

    Unimodular row operations (Euclid on each pivot column), so the
    returned rows span exactly the same lattice; zero rows dropped.
    """
    rows = [list(r) for r in rows if any(r)]
    if not rows:
        return []
    ncols = len(rows[0])
    basis: list[list[int]] = []
    col = 0
    while rows and col < ncols:
        active = [r for r in rows if r[col] != 0]
        rest = [r for r in rows if r[col] == 0]
        while len(active) > 1:
            active.sort(key=lambda r: abs(r[col]))
            pivot = active[0]
            reduced = [pivot]
            for r in active[1:]:
                q = r[col] // pivot[col]
                new = [x - q * y for x, y in zip(r, pivot, strict=True)]
                if new[col] != 0:
                    reduced.append(new)
                elif any(new):
                    rest.append(new)
            active = reduced
        if active:
            pivot = active[0]
            if pivot[col] < 0:
                pivot = [-x for x in pivot]
            basis.append(pivot)
        rows = [r for r in rest if any(r)]
        col += 1
    return basis


def _coordinates_in(basis: list[list[int]], vector: IntVec) -> IntVec:
    """Integer coordinates of ``vector`` in a row-echelon basis."""
    remaining = list(vector)
    coords = []
    for row in basis:
        col = next(i for i, x in enumerate(row) if x != 0)
        q, r = divmod(remaining[col], row[col])
        if r:
            raise ValueError("vector outside the lattice")
        coords.append(q)
        remaining = [x - q * y for x, y in zip(remaining, row, strict=True)]
    if any(remaining):
        raise ValueError("vector outside the lattice")
    return tuple(coords)


def _solve_exact(
    matrix: list[dict[int, Fraction]], rhs: list[list[Fraction]], size: int
) -> list[list[Fraction]]:
    """Solve a nonsingular sparse system exactly (Gauss-Jordan).

    ``matrix`` rows are {column: value} dicts; ``rhs`` one list per
    row. Returns the solution, one list per unknown.
    """
    rows = [(dict(m), list(b)) for m, b in zip(matrix, rhs, strict=True)]
    pivots: dict[int, tuple[dict[int, Fraction], list[Fraction]]] = {}
    for col in range(size):
        candidates = [i for i, (m, _) in enumerate(rows) if m.get(col)]
        if not candidates:
            raise _Undecided("singular barycentric system")
        best = min(candidates, key=lambda i: len(rows[i][0]))
        prow, pb = rows.pop(best)
        inv = 1 / prow[col]
        prow = {k: v * inv for k, v in prow.items()}
        pb = [v * inv for v in pb]
        for i, (m, b) in enumerate(rows):
            factor = m.get(col)
            if factor:
                for k, v in prow.items():
                    value = m.get(k, Fraction(0)) - factor * v
                    if value:
                        m[k] = value
                    else:
                        m.pop(k, None)
                rows[i] = (m, [x - factor * y for x, y in zip(b, pb, strict=True)])
        pivots[col] = (prow, pb)
    solution: list[list[Fraction]] = [[] for _ in range(size)]
    for col in reversed(range(size)):
        prow, pb = pivots[col]
        values = list(pb)
        for k, v in prow.items():
            if k != col:
                values = [x - v * y for x, y in zip(values, solution[k], strict=True)]
        solution[col] = values
    return solution


def _frac_part(vec: Vec) -> Vec:
    return tuple(x - math.floor(x) for x in vec)


def _sub(a: Vec, b: Vec) -> Vec:
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _matvec(matrix: list[list[Fraction]], vec: tuple[Fraction | int, ...]) -> Vec:
    return tuple(
        sum((m * v for m, v in zip(row, vec, strict=True)), Fraction(0))
        for row in matrix
    )


def _inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]] | None:
    """Exact inverse of a small square matrix, None when singular."""
    n = len(matrix)
    aug = [
        list(row) + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        inv = 1 / aug[col][col]
        aug[col] = [x * inv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[col], strict=True)]
    return [row[n:] for row in aug]


def _determinant(matrix: list[list[Fraction]]) -> Fraction:
    n = len(matrix)
    m = [list(row) for row in matrix]
    det = Fraction(1)
    for col in range(n):
        pivot = next((r for r in range(col, n) if m[r][col] != 0), None)
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
            det = -det
        det *= m[col][col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return det


def _rank(vectors: list[Vec]) -> int:
    rows = [list(v) for v in vectors]
    rank = 0
    ncols = len(rows[0]) if rows else 0
    for col in range(ncols):
        pivot = next((r for r in range(rank, len(rows)) if rows[r][col] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][col] != 0:
                f = rows[r][col] / rows[rank][col]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[rank], strict=True)]
        rank += 1
    return rank


# ---------------------------------------------------------------------
# reduction and placement
# ---------------------------------------------------------------------


def _half_edges(edges: Counter[Edge]) -> dict[int, list[tuple[int, IntVec]]]:
    adjacency: dict[int, list[tuple[int, IntVec]]] = defaultdict(list)
    for (a, b, voltage), multiplicity in edges.items():
        v = tuple(int(x) for x in voltage)
        neg = tuple(-x for x in v)
        for _ in range(int(multiplicity)):
            adjacency[a].append((b, v))
            adjacency[b].append((a, neg))
    return dict(adjacency)


def _barycentric(
    vertices: list[int], adjacency: dict[int, list[tuple[int, IntVec]]], dim: int
) -> dict[int, Vec]:
    """Exact barycentric placement, first vertex at the origin.

    Solves deg(v) x_v - sum_w x_w = sum t over v's half-edges. A float
    solve rationalised and checked exactly is tried first; any failure
    of the check falls back to exact sparse elimination.
    """
    index = {v: i for i, v in enumerate(vertices)}
    n = len(vertices)
    if n == 1:
        return {vertices[0]: tuple(Fraction(0) for _ in range(dim))}
    lap = np.zeros((n, n))
    rhs = np.zeros((n, dim))
    for v, halves in adjacency.items():
        i = index[v]
        for w, t in halves:
            lap[i, i] += 1
            lap[i, index[w]] -= 1
            rhs[i] += t
    reduced = lap[1:, 1:]
    try:
        approx = np.linalg.solve(reduced, rhs[1:])
    except np.linalg.LinAlgError:
        approx = None
    if approx is not None and np.all(np.isfinite(approx)):
        positions = {vertices[0]: tuple(Fraction(0) for _ in range(dim))}
        for k, v in enumerate(vertices[1:]):
            positions[v] = tuple(
                Fraction(float(x)).limit_denominator(_RATIONALISE_DENOMINATOR)
                for x in approx[k]
            )
        if _is_barycentric(positions, adjacency, dim):
            return positions
    matrix: list[dict[int, Fraction]] = []
    exact_rhs: list[list[Fraction]] = []
    for v in vertices[1:]:
        row: dict[int, Fraction] = defaultdict(Fraction)
        b = [Fraction(0)] * dim
        for w, t in adjacency[v]:
            row[index[v] - 1] += 1
            if index[w] != 0:
                row[index[w] - 1] -= 1
            b = [x + y for x, y in zip(b, t, strict=True)]
        matrix.append({k: val for k, val in row.items() if val})
        exact_rhs.append(b)
    solution = _solve_exact(matrix, exact_rhs, n - 1)
    positions = {vertices[0]: tuple(Fraction(0) for _ in range(dim))}
    for k, v in enumerate(vertices[1:]):
        positions[v] = tuple(solution[k])
    if not _is_barycentric(positions, adjacency, dim):  # pragma: no cover
        raise _Undecided("barycentric solve failed its exact check")
    return positions


def _is_barycentric(
    positions: dict[int, Vec], adjacency: dict[int, list[tuple[int, IntVec]]], dim: int
) -> bool:
    for v, halves in adjacency.items():
        total = [Fraction(0)] * dim
        for w, t in halves:
            total = [
                s + pw + tw - pv
                for s, pw, tw, pv in zip(
                    total, positions[w], t, positions[v], strict=True
                )
            ]
        if any(total):
            return False
    return True


def periodic_net(edges: Counter[Edge]) -> PeriodicNet:
    """Reduce a quotient edge multiset to a connected periodic net.

    Gauges the vertices along a BFS spanning tree, re-expresses the
    remaining voltages in an integer basis of the cycle lattice and
    computes the exact barycentric placement (see module docstring).

    Parameters
    ----------
    edges : Counter[Edge]
        Labelled quotient graph (``autografs.net`` edge form).

    Returns
    -------
    PeriodicNet

    Raises
    ------
    ValueError
        If the quotient graph is empty, disconnected, or its cycle
        lattice is trivial (a finite graph, not a net).
    """
    adjacency = _half_edges(edges)
    if not adjacency:
        raise ValueError("empty quotient graph")
    vertices = sorted(adjacency)
    root = vertices[0]
    width = len(next(iter(edges))[2])
    shift: dict[int, IntVec] = {root: tuple(0 for _ in range(width))}
    order = [root]
    for v in order:
        for w, t in adjacency[v]:
            if w not in shift:
                shift[w] = tuple(a + b for a, b in zip(shift[v], t, strict=True))
                order.append(w)
    if len(shift) != len(vertices):
        raise ValueError("quotient graph is disconnected")
    gauged: dict[int, list[tuple[int, IntVec]]] = {
        v: [
            (w, tuple(a + b - c for a, b, c in zip(t, shift[v], shift[w], strict=True)))
            for w, t in halves
        ]
        for v, halves in adjacency.items()
    }
    generators = [list(t) for halves in gauged.values() for _, t in halves if any(t)]
    basis = _row_echelon_basis(generators)
    dim = len(basis)
    if dim == 0:
        raise ValueError("quotient graph has no periodicity (finite graph)")
    reduced = {
        v: [(w, _coordinates_in(basis, t)) for w, t in halves]
        for v, halves in gauged.items()
    }
    positions = _barycentric(order, reduced, dim)
    seen = {_frac_part(positions[v]) for v in vertices}
    return PeriodicNet(
        dimension=dim,
        vertices=tuple(vertices),
        adjacency=reduced,
        positions=positions,
        stable=len(seen) == len(vertices),
    )


# ---------------------------------------------------------------------
# isomorphism search
# ---------------------------------------------------------------------


def _edge_vectors(net: PeriodicNet) -> dict[int, Counter[Vec]]:
    return {
        v: Counter(
            tuple(
                pw + tw - pv
                for pw, tw, pv in zip(
                    net.positions[w], t, net.positions[v], strict=True
                )
            )
            for w, t in halves
        )
        for v, halves in net.adjacency.items()
    }


_TreeNode = tuple[int, int, Vec]


def _spanning_tree(
    net: PeriodicNet, base: int
) -> tuple[list[_TreeNode], list[int]] | None:
    """A small tree of lifted vertices from ``base`` spanning R^d.

    Returns BFS-ordered nodes (parent node index, quotient vertex,
    position); node 0 is the base (parent -1). The tree is the union
    of the BFS paths to d vertices whose offsets from the base are
    linearly independent.
    """
    d = net.dimension
    origin = net.positions[base]
    nodes: list[tuple[int, int, Vec]] = [(-1, base, origin)]
    seen = {origin}
    chosen: list[int] = []
    offsets: list[Vec] = []
    head = 0
    while head < len(nodes) and len(chosen) < d:
        _, v, pos = nodes[head]
        for w, t in net.adjacency[v]:
            p = tuple(
                a + b - c + e
                for a, b, c, e in zip(
                    net.positions[w], t, net.positions[v], pos, strict=True
                )
            )
            if p in seen:
                continue
            seen.add(p)
            nodes.append((head, w, p))
            offset = _sub(p, origin)
            if _rank([*offsets, offset]) > len(offsets):
                offsets.append(offset)
                chosen.append(len(nodes) - 1)
                if len(chosen) == d:
                    break
        head += 1
    if len(chosen) < d:  # pragma: no cover - a connected net spans R^d
        return None
    keep: set[int] = set()
    for idx in chosen:
        while idx != -1 and idx not in keep:
            keep.add(idx)
            idx = nodes[idx][0]
    renumber = {old: new for new, old in enumerate(sorted(keep))}
    tree = [
        (renumber[nodes[i][0]] if nodes[i][0] != -1 else -1, nodes[i][1], nodes[i][2])
        for i in sorted(keep)
    ]
    return tree, [renumber[i] for i in chosen]


def _coset_representatives(matrix: list[list[Fraction]], dim: int) -> list[IntVec]:
    """One t per class of Z^d modulo {t : M t in Z^d}.

    t and t' are equivalent exactly when frac(M t) == frac(M t'), so a
    closure of the unit steps over that key enumerates the classes.
    """
    zero: IntVec = tuple(0 for _ in range(dim))
    reps = {_frac_part(_matvec(matrix, zero)): zero}
    queue = [zero]
    for t in queue:
        for i in range(dim):
            step = tuple(x + (1 if j == i else 0) for j, x in enumerate(t))
            key = _frac_part(_matvec(matrix, step))
            if key not in reps:
                reps[key] = step
                queue.append(step)
    return list(reps.values())


def _verify(
    a: PeriodicNet,
    b: PeriodicNet,
    matrix: list[list[Fraction]],
    offset: Vec,
    vectors_a: dict[int, Counter[Vec]],
    vectors_b: dict[int, Counter[Vec]],
    lookup_b: dict[Vec, int],
) -> bool:
    """Is x -> matrix @ x + offset an isomorphism from a onto b?"""
    mapped_vectors = {
        v: Counter({_matvec(matrix, vec): n for vec, n in counts.items()})
        for v, counts in vectors_a.items()
    }
    for rep in _coset_representatives(matrix, a.dimension):
        for v in a.vertices:
            x = tuple(p + r for p, r in zip(a.positions[v], rep, strict=True))
            y = tuple(m + o for m, o in zip(_matvec(matrix, x), offset, strict=True))
            w = lookup_b.get(_frac_part(y))
            if w is None or mapped_vectors[v] != vectors_b[w]:
                return False
    return True


def _isomorphic(a: PeriodicNet, b: PeriodicNet, cs_a: dict, cs_b: dict) -> bool:
    vectors_a = _edge_vectors(a)
    vectors_b = _edge_vectors(b)
    lookup_b = {_frac_part(b.positions[w]): w for w in b.vertices}
    density = Fraction(len(a.vertices), len(b.vertices))
    classes_a = Counter(cs_a[v] for v in a.vertices)
    base = min(a.vertices, key=lambda v: (classes_a[cs_a[v]], v))
    tree = _spanning_tree(a, base)
    if tree is None:  # pragma: no cover
        return False
    nodes, chosen = tree
    origin_a = a.positions[base]
    delta_a = [list(_sub(nodes[i][2], origin_a)) for i in chosen]
    # columns of delta_a^T are the spanning offsets
    inv_a = _inverse(
        [[delta_a[j][i] for j in range(len(chosen))] for i in range(a.dimension)]
    )
    if inv_a is None:  # pragma: no cover
        return False
    tried: set[tuple[tuple[Fraction, ...], ...]] = set()

    def candidates(images: list[tuple[int, Vec]], used: set[Vec]):
        k = len(images)
        if k == len(nodes):
            yield images
            return
        parent, quotient_vertex, _ = nodes[k]
        pw, ppos = images[parent]
        for w, t in b.adjacency[pw]:
            if cs_b[w] != cs_a[quotient_vertex]:
                continue
            p = tuple(
                x + y - z + e
                for x, y, z, e in zip(
                    b.positions[w], t, b.positions[pw], ppos, strict=True
                )
            )
            if p in used:
                continue
            used.add(p)
            yield from candidates([*images, (w, p)], used)
            used.discard(p)

    for w0 in b.vertices:
        if cs_b[w0] != cs_a[base]:
            continue
        origin_b = b.positions[w0]
        for images in candidates([(w0, origin_b)], {origin_b}):
            delta_b = [_sub(images[i][1], origin_b) for i in chosen]
            image_cols = [
                [delta_b[j][i] for j in range(len(chosen))] for i in range(b.dimension)
            ]
            matrix = [
                [
                    sum(
                        (image_cols[r][k] * inv_a[k][c] for k in range(len(chosen))),
                        Fraction(0),
                    )
                    for c in range(a.dimension)
                ]
                for r in range(b.dimension)
            ]
            if abs(_determinant(matrix)) != density:
                continue
            offset = _sub(origin_b, _matvec(matrix, origin_a))
            key = (*(tuple(row) for row in matrix), _frac_part(offset))
            if key in tried:
                continue
            tried.add(key)
            if _verify(a, b, matrix, offset, vectors_a, vectors_b, lookup_b):
                return True
    return False


def _reduced_cs_multiset(cs: dict[int, tuple[int, ...]]) -> tuple:
    counts = Counter(cs.values())
    divisor = math.gcd(*counts.values())
    return tuple(sorted((seq, n // divisor) for seq, n in counts.items()))


def nets_isomorphic(
    edges_a: Counter[Edge], edges_b: Counter[Edge], shells: int = SIGNATURE_SHELLS
) -> bool | None:
    """Exact isomorphism test of two periodic nets.

    Decides whether the connected periodic graphs described by two
    labelled quotient graphs are isomorphic, independently of the cell,
    lattice basis, vertex gauge and vertex numbering either is written
    in (see the module docstring for the method).

    Parameters
    ----------
    edges_a, edges_b : Counter[Edge]
        Labelled quotient graphs in ``autografs.net`` edge form. Each
        must be connected as a quotient graph; the comparison is of one
        connected component of each periodic graph (so the number of
        interpenetrating copies is not compared).
    shells : int, optional
        Coordination-sequence depth used to reject early and to prune
        the search. It never changes a True answer and never produces a
        wrong False (coordination sequences are invariants); it only
        changes how much work the exact search does.

    Returns
    -------
    bool or None
        True when an isomorphism was found and verified, False when
        none exists, None (undecided) when either net is unstable -
        two vertices of its periodic graph collide in the barycentric
        placement, where the affine method proves nothing - or a
        quotient is disconnected or not periodic.
    """
    try:
        net_a = periodic_net(edges_a)
        net_b = periodic_net(edges_b)
    except ValueError:
        return None
    if net_a.dimension != net_b.dimension:
        return False
    cs_a = coordination_sequences(edges_a, shells=shells)
    cs_b = coordination_sequences(edges_b, shells=shells)
    if _reduced_cs_multiset(cs_a) != _reduced_cs_multiset(cs_b):
        return False
    if not (net_a.stable and net_b.stable):
        return None
    return _isomorphic(net_a, net_b, cs_a, cs_b)
