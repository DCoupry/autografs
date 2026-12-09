"""
Heterostructure stacking: two DIFFERENT 2D layers in one periodic cell.

``Framework.stack`` replicates one layer onto itself, so every stacking
mode shares the layer's own in-plane lattice. Two different layers
(say a square and a hexagonal COF, or the same net built from linkers
of different lengths) generally share no lattice at all; a periodic
heterobilayer needs a *common in-plane supercell* — integer supercells
``M_a`` of the bottom lattice and ``M_b`` of the (optionally rotated)
top lattice spanning the same parallelogram:

    M_a @ B_a  ==  M_b @ B_b @ R(angle) @ S

where ``S`` is a small residual strain. ``common_supercell`` finds the
smallest such pair by enumeration (coincidence vectors with integer
components up to ``max_index``, the same bounded search ``autografs.twist``
uses for moiré cells, here between two lattices at a FIXED relative
angle), keeps the bottom layer exact and absorbs the whole mismatch
into the top layer, whose in-plane map ``transform`` (rotation and
strain together) is reported with its largest principal-stretch
deviation from 1 as ``strain``.

The bilayer itself reuses the moiré machinery of ``autografs.twist``:
each layer is tiled into the common cell with its boundary-crossing
bonds rewired into the neighbouring copy (``_tiled_layer_graph``), and
the second layer is spliced in with its node ids, anchor tags and slot
ids offset past the first's (``_append_graph``). Layers are
van-der-Waals stacked: no interlayer bonds.

What is NOT modelled: the strain is a uniform affine map of the top
layer, so its bonds stretch by up to ``strain`` (relative); nothing
re-optimizes either layer, and no interlayer registry is searched — the
``offset`` is the caller's choice. Run ``Framework.relax`` (or
``min_contact``) on the result before trusting the interlayer geometry.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import networkx
import numpy as np

from autografs.exceptions import StackingError
from autografs.twist import (
    _append_graph,
    _supercell_translations,
    _tiled_layer_graph,
    _transformed_layer,
)

if TYPE_CHECKING:
    from autografs.framework import Framework

logger = logging.getLogger(__name__)

# shortest coincidence vectors kept for the pairwise basis search; the
# minimal-area cell's reduced basis is made of short vectors, and the
# pair count grows quadratically with this
MAX_COINCIDENCE_VECTORS = 600

# relative tolerance that counts as "exactly commensurate" in floats
EXACT_TOLERANCE = 1e-8


@dataclass(frozen=True, eq=False)
class HeteroCandidate:
    """A common in-plane supercell of two layer lattices.

    Attributes
    ----------
    supercell_a : np.ndarray
        (2, 2) integer matrix: rows are the common cell vectors in
        units of the bottom layer's in-plane cell vectors (exact).
    supercell_b : np.ndarray
        (2, 2) integer matrix: the same cell in units of the top
        layer's original (unrotated, unstrained) cell vectors.
    transform : np.ndarray
        (2, 2) in-plane map applied to the top layer (row-vector
        convention, ``xy' = xy @ transform``): the requested rotation
        composed with the residual strain that closes the coincidence.
    angle : float
        Rotation angle in degrees of the pure-rotation (polar) part of
        ``transform`` — the relative angle actually built.
    strain : float
        Largest principal-stretch deviation from 1 of ``transform``
        (0 for an exact coincidence).
    """

    supercell_a: np.ndarray = field(repr=False)
    supercell_b: np.ndarray = field(repr=False)
    transform: np.ndarray = field(repr=False)
    angle: float = 0.0
    strain: float = 0.0

    @property
    def n_cells_a(self) -> int:
        """Bottom-layer primitive cells in the common cell."""
        return int(round(abs(np.linalg.det(self.supercell_a))))

    @property
    def n_cells_b(self) -> int:
        """Top-layer primitive cells in the common cell."""
        return int(round(abs(np.linalg.det(self.supercell_b))))

    def __repr__(self) -> str:
        return (
            f"HeteroCandidate(n_cells=({self.n_cells_a}, {self.n_cells_b}), "
            f"angle={self.angle:.4f}, strain={self.strain:.2e})"
        )


def _rotation(angle: float) -> np.ndarray:
    """Counter-clockwise in-plane rotation, row-vector convention."""
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, s], [-s, c]])


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.asarray(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])


def _reduce(
    s: np.ndarray, ma: np.ndarray, mb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-reduce a 2D cell, applying the same unimodular steps to
    both integer supercell matrices; returns a right-handed basis."""
    s, ma, mb = s.copy(), ma.copy(), mb.copy()
    for _ in range(100):
        if np.linalg.norm(s[0]) > np.linalg.norm(s[1]):
            s, ma, mb = s[::-1].copy(), ma[::-1].copy(), mb[::-1].copy()
        mu = int(round(float(s[0] @ s[1]) / float(s[0] @ s[0])))
        if mu == 0:
            break
        s[1] -= mu * s[0]
        ma[1] -= mu * ma[0]
        mb[1] -= mu * mb[0]
    if _cross(s[0], s[1]) < 0:
        s[1], ma[1], mb[1] = -s[1], -ma[1], -mb[1]
    # cosmetic: point the first vector into the +x half-plane (a
    # half-turn keeps the handedness)
    if s[0, 0] < -1e-9 or (abs(s[0, 0]) <= 1e-9 and s[0, 1] < 0):
        s, ma, mb = -s, -ma, -mb
    return s, ma, mb


def common_supercell(
    cell_a: np.ndarray,
    cell_b: np.ndarray,
    angle: float = 0.0,
    max_index: int = 8,
    max_strain: float = 0.0,
    atoms: tuple[int, int] = (1, 1),
) -> HeteroCandidate | None:
    """The smallest common in-plane supercell of two layer lattices.

    Parameters
    ----------
    cell_a, cell_b : np.ndarray
        The bottom and top layer cells (3x3 slab convention, a and b
        spanning the plane) or bare (2, 2) in-plane bases.
    angle : float, optional
        Relative rotation of the top layer in degrees, by default 0.
    max_index : int, optional
        Coincidence vectors are searched with integer components up to
        this bound in each lattice, by default 8.
    max_strain : float, optional
        Largest admitted principal-stretch deviation of the top layer's
        transform, by default 0 (exact coincidences only).
    atoms : tuple[int, int], optional
        Atoms per primitive cell of each layer. The candidate with the
        fewest total atoms wins (then the least strain, then the most
        compact cell); with the default (1, 1) that is the fewest cells.

    Returns
    -------
    HeteroCandidate or None
        None when no coincidence exists within the search bounds.
    """
    basis_a = np.asarray(cell_a, dtype=float)[:2, :2]
    basis_b = np.asarray(cell_b, dtype=float)[:2, :2]
    rotated_b = basis_b @ _rotation(angle)
    tolerance = max(float(max_strain), EXACT_TOLERANCE)

    indices = np.array(
        [
            (i, j)
            for i in range(-max_index, max_index + 1)
            for j in range(-max_index, max_index + 1)
            if (i, j) != (0, 0)
        ],
        dtype=int,
    )
    vec_a = indices @ basis_a
    vec_b = indices @ rotated_b
    len_a = np.linalg.norm(vec_a, axis=1)
    mismatch = (
        np.linalg.norm(vec_a[:, None, :] - vec_b[None, :, :], axis=2) / len_a[:, None]
    )
    ia, ib = np.nonzero(mismatch <= tolerance)
    if len(ia) < 2:
        return None
    order = np.argsort(len_a[ia], kind="stable")[:MAX_COINCIDENCE_VECTORS]
    ia, ib = ia[order], ib[order]
    int_a, int_b = indices[ia], indices[ib]
    cart_a = vec_a[ia]

    p, q = np.triu_indices(len(ia), k=1)
    det_a = _cross(int_a[p], int_a[q])
    det_b = _cross(int_b[p], int_b[q])
    area = _cross(cart_a[p], cart_a[q])
    # independent in both lattices, and the same handedness in both
    # (a mismatched pair would need a reflection of the top layer)
    keep = (det_a != 0) & (det_b != 0)
    keep &= np.sign(area) == np.sign(_cross(int_b[p] @ basis_b, int_b[q] @ basis_b))
    if not keep.any():
        return None
    p, q = p[keep], q[keep]
    ma = np.stack([int_a[p], int_a[q]], axis=1).astype(float)
    mb = np.stack([int_b[p], int_b[q]], axis=1).astype(float)
    common = ma @ basis_a
    # the top-layer map that carries its M_b supercell onto the exact
    # common cell: M_b @ B_b @ T = M_a @ B_a
    transform = np.linalg.solve(mb @ basis_b, common)
    singulars = np.linalg.svd(transform, compute_uv=False)
    strain = np.abs(singulars - 1.0).max(axis=1)
    passing = strain <= tolerance
    if not passing.any():
        return None
    total = np.abs(det_a[keep]) * atoms[0] + np.abs(det_b[keep]) * atoms[1]
    longest = np.linalg.norm(common, axis=2).max(axis=1)
    candidates = np.nonzero(passing)[0]
    best = candidates[
        np.lexsort(
            (longest[candidates], np.round(strain[candidates], 12), total[candidates])
        )[0]
    ]
    s, sa, sb = _reduce(common[best], ma[best], mb[best])
    sa_int = np.rint(sa).astype(int)
    sb_int = np.rint(sb).astype(int)
    exact_common = sa_int.astype(float) @ basis_a
    final = np.linalg.solve(sb_int.astype(float) @ basis_b, exact_common)
    u_mat, values, vt_mat = np.linalg.svd(final)
    polar = u_mat @ vt_mat
    return HeteroCandidate(
        supercell_a=sa_int,
        supercell_b=sb_int,
        transform=final,
        angle=math.degrees(math.atan2(polar[0, 1], polar[0, 0])),
        strain=float(np.abs(values - 1.0).max()),
    )


def _mean_plane(framework: Framework) -> float:
    return float(np.mean(framework.cart_coords[:, 2]))


def _shifted_layer(framework: Framework, shift: np.ndarray) -> Framework:
    """A copy of a layer with every coordinate translated by ``shift``."""
    from autografs.framework import Framework as FrameworkCls

    graph = networkx.Graph(cell=framework.cell.copy())
    graph.graph.update(framework.graph.graph)
    for node in sorted(framework.graph):
        copied = dict(framework.graph.nodes[node])
        copied["coord"] = np.asarray(copied["coord"], dtype=float) + shift
        graph.add_node(node, **copied)
    graph.add_edges_from(framework.graph.edges(data=True))
    return FrameworkCls(graph, name=framework.name)


def heterostructure_bilayer(
    bottom: Framework,
    top: Framework,
    interlayer: float,
    angle: float = 0.0,
    offset: tuple[float, float] = (0.0, 0.0),
    max_strain: float = 0.0,
    max_index: int = 8,
    max_atoms: int = 20000,
) -> Framework:
    """A periodic bilayer of two different 2D layer frameworks.

    The bottom layer is kept exact; the top layer is rotated by
    ``angle`` and strained by the smallest map that makes the two
    lattices share a supercell (see ``common_supercell``). The built
    angle, residual strain and cells per layer are recorded on the
    result's graph as ``heterostack_angle``, ``heterostack_strain`` and
    ``heterostack_cells`` (``[bottom, top]``), all preserved by
    ``Framework.save``/``load`` and by ``supercell``.

    Parameters
    ----------
    bottom, top : Framework
        Flat layers in the padded-slab convention (as any 2D build).
        Both must already have passed ``Framework._require_layer_slab``.
    interlayer : float
        Spacing between the two layers' mean planes in Angstrom; c
        becomes ``2 * interlayer`` (an ...ABAB... stacking).
    angle : float, optional
        Relative rotation of the top layer in degrees, by default 0.
    offset : tuple[float, float], optional
        In-plane offset of the top layer in fractions of its own
        (rotated, strained) primitive cell, by default (0, 0). The
        interlayer registry is not optimized.
    max_strain : float, optional
        Largest principal-stretch deviation admitted on the top layer,
        by default 0 (exactly commensurate lattices only). Different
        layers rarely coincide exactly; a few percent is typical.
    max_index : int, optional
        Coincidence search bound, by default 8.
    max_atoms : int, optional
        Refuse common cells holding more atoms than this, by default
        20000.

    Returns
    -------
    Framework
        The heterobilayer; neither input is changed.

    Raises
    ------
    StackingError
        If no common supercell exists within the search bounds, or the
        smallest one exceeds ``max_atoms``.
    """
    from autografs.framework import Framework as FrameworkCls

    if interlayer <= 0:
        raise ValueError(f"Interlayer spacing must be positive, got {interlayer}.")
    candidate = common_supercell(
        bottom.cell,
        top.cell,
        angle=angle,
        max_index=max_index,
        max_strain=max_strain,
        atoms=(len(bottom), len(top)),
    )
    if candidate is None:
        raise StackingError(
            f"No common supercell of {bottom.name!r} and {top.name!r} at "
            f"{angle}° with max_index={max_index} and "
            f"max_strain={max_strain}; allow more strain or raise max_index."
        )
    n_total = candidate.n_cells_a * len(bottom) + candidate.n_cells_b * len(top)
    if n_total > max_atoms:
        raise StackingError(
            f"The smallest common supercell of {bottom.name!r} and "
            f"{top.name!r} holds {n_total} atoms (cap {max_atoms}); raise "
            "max_atoms to build it anyway, or allow more max_strain."
        )

    basis_a = bottom.cell[:2, :2]
    super2d = candidate.supercell_a.astype(float) @ basis_a
    new_cell = np.zeros((3, 3))
    new_cell[:2, :2] = super2d
    new_cell[2, 2] = 2.0 * interlayer

    combined = _tiled_layer_graph(
        bottom, _supercell_translations(basis_a, super2d), new_cell, 0.0
    )

    transformed = _transformed_layer(top, candidate.transform)
    top_basis = transformed.cell[:2, :2]
    shift = np.zeros(3)
    shift[:2] = np.asarray(offset, dtype=float) @ top_basis
    shift[2] = _mean_plane(bottom) - _mean_plane(top) + interlayer
    placed = _shifted_layer(transformed, shift)
    top_graph = _tiled_layer_graph(
        placed, _supercell_translations(top_basis, super2d), new_cell, 0.0
    )
    _append_graph(combined, top_graph)

    combined.graph["heterostack_angle"] = candidate.angle
    combined.graph["heterostack_strain"] = candidate.strain
    combined.graph["heterostack_cells"] = [candidate.n_cells_a, candidate.n_cells_b]
    result = FrameworkCls(combined, name=f"{bottom.name}_{top.name}_hetero")
    logger.info(
        f"Built heterobilayer {bottom.name!r}/{top.name!r}: "
        f"{candidate.n_cells_a}+{candidate.n_cells_b} cells, {n_total} atoms, "
        f"angle {candidate.angle:.4f}° (requested {angle}°), top-layer "
        f"strain {candidate.strain:.2e}."
    )
    return result
