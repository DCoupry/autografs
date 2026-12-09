"""
Geometric porosity descriptors for built frameworks.

For a generator of porous materials, the first questions about any
output are geometric: how dense is it, how much empty space does it
hold, how big is its largest cavity, and what is the widest probe that
can actually travel through it? This module answers them with a
periodic distance grid - ranking-quality numbers from pure geometry,
not a replacement for Zeo++-grade analysis.

All functions work on the vdW-surface convention: the distance field
d(p) is the distance from point p to the nearest atom's van der Waals
surface (negative inside an atom). A probe of radius r fits at p when
d(p) >= r.

- ``void_fraction``: fraction of the cell where a probe fits.
- ``largest_cavity_diameter`` (LCD): diameter of the largest sphere
  that fits anywhere in the structure.
- ``pore_limiting_diameter`` (PLD): diameter of the largest sphere
  that can percolate through the periodic structure - found by binary
  search over the grid with a wrap-detecting union-find.

Resolution is controlled by ``spacing`` (grid step in Angstrom):
smaller is more accurate and slower; the 0.4 A default resolves
typical MOF pores to a few tenths of an Angstrom.

Opt-in extras (none changes the three descriptors above):

- ``accessible_surface_area``: probe-centre surface area (default N2
  probe, 1.82 A), by deterministic sphere sampling of every atom's
  probe-expanded sphere; optionally only the part facing percolating
  channels (classified on the shared distance grid).
- ``accessible_volume``: probe-centre volume split into the part in
  percolating channels and the part in closed pockets.
- ``pore_size_distribution``: geometric (Gelb-Gubbins) PSD - each void
  point is assigned the diameter of the largest void sphere containing
  it, computed as a morphological granulometry on the shared grid.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from pymatgen.analysis.local_env import CovalentRadius
from pymatgen.core.periodic_table import Element
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from autografs.framework import Framework

__all__ = [
    "void_fraction",
    "largest_cavity_diameter",
    "pore_limiting_diameter",
    "porosity_report",
    "PorosityReport",
    "accessible_surface_area",
    "accessible_volume",
    "pore_size_distribution",
    "SurfaceArea",
    "PoreVolumes",
    "PoreSizeDistribution",
    "N2_PROBE_RADIUS",
]

logger = logging.getLogger(__name__)

DEFAULT_SPACING = 0.4

# elements without a tabulated vdW radius fall back to their covalent
# radius plus this pad (a typical covalent-to-vdW gap)
_VDW_FALLBACK_PAD = 0.8


def _vdw_radius(symbol: str) -> float:
    radius = Element(symbol).van_der_waals_radius
    if radius:
        return float(radius)
    return float(CovalentRadius.radius.get(symbol, 1.2) + _VDW_FALLBACK_PAD)


def _distance_grid(
    framework: Framework, spacing: float
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Distance from each grid point to the nearest vdW surface.

    Returns the (n1*n2*n3,) distance array (negative inside atoms) and
    the grid dimensions. Periodicity is handled by replicating atoms
    into the 27 neighboring images; one KD-tree per element keeps the
    per-element vdW offset exact.
    """
    cell = framework.cell
    a, b, c = framework.lattice.abc
    dims = (
        max(2, math.ceil(a / spacing)),
        max(2, math.ceil(b / spacing)),
        max(2, math.ceil(c / spacing)),
    )
    axes = [(np.arange(n) + 0.5) / n for n in dims]
    frac = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points = frac @ cell

    atom_frac = framework.cart_coords @ np.linalg.inv(cell) % 1.0
    shifts = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=float,
    )
    symbols = np.array(framework.symbols)
    distances = np.full(len(points), np.inf)
    for symbol in sorted(set(symbols)):
        element_frac = atom_frac[symbols == symbol]
        images = (element_frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        tree = cKDTree(images @ cell)
        raw, _ = tree.query(points)
        distances = np.minimum(distances, raw - _vdw_radius(symbol))
    return distances, dims


def void_fraction(
    framework: Framework,
    probe_radius: float = 0.0,
    spacing: float = DEFAULT_SPACING,
) -> float:
    """Fraction of the cell volume where a probe sphere fits.

    Parameters
    ----------
    framework : Framework
        The framework to analyze.
    probe_radius : float, optional
        Probe radius in Angstrom; 0.0 (default) gives the geometric
        void fraction outside the vdW surfaces. 1.2 approximates a
        helium probe, 1.86 nitrogen.
    spacing : float, optional
        Grid resolution in Angstrom.

    Returns
    -------
    float
        Accessible-volume fraction, in [0, 1].
    """
    distances, _ = _distance_grid(framework, spacing)
    return _void_fraction_from(distances, probe_radius)


def largest_cavity_diameter(
    framework: Framework, spacing: float = DEFAULT_SPACING
) -> float:
    """Diameter of the largest sphere fitting anywhere in the cell (LCD).

    Returns
    -------
    float
        The LCD in Angstrom; 0.0 when no grid point lies outside the
        vdW surfaces (a dense structure).
    """
    distances, _ = _distance_grid(framework, spacing)
    return _lcd_from(distances)


def pore_limiting_diameter(
    framework: Framework, spacing: float = DEFAULT_SPACING
) -> float:
    """Diameter of the largest sphere that can travel through the net (PLD).

    Binary-searches the probe radius: at each radius, the grid points
    with enough clearance form a graph (periodic 6-neighbor
    connectivity), and a wrap-detecting union-find checks whether any
    open component connects to its own periodic image - the definition
    of a percolating channel, in any direction.

    Returns
    -------
    float
        The PLD in Angstrom; 0.0 when not even a point probe
        percolates (a closed-pore or dense structure).
    """
    distances, dims = _distance_grid(framework, spacing)
    return _pld_from(distances, dims, spacing)


def _void_fraction_from(distances: np.ndarray, probe_radius: float) -> float:
    return float(np.count_nonzero(distances >= probe_radius) / len(distances))


def _lcd_from(distances: np.ndarray) -> float:
    return max(0.0, 2.0 * float(distances.max()))


def _pld_from(
    distances: np.ndarray, dims: tuple[int, int, int], spacing: float
) -> float:
    hi = float(distances.max())
    if hi <= 0.0 or not _percolates(distances >= 0.0, dims):
        return 0.0
    lo = 0.0
    # bisect until the radius bracket is far below the grid resolution
    while hi - lo > spacing / 8.0:
        mid = 0.5 * (lo + hi)
        if _percolates(distances >= mid, dims):
            lo = mid
        else:
            hi = mid
    return 2.0 * lo


@dataclass(frozen=True)
class PorosityReport:
    """The three geometric descriptors, from one shared distance grid.

    The trailing fields are filled only by ``porosity_report(...,
    extended=True)`` and stay None otherwise.
    """

    void_fraction: float
    largest_cavity_diameter: float
    pore_limiting_diameter: float
    surface_area: SurfaceArea | None = None
    accessible_surface_area: SurfaceArea | None = None
    pore_volumes: PoreVolumes | None = None
    pore_size_distribution: PoreSizeDistribution | None = None


def porosity_report(
    framework: Framework,
    probe_radius: float = 0.0,
    spacing: float = DEFAULT_SPACING,
    *,
    extended: bool = False,
    accessibility_probe_radius: float | None = None,
    samples_per_atom: int | None = None,
    bin_width: float | None = None,
) -> PorosityReport:
    """All three porosity descriptors of a framework, computed together.

    Building the periodic distance grid dominates the cost of every
    descriptor, and the individual functions each rebuild it - so the
    common "characterize this framework" call pattern pays for it three
    times. This computes the grid once. Values are identical to the
    individual functions at the same ``spacing``.

    With ``extended=True`` the report also carries the surface areas
    (total and channel-accessible), the accessible/pocket volume split
    and the pore size distribution, all from the same grid and equal to
    the individual functions at the same arguments.
    ``accessibility_probe_radius`` (default ``N2_PROBE_RADIUS``) is the
    probe for the surface and volume split; ``probe_radius`` keeps its
    meaning for ``void_fraction`` only.
    """
    distances, dims = _distance_grid(framework, spacing)
    if not extended:
        return PorosityReport(
            void_fraction=_void_fraction_from(distances, probe_radius),
            largest_cavity_diameter=_lcd_from(distances),
            pore_limiting_diameter=_pld_from(distances, dims, spacing),
        )
    probe = (
        N2_PROBE_RADIUS
        if accessibility_probe_radius is None
        else float(accessibility_probe_radius)
    )
    samples = DEFAULT_SURFACE_SAMPLES if samples_per_atom is None else samples_per_atom
    total, accessible = _surface_areas(framework, probe, samples, (distances, dims))
    return PorosityReport(
        void_fraction=_void_fraction_from(distances, probe_radius),
        largest_cavity_diameter=_lcd_from(distances),
        pore_limiting_diameter=_pld_from(distances, dims, spacing),
        surface_area=total,
        accessible_surface_area=accessible,
        pore_volumes=_pore_volumes_from(framework, distances, dims, probe),
        pore_size_distribution=_psd_from(
            framework, distances, dims, spacing if bin_width is None else bin_width
        ),
    )


def _percolates(open_mask: np.ndarray, dims: tuple[int, int, int]) -> bool:
    """Whether the open grid cells contain a periodically wrapping path.

    Two-stage quotient construction. ``scipy.ndimage.label`` first
    finds the NON-periodic connected components of the open cells (C
    speed, 6-connectivity - the same neighbor convention the previous
    per-cell Python union-find walked in ~10^5 iterations per call).
    Any two cells of one component are connected with zero net wrap, so
    each component contracts to a single vertex, and only the
    boundary-face edges (last slice -> first slice per axis, wrap +1 on
    that axis) remain. The wrap-tracking union-find then runs over
    those component-level edges - typically tens of vertices instead of
    the full grid. Joining two components that already share a root
    through an edge whose wrap disagrees with the recorded counts means
    a component connects to its own periodic image - a percolating
    channel, in any direction.
    """
    open_grid = open_mask.reshape(dims)
    labels, n_labels = ndimage.label(open_grid)
    if not n_labels:
        return False
    parent = list(range(n_labels + 1))
    wraps: list[tuple[int, int, int]] = [(0, 0, 0)] * (n_labels + 1)

    def find(node: int) -> tuple[int, tuple[int, int, int]]:
        # accumulate the wrap count along the chain to the root
        root = node
        w0 = w1 = w2 = 0
        while parent[root] != root:
            r0, r1, r2 = wraps[root]
            w0, w1, w2 = w0 + r0, w1 + r1, w2 + r2
            root = parent[root]
        # path compression, keeping every wrap count consistent
        current = node
        a0, a1, a2 = w0, w1, w2
        while parent[current] != root:
            following = parent[current]
            s0, s1, s2 = wraps[current]
            parent[current] = root
            wraps[current] = (a0, a1, a2)
            a0, a1, a2 = a0 - s0, a1 - s1, a2 - s2
            current = following
        return root, (w0, w1, w2)

    unit_steps = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for axis in range(3):
        last = labels[(slice(None),) * axis + (-1,)].ravel()
        first = labels[(slice(None),) * axis + (0,)].ravel()
        both_open = (last > 0) & (first > 0)
        pairs = np.unique(np.stack([last[both_open], first[both_open]], axis=1), axis=0)
        step = unit_steps[axis]
        for a, b in pairs.tolist():
            root_a, (a0, a1, a2) = find(a)
            root_b, (b0, b1, b2) = find(b)
            delta = (a0 + step[0] - b0, a1 + step[1] - b1, a2 + step[2] - b2)
            if root_a == root_b:
                if delta != (0, 0, 0):
                    return True
                continue
            # attach root_b under root_a with the consistent wrap count
            parent[root_b] = root_a
            wraps[root_b] = delta
    return False


# ----------------------------------------------------------------------
# opt-in extras: surface area, accessible/pocket volume, pore sizes
# ----------------------------------------------------------------------

# kinetic radius of N2 used by Zeo++'s ASA convention (Angstrom)
N2_PROBE_RADIUS = 1.82

# golden-spiral sample points per atom sphere for the surface area
DEFAULT_SURFACE_SAMPLES = 1000

# grams per atomic mass unit
_AMU_GRAMS = 1.66053906660e-24

# sample points per occlusion query batch (bounds peak memory)
_SURFACE_CHUNK = 200_000

# seed of the per-atom spiral orientations (results are reproducible)
_SURFACE_SEED = 20261209


@dataclass(frozen=True)
class SurfaceArea:
    """A probe-centre surface area.

    Attributes
    ----------
    probe_radius : float
        Probe radius in Angstrom.
    accessible_only : bool
        Whether only surface facing percolating channels was counted.
    area : float
        Surface area per unit cell, Angstrom^2.
    m2_per_g : float
        Gravimetric surface area.
    m2_per_cm3 : float
        Volumetric surface area.
    unresolved_area : float
        Angstrom^2 of sampled surface the grid could not classify as
        channel or pocket (no probe-open grid point near it - a sliver
        thinner than the grid). Excluded from ``area``; always 0.0 when
        ``accessible_only`` is False.
    """

    probe_radius: float
    accessible_only: bool
    area: float
    m2_per_g: float
    m2_per_cm3: float
    unresolved_area: float = 0.0


@dataclass(frozen=True)
class PoreVolumes:
    """Probe-centre volume split into channels and closed pockets.

    ``accessible_fraction + pocket_fraction`` equals
    ``void_fraction(probe_radius)`` at the same spacing, exactly: the
    same grid points, partitioned by whether their probe-open component
    percolates.
    """

    probe_radius: float
    accessible_fraction: float
    pocket_fraction: float
    accessible_cm3_per_g: float
    pocket_cm3_per_g: float


@dataclass(frozen=True)
class PoreSizeDistribution:
    """Geometric pore size distribution over the void (point-probe) space.

    Attributes
    ----------
    bin_edges : numpy.ndarray
        Diameter bin edges in Angstrom, ``len(volume_fraction) + 1``
        entries starting at 0.
    volume_fraction : numpy.ndarray
        Fraction of the CELL volume whose largest containing void
        sphere has a diameter in each bin.
    cumulative : numpy.ndarray
        Fraction of the VOID volume in pores of diameter >= each lower
        bin edge (1.0 at the first bin, non-increasing).
    void_fraction : float
        Total void fraction (``volume_fraction.sum()``).
    """

    bin_edges: np.ndarray
    volume_fraction: np.ndarray
    cumulative: np.ndarray
    void_fraction: float

    @property
    def dominant_diameter(self) -> float:
        """Centre of the most populated bin (0.0 when there is no void)."""
        if not self.volume_fraction.size or self.void_fraction == 0.0:
            return 0.0
        k = int(np.argmax(self.volume_fraction))
        return float(0.5 * (self.bin_edges[k] + self.bin_edges[k + 1]))


def _cell_heights(cell: np.ndarray) -> np.ndarray:
    """Perpendicular distance between opposite faces, per lattice axis."""
    volume = abs(float(np.linalg.det(cell)))
    return np.array(
        [
            volume / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3]))
            for i in range(3)
        ]
    )


def _image_shifts(cell: np.ndarray, reach: float) -> np.ndarray:
    """Every integer image shift needed to see ``reach`` Angstrom out."""
    n = [max(1, math.ceil(reach / h)) for h in _cell_heights(cell)]
    return np.array(
        [
            [i, j, k]
            for i in range(-n[0], n[0] + 1)
            for j in range(-n[1], n[1] + 1)
            for k in range(-n[2], n[2] + 1)
        ],
        dtype=float,
    )


def _sphere_points(n: int) -> np.ndarray:
    """``n`` near-uniform unit vectors on a golden spiral (deterministic)."""
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    rho = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    phi = k * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=1)


def _percolating_mask(open_mask: np.ndarray, dims: tuple[int, int, int]) -> np.ndarray:
    """Grid points whose open component connects to its own periodic image.

    The component-level version of ``_percolates``: same two-stage
    construction (non-periodic ``ndimage.label`` components, then a
    wrap-tracking union-find over boundary-face edges), but instead of
    stopping at the first wrapping cycle it runs to completion and
    flags every periodic component that holds one. Returns a flat
    boolean array aligned with ``open_mask``.
    """
    open_grid = open_mask.reshape(dims)
    labels, n_labels = ndimage.label(open_grid)
    if not n_labels:
        return np.zeros(open_mask.shape, dtype=bool)
    parent = list(range(n_labels + 1))
    wraps: list[tuple[int, int, int]] = [(0, 0, 0)] * (n_labels + 1)
    wrapping = [False] * (n_labels + 1)

    def find(node: int) -> tuple[int, tuple[int, int, int]]:
        root = node
        w0 = w1 = w2 = 0
        while parent[root] != root:
            r0, r1, r2 = wraps[root]
            w0, w1, w2 = w0 + r0, w1 + r1, w2 + r2
            root = parent[root]
        current = node
        a0, a1, a2 = w0, w1, w2
        while parent[current] != root:
            following = parent[current]
            s0, s1, s2 = wraps[current]
            parent[current] = root
            wraps[current] = (a0, a1, a2)
            a0, a1, a2 = a0 - s0, a1 - s1, a2 - s2
            current = following
        return root, (w0, w1, w2)

    unit_steps = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for axis in range(3):
        last = labels[(slice(None),) * axis + (-1,)].ravel()
        first = labels[(slice(None),) * axis + (0,)].ravel()
        both_open = (last > 0) & (first > 0)
        pairs = np.unique(np.stack([last[both_open], first[both_open]], axis=1), axis=0)
        step = unit_steps[axis]
        for a, b in pairs.tolist():
            root_a, (a0, a1, a2) = find(a)
            root_b, (b0, b1, b2) = find(b)
            delta = (a0 + step[0] - b0, a1 + step[1] - b1, a2 + step[2] - b2)
            if root_a == root_b:
                if delta != (0, 0, 0):
                    wrapping[root_a] = True
                continue
            parent[root_b] = root_a
            wraps[root_b] = delta
            wrapping[root_a] = wrapping[root_a] or wrapping[root_b]
    flags = np.array(
        [False] + [wrapping[find(label)[0]] for label in range(1, n_labels + 1)]
    )
    return np.asarray(flags[labels.ravel()])


def _mass_volume(framework: Framework) -> tuple[float, float]:
    """Cell mass in grams and cell volume in Angstrom^3."""
    grams = float(framework.structure.composition.weight) * _AMU_GRAMS
    return grams, abs(float(np.linalg.det(framework.cell)))


def _surface_areas(
    framework: Framework,
    probe_radius: float,
    samples_per_atom: int,
    grid: tuple[np.ndarray, tuple[int, int, int]] | None,
) -> tuple[SurfaceArea, SurfaceArea | None]:
    """Total and (when a grid is given) channel-accessible surface area.

    Each atom's sphere of radius vdW + probe is sampled with
    ``samples_per_atom`` golden-spiral points; a point counts when no
    other atom's expanded sphere contains it (strictly - the point lies
    exactly on its own sphere). The atom contributes
    4 pi (vdW + probe)^2 times its uncovered fraction. With a grid, each
    counted point is then classified by the grid point of largest
    clearance among the 27 nearest: in a percolating component
    (channel), in a closed one (pocket), or unresolved when that grid
    point is not probe-open.
    """
    if samples_per_atom < 1:
        raise ValueError("samples_per_atom must be positive")
    cell = framework.cell
    inverse = np.linalg.inv(cell)
    symbols = np.array(framework.symbols)
    radii = {symbol: _vdw_radius(symbol) + probe_radius for symbol in set(symbols)}
    atom_frac = framework.cart_coords @ inverse % 1.0
    atom_cart = atom_frac @ cell
    atom_radii = np.array([radii[symbol] for symbol in symbols])

    # occluders: every image an expanded sphere around a home atom can touch
    shifts = _image_shifts(cell, 2.0 * max(radii.values()))
    trees = {}
    for symbol in sorted(radii):
        element_frac = atom_frac[symbols == symbol]
        images = (element_frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        trees[symbol] = cKDTree(images @ cell)

    unit = _sphere_points(samples_per_atom)
    # one fixed-seed orientation of the spiral per atom: on a lattice of
    # equivalent atoms an identical spiral aliases (every atom's exposed
    # cap lands on the same samples, so the error never averages out;
    # measured +17% on a flat wall of 1 A-spaced atoms)
    quaternions = np.random.default_rng(_SURFACE_SEED).normal(size=(len(atom_cart), 4))
    rotations = Rotation.from_quat(quaternions).as_matrix().reshape(-1, 3, 3)
    classify = grid is not None
    if grid is not None:
        distances, dims = grid
        dims_array = np.array(dims)
        distance_grid = distances.reshape(dims)
        open_grid = distance_grid >= probe_radius
        channel_grid = _percolating_mask(distances >= probe_radius, dims).reshape(dims)
        offsets = np.array(
            [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
        )

    total = accessible = unresolved = 0.0
    atoms_per_chunk = max(1, _SURFACE_CHUNK // samples_per_atom)
    for start in range(0, len(atom_cart), atoms_per_chunk):
        stop = min(start + atoms_per_chunk, len(atom_cart))
        radius = atom_radii[start:stop]
        directions = np.einsum("aij,sj->asi", rotations[start:stop], unit)
        points = (
            atom_cart[start:stop, None, :] + radius[:, None, None] * directions
        ).reshape(-1, 3)
        free = np.ones(len(points), dtype=bool)
        for symbol, tree in trees.items():
            bound = radii[symbol]
            raw, _ = tree.query(points, distance_upper_bound=bound)
            free &= ~(raw < bound * (1.0 - 1e-9))
        weight = np.repeat(4.0 * math.pi * radius**2 / samples_per_atom, len(unit))
        total += float(weight[free].sum())
        if not classify:
            continue
        kept = points[free]
        kept_weight = weight[free]
        # grid point i sits at fractional (i + 0.5) / n
        nearest = np.rint((kept @ inverse) * dims_array - 0.5).astype(int)
        candidates = (nearest[:, None, :] + offsets[None, :, :]) % dims_array
        ci, cj, ck = candidates[..., 0], candidates[..., 1], candidates[..., 2]
        best = np.argmax(distance_grid[ci, cj, ck], axis=1)
        rows = np.arange(len(kept))
        bi, bj, bk = ci[rows, best], cj[rows, best], ck[rows, best]
        is_open = open_grid[bi, bj, bk]
        accessible += float(kept_weight[is_open & channel_grid[bi, bj, bk]].sum())
        unresolved += float(kept_weight[~is_open].sum())

    grams, volume = _mass_volume(framework)

    def wrap(area: float, accessible_only: bool, lost: float) -> SurfaceArea:
        return SurfaceArea(
            probe_radius=probe_radius,
            accessible_only=accessible_only,
            area=area,
            m2_per_g=area * 1e-20 / grams,
            m2_per_cm3=area * 1e4 / volume,
            unresolved_area=lost,
        )

    total_area = wrap(total, False, 0.0)
    if not classify:
        return total_area, None
    if unresolved:
        logger.debug("%.2f A^2 of surface left unclassified by the grid", unresolved)
    return total_area, wrap(accessible, True, unresolved)


def accessible_surface_area(
    framework: Framework,
    probe_radius: float = N2_PROBE_RADIUS,
    accessible_only: bool = False,
    samples_per_atom: int = DEFAULT_SURFACE_SAMPLES,
    spacing: float = DEFAULT_SPACING,
) -> SurfaceArea:
    """Probe-centre accessible surface area.

    The surface traced by the centre of a probe sphere rolled over the
    vdW spheres: the boundary of the union of spheres of radius
    vdW + probe, sampled with a deterministic golden spiral per atom
    (no randomness, so the number is reproducible).

    Parameters
    ----------
    framework : Framework
        The framework to analyze.
    probe_radius : float, optional
        Probe radius in Angstrom; default 1.82 (N2, Zeo++ convention).
    accessible_only : bool, optional
        Count only the surface facing channels that percolate through
        the periodic structure (Zeo++'s ASA), dropping closed pockets
        (Zeo++'s NASA). Needs the distance grid at ``spacing``; off by
        default, in which case the grid is never built.
    samples_per_atom : int, optional
        Sample points per atom sphere; exact on an unburied atom, and
        the discretization error on a partly buried one shrinks as the
        sample count grows.
    spacing : float, optional
        Grid resolution in Angstrom, used only by ``accessible_only``.

    Returns
    -------
    SurfaceArea
        Area per cell in Angstrom^2, plus m^2/g and m^2/cm^3.
    """
    grid = _distance_grid(framework, spacing) if accessible_only else None
    total, accessible = _surface_areas(framework, probe_radius, samples_per_atom, grid)
    return accessible if accessible is not None else total


def _pore_volumes_from(
    framework: Framework,
    distances: np.ndarray,
    dims: tuple[int, int, int],
    probe_radius: float,
) -> PoreVolumes:
    open_mask = distances >= probe_radius
    channel = _percolating_mask(open_mask, dims)
    n = len(distances)
    accessible_fraction = float(np.count_nonzero(channel) / n)
    pocket_fraction = float(np.count_nonzero(open_mask & ~channel) / n)
    grams, volume = _mass_volume(framework)
    cm3_per_g = volume * 1e-24 / grams
    return PoreVolumes(
        probe_radius=probe_radius,
        accessible_fraction=accessible_fraction,
        pocket_fraction=pocket_fraction,
        accessible_cm3_per_g=accessible_fraction * cm3_per_g,
        pocket_cm3_per_g=pocket_fraction * cm3_per_g,
    )


def accessible_volume(
    framework: Framework,
    probe_radius: float = N2_PROBE_RADIUS,
    spacing: float = DEFAULT_SPACING,
) -> PoreVolumes:
    """Probe-centre volume, split into percolating channels and pockets.

    The probe-centre volume is the region where the probe's centre
    fits (the ``void_fraction(probe_radius)`` region); a grid point is
    *accessible* when its open component percolates through the
    periodic structure and a *pocket* otherwise - a probe can occupy a
    pocket only if it was there to begin with.

    Parameters
    ----------
    framework : Framework
        The framework to analyze.
    probe_radius : float, optional
        Probe radius in Angstrom; default 1.82 (N2).
    spacing : float, optional
        Grid resolution in Angstrom.

    Returns
    -------
    PoreVolumes
        Fractions of the cell volume and the matching cm^3/g.
    """
    distances, dims = _distance_grid(framework, spacing)
    return _pore_volumes_from(framework, distances, dims, probe_radius)


def _psd_from(
    framework: Framework,
    distances: np.ndarray,
    dims: tuple[int, int, int],
    bin_width: float,
) -> PoreSizeDistribution:
    """Geometric PSD by granulometry on the distance grid.

    A void sphere of radius s >= r centred at x is the union of the
    radius-r spheres centred inside it, all of which fit too; so the
    region covered by void spheres of radius >= r is exactly the set of
    points within r of the probe-open set {d >= r} (a morphological
    opening). Sweeping r down over the bin edges assigns each void
    point the largest r covering it; KD-tree queries over the open grid
    points (with the periodic images that can reach the cell) do the
    dilation in any cell shape.
    """
    if bin_width <= 0.0:
        raise ValueError("bin_width must be positive")
    cell = framework.cell
    n_points = len(distances)
    void = distances >= 0.0
    half = 0.5 * bin_width
    top = float(distances.max())
    if top < 0.0:
        edges = np.array([0.0, bin_width])
        return PoreSizeDistribution(edges, np.zeros(1), np.zeros(1), 0.0)
    n_bins = int(math.floor(top / half + 1e-9)) + 1
    axes = [(np.arange(n) + 0.5) / n for n in dims]
    frac = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points = frac @ cell
    heights = _cell_heights(cell)

    level = np.zeros(n_points, dtype=int)  # bin index per void point
    pending = np.flatnonzero(void)
    for k in range(n_bins - 1, 0, -1):
        if not len(pending):
            break
        radius = k * half
        centres = frac[distances >= radius]
        margin = radius / heights
        n_img = np.ceil(margin).astype(int)
        blocks = []
        for i in range(-n_img[0], n_img[0] + 1):
            for j in range(-n_img[1], n_img[1] + 1):
                for m in range(-n_img[2], n_img[2] + 1):
                    shifted = centres + np.array([i, j, m], dtype=float)
                    inside = np.all(
                        (shifted > -margin) & (shifted < 1.0 + margin), axis=1
                    )
                    blocks.append(shifted[inside])
        tree = cKDTree(np.concatenate(blocks) @ cell)
        gap, _ = tree.query(points[pending], distance_upper_bound=radius * 1.000001)
        covered = gap <= radius * (1.0 + 1e-9)
        level[pending[covered]] = k
        pending = pending[~covered]

    volume_fraction = np.bincount(level[void], minlength=n_bins).astype(float)
    volume_fraction /= n_points
    edges = np.arange(n_bins + 1) * bin_width
    total = float(volume_fraction.sum())
    tail = np.cumsum(volume_fraction[::-1])[::-1]
    cumulative = tail / total if total > 0.0 else np.zeros(n_bins)
    return PoreSizeDistribution(edges, volume_fraction, cumulative, total)


def pore_size_distribution(
    framework: Framework,
    spacing: float = DEFAULT_SPACING,
    bin_width: float | None = None,
) -> PoreSizeDistribution:
    """Geometric pore size distribution (Gelb-Gubbins convention).

    Every point of the void (outside all vdW spheres) is assigned the
    diameter of the largest sphere that contains it and fits in the
    void; the distribution is the volume histogram of those diameters.
    The last populated bin holds the LCD; a slit pore of width w puts
    its volume at w.

    Parameters
    ----------
    framework : Framework
        The framework to analyze.
    spacing : float, optional
        Grid resolution in Angstrom.
    bin_width : float, optional
        Diameter bin width in Angstrom; defaults to ``spacing`` (finer
        bins than the grid resolve only grid noise).

    Returns
    -------
    PoreSizeDistribution
        Per-bin volume fractions and the cumulative void distribution.
    """
    distances, dims = _distance_grid(framework, spacing)
    width = spacing if bin_width is None else bin_width
    return _psd_from(framework, distances, dims, width)
