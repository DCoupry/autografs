"""Analytic validation of the opt-in porosity extras.

Every case has a known answer: an isolated atom's probe-centre surface
is a sphere; two overlapping atoms leave the union of two spheres
(each loses one spherical cap); a dense periodic sheet of atoms is a
slit pore of known width whose probe-centre surface is two planes; a
spherical hole cut from a dense lattice is a closed pocket that no
probe can reach from outside; a cylindrical hole is a channel.
"""

import math

import networkx
import numpy as np
import pytest

from autografs import porosity
from autografs.framework import Framework

N2 = porosity.N2_PROBE_RADIUS
R_AR = porosity._vdw_radius("Ar")
R_H = porosity._vdw_radius("H")


def _framework(symbols, coords, cell):
    graph = networkx.Graph(cell=np.asarray(cell, dtype=float))
    for i, (symbol, coord) in enumerate(zip(symbols, coords, strict=True)):
        graph.add_node(
            i,
            symbol=symbol,
            coord=np.asarray(coord, dtype=float),
            tag=0,
            ufftype="H_",
        )
    return Framework(graph, name="synthetic")


@pytest.fixture(scope="module")
def lone_atom():
    return _framework(["Ar"], [[15.0, 15.0, 15.0]], np.eye(3) * 30.0)


# slit: a square sheet of H at 0.5 A pitch (vdW surface flat to 0.06 A)
SLIT_A = 6.0
SLIT_C = 14.0
SLIT_WIDTH = SLIT_C - 2.0 * R_H


@pytest.fixture(scope="module")
def slit():
    xs = np.arange(0.0, SLIT_A, 0.5)
    coords = [[x, y, 0.0] for x in xs for y in xs]
    return _framework(["H"] * len(coords), coords, np.diag([SLIT_A, SLIT_A, SLIT_C]))


def _dense_lattice():
    axis = np.arange(0.0, 12.0, 1.0)
    return np.array([[x, y, z] for x in axis for y in axis for z in axis])


@pytest.fixture(scope="module")
def pocket():
    """A 5 A-radius spherical hole in a dense 1 A cubic H lattice."""
    points = _dense_lattice()
    kept = points[np.linalg.norm(points - 6.0, axis=1) >= 5.0]
    return _framework(["H"] * len(kept), kept, np.eye(3) * 12.0)


@pytest.fixture(scope="module")
def cylinder():
    """A 4 A-radius channel along c through the same dense lattice."""
    points = _dense_lattice()
    kept = points[np.linalg.norm(points[:, :2] - 6.0, axis=1) >= 4.0]
    return _framework(["H"] * len(kept), kept, np.eye(3) * 12.0)


class TestSurfaceArea:
    def test_lone_atom_is_a_sphere(self, lone_atom):
        result = porosity.accessible_surface_area(lone_atom)
        expected = 4.0 * math.pi * (R_AR + N2) ** 2
        assert result.area == pytest.approx(expected, rel=1e-9)
        assert result.probe_radius == N2
        assert not result.accessible_only

    def test_units(self, lone_atom):
        result = porosity.accessible_surface_area(lone_atom)
        grams = lone_atom.structure.composition.weight * 1.66053906660e-24
        assert result.m2_per_g == pytest.approx(result.area * 1e-20 / grams)
        assert result.m2_per_cm3 == pytest.approx(result.area * 1e4 / 30.0**3)

    def test_lone_atom_surface_is_all_channel(self, lone_atom):
        total = porosity.accessible_surface_area(lone_atom)
        reached = porosity.accessible_surface_area(lone_atom, accessible_only=True)
        assert reached.accessible_only
        assert reached.area == pytest.approx(total.area, rel=1e-9)
        assert reached.unresolved_area == 0.0

    def test_two_overlapping_atoms_lose_one_cap_each(self):
        separation = 2.0
        pair = _framework(
            ["Ar", "Ar"],
            [[15.0, 15.0, 15.0], [15.0 + separation, 15.0, 15.0]],
            np.eye(3) * 30.0,
        )
        radius = R_AR + N2
        cap = 2.0 * math.pi * radius * (radius - separation / 2.0)
        expected = 2.0 * (4.0 * math.pi * radius**2 - cap)
        area = porosity.accessible_surface_area(pair, samples_per_atom=4000).area
        assert area == pytest.approx(expected, rel=0.005)

    def test_slit_surface_is_two_planes(self, slit):
        # each sheet atom exposes a ~0.5 A^2 cap: the sampling error is
        # a few percent at 1000 points and shrinks with more
        planes = 2.0 * SLIT_A * SLIT_A
        coarse = porosity.accessible_surface_area(slit).area
        fine = porosity.accessible_surface_area(slit, samples_per_atom=8000).area
        assert coarse == pytest.approx(planes, rel=0.05)
        assert fine == pytest.approx(planes, rel=0.02)

    def test_pocket_surface_is_not_accessible(self, pocket):
        total = porosity.accessible_surface_area(pocket, spacing=0.3)
        reached = porosity.accessible_surface_area(
            pocket, accessible_only=True, spacing=0.3
        )
        assert total.area > 0.0
        assert reached.area == 0.0

    def test_cylinder_surface_is_accessible(self, cylinder):
        total = porosity.accessible_surface_area(cylinder, spacing=0.3)
        reached = porosity.accessible_surface_area(
            cylinder, accessible_only=True, spacing=0.3
        )
        assert total.area > 0.0
        assert reached.area + reached.unresolved_area == pytest.approx(total.area)
        assert reached.unresolved_area < 0.02 * total.area

    def test_rejects_nonpositive_samples(self, lone_atom):
        with pytest.raises(ValueError):
            porosity.accessible_surface_area(lone_atom, samples_per_atom=0)


class TestPoreVolumes:
    def test_split_sums_to_void_fraction(self, slit, pocket):
        for framework in (slit, pocket):
            volumes = porosity.accessible_volume(framework, spacing=0.3)
            void = porosity.void_fraction(framework, probe_radius=N2, spacing=0.3)
            total = volumes.accessible_fraction + volumes.pocket_fraction
            assert total == pytest.approx(void, abs=1e-12)

    def test_slit_is_all_channel(self, slit):
        spacing = 0.25
        volumes = porosity.accessible_volume(slit, spacing=spacing)
        assert volumes.pocket_fraction == 0.0
        # probe centres fit between the planes z = +-(R_H + N2)
        expected = (SLIT_C - 2.0 * (R_H + N2)) / SLIT_C
        assert volumes.accessible_fraction == pytest.approx(
            expected, abs=spacing / SLIT_C
        )
        density = slit.density
        assert volumes.accessible_cm3_per_g == pytest.approx(
            volumes.accessible_fraction / density, rel=1e-6
        )

    def test_pocket_is_all_pocket(self, pocket):
        volumes = porosity.accessible_volume(pocket, spacing=0.3)
        assert volumes.accessible_fraction == 0.0
        assert volumes.pocket_fraction > 0.0
        assert volumes.pocket_cm3_per_g > 0.0
        assert pocket.pore_limiting_diameter(spacing=0.3) == 0.0

    def test_cylinder_is_all_channel(self, cylinder):
        volumes = porosity.accessible_volume(cylinder, spacing=0.3)
        assert volumes.pocket_fraction == 0.0
        assert volumes.accessible_fraction > 0.0


class TestPoreSizeDistribution:
    def test_slit_volume_sits_at_the_slit_width(self, slit):
        spacing = 0.25
        psd = porosity.pore_size_distribution(slit, spacing=spacing)
        assert psd.void_fraction == pytest.approx(
            porosity.void_fraction(slit, spacing=spacing)
        )
        # every void point lies in a sphere spanning the whole slit
        assert psd.volume_fraction[-1] == pytest.approx(psd.void_fraction)
        assert abs(psd.dominant_diameter - SLIT_WIDTH) <= spacing + 0.5 * spacing

    def test_cylinder_peak_holds_the_lcd(self, cylinder):
        spacing = 0.3
        psd = porosity.pore_size_distribution(cylinder, spacing=spacing)
        lcd = cylinder.largest_cavity_diameter(spacing=spacing)
        top = int(np.flatnonzero(psd.volume_fraction)[-1])
        assert psd.bin_edges[top] <= lcd < psd.bin_edges[top + 1] + 1e-9
        assert psd.dominant_diameter == pytest.approx(
            0.5 * (psd.bin_edges[top] + psd.bin_edges[top + 1])
        )
        # the channel's bulk is in its own diameter, not the corners
        assert psd.volume_fraction[top] > 0.5 * psd.void_fraction

    def test_cumulative_shape(self, cylinder):
        psd = porosity.pore_size_distribution(cylinder, spacing=0.3, bin_width=0.5)
        assert len(psd.bin_edges) == len(psd.volume_fraction) + 1
        assert psd.bin_edges[1] - psd.bin_edges[0] == pytest.approx(0.5)
        assert psd.cumulative[0] == pytest.approx(1.0)
        assert np.all(np.diff(psd.cumulative) <= 1e-12)
        assert psd.volume_fraction.sum() == pytest.approx(psd.void_fraction)

    def test_dense_has_empty_distribution(self):
        cell = np.eye(3) * 3.6
        coords = [[0, 0, 0], [1.8, 1.8, 0], [1.8, 0, 1.8], [0, 1.8, 1.8]]
        dense = _framework(["Cu"] * 4, coords, cell)
        psd = porosity.pore_size_distribution(dense, spacing=0.3)
        assert psd.dominant_diameter == 0.0 or psd.void_fraction < 0.05

    def test_rejects_nonpositive_bin_width(self, slit):
        with pytest.raises(ValueError):
            porosity.pore_size_distribution(slit, bin_width=0.0)


class TestReport:
    def test_default_report_is_unchanged(self, slit):
        report = porosity.porosity_report(slit, spacing=0.3)
        assert report.surface_area is None
        assert report.accessible_surface_area is None
        assert report.pore_volumes is None
        assert report.pore_size_distribution is None
        assert report.void_fraction == porosity.void_fraction(slit, spacing=0.3)

    def test_extended_matches_individual_functions(self, cylinder):
        spacing = 0.3
        report = cylinder.porosity_report(spacing=spacing, extended=True)
        base = porosity.porosity_report(cylinder, spacing=spacing)
        assert report.void_fraction == base.void_fraction
        assert report.largest_cavity_diameter == base.largest_cavity_diameter
        assert report.pore_limiting_diameter == base.pore_limiting_diameter
        total = cylinder.accessible_surface_area(spacing=spacing)
        reached = cylinder.accessible_surface_area(
            accessible_only=True, spacing=spacing
        )
        assert report.surface_area == total
        assert report.accessible_surface_area == reached
        assert report.pore_volumes == cylinder.accessible_volume(spacing=spacing)
        psd = cylinder.pore_size_distribution(spacing=spacing)
        assert np.array_equal(
            report.pore_size_distribution.volume_fraction, psd.volume_fraction
        )

    def test_framework_defaults_match_module(self):
        import inspect

        method = inspect.signature(Framework.accessible_surface_area).parameters
        assert method["probe_radius"].default == porosity.N2_PROBE_RADIUS
        assert method["samples_per_atom"].default == porosity.DEFAULT_SURFACE_SAMPLES
        assert method["spacing"].default == porosity.DEFAULT_SPACING


def test_mof5_sanity():
    """MOF-5 (fixture build): one open channel system, no pockets.

    A sanity window, not a validation: geometric N2 ASA values reported
    for MOF-5 are of the order of 3500-3800 m^2/g.
    """
    import os

    from autografs import Autografs

    fixture = os.path.join(os.path.dirname(__file__), "data", "topologies_fixture.json")
    mofgen = Autografs(topofile=fixture)
    topology = mofgen.topologies["pcu"]
    mappings = {}
    for key in topology.mappings:
        conn = len(key.atoms.indices_from_symbol("X"))
        mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
    mof5 = mofgen.build(topology, mappings=mappings, refine_cell=True, max_rmsd=0.5)
    report = mof5.porosity_report(spacing=0.5, extended=True)
    assert 2800.0 < report.accessible_surface_area.m2_per_g < 4300.0
    assert report.accessible_surface_area.area == pytest.approx(
        report.surface_area.area
    )
    assert report.pore_volumes.pocket_fraction == 0.0
    assert report.pore_volumes.accessible_fraction > 0.0
