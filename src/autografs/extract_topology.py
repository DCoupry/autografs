"""Topology extraction from tetrahedral framework structures.

The fast path from an idealized zeolite crystal (T atoms bridged by
oxygen, e.g. the IZA idealized SiO2 CIFs) to a buildable library
Topology: T atoms become 4-connected node slots, bridging oxygens
become 2-connected edge-center slots, and the connection dummies sit
at the T-O midpoints - the quarter points of the T...T edge, exactly
the convention the CGD parser produces for RCSR nets, so an extracted
zeolite and a CGD-imported net are structurally identical down to the
exact identification tier. Slot extraction, point groups, and
crystallographic orbits are cgd.analyze / cgd.orbit_equivalence_classes,
shared with the CGD path rather than re-implemented.

>>> from autografs.extract_topology import topology_from_tetrahedral
>>> topology = topology_from_tetrahedral(Structure.from_file("FAU.cif"), "FAU")
>>> identify_net(topology_quotient_edges(topology), mofgen.topologies)
['fau']

Interrupted frameworks (terminal OH/F on a T site, IZA dash codes) are
rejected: a T atom with fewer than four bridges has no 4-c vertex, and
the extracted net would not be the framework type.

``topology_from_deconstruction`` is the general path (coverage plan
stage 3): any finite deconstruction's own blueprint, one slot per
building unit at its real position, one shared connection point per
cut bond - the self-templated round trip's template. Unlike the
tetrahedral path it makes no idealization at all: the blueprint IS the
crystal's embedding, so a rebuild against it tests whether rigid
representative units regenerate the material, with the idealized
embedding removed from the question entirely.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pymatgen.core.periodic_table import get_el_sp
from pymatgen.core.structure import Molecule, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from autografs.cgd import analyze, orbit_equivalence_classes
from autografs.exceptions import TopologyExtractionError
from autografs.fragment import Fragment
from autografs.topology import Topology

if TYPE_CHECKING:
    from autografs.deconstruct import Deconstruction

__all__ = [
    "rod_topology_from_deconstruction",
    "rod_topology_from_deconstruction_multi",
    "topology_from_deconstruction",
    "topology_from_tetrahedral",
]

logger = logging.getLogger(__name__)

# a T-O bond in tetrahedral frameworks is 1.5-1.8 A (Si/Al/P/Ge...);
# the next-nearest contact (O-O at ~2.6 A) is comfortably beyond
T_O_CUTOFF = 2.3


def topology_from_tetrahedral(
    structure: Structure, name: str, cutoff: float = T_O_CUTOFF
) -> Topology:
    """Extract a buildable Topology from a tetrahedral framework.

    Parameters
    ----------
    structure : Structure
        The idealized crystal: T atoms (any non-oxygen species) and
        bridging oxygens, nothing else. Cell and coordinates are used
        as given - IZA idealized CIFs are already maximum-symmetry
        embeddings.
    name : str
        Name of the resulting topology (e.g. the framework type code).
    cutoff : float, optional
        T-O bond cutoff in Angstrom.

    Returns
    -------
    Topology
        Node slots on the T atoms, edge-center slots on the oxygens,
        shared dummies at the T-O midpoints, orbits from spglib.

    Raises
    ------
    TopologyExtractionError
        For non-tetrahedral input: an oxygen not bridging exactly two
        T atoms, or a T atom without exactly four bridges (interrupted
        frameworks, dash-coded in the IZA nomenclature).
    """
    structure = structure.copy()
    structure.remove_oxidation_states()
    t_indices = [i for i, site in enumerate(structure) if site.specie.symbol != "O"]
    o_indices = [i for i, site in enumerate(structure) if site.specie.symbol == "O"]
    if not t_indices or not o_indices:
        raise TopologyExtractionError(
            f"{name}: a tetrahedral framework needs T atoms and bridging "
            f"oxygens; got {len(t_indices)} T and {len(o_indices)} O sites."
        )
    t_set = set(t_indices)

    # every oxygen must bridge exactly two T atoms; collect the bridge
    # geometry (the neighbor coords carry the correct periodic image).
    # Species follow the CGD convention: centers encode their
    # coordination as the atomic number (Z=4 nodes, Z=2 edge centers),
    # dummies are X at the T-O midpoints - the quarter points of the
    # T...T edge, exactly where the CGD parser puts them
    node_species = get_el_sp(4)
    edge_species = get_el_sp(2)
    dummy_species = get_el_sp("X")
    species: list = [node_species] * len(t_indices)
    coords: list[np.ndarray] = [structure[i].coords for i in t_indices]
    t_bridges = dict.fromkeys(t_indices, 0)
    for o_index in o_indices:
        site = structure[o_index]
        neighbors = [
            neighbor
            for neighbor in structure.get_neighbors(site, r=cutoff)
            if neighbor.index in t_set
        ]
        if len(neighbors) != 2:
            raise TopologyExtractionError(
                f"{name}: an oxygen bridges {len(neighbors)} T atom(s) "
                "instead of two - a terminal or over-coordinated oxygen "
                "(interrupted or non-tetrahedral framework)."
            )
        species.append(edge_species)
        coords.append(site.coords)
        for neighbor in neighbors:
            t_bridges[neighbor.index] += 1
            species.append(dummy_species)
            coords.append((site.coords + neighbor.coords) / 2.0)
    under = {i: n for i, n in t_bridges.items() if n != 4}
    if under:
        example = structure[min(under)].specie.symbol
        raise TopologyExtractionError(
            f"{name}: {len(under)} T atom(s) (e.g. {example}) do not carry "
            "exactly four oxygen bridges - an interrupted or "
            "non-tetrahedral framework, which has no 4-coordinated net."
        )

    net = Structure(
        structure.lattice,
        species,
        [structure.lattice.get_fractional_coords(c) for c in coords],
    )
    fragments = analyze(net)
    # center indices inside net: all T first, then one He per oxygen
    # every third site (each O appended as He, X, X)
    n_t = len(t_indices)
    centers = list(range(n_t)) + [n_t + 3 * k for k in range(len(o_indices))]
    equivalence_classes = orbit_equivalence_classes(net, centers)
    try:
        spacegroup = SpacegroupAnalyzer(
            structure, symprec=1e-3
        ).get_space_group_number()
    except Exception:  # noqa: BLE001 - spglib failure is metadata loss only
        spacegroup = None
    logger.info(
        f"\t[x] extracted {name}: {len(t_indices)} T slots, "
        f"{len(o_indices)} edge centers, spacegroup {spacegroup}."
    )
    return Topology(
        name=name,
        slots=fragments,
        cell=net.lattice,
        equivalence_classes=equivalence_classes or None,
        spacegroup_number=spacegroup,
        is_2d=False,
    )


def topologies_from_tetrahedral_cifs(
    paths: dict[str, Path], cutoff: float = T_O_CUTOFF
) -> dict[str, Topology]:
    """Convert a batch of tetrahedral-framework CIFs to Topologies.

    The workhorse behind ``autografs-topologies --use_iza``: each CIF
    (e.g. an IZA idealized SiO2 framework) goes through
    ``topology_from_tetrahedral``; entries that are interrupted,
    non-tetrahedral, or unparseable are skipped with a per-entry
    reason, mirroring ``cgd.read_cgd_data``'s error accounting.

    Parameters
    ----------
    paths : dict[str, Path]
        CIF path per topology name (e.g. official framework codes).
    cutoff : float, optional
        T-O bond cutoff in Angstrom.

    Returns
    -------
    dict[str, Topology]
        The successfully converted entries.
    """
    converted: dict[str, Topology] = {}
    failures: dict[str, str] = {}
    for name in sorted(paths):
        try:
            structure = Structure.from_file(paths[name])
            converted[name] = topology_from_tetrahedral(
                structure, name=name, cutoff=cutoff
            )
        except TopologyExtractionError as exc:
            failures[name] = str(exc)
        except Exception as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"
    logger.info(
        f"Converted {len(converted)}/{len(paths)} tetrahedral CIFs "
        f"({len(failures)} skipped)."
    )
    for name, reason in sorted(failures.items()):
        logger.info(f"    - {name}: {reason}")
    return converted


def topology_from_deconstruction(
    result: Deconstruction, name: str = "self"
) -> tuple[Topology, dict[int, str]]:
    """The structure's own blueprint, plus its identity slot mapping.

    Erects a Topology directly from a deconstruction's
    ``BlueprintRecipe``: one slot per building unit, centered at the
    unit's real (home-gauge) centroid, with one X dummy per cut bond at
    the real bond midpoint. Each cut's two dummy expressions - the same
    physical point in each end's gauge - share one tag, which is
    exactly the pairing convention ``alignment.prepare_build`` consumes,
    and their fractional difference is the cut's integer voltage by
    construction.

    Slot center species encode the connectivity (Z = number of
    connections, the CGD ``NODE`` convention). The spacegroup is set to
    1 (triclinic): a real crystal's symmetry is approximate, and P1
    gives the cell optimizer full freedom rather than a constraint the
    embedding may not satisfy; crystallographic orbits are attempted on
    the erected net and fall back to one class per slot.

    Returns ``(topology, mapping)`` where ``mapping`` is the identity
    assignment ``{slot index: fragment name}`` - each slot takes its
    own unit's (deduplicated, representative) fragment.

    Raises
    ------
    TopologyExtractionError
        When the deconstruction has no blueprint recipe (rod-containing
        structures) or a unit exceeds the library's connectivity range.
    """
    recipe = result.blueprint
    if getattr(result, "layer_units", []):
        raise TopologyExtractionError(
            "Layer (2-periodic) units have no self-template blueprint: "
            "forward building of layers is not supported."
        )
    if recipe is None or result.rod_units:
        raise TopologyExtractionError(
            "Rod-containing deconstructions need a slot-run blueprint "
            "(the recipe carries the rod's points of extension in "
            "rod_poe; the run-consuming constructor is the next "
            "increment of the coverage plan)."
        )
    lattice = result.structure.lattice
    per_unit_cuts: dict[int, list[tuple[int, tuple]]] = {}
    for cut_index, (unit_a, unit_b, mid_a, mid_b) in enumerate(recipe.cuts):
        per_unit_cuts.setdefault(unit_a, []).append((cut_index, mid_a))
        per_unit_cuts.setdefault(unit_b, []).append((cut_index, mid_b))

    slots: list[Fragment] = []
    mapping: dict[int, str] = {}
    for k, unit in enumerate(result.units):
        connections = per_unit_cuts.get(k, [])
        if not connections:
            raise TopologyExtractionError(
                f"Unit {k} ({unit.name}) carries no cut bond; a "
                "disconnected unit has no slot."
            )
        center = lattice.get_cartesian_coords(
            np.asarray(recipe.centers[k], dtype=float)
        )
        carts = [
            lattice.get_cartesian_coords(np.asarray(mid, dtype=float))
            for _index, mid in connections
        ]
        tags = [cut_index + 1 for cut_index, _mid in connections]
        slots.append(_slot_fragment(center, carts, tags, f"slot_{k}"))
        mapping[k] = unit.name

    # orbits on the erected net, so symmetric self-templates group
    # their slots; a distorted P1 crystal degrades gracefully to one
    # class per slot
    all_species: list = []
    all_frac: list[np.ndarray] = []
    for slot in slots:
        for site in slot.atoms:
            all_species.append(site.specie)
            all_frac.append(lattice.get_fractional_coords(site.coords))
    try:
        erected = Structure(
            lattice, all_species, np.array(all_frac), coords_are_cartesian=False
        )
        centers_idx = []
        offset = 0
        for slot in slots:
            centers_idx.append(offset)
            offset += len(slot.atoms)
        classes = orbit_equivalence_classes(erected, centers_idx)
    except Exception:  # noqa: BLE001 - orbits are an optimization only
        classes = []
    if len(classes) != len(slots):
        classes = list(range(len(slots)))

    return (
        Topology(
            name=name,
            slots=slots,
            cell=lattice,
            equivalence_classes=classes,
            spacegroup_number=1,
            is_2d=False,
        ),
        mapping,
    )


def _slot_fragment(
    center_cart: np.ndarray,
    cut_carts: list[np.ndarray],
    tags: list[int],
    name: str,
) -> Fragment:
    """One blueprint slot: a Z-encoded center plus an X dummy per cut.

    The CGD conventions in one place (Z = connectivity for the center
    species, tags pair the dummies across slots): the finite units,
    the rod laterals, and the rod repeats all build their slots
    through this.
    """
    if len(cut_carts) > 118:
        raise TopologyExtractionError(
            f"Slot {name!r} carries {len(cut_carts)} connections; no "
            "element encodes that connectivity."
        )
    molecule = Molecule(
        [get_el_sp(len(cut_carts))] + ["X"] * len(cut_carts),
        [center_cart, *cut_carts],
        site_properties={"tags": [0, *tags]},
    )
    return Fragment(atoms=molecule, name=name)


def rod_topology_from_deconstruction(result: Deconstruction, name: str = "self-rod"):
    """The rod structure's own blueprint, its run, and its mappings.

    The slot-run counterpart of ``topology_from_deconstruction``
    (coverage plan, rod self-templates): the single rod's points of
    extension become node slots along the crystal's own axis, finite
    units become lateral slots, and the run handed back is built
    directly from the rod's measured geometry - no run detection, no
    library. ``build_rod_framework(topology, rod_fragment, laterals,
    run=run)`` then reuses the validated rod builder unchanged.

    Returns
    -------
    tuple
        ``(topology, run, lateral_mapping, rod_fragment)`` where
        ``run`` is a ``SlotRun`` (screwless rod) or ``HelicalRun``
        (its screw from the rod's own canonical repeat),
        ``lateral_mapping`` maps lateral slot index -> fragment name
        (the identity assignment), and ``rod_fragment`` is the
        harvested rod in its buildable form - the ``RodFragment`` to
        hand to ``build_rod_framework``.

    Raises
    ------
    TopologyExtractionError
        For structures without exactly one rod and one periodic
        component (several rods of one species in one periodic
        component: ``rod_topology_from_deconstruction_multi``), or when
        a cut cannot be attributed to a point of extension
        unambiguously.
    """
    recipe = result.blueprint
    if recipe is None or not recipe.rod_poe:
        raise TopologyExtractionError("No rod recipe on this deconstruction.")
    if getattr(result, "layer_units", []):
        raise TopologyExtractionError(
            "Rod self-templates cannot carry layer (2-periodic) units."
        )
    if len(result.rod_units) != 1 or result.n_periodic_components != 1:
        raise TopologyExtractionError(
            "Rod self-templates currently take exactly one rod and one "
            "periodic component."
        )
    topology, runs, lateral_mapping, fragment = _rod_self_blueprint(result, name)
    return topology, runs[0], lateral_mapping, fragment


def rod_topology_from_deconstruction_multi(
    result: Deconstruction, name: str = "self-rod"
):
    """A self-blueprint for several rods of one species: one run per rod.

    The multi-rod generalization of ``rod_topology_from_deconstruction``:
    every rod of the deconstruction gets its own node slots (one per
    chemical repeat, on that rod's own axis line, in its own unwrapped
    gauge) and its own run, all in one P1 blueprint with the finite
    units as lateral slots. Each rod is treated exactly as the
    single-rod path treats its one rod, so on a single-rod structure
    the topology, mapping and fragment are identical to it and
    ``runs == [run]``.

    The rods must be one building-unit species - ``RodFragment.matches``
    up to a mirror image, since a centrosymmetric crystal carries both
    hands of a helical rod (etb's six 3_1 helices) and the rod builder
    places the enantiomer by reflection. Each run records its own rod's
    *signed* screw angle, which is how the builder decides that.

    The blueprint's rod-form quotient
    (``net.topology_rod_quotient_edges(topology, runs)``) is the
    structure's own net in the per-repeat point-of-extension
    convention, and ``Framework.verify_net(topology, runs=runs)`` is
    the gate a rebuild answers to. Building one is outside this
    function: ``build_rod_framework`` takes a single ``run`` and places
    several rods only on helical runs (see the rod_build module).

    Returns
    -------
    tuple
        ``(topology, runs, lateral_mapping, rod_fragment)``: ``runs``
        is a list with one ``SlotRun``/``HelicalRun`` per rod, in the
        order of ``result.rod_units``, and ``rod_fragment`` is the
        first rod's buildable form (the shared species).

    Raises
    ------
    TopologyExtractionError
        Without a rod recipe, for an interpenetrated structure (several
        periodic components), when the rods are different species, or
        for the single-rod path's own refusals.
    """
    recipe = result.blueprint
    if recipe is None or not recipe.rod_poe:
        raise TopologyExtractionError("No rod recipe on this deconstruction.")
    if result.n_periodic_components != 1:
        raise TopologyExtractionError(
            "Rod self-templates take one periodic component; an "
            f"interpenetrated structure ({result.n_periodic_components}-fold) "
            "has no single blueprint they describe."
        )
    return _rod_self_blueprint(result, name)


def _mirrored_repeat(repeat):
    """The rod's mirror image in its own frame: (theta, z) -> (-theta, z)."""
    from dataclasses import replace

    return replace(repeat, angular=-repeat.angular, screw_angle=-repeat.screw_angle)


def _one_rod_species(reference, other) -> bool:
    """Same rod building unit up to a mirror image.

    ``RodRepeat.matches`` deliberately keeps enantiomeric helices apart
    (no proper isometry relates them). A self-blueprint does not need
    that distinction: the rod builder places an opposite-handed helix
    by reflecting the template, so both hands are one species here.
    """
    return bool(reference.matches(other) or reference.matches(_mirrored_repeat(other)))


def _rod_self_blueprint(result: Deconstruction, name: str):
    """Shared core of the rod self-blueprints: one run per rod.

    Lateral slots first (in recipe order), then each rod's node slots
    in ``result.rod_units`` order. Single-rod output is bit-for-bit
    what ``rod_topology_from_deconstruction`` always produced.
    """
    from autografs.net import HelicalRun, SlotRun
    from autografs.rods import rod_fragment as _rod_fragment

    recipe = result.blueprint
    assert recipe is not None and recipe.rod_poe
    # recipe.rod_poe is keyed by RAW unit index in ascending order, and
    # deconstruct appends result.rod_units in the same ascending order
    rod_keys = sorted(recipe.rod_poe)
    if len(rod_keys) != len(result.rod_units):
        raise TopologyExtractionError(
            f"The recipe holds {len(rod_keys)} rod(s) but the deconstruction "
            f"{len(result.rod_units)}; they cannot be paired."
        )
    rod_position = {key: r for r, key in enumerate(rod_keys)}
    lattice = result.structure.lattice

    # attribute each rod-end cut to its point of extension: the
    # midpoint sits half a bond from its own anchor and full bond
    # lengths from any other PoE atom, so nearest-position wins; an
    # ambiguous case is refused, not guessed. Only the cut's own rod's
    # points of extension compete.
    home_poe = [
        {
            atom: lattice.get_cartesian_coords(np.asarray(pos, dtype=float))
            for atom, pos in recipe.rod_poe[key]
        }
        for key in rod_keys
    ]
    unit_is_rod = [center is None for center in recipe.centers]

    def poe_of(rod: int, mid_frac: tuple) -> int:
        poe_carts = home_poe[rod]
        mid = lattice.get_cartesian_coords(np.asarray(mid_frac, dtype=float))
        ranked = sorted(
            poe_carts, key=lambda atom: float(np.linalg.norm(poe_carts[atom] - mid))
        )
        if len(ranked) > 1:
            best = float(np.linalg.norm(poe_carts[ranked[0]] - mid))
            runner = float(np.linalg.norm(poe_carts[ranked[1]] - mid))
            if runner - best < 0.2:
                raise TopologyExtractionError(
                    f"Ambiguous cut-to-PoE attribution ({best:.2f} vs {runner:.2f} A)."
                )
        return ranked[0]

    poe_cuts: list[dict[int, list[tuple[int, tuple]]]] = [
        {atom: [] for atom, _ in recipe.rod_poe[key]} for key in rod_keys
    ]
    lateral_cuts: dict[int, list[tuple[int, tuple]]] = {}
    for cut_index, (unit_a, unit_b, mid_a, mid_b) in enumerate(recipe.cuts):
        for unit, mid in ((unit_a, mid_a), (unit_b, mid_b)):
            if unit_is_rod[unit]:
                rod = rod_position[unit]
                poe_cuts[rod][poe_of(rod, mid)].append((cut_index, mid))
            else:
                lateral_cuts.setdefault(unit, []).append((cut_index, mid))

    slots: list[Fragment] = []
    lateral_mapping: dict[int, str] = {}
    # recipe indices follow the RAW unit partition (rod included);
    # result.units is the compacted finite list in the same order
    finite_raw = [index for index, is_rod in enumerate(unit_is_rod) if not is_rod]
    for k, building_unit in zip(finite_raw, result.units, strict=True):
        connections = lateral_cuts.get(k, [])
        if not connections:
            raise TopologyExtractionError(
                f"Lateral unit {k} ({building_unit.name}) carries no cut bond."
            )
        center = lattice.get_cartesian_coords(
            np.asarray(recipe.centers[k], dtype=float)
        )
        carts = [
            lattice.get_cartesian_coords(np.asarray(mid, dtype=float))
            for _index, mid in connections
        ]
        tags = [cut_index + 1 for cut_index, _mid in connections]
        slots.append(_slot_fragment(center, carts, tags, f"slot_{k}"))
        lateral_mapping[len(slots) - 1] = building_unit.name

    fragments = [
        _rod_fragment(result.structure, rod_unit, name="self_rod")
        for rod_unit in result.rod_units
    ]
    reference = fragments[0]
    for r, other in enumerate(fragments[1:], start=1):
        if not _one_rod_species(reference.repeat, other.repeat):
            raise TopologyExtractionError(
                f"Rod {r} ({other.repeat.formula}, screw "
                f"{other.repeat.screw_angle:.1f} deg x{other.repeat.screw_order}) "
                f"is not the species of rod 0 ({reference.repeat.formula}, screw "
                f"{reference.repeat.screw_angle:.1f} deg "
                f"x{reference.repeat.screw_order}); a rod self-blueprint takes "
                "one rod species."
            )

    runs: list[SlotRun | HelicalRun] = []
    multi = len(rod_keys) > 1
    for r, (key, rod_unit, fragment) in enumerate(
        zip(rod_keys, result.rod_units, fragments, strict=True)
    ):
        runs.append(
            _rod_run_slots(
                result,
                rod_unit,
                recipe.rod_poe[key],
                home_poe[r],
                poe_cuts[r],
                fragment,
                slots,
                prefix=f"rod{r}_" if multi else "",
            )
        )

    topology = Topology(
        name=name,
        slots=slots,
        cell=lattice,
        equivalence_classes=list(range(len(slots))),
        spacegroup_number=1,
        is_2d=False,
    )
    return topology, runs, lateral_mapping, reference


def _rod_run_slots(
    result: Deconstruction,
    rod_unit,
    poe_entries: list[tuple[int, tuple]],
    home_poe: dict[int, np.ndarray],
    poe_cuts: dict[int, list[tuple[int, tuple]]],
    fragment,
    slots: list[Fragment],
    prefix: str = "",
):
    """Append one rod's node slots to ``slots`` and return its run."""
    from autografs.net import HelicalRun, SlotRun
    from autografs.rods import _local_positions

    lattice = result.structure.lattice
    # one node slot per CHEMICAL repeat, not per PoE atom. The builder's
    # node convention filters slots with two or fewer connection points
    # (a run "node" must out-connect an edge center), and a real rod's
    # individual points of extension usually carry one or two cuts each
    # - per-atom slots emptied every run and the repeat arithmetic
    # divided by zero (measured: 181 of the 215 single-rod corpus
    # attempts). Binning the PoE atoms by axial position into one bin
    # per chemical repeat aggregates each repeat's cuts into one slot,
    # which simultaneously clears the filter and makes the node count
    # equal screw_order, the helical builder's expectation.
    n_bins = max(1, int(fragment.repeat.screw_order))
    axis_hat = np.asarray(rod_unit.axis, dtype=float)
    axis_hat = axis_hat / np.linalg.norm(axis_hat)

    # The recipe's PoE positions are in the home gauge, so a rod crossing
    # a cell boundary has some of them wrapped to the far side - and a
    # wrapped copy sits off the rod's axis. That matters because the
    # builder anchors placement to the node centre and can only rotate
    # about, and slide along, the run axis: a centre off the true axis
    # line is unreachable geometry, no (theta, z0) recovers it (measured:
    # node centres 7.6-8.0 A off the axis of rods whose own atoms sit
    # within 2.2 A of it, and a 128-start rotation x phase grid could not
    # touch the resulting 6 A error). So work in the rod's UNWRAPPED
    # gauge throughout: heights, the axis line, and the cut midpoints all
    # shifted by their own atom's unwrap image. The slot then differs
    # from its home-cell placement by a lattice vector at most, which is
    # just a periodic image and leaves the quotient unchanged.
    unwrapped = _local_positions(
        result.structure,
        rod_unit.atom_indices,
        rod_unit.atom_indices[0],
        rod_unit.internal_bonds,
    )
    row_of_site = {site: row for row, site in enumerate(rod_unit.atom_indices)}
    lattice_matrix = lattice.matrix
    inverse_matrix = np.linalg.inv(lattice_matrix)
    poe_shift = {}
    for atom, _pos in poe_entries:
        row = row_of_site.get(atom)
        if row is None:
            raise TopologyExtractionError(
                f"Point of extension {atom} is not among the rod's atoms."
            )
        home = np.asarray(result.structure[atom].coords, dtype=float)
        poe_shift[atom] = np.rint((unwrapped[row] - home) @ inverse_matrix)
    poe_carts = {
        atom: cart + poe_shift[atom] @ lattice_matrix for atom, cart in home_poe.items()
    }
    # the axis line: perpendicular centroid of the rod's own unwrapped
    # atoms, which is canonical_rod's convention and the only transverse
    # origin a screw symmetry admits
    centroid = unwrapped.mean(axis=0)
    axis_origin = centroid - float(np.dot(centroid, axis_hat)) * axis_hat
    heights = {
        atom: float(np.dot(poe_carts[atom], axis_hat)) for atom, _pos in poe_entries
    }
    # bin the points of extension by the rod's OWN decomposition rather
    # than by axial height. Height binning is only a proxy for it, and
    # the two part company exactly where rod_fragment's slab cut would
    # have split an atom cluster and it fell back to a
    # nearest-to-expected selection: the blueprint then hands a node
    # slot a different number of cuts than the fragment has arms per
    # repeat, and the build is refused for a disagreement that is an
    # artifact of measuring the same decomposition twice.
    chemical = float(rod_unit.repeat_length) / n_bins
    assignment = fragment.atom_repeats or {}
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    for atom, _pos in poe_entries:
        if atom in assignment:
            index = assignment[atom] % n_bins
        else:  # a point of extension the fragment did not place
            z_min = float(np.min(unwrapped @ axis_hat))
            index = int(np.floor((heights[atom] - z_min) / chemical + 1e-6))
        bins[min(max(index, 0), n_bins - 1)].append(atom)

    run_slots: list[int] = []
    for bin_index, members in enumerate(bins):
        if not members:
            raise TopologyExtractionError(
                f"Chemical repeat {bin_index} holds no point of "
                "extension; the axial binning does not describe this rod."
            )
        # each midpoint follows its own PoE atom into the unwrapped gauge
        node_cuts = [
            (cut_index, mid, atom)
            for atom in members
            for cut_index, mid in poe_cuts[atom]
        ]
        if not node_cuts:
            raise TopologyExtractionError(
                f"Chemical repeat {bin_index} carries no connection to "
                "any lateral unit, so it has nothing to build against."
            )
        # ON the axis line, at this repeat's own height - not the PoE
        # centroid, which is transverse to it
        center = (
            axis_origin + float(np.mean([heights[atom] for atom in members])) * axis_hat
        )
        carts = [
            lattice.get_cartesian_coords(np.asarray(mid, dtype=float))
            + poe_shift[atom] @ lattice_matrix
            for _index, mid, atom in node_cuts
        ]
        tags = [cut_index + 1 for cut_index, _mid, _atom in node_cuts]
        slots.append(_slot_fragment(center, carts, tags, f"{prefix}repeat_{bin_index}"))
        run_slots.append(len(slots) - 1)

    direction = (
        int(rod_unit.generator[0]),
        int(rod_unit.generator[1]),
        int(rod_unit.generator[2]),
    )
    period = float(rod_unit.repeat_length)
    if fragment.repeat.screw_order > 1:
        axis_point = axis_origin
        # every slot on this run is a point of extension by construction
        # (one per chemical repeat, no edge centers), which the
        # builder's dummy-count convention cannot infer - so declare it
        run: SlotRun | HelicalRun = HelicalRun(
            direction=direction,
            slots=tuple(run_slots),
            period=period,
            screw_angle=float(fragment.repeat.screw_angle),
            screw_order=int(fragment.repeat.screw_order),
            axis_point=(
                float(axis_point[0]),
                float(axis_point[1]),
                float(axis_point[2]),
            ),
            nodes=tuple(run_slots),
        )
    else:
        run = SlotRun(
            direction=direction,
            slots=tuple(run_slots),
            period=period,
            nodes=tuple(run_slots),
        )
    return run
