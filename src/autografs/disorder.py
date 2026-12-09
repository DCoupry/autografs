"""Opt-in resolution of crystallographic disorder before deconstruction.

Experimental structures often carry partially occupied sites: a linker
refined in two orientations, a rotating methyl group, solvent smeared
over several positions, or a mixed-metal site. Deconstruction needs one
ordered structure, so by default it refuses such input. This module is
the opt-in resolver behind ``deconstruct(..., resolve_disorder=True)``.

What it does, in order:

1. **Substitutional sites** (several species on one site) take their
   majority species; equal majorities are refused.
2. **Clashes with ordered atoms**: a partial site too close to a fully
   occupied one is dropped - the ordered atom is always present.
3. **Solvent**: a cluster of partial sites with no bond to any fully
   occupied site is a free molecule and is dropped.
4. **Parts**: the remaining partial sites are grouped into parts -
   connected by bond-length contacts between sites of *equal*
   occupancy, the signature of one refined disorder component (one
   orientation of a linker). A part that clashes with itself (two of
   its own sites too close to coexist) is refused.
5. **Alternatives**: parts that clash with each other are resolved
   greedily by occupancy - the highest-occupancy parts are kept, the
   parts they clash with dropped, repeated. When parts tied in
   occupancy clash with each other there is no geometric way to pick
   one consistently, and the resolver refuses. A part with *any*
   conflict already dropped is no longer a clean alternative set and is
   not promoted: it falls through to rule 6, and so does every contested
   part clashing with it, transitively (so a weaker site's presence
   never decides whether a minority part survives). Two such parts both
   kept by rule 6 that clash are refused.
6. **Lone partial parts** attached to the framework but with no
   alternative are kept above half occupancy, dropped below it, and
   refused at exactly one half (present or absent equally often - and
   often the sign of an alternative the geometry could not see). A
   minority part that *bridges* two or more ordered sites is dropped
   only if a kept part bridges the same sites (it was replaced, as in a
   ring flip); otherwise it is framework whose alternatives sit too far
   apart to clash (three ring orientations 60 degrees apart read as
   bonded), and the resolver refuses.

A partial site too close to its own periodic image is refused too.

"Too close" is a distance below ``CLASH_FACTOR`` times the Cordero
covalent radius sum (``H_H_CLASH`` for two hydrogens, which never bond
in a framework); "bonded" is a non-clashing distance up to
``BOND_SLACK`` times the sum. Every dropped site is recorded with its
reason on the returned ``DisorderResolution``.

The resolver never guesses: every ambiguity it cannot settle from
occupancy and geometry raises ``DeconstructionError``. It does not read
CIF disorder-group tags (``_atom_site_disorder_group``); pymatgen does
not carry them onto the Structure, so the parts are perceived from
geometry and occupancy alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pymatgen.analysis.local_env import CovalentRadius
from pymatgen.core.structure import Structure

from autografs.exceptions import DeconstructionError

__all__ = [
    "BOND_SLACK",
    "CLASH_FACTOR",
    "H_H_CLASH",
    "OCCUPANCY_TOLERANCE",
    "DisorderResolution",
    "DroppedSite",
    "resolve_disorder",
]

CLASH_FACTOR = 0.75
"""Two sites closer than this fraction of their covalent radius sum
cannot both be present (shortest real bonds sit near 0.8-0.85)."""

H_H_CLASH = 1.3
"""Two hydrogens closer than this (Angstrom) cannot both be present:
non-bonded H...H contacts are >= ~1.5 Angstrom (geminal ~1.75)."""

BOND_SLACK = 1.25
"""A non-clashing distance up to this multiple of the covalent radius
sum counts as a bond (the same slack ``deconstruct`` allows)."""

OCCUPANCY_TOLERANCE = 0.01
"""Occupancies within this of each other are equal (one refined
component, or a tie); a site within it of 1 is fully occupied."""

_FALLBACK_RADIUS = 1.2


@dataclass(frozen=True)
class DroppedSite:
    """A site the resolver removed.

    Attributes
    ----------
    index : int
        Index of the site in the input structure.
    species : str
        Element symbol (the majority species for a substitutional site).
    occupancy : float
        Total occupancy of the site.
    frac_coords : tuple[float, float, float]
        Fractional coordinates of the site.
    reason : str
        ``"clash"`` (too close to a fully occupied site),
        ``"alternative"`` (lost to a higher-occupancy alternative),
        ``"solvent"`` (part of a partially occupied free molecule) or
        ``"minority"`` (lone partial site below half occupancy).
    """

    index: int
    species: str
    occupancy: float
    frac_coords: tuple[float, float, float]
    reason: str


@dataclass
class DisorderResolution:
    """What the disorder resolver kept and dropped.

    Attributes
    ----------
    n_input_sites : int
        Number of sites in the disordered input.
    kept_indices : list[int]
        Input indices of the sites kept, in output order.
    dropped : list[DroppedSite]
        Every removed site with the reason it was removed.
    substitutions : list[tuple[int, str, str]]
        ``(index, input composition, chosen element)`` for each
        substitutional site resolved to its majority species.
    """

    n_input_sites: int
    kept_indices: list[int] = field(default_factory=list)
    dropped: list[DroppedSite] = field(default_factory=list)
    substitutions: list[tuple[int, str, str]] = field(default_factory=list)

    @property
    def n_dropped(self) -> int:
        """Number of dropped sites."""
        return len(self.dropped)

    def dropped_by_reason(self) -> dict[str, int]:
        """Counts of dropped sites per reason."""
        counts: dict[str, int] = {}
        for site in self.dropped:
            counts[site.reason] = counts.get(site.reason, 0) + 1
        return counts

    def __repr__(self) -> str:
        reasons = ", ".join(
            f"{n} {reason}" for reason, n in sorted(self.dropped_by_reason().items())
        )
        return (
            f"DisorderResolution({len(self.kept_indices)} of "
            f"{self.n_input_sites} sites kept; dropped: {reasons or 'none'}; "
            f"{len(self.substitutions)} substitution(s))"
        )


def _radius(symbol: str) -> float:
    return float(CovalentRadius.radius.get(symbol, _FALLBACK_RADIUS))


def _clash_distance(a: str, b: str) -> float:
    if a == "H" and b == "H":
        return H_H_CLASH
    return CLASH_FACTOR * (_radius(a) + _radius(b))


def _bond_distance(a: str, b: str) -> float:
    if a == "H" and b == "H":
        return 0.0
    return BOND_SLACK * (_radius(a) + _radius(b))


def _site_species(structure: Structure) -> tuple[list[str], np.ndarray, list]:
    """Per-site element and total occupancy; majority for mixed sites."""
    symbols: list[str] = []
    occupancies = np.zeros(len(structure))
    substitutions: list[tuple[int, str, str]] = []
    for i, site in enumerate(structure):
        items = [(sp.symbol, float(amount)) for sp, amount in site.species.items()]
        # merge oxidation-state variants of one element
        merged: dict[str, float] = {}
        for symbol, amount in items:
            merged[symbol] = merged.get(symbol, 0.0) + amount
        ranked = sorted(merged.items(), key=lambda kv: -kv[1])
        if len(ranked) > 1:
            if ranked[0][1] - ranked[1][1] <= OCCUPANCY_TOLERANCE:
                raise DeconstructionError(
                    f"Site {i} is a substitutional mix "
                    f"({site.species.formula}) with no majority species; "
                    "the disorder resolver will not pick one. Order the "
                    "site before deconstructing."
                )
            substitutions.append((i, site.species.formula, ranked[0][0]))
        symbols.append(ranked[0][0])
        occupancies[i] = sum(merged.values())
    return symbols, occupancies, substitutions


def _components(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Connected components of a graph on 0..n-1 (union-find)."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for x in range(n):
        groups.setdefault(find(x), []).append(x)
    return [sorted(g) for g in groups.values()]


def resolve_disorder(structure: Structure) -> tuple[Structure, DisorderResolution]:
    """Resolve a partially occupied structure to one ordered structure.

    See the module documentation for the rules. An already ordered
    structure is returned unchanged (as a copy) with nothing dropped.

    Parameters
    ----------
    structure : Structure
        The (possibly) disordered structure, expanded to P1 as pymatgen
        reads it from a CIF.

    Returns
    -------
    tuple[Structure, DisorderResolution]
        The ordered structure (every site one element at occupancy 1)
        and the record of what was dropped and substituted.

    Raises
    ------
    DeconstructionError
        When the disorder cannot be resolved without guessing: tied
        alternatives that clash, a substitutional site with no majority
        species, a part that clashes with itself, a lone partial site at
        exactly half occupancy, a minority part bridging ordered sites
        that nothing kept replaces, a partial site clashing with its own
        periodic image, or two clashing parts both kept by majority.
    """
    n = len(structure)
    symbols, occupancy, substitutions = _site_species(structure)
    full = occupancy >= 1.0 - OCCUPANCY_TOLERANCE
    report = DisorderResolution(n_input_sites=n, substitutions=substitutions)
    frac = structure.frac_coords

    def drop(i: int, reason: str) -> None:
        report.dropped.append(
            DroppedSite(
                index=i,
                species=symbols[i],
                occupancy=float(occupancy[i]),
                frac_coords=(float(frac[i][0]), float(frac[i][1]), float(frac[i][2])),
                reason=reason,
            )
        )

    partial = [i for i in range(n) if not full[i]]
    if not partial:
        report.kept_indices = list(range(n))
        return _ordered(structure, symbols, report.kept_indices), report

    # every contact involving a partial site, within the longest bond
    elements = sorted(set(symbols))
    cutoff = max(
        max(_bond_distance(a, b), _clash_distance(a, b))
        for a in elements
        for b in elements
    )
    centers, points, _, distances = structure.get_neighbor_list(cutoff)
    # one entry per periodic image: dedupe pairs, and a pair that clashes
    # through any image clashes (it is not also a bond)
    clash_set: set[tuple[int, int]] = set()
    bond_set: set[tuple[int, int]] = set()
    for i, j, d in zip(centers, points, distances, strict=True):
        i, j = int(i), int(j)
        if full[i] and full[j]:
            continue
        if i == j:
            if d < _clash_distance(symbols[i], symbols[i]):
                raise DeconstructionError(
                    f"Partially occupied site {i} ({symbols[i]}) is too close "
                    "to its own periodic image to coexist with it; the "
                    "disorder resolver will not guess which copies are "
                    "present. Resolve the disorder first."
                )
            continue
        pair = (min(i, j), max(i, j))
        if d < _clash_distance(symbols[i], symbols[j]):
            clash_set.add(pair)
        elif d <= _bond_distance(symbols[i], symbols[j]):
            bond_set.add(pair)
    clashes = sorted(clash_set)
    bonds = sorted(bond_set - clash_set)

    # 2. a partial site clashing with an ordered one is never present
    removed: set[int] = set()
    for i, j in clashes:
        if full[i] != full[j]:
            loser = j if full[i] else i
            if loser not in removed:
                removed.add(loser)
                drop(loser, "clash")
    live = [i for i in partial if i not in removed]
    local = {site: k for k, site in enumerate(live)}
    partial_clashes = [
        (local[i], local[j]) for i, j in clashes if i in local and j in local
    ]
    partial_bonds = [
        (local[i], local[j]) for i, j in bonds if i in local and j in local
    ]
    attached = {
        local[i if j not in local else j]
        for i, j in bonds
        if (i in local) != (j in local) and (full[i] or full[j])
    }

    # 3. free clusters of partial sites (bonds or clashes linking them,
    # no bond to an ordered site) are partially occupied solvent
    solvent: set[int] = set()
    for cluster in _components(len(live), partial_bonds + partial_clashes):
        if not attached.intersection(cluster):
            solvent.update(cluster)
            for k in cluster:
                drop(live[k], "solvent")

    # 4. parts: equal-occupancy sites joined by bonds
    same_component = [
        (a, b)
        for a, b in partial_bonds
        if a not in solvent
        and b not in solvent
        and abs(occupancy[live[a]] - occupancy[live[b]]) <= OCCUPANCY_TOLERANCE
    ]
    parts = [
        [k for k in group if k not in solvent]
        for group in _components(len(live), same_component)
    ]
    parts = [p for p in parts if p]
    part_of = {k: p for p, members in enumerate(parts) for k in members}
    part_occupancy = [
        float(np.mean([occupancy[live[k]] for k in members])) for members in parts
    ]
    conflicts: list[set[int]] = [set() for _ in parts]
    for a, b in partial_clashes:
        if a in solvent or b in solvent:
            continue
        pa, pb = part_of[a], part_of[b]
        if pa == pb:
            i, j = live[a], live[b]
            raise DeconstructionError(
                f"Partially occupied sites {i} ({symbols[i]}) and {j} "
                f"({symbols[j]}) share an occupancy and a bonded group but "
                "are too close to coexist; the disorder resolver cannot "
                "tell the alternatives apart. Resolve the disorder first."
            )
        conflicts[pa].add(pb)
        conflicts[pb].add(pa)

    # ordered sites each part bonds to (where it attaches to the framework)
    anchors: list[set[int]] = [set() for _ in parts]
    for i, j in bonds:
        if full[i] != full[j]:
            site, ordered_site = (j, i) if full[i] else (i, j)
            slot = local.get(site)
            if slot is not None and slot in part_of:
                anchors[part_of[slot]].add(ordered_site)

    # 5. alternatives: greedy by occupancy, refusing clashing ties. A part
    # with ANY conflict already lost is no longer a clean alternative set:
    # it falls through to the lone-part rule (6), never promoted - and so,
    # transitively, does every contested part clashing with a freed one
    # (otherwise a weaker site's mere presence decides whether a minority
    # part wins its round or is dropped as a minority)
    kept_parts: set[int] = set()
    lost: set[int] = set()
    freed_all: set[int] = set()
    lone = {p for p in range(len(parts)) if not conflicts[p]}
    contested = {p for p in range(len(parts)) if conflicts[p]}
    while contested:
        top = max(part_occupancy[p] for p in contested)
        tied = {p for p in contested if part_occupancy[p] >= top - OCCUPANCY_TOLERANCE}
        for p in tied:
            if conflicts[p] & tied:
                q = min(conflicts[p] & tied)
                i, j = live[parts[p][0]], live[parts[q][0]]
                raise DeconstructionError(
                    "Disorder alternatives tie in occupancy "
                    f"({part_occupancy[p]:.3g} vs {part_occupancy[q]:.3g}, "
                    f"around sites {i} and {j}) and clash with each other: "
                    "there is no geometric way to pick one consistently. "
                    "Resolve the disorder first."
                )
        kept_parts |= tied
        contested -= tied
        losers = {q for q in contested if conflicts[q] & tied}
        lost |= losers
        contested -= losers
        frontier = lost | freed_all
        while True:
            freed = {q for q in contested if conflicts[q] & frontier}
            if not freed:
                break
            freed_all |= freed
            frontier |= freed
            contested -= freed
    lone |= freed_all
    for p in sorted(lost):
        for k in parts[p]:
            drop(live[k], "alternative")

    # 6. lone partial parts on the framework: majority rule
    minority: list[int] = []
    for p in sorted(lone):
        if part_occupancy[p] > 0.5 + OCCUPANCY_TOLERANCE:
            kept_parts.add(p)
        elif part_occupancy[p] < 0.5 - OCCUPANCY_TOLERANCE:
            minority.append(p)
        else:
            i = live[parts[p][0]]
            raise DeconstructionError(
                f"Partially occupied site {i} ({symbols[i]}) is half "
                "occupied with no alternative position in reach: present "
                "and absent are equally likely, and the disorder resolver "
                "will not guess. Resolve the disorder first."
            )

    # parts freed from rule 5 may clash with each other: two of them both
    # above half occupancy cannot coexist, and occupancy no longer orders
    # them (they were set aside precisely for having no clean contest)
    for p in sorted(kept_parts):
        clash = conflicts[p] & kept_parts
        if clash:
            q = min(clash)
            i, j = live[parts[p][0]], live[parts[q][0]]
            raise DeconstructionError(
                f"Partially occupied groups around sites {i} and {j} are both "
                "above half occupancy but too close to coexist, and they are "
                "not a clean set of alternatives: the disorder resolver will "
                "not guess which is present. Resolve the disorder first."
            )

    # a minority part bridging two or more ordered sites is a piece of the
    # framework: dropping it is only safe when a kept part bridges the same
    # sites (it was replaced, as in a ring flip). Otherwise it is an
    # alternative the clash test could not see - e.g. orientations far
    # enough apart to read as bonded - and the resolver refuses
    for p in minority:
        if len(anchors[p]) >= 2 and not any(
            anchors[p] <= anchors[q] for q in kept_parts
        ):
            i = live[parts[p][0]]
            raise DeconstructionError(
                f"A partially occupied group around site {i} ({symbols[i]}, "
                f"occupancy {part_occupancy[p]:.3g}) bridges ordered sites "
                f"{sorted(anchors[p])} and nothing kept replaces it: it is "
                "part of the framework, and its alternatives (if any) do "
                "not clash, so the disorder resolver cannot pick one. "
                "Resolve the disorder first."
            )
        for k in parts[p]:
            drop(live[k], "minority")

    kept_partial = {live[k] for p in kept_parts for k in parts[p]}
    report.kept_indices = [i for i in range(n) if full[i] or i in kept_partial]
    report.dropped.sort(key=lambda d: d.index)
    return _ordered(structure, symbols, report.kept_indices), report


def _ordered(structure: Structure, symbols: list[str], keep: list[int]) -> Structure:
    """The kept sites as an ordered structure, one element per site.

    Only species, coordinates and labels are carried over: other site
    properties of the input (magmoms, charges, ...) are dropped.
    """
    return Structure(
        structure.lattice,
        [symbols[i] for i in keep],
        structure.frac_coords[keep] if keep else np.zeros((0, 3)),
        labels=[structure[i].label for i in keep],
    )
