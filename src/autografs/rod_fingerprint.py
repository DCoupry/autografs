"""Rod-aware assembly fingerprints: (net, rods, lateral blocks, fold).

The rod counterpart of :mod:`autografs.fingerprint`. A rod (1-periodic)
building unit has no finite fragment, so the finite fingerprint's block
multiset is undefined for rod MOFs and ``fingerprint.from_deconstruction``
refuses them. Here a rod enters the assembly as its *chemical repeat*:
its identity is the canonical :class:`autografs.rods.RodRepeat`
(composition, repeat length, connections and the **signed** screw angle,
compared with exactly the semantics of ``RodRepeat.matches`` - so
enantiomeric helices stay distinct), and its count is the number of
chemical repeats per cell. The finite lateral units (linkers and any
finite nodes) are counted as in the finite fingerprint. Rods and blocks
are gcd-reduced jointly, so a supercell of the same assembly - more
rods, more repeats, more linkers in the same proportion - fingerprints
identically.

Like the finite fingerprint, names are meaningful only inside one
shared vocabulary: a harvest's ``rods`` (deduplicated by ``merge_rod``)
and ``fragments`` (deduplicated by ``merge_fragment``). A rod framework
built from that harvest records the rod's library name on every rod
atom and each lateral linker's name on its atoms - but the SAME name on
the reflected template it places on opposite-handed runs, so
``from_framework`` measures each repeat's hand (:func:`rod_handedness`)
and re-expresses mirrored repeats in the vocabulary. The two directions
meet - provided the rod vocabulary follows the harvest's ``rod_<formula>``
naming, since ``from_deconstruction`` looks rods up by that base name
(a hand-named vocabulary gives ``unmatched:`` on the deconstruction
side):

>>> harvest = mofgen.harvest(["rod-mof.cif"])
>>> experimental = rod_fingerprint.from_deconstruction(
...     mofgen.deconstruct("rod-mof.cif"),
...     rods=harvest.rods, library=harvest.fragments)
>>> built = mofgen.build_rod(topology, harvest.rods["rod_OZn"], linker)
>>> experimental == rod_fingerprint.from_framework(built, rods=harvest.rods)

The finite :class:`autografs.fingerprint.AssemblyFingerprint` is left
untouched (same value, same hash); a :class:`RodAssemblyFingerprint` is
a different type and never equals a finite one - a rod MOF and a
finite MOF are never the same assembly.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import gcd
from typing import TYPE_CHECKING

import numpy as np

from autografs.alignment import kabsch
from autografs.deconstruct import Deconstruction, match_fragment
from autografs.fingerprint import _SUFFIX
from autografs.rods import RodFragment, RodRepeat, merge_rod, rod_fragment

if TYPE_CHECKING:
    from collections.abc import Mapping

    from autografs.fragment import Fragment
    from autografs.framework import Framework

__all__ = [
    "RodAssemblyFingerprint",
    "from_deconstruction",
    "from_framework",
    "match_rod",
    "mirrored_repeat",
    "rod_handedness",
    "rod_names",
]


def _repeat_of(entry: RodFragment | RodRepeat) -> RodRepeat:
    return entry.repeat if isinstance(entry, RodFragment) else entry


def match_rod(
    library: Mapping[str, RodFragment | RodRepeat],
    instance: RodFragment | RodRepeat,
    base_name: str,
) -> str | None:
    """Name of the library rod ``instance`` would merge into, or None.

    The read-only counterpart of :func:`autografs.rods.merge_rod` (as
    ``deconstruct.match_fragment`` is of ``merge_fragment``): the same
    walk over ``base_name`` and its numeric suffixes, the same identity
    test (``RodRepeat.matches``, signed screw included), no mutation.
    """
    repeat = _repeat_of(instance)
    name = base_name
    suffix = 1
    while name in library:
        if _repeat_of(library[name]).matches(repeat):
            return name
        suffix += 1
        name = f"{base_name}_{suffix}"
    return None


def _reduced_jointly(
    rods: Counter[str], blocks: Counter[str]
) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]:
    """Both multisets divided by ONE common gcd (supercell invariance
    must not decouple the rod:linker proportion)."""
    values = list(rods.values()) + list(blocks.values())
    if not values:
        return (), ()
    divisor = gcd(*values)

    def _sorted(counts: Counter[str]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted((name, count // divisor) for name, count in counts.items()))

    return _sorted(rods), _sorted(blocks)


@dataclass(frozen=True)
class RodAssemblyFingerprint:
    """One rod assembly: nets, rod repeats, lateral blocks, fold.

    Attributes
    ----------
    nets : tuple[str, ...]
        Sorted net candidates (empty = unidentified).
    rods : tuple[tuple[str, int], ...]
        Sorted (rod name, chemical repeats) pairs. Names are rod
        vocabulary names; rods absent from the vocabulary appear as
        ``"unmatched:<base name>"``.
    blocks : tuple[tuple[str, int], ...]
        Sorted (finite block name, count) pairs - the lateral linkers
        and any finite nodes; caps excluded. Unmatched blocks carry the
        ``"unmatched:"`` marker as in the finite fingerprint.
    fold : int
        Interpenetration fold (1 = non-catenated).

    ``rods`` and ``blocks`` share one gcd reduction.
    """

    nets: tuple[str, ...]
    rods: tuple[tuple[str, int], ...]
    blocks: tuple[tuple[str, int], ...]
    fold: int = 1

    @property
    def is_buildable_vocabulary(self) -> bool:
        """False when any rod or block failed to match the vocabulary."""
        return not any(
            name.startswith("unmatched:") for name, _ in (*self.rods, *self.blocks)
        )

    def __str__(self) -> str:
        nets = ",".join(self.nets) or "?"
        parts = " + ".join(
            f"{count}x{name}" if count > 1 else name
            for name, count in (*self.rods, *self.blocks)
        )
        fold = f" (x{self.fold})" if self.fold > 1 else ""
        return f"{nets}: {parts}{fold}"


def from_deconstruction(
    result: Deconstruction,
    rods: Mapping[str, RodFragment | RodRepeat] | None = None,
    library: Mapping[str, Fragment] | None = None,
) -> RodAssemblyFingerprint:
    """Rod-aware fingerprint of a deconstructed rod structure.

    Each ``RodUnit`` is canonicalized (``rods.rod_fragment``, as the
    harvest does) and counted in *chemical repeats*: its atoms in the
    cell divided by the atoms of one chemical repeat. With ``rods``
    given, each rod is re-expressed in that vocabulary by
    :func:`match_rod`; without it, rods are named as a one-structure
    harvest would name them (``rod_<formula>``, suffixed when distinct
    rods share a composition). Finite units (caps excluded) are named
    as in :func:`autografs.fingerprint.from_deconstruction`, through
    ``library`` when given.

    Raises
    ------
    ValueError
        If the structure has no rod units (use the finite
        ``fingerprint.from_deconstruction``), or a rod's atom count in
        the cell is not a whole number of chemical repeats.
    """
    if not result.rod_units:
        raise ValueError(
            "No rod units: use autografs.fingerprint.from_deconstruction "
            "for finite frameworks."
        )
    rod_counts: Counter[str] = Counter()
    local: dict[str, RodFragment] = {}
    for rod in result.rod_units:
        fragment = rod_fragment(result.structure, rod)
        base = f"rod_{fragment.repeat.formula}"
        if rods is not None:
            matched = match_rod(rods, fragment, base)
            name = matched if matched is not None else f"unmatched:{base}"
        else:
            name = merge_rod(local, fragment, base)
        per_repeat = len(fragment.repeat.symbols)
        n_repeats, remainder = divmod(len(rod.atom_indices), per_repeat)
        if remainder or not n_repeats:
            raise ValueError(
                f"Rod {name} holds {len(rod.atom_indices)} atoms in the cell, "
                f"not a whole number of {per_repeat}-atom chemical repeats."
            )
        rod_counts[name] += n_repeats
    block_counts: Counter[str] = Counter()
    for unit in result.units:
        if unit.kind == "cap":
            continue
        name = unit.name
        if library is not None:
            base = _SUFFIX.sub("", name)
            matched = match_fragment(library, result.fragments[name], base)
            name = matched if matched is not None else f"unmatched:{base}"
        block_counts[name] += 1
    rod_pairs, block_pairs = _reduced_jointly(rod_counts, block_counts)
    return RodAssemblyFingerprint(
        nets=tuple(sorted(result.net_candidates)),
        rods=rod_pairs,
        blocks=block_pairs,
        fold=result.n_periodic_components,
    )


def rod_names(framework: Framework) -> set[str]:
    """SBU names of the rod atoms of a ``build_rod`` framework.

    ``build_rod`` numbers its slots rods first - rod-repeat slots
    ``0 .. n_rods * n_repeats - 1``, then the laterals - and places one
    rod species, so the rod is the SBU of slot 0. Supercells and
    interpenetration offset slot ids per copy but keep the names, and
    functionalization keeps the parent's provenance, so the name read
    from slot 0 labels every rod atom of an edited framework too.

    Raises
    ------
    ValueError
        If the framework is not a rod framework or carries no slot
        provenance.
    """
    if not framework.is_rod:
        raise ValueError("Not a rod (build_rod) framework.")
    slots = framework.slots
    if 0 not in slots:
        raise ValueError("The rod framework carries no slot-0 provenance.")
    return {slots[0]}


#: Below this |normalized torsion| a rod's repeat helix counts as
#: achiral (a straight rod, or a 2_1 screw whose 180-degree turn has no
#: sense); a 3_1 or 4_1 helix sits far above it.
HANDEDNESS_TOLERANCE = 0.05

#: Largest RMSD (Angstrom) at which two neighbouring repeats count as
#: one screw step of the same rod (build_rod lays repeats down by the
#: exact screw operation, so a genuine chain sits near zero).
CHAIN_RMSD = 0.05


def rod_handedness(framework: Framework) -> dict[int, int | None]:
    """Measured helix sense of every rod-repeat slot of a rod framework.

    ``build_rod`` fills an opposite-handed run with the **reflected**
    rod template while still recording the library rod's name, so the
    ``sbu`` provenance alone cannot tell the two hands apart (etb and
    every centrosymmetric cross-linked rod net place both). The sense
    is read from the geometry instead: each repeat slot is walked along
    its own rod (prev/next repeat through the rod-rod bonds, periodic
    images resolved by min-image rounding) to four consecutive repeats,
    and the torsion of every template atom's path through them is
    summed - every off-axis atom of a screw rod traces a helix of the
    same sense, ``sign(screw angle x axial step)``, which is the sign
    ``RodRepeat.screw_angle`` carries (axial step normalized positive).

    When a repeat bonds to more than two rod repeats (lateral slots
    emptied, so different rods bond directly), its chain is the
    neighbour pair related to it by one proper rigid motion - the
    screw - and the sense is read from that motion; see
    ``_branched_hand``.

    Returns ``{slot: +1 | -1 | 0 | None}``: +1 right-handed (positive
    screw angle), -1 left-handed, 0 achiral (straight rod or
    180-degree screw), None unresolved (the rod chain through the
    repeat could not be identified - never silently counted as a hand).
    """
    names = rod_names(framework)
    graph = framework.graph
    cell = framework.cell
    inverse = np.linalg.inv(cell)
    members: dict[int, list[int]] = {}
    for node in sorted(graph):
        data = graph.nodes[node]
        if data.get("sbu") in names:
            members.setdefault(data["slot"], []).append(node)
    coords = {
        slot: np.array([graph.nodes[n]["coord"] for n in nodes], dtype=float)
        for slot, nodes in members.items()
    }
    # neighbour states of each slot placed at the origin: (slot, image)
    neighbours: dict[int, set[tuple[int, tuple[int, int, int]]]] = {
        slot: set() for slot in members
    }
    for slot, nodes in members.items():
        for node in nodes:
            for other in graph[node]:
                other_slot = graph.nodes[other].get("slot")
                if other_slot == slot or other_slot not in members:
                    continue
                delta = (
                    np.asarray(graph.nodes[other]["coord"], dtype=float)
                    - np.asarray(graph.nodes[node]["coord"], dtype=float)
                ) @ inverse
                image = tuple(int(-k) for k in np.round(delta))
                neighbours[slot].add((other_slot, image))  # type: ignore[arg-type]

    def _placed(state: tuple[int, tuple[int, int, int]]) -> np.ndarray:
        slot, image = state
        return np.asarray(coords[slot] + np.asarray(image, dtype=float) @ cell)

    def _sense(points: np.ndarray) -> int:
        """Helix sense of (4, n, 3) consecutive repeat positions."""
        a, b, c = points[1] - points[0], points[2] - points[1], points[3] - points[2]
        torsion = np.einsum("ij,ij->i", np.cross(a, b), c)
        norms = (
            np.linalg.norm(a, axis=1)
            * np.linalg.norm(b, axis=1)
            * np.linalg.norm(c, axis=1)
        )
        valid = norms > 1e-12
        if not valid.any():
            return 0
        sense = float(np.mean(torsion[valid] / norms[valid]))
        return 0 if abs(sense) < HANDEDNESS_TOLERANCE else int(np.sign(sense))

    def _branched_hand(slot: int) -> int | None:
        """Sense of a repeat bonded to more than two rod repeats.

        Happens when lateral slots are emptied and different rods bond
        directly. The rod's own chain is the neighbour pair (p, n) with
        ONE proper rigid motion taking p onto this repeat and this
        repeat onto n (atoms in template order): the screw. Every such
        pair is a candidate; the sense is returned only when all
        candidates agree (a lattice translation between straight rods
        also qualifies, harmlessly: it carries no sense either), and
        None - unresolved, never a guess - otherwise.
        """
        here = coords[slot]
        senses: set[int] = set()
        states = sorted(neighbours[slot])
        for i, first in enumerate(states):
            for second in states[i + 1 :]:
                if not len(coords[first[0]]) == len(coords[second[0]]) == len(here):
                    continue
                before, after = _placed(first), _placed(second)
                # ONE motion taking (before, here) onto (here, after):
                # fitted on both repeats at once, since a single short
                # repeat (two atoms) leaves a free spin about itself
                source = np.concatenate([before, here])
                target = np.concatenate([here, after])
                origin, destination = source.mean(0), target.mean(0)
                rotation = kabsch(source - origin, target - destination)
                moved = (source - origin) @ rotation.T + destination
                if np.sqrt(np.mean(np.sum((moved - target) ** 2, axis=1))) > CHAIN_RMSD:
                    continue
                beyond = (after - origin) @ rotation.T + destination
                senses.add(_sense(np.stack([before, here, after, beyond])))
        return senses.pop() if len(senses) == 1 else None

    hands: dict[int, int | None] = {}
    for slot in members:
        if len(neighbours[slot]) > 2:
            hands[slot] = _branched_hand(slot)
            continue
        if len(neighbours[slot]) < 2:
            hands[slot] = None  # no rod chain through this repeat
            continue
        walk = [(slot, (0, 0, 0)), min(neighbours[slot])]
        while len(walk) < 4:
            current_slot, current_image = walk[-1]
            if len(neighbours[current_slot]) != 2:
                break
            steps = [
                (s, tuple(a + b for a, b in zip(current_image, image, strict=True)))
                for s, image in neighbours[current_slot]
            ]
            forward = [state for state in steps if state != walk[-2]]
            if len(forward) != 1:
                break
            walk.append(forward[0])  # type: ignore[arg-type]
        sizes = {len(coords[s]) for s, _ in walk}
        if len(walk) < 4 or len(sizes) != 1:
            # the chain branches further along: resolve it from here
            hands[slot] = _branched_hand(slot)
            continue
        hands[slot] = _sense(np.stack([_placed(state) for state in walk]))
    return hands


def mirrored_repeat(repeat: RodRepeat) -> RodRepeat:
    """The enantiomer of a rod repeat: azimuths and screw angle negated.

    Exactly what ``build_rod`` places on an opposite-handed run (the
    template reflected through its local xz plane, y -> -y).
    """
    angle = -repeat.screw_angle
    if angle <= -180.0:
        angle += 360.0
    return replace(repeat, angular=-repeat.angular, screw_angle=angle)


def _hand_of(repeat: RodRepeat) -> int:
    """Sign of a repeat's screw sense; 0 for no screw or a half turn."""
    angle = repeat.screw_angle
    if abs(angle) < 1.0 or abs(angle) > 179.0:
        return 0
    return 1 if angle > 0 else -1


def _rod_counts(
    framework: Framework,
    names: set[str],
    rods: Mapping[str, RodFragment | RodRepeat] | None,
) -> Counter[str]:
    """Rod-repeat counts per rod identity, the two hands told apart."""
    hands = rod_handedness(framework)
    slot_names = framework.slots
    per_name: dict[str, Counter[int | None]] = {}
    for slot, hand in hands.items():
        per_name.setdefault(slot_names[slot], Counter())[hand] += 1
    counts: Counter[str] = Counter()
    for name, by_hand in per_name.items():
        library_rod = rods.get(name) if rods is not None else None
        if library_rod is not None:
            repeat = _repeat_of(library_rod)
            own = _hand_of(repeat)
            if own != 0 and (None in by_hand or 0 in by_hand):
                raise ValueError(
                    f"Rod {name} is chiral but the helix sense of "
                    f"{by_hand[None] + by_hand[0]} of its repeats could not be "
                    "measured: refusing to guess which enantiomer they are."
                )
            for hand, count in by_hand.items():
                if own == 0 or hand == own:
                    counts[name] += count
                    continue
                # the reflected template: its own identity in the vocabulary
                base = _SUFFIX.sub("", name)
                matched = match_rod(rods, mirrored_repeat(repeat), base)  # type: ignore[arg-type]
                counts[matched if matched is not None else f"unmatched:{base}"] += count
        elif None in by_hand:
            raise ValueError(
                f"The helix sense of {by_hand[None]} repeats of rod {name} "
                "could not be measured and no rod vocabulary says whether "
                "it is chiral: refusing to guess whether they are one rod."
            )
        elif {+1, -1} <= set(by_hand):
            # both hands, no vocabulary to say which is the library rod:
            # label them by measured sense; measured-achiral repeats
            # (no sense to label) keep the plain name
            counts[f"{name}(-)"] += by_hand[-1]
            counts[f"{name}(+)"] += by_hand[+1]
            if by_hand[0]:
                counts[name] += by_hand[0]
        else:
            counts[name] += sum(by_hand.values())
    return counts


def from_framework(
    framework: Framework,
    nets: tuple[str, ...] | None = None,
    fold: int = 1,
    rods: Mapping[str, RodFragment | RodRepeat] | None = None,
) -> RodAssemblyFingerprint:
    """Rod-aware fingerprint of a ``build_rod`` framework.

    Every rod-repeat slot holds exactly one chemical repeat, so the rod
    count is its slot count; lateral slots count as finite blocks. The
    names are the library names the framework was built from (per-atom
    ``sbu`` provenance). ``nets`` defaults to the blueprint name, read
    from the framework name ``build_rod`` sets (``<topology>_<rod>``);
    pass it explicitly for renamed frameworks. ``fold`` as in the
    finite ``fingerprint.from_framework``.

    **Handedness.** A multi-rod build places the reflected template on
    opposite-handed runs under the same ``sbu`` name, so each repeat's
    sense is measured (:func:`rod_handedness`). With ``rods`` (the
    vocabulary the framework was built from, e.g. ``harvest.rods``)
    a repeat of the library rod's own sense keeps its name and a
    mirrored one is renamed to the vocabulary entry matching
    :func:`mirrored_repeat` (``RodRepeat.matches``, signed screw), or
    ``unmatched:<base>`` when the vocabulary holds only one hand -
    the same names ``from_deconstruction`` gives the two enantiomers.
    Without ``rods``, a single-handed build keeps the plain name and a
    two-handed one is split into ``<name>(+)`` / ``<name>(-)`` by
    measured sense (which hand is the library rod is not recorded).
    """
    names = rod_names(framework)
    counts = Counter(framework.slots.values())
    rod_counts = _rod_counts(framework, names, rods)
    block_counts = Counter({n: c for n, c in counts.items() if n not in names})
    if nets is None:
        # build_rod names the framework "<topology>_<rod>"; editing
        # appends suffixes (supercell "_2x1x1", interpenetrate "_cat2")
        (rod_name,) = names
        net = framework.name
        cut = net.rfind(f"_{rod_name}")
        nets = (net[:cut] if cut > 0 else net,)
    rod_pairs, block_pairs = _reduced_jointly(rod_counts, block_counts)
    return RodAssemblyFingerprint(
        nets=tuple(sorted(nets)),
        rods=rod_pairs,
        blocks=block_pairs,
        fold=fold,
    )
