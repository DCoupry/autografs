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
atom and each lateral linker's name on its atoms, so the two directions
meet:

>>> harvest = mofgen.harvest(["rod-mof.cif"])
>>> experimental = rod_fingerprint.from_deconstruction(
...     mofgen.deconstruct("rod-mof.cif"),
...     rods=harvest.rods, library=harvest.fragments)
>>> built = mofgen.build_rod(topology, harvest.rods["rod_OZn"], linker)
>>> experimental == rod_fingerprint.from_framework(built)

The finite :class:`autografs.fingerprint.AssemblyFingerprint` is left
untouched (same value, same hash); a :class:`RodAssemblyFingerprint` is
a different type and never equals a finite one - a rod MOF and a
finite MOF are never the same assembly.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import gcd
from typing import TYPE_CHECKING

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
    "rod_names",
    "rod_slots",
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


def rod_slots(framework: Framework) -> set[int]:
    """Slot ids holding rod repeats (see :func:`rod_names`)."""
    names = rod_names(framework)
    return {slot for slot, sbu in framework.slots.items() if sbu in names}


def from_framework(
    framework: Framework,
    nets: tuple[str, ...] | None = None,
    fold: int = 1,
) -> RodAssemblyFingerprint:
    """Rod-aware fingerprint of a ``build_rod`` framework.

    Every rod-repeat slot holds exactly one chemical repeat, so the rod
    count is its slot count; lateral slots count as finite blocks. The
    names are the library names the framework was built from (per-atom
    ``sbu`` provenance). ``nets`` defaults to the blueprint name, read
    from the framework name ``build_rod`` sets (``<topology>_<rod>``);
    pass it explicitly for renamed frameworks. ``fold`` as in the
    finite ``fingerprint.from_framework``.
    """
    names = rod_names(framework)
    counts = Counter(framework.slots.values())
    rod_counts = Counter({n: c for n, c in counts.items() if n in names})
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
