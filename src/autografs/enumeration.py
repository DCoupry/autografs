"""Steric ranking of the SBU combinations ``build_all`` enumerates.

``build_all`` enumerates every compatible (slot type -> SBU) combination
of a net, or a seeded sample of them. The sieve behind that list judges
arm *directions* only, so on a 2-connected slot every ditopic linker
"fits", whatever its length - and most of the enumerated combinations
are proportioned so that no single cell scale suits every edge.

``validation.edge_scales`` measures exactly that: the cell scale each
blueprint edge demands, whose spread (max/min, ``scale_spread``) is the
corpus-measured packing predictor behind ``suggest_mappings`` (spread
below 1.05: 30% of builds clash-free; above 1.6: 1 in 160). This module
scores every enumerated combination by that spread, so ``build_all`` can
build the best-proportioned combinations first, or only the best ``k``.

What it is and is not
---------------------
The spread is a *proxy* for packing, computed from the blueprint and the
units alone. Ranking by it is an ordering by predicted steric balance,
not by build quality; in particular the lowest-spread combination is not
guaranteed to be the best structure (minimizing the spread further than
``balance_mappings``' per-slot choice was measured to improve the proxy
and worsen the result). Pruning to the best ``k`` has not been measured
against realized outcomes over a corpus; treat it as a cost control.

The per-(slot, SBU) part of the calculation - including the arm
assignment by Hungarian matching on polytopic slots - is computed once
and reused across every combination, so scoring a combination costs a
pass over the slots' tags, not a fresh ``edge_scales`` call.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from autografs.validation import (
    scale_spread,
    scales_from_slot_lengths,
    slot_edge_lengths,
)

__all__ = [
    "combination_spreads",
    "rank_combinations",
]


def combination_spreads(
    topology,
    slot_types: Sequence,
    choices: Sequence[tuple[str, ...]],
    sbus: Mapping,
) -> list[float | None]:
    """Predicted edge-scale spread of each SBU-name combination.

    Parameters
    ----------
    topology : Topology
        The blueprint.
    slot_types : sequence of slot-type Fragments
        Keys of ``topology.mappings``, in the order the names of each
        combination follow.
    choices : sequence of tuple[str, ...]
        One SBU name per slot type, per combination.
    sbus : Mapping[str, Fragment]
        Name -> Fragment lookup (the SBU library).

    Returns
    -------
    list[float | None]
        ``scale_spread(edge_scales(...))`` for each combination, exactly
        as ``validation.edge_scales`` computes it for the equivalent
        slot-index mapping; None where the blueprint has too few paired
        edges to compare.
    """
    cache: dict[tuple[int, str], tuple | None] = {}

    def lengths(slot_index: int, name: str):
        key = (slot_index, name)
        if key not in cache:
            cache[key] = slot_edge_lengths(topology, slot_index, sbus[name])
        return cache[key]

    spreads: list[float | None] = []
    for choice in choices:
        per_slot = []
        for slot_type, name in zip(slot_types, choice, strict=True):
            for slot_index in topology.mappings[slot_type]:
                entry = lengths(slot_index, name)
                if entry is not None:
                    per_slot.append(entry)
        spreads.append(scale_spread(scales_from_slot_lengths(per_slot)))
    return spreads


def rank_combinations(
    topology,
    slot_types: Sequence,
    choices: Sequence[tuple[str, ...]],
    sbus: Mapping,
    keep_best: int | None = None,
) -> list[tuple[str, ...]]:
    """Order combinations by predicted spread, optionally keeping the best k.

    Lowest spread first (1.0 is perfect agreement); ties keep their
    enumeration order, and combinations whose spread cannot be computed
    (None) go last, in enumeration order. ``keep_best`` truncates the
    ranked list; None keeps every combination.
    """
    if keep_best is not None and keep_best < 1:
        raise ValueError(f"keep_best must be a positive integer, got {keep_best}")
    spreads = combination_spreads(topology, slot_types, choices, sbus)
    order = sorted(
        range(len(choices)),
        key=lambda i: (
            spreads[i] is None,
            np.inf if spreads[i] is None else spreads[i],
            i,
        ),
    )
    ranked = [tuple(choices[i]) for i in order]
    return ranked if keep_best is None else ranked[:keep_best]
