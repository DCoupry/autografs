"""
Net verification and identification on labeled quotient graphs.

Verification: does a built framework realize its blueprint? The build
gates check geometry (``max_rmsd``) and overlap (``min_distance``),
but neither verifies that the output actually realizes the requested
topology - mis-paired tags or a bond through the wrong periodic image
would pass both while building a different net. Comparing labeled
quotient graphs closes that gap.

Both a Topology and a built Framework reduce to the same object: one
node per slot, and one edge per inter-slot bond carrying an integer
*voltage* (the periodic image offset between the two slots' home-cell
representatives). Because every built atom records which blueprint
slot it fills (the ``slot`` provenance attribute), the two quotient
graphs share their node labels, and verification is an exact multiset
comparison of canonicalized edges - no graph isomorphism search.

>>> mof = mofgen.build(topology, mappings, verify_net=True)   # gated
>>> mof.verify_net(topology)                                  # explicit

Identification: which library net does an *unlabeled* quotient graph
realize? Deconstruction (autografs.deconstruct) produces a quotient
graph with arbitrary node ids, so the multiset comparison above does
not apply. Instead each net is reduced to a cell-choice-invariant
signature - the multiset of per-vertex coordination sequences of the
underlying periodic graph, with 1-coordinated vertices (caps) pruned
and 2-coordinated vertices (edge centers, ditopic linkers) contracted
first - and matched against signatures computed the same way from the
topology library. This is the CrystalNets/ToposPro approach:
coordination sequences are not a proof of isomorphism, but they are an
almost-unique invariant across known net archives, and matching is
against a fixed library, so collisions surface as multiple candidates
rather than silent errors.

>>> identify_net(framework_quotient_edges(mof), mofgen.topologies)
['pcu']
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from weakref import WeakKeyDictionary

import numpy as np

from autografs.exceptions import NetMismatchError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from autografs.framework import Framework
    from autografs.topology import Topology

__all__ = [
    "topology_quotient_edges",
    "topology_rod_quotient_edges",
    "framework_quotient_edges",
    "contract_quotient_edges",
    "verify_net",
    "coordination_sequences",
    "net_signature",
    "identify_net",
    "SlotRun",
    "axial_runs",
    "HelicalRun",
    "helical_runs",
    "NetMatches",
]

logger = logging.getLogger(__name__)

# fractional coordinates are rounded to this many decimals before the
# integer/fractional split, so a center sitting a float-noise away
# from a cell boundary wraps identically on both sides
_WRAP_DECIMALS = 6

Edge = tuple[int, int, tuple[int, int, int]]


def _split_image(frac: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split fractional coords into integer image and wrapped remainder."""
    stabilized = np.round(np.asarray(frac, dtype=float), _WRAP_DECIMALS)
    image = np.floor(stabilized)
    return image.astype(int), stabilized - image


def _canonical(slot_a: int, slot_b: int, voltage: np.ndarray) -> Edge:
    """Direction-independent form of one quotient edge.

    An edge from a to b with voltage v equals the edge from b to a
    with voltage -v; self-edges (a slot bonded to its own image)
    canonicalize the voltage sign lexicographically.
    """
    v0, v1, v2 = (int(x) for x in voltage)
    v = (v0, v1, v2)
    negated = (-v0, -v1, -v2)
    if slot_a < slot_b:
        return (slot_a, slot_b, v)
    if slot_b < slot_a:
        return (slot_b, slot_a, negated)
    return (slot_a, slot_a, max(v, negated))


def _require_provenance(framework: Framework) -> None:
    if any("slot" not in data for _, data in framework.graph.nodes(data=True)):
        raise NetMismatchError(
            "The framework graph carries no slot provenance; net "
            "verification needs the per-atom 'slot' attributes recorded "
            "at build time."
        )


def _topology_slot_images(topology: Topology) -> dict[int, np.ndarray]:
    """Home-cell image of every blueprint slot's dummy centroid.

    These are the shared gauge for both quotient graphs: the builder
    places each SBU with its dummy centroid exactly at the blueprint
    slot center, so using the blueprint's integer/fractional split on
    both sides removes the per-node gauge freedom that would otherwise
    let float noise at a cell boundary flip a voltage.
    """
    inv_cell = np.linalg.inv(topology.cell.matrix)
    images: dict[int, np.ndarray] = {}
    for slot_index, slot in enumerate(topology.slots):
        dummy_idx = [
            i for i, site in enumerate(slot.atoms) if site.specie.symbol == "X"
        ]
        dummy_frac = np.asarray(slot.atoms.cart_coords)[dummy_idx] @ inv_cell
        images[slot_index], _ = _split_image(dummy_frac.mean(axis=0))
    return images


def topology_quotient_edges(topology: Topology) -> Counter[Edge]:
    """The blueprint's labeled quotient graph as an edge multiset.

    Nodes are slot indices; one edge per shared blueprint dummy (the
    same tag on two slots), with the voltage worked out from the
    dummies' coincident positions and the slots' home-cell images.
    """
    inv_cell = np.linalg.inv(topology.cell.matrix)
    images = _topology_slot_images(topology)
    tag_sites: dict[int, list[tuple[int, np.ndarray]]] = {}
    for slot_index, slot in enumerate(topology.slots):
        dummy_idx = [
            i for i, site in enumerate(slot.atoms) if site.specie.symbol == "X"
        ]
        dummy_frac = np.asarray(slot.atoms.cart_coords)[dummy_idx] @ inv_cell
        for i, dummy in zip(dummy_idx, dummy_frac, strict=True):
            tag = int(slot.atoms[i].properties["tags"])
            tag_sites.setdefault(tag, []).append((slot_index, dummy))
    edges: Counter[Edge] = Counter()
    for tag in sorted(tag_sites):
        entries = tag_sites[tag]
        if len(entries) < 2:
            continue
        # >2 slots on one tag is malformed input; prepare_build warns
        # and bonds the first two, so the quotient must mirror that
        (slot_a, frac_a), (slot_b, frac_b) = entries[:2]
        shift = np.round(frac_a - frac_b).astype(int)
        voltage = images[slot_b] + shift - images[slot_a]
        edges[_canonical(slot_a, slot_b, voltage)] += 1
    return edges


def framework_quotient_edges(
    framework: Framework, images: dict[int, np.ndarray] | None = None
) -> Counter[Edge]:
    """The built framework's labeled quotient graph as an edge multiset.

    Nodes are the ``slot`` provenance ids; one edge per inter-slot
    bond, with the voltage recovered from the bond's minimum-image
    crossing and the slots' home-cell images (coordinates are
    unwrapped cartesian, so both are exact integer roundings).

    Parameters
    ----------
    framework : Framework
        The built framework.
    images : dict[int, np.ndarray] or None, optional
        Home-cell image per slot id. verify_net passes the blueprint's
        (see _topology_slot_images) so both sides share one gauge;
        when omitted, images are derived from each placed SBU's atom
        centroid - fine standalone, but a centroid within float noise
        of a cell boundary may wrap differently than the blueprint's.
    """
    graph = framework.graph
    _require_provenance(framework)
    inv_cell = np.linalg.inv(framework.cell)
    if images is None:
        by_slot: dict[int, list[int]] = {}
        for node, data in graph.nodes(data=True):
            by_slot.setdefault(data["slot"], []).append(node)
        images = {}
        for slot, nodes in by_slot.items():
            center = np.mean(
                [np.asarray(graph.nodes[n]["coord"], dtype=float) for n in nodes],
                axis=0,
            )
            images[slot], _ = _split_image(center @ inv_cell)
    edges: Counter[Edge] = Counter()
    for u, v in graph.edges():
        slot_u = graph.nodes[u]["slot"]
        slot_v = graph.nodes[v]["slot"]
        delta = np.asarray(graph.nodes[u]["coord"], dtype=float) - np.asarray(
            graph.nodes[v]["coord"], dtype=float
        )
        shift = np.round(delta @ inv_cell).astype(int)
        if slot_u == slot_v and not np.any(shift):
            # a bond internal to one placed SBU (coords are unwrapped,
            # so intra-fragment bonds never cross a boundary). A
            # same-slot bond WITH a crossing is a genuine quotient
            # self-loop - a unit bonding its own periodic image, which
            # emptied edge-center slots make real (#179)
            continue
        edges[_canonical(slot_u, slot_v, images[slot_v] + shift - images[slot_u])] += 1
    return edges


def verify_net(
    framework: Framework,
    topology: Topology,
    runs: Sequence[SlotRun | HelicalRun] | None = None,
) -> None:
    """Check that a built framework realizes its blueprint topology.

    Compares the labeled quotient graphs (slots + inter-slot bonds
    with periodic image voltages) as exact edge multisets - possible
    because the build records which blueprint slot every atom fills.
    Only meaningful for as-built frameworks: supercells, stacks and
    defective frameworks intentionally change the quotient graph.

    Parameters
    ----------
    framework : Framework
        The built framework (untouched by post-build editing).
    topology : Topology
        The blueprint it was built on.
    runs : sequence of SlotRun or HelicalRun, optional
        Rod frameworks only: the slot run(s) the rod was laid down on.
        When given, verification is against exactly that rod form
        instead of every run detection finds on the blueprint - the
        only route for a blueprint detection cannot read, such as a
        structure's own P1 self-blueprint. Ignored for finite builds.

    Raises
    ------
    NetMismatchError
        If the slot sets or the bonded quotient edges differ - the
        framework does not realize the blueprint's net.

    Notes
    -----
    Rod frameworks (``Framework.is_rod``) take a different route: their
    slots are rod repeats and linker placements, not blueprint slots, so
    the exact-multiset comparison does not apply. They are verified
    against the blueprint's points-of-extension form instead (see
    _verify_rod_net).
    """
    _require_provenance(framework)
    if framework.is_rod:
        _verify_rod_net(framework, topology, runs)
        return
    # slots deliberately left empty (#179) exist in the blueprint but
    # not in the build; contract them out of the blueprint's quotient
    # so both sides describe the same net
    empty_slots = set(framework.graph.graph.get("empty_slots", ()))
    built_slots = set(framework.slots)
    blueprint_slots = set(range(len(topology))) - empty_slots
    if built_slots != blueprint_slots:
        raise NetMismatchError(
            f"Framework {framework.name!r} fills slots "
            f"{sorted(built_slots)} but topology {topology.name!r} has "
            f"slots {sorted(blueprint_slots)}."
        )
    blueprint = topology_quotient_edges(topology)
    if empty_slots:
        blueprint = _contract_slots(blueprint, empty_slots)
    # both quotient graphs use the blueprint's slot images: one shared
    # gauge, so equal nets compare equal edge-for-edge (see
    # _topology_slot_images)
    built = framework_quotient_edges(framework, images=_topology_slot_images(topology))
    if built == blueprint:
        return
    missing = blueprint - built
    extra = built - blueprint
    details = []
    if missing:
        details.append(f"missing inter-SBU bonds: {sorted(missing.elements())}")
    if extra:
        details.append(f"unexpected inter-SBU bonds: {sorted(extra.elements())}")
    raise NetMismatchError(
        f"Framework {framework.name!r} does not realize topology "
        f"{topology.name!r} ({'; '.join(details)}). Edges are "
        "(slot_a, slot_b, periodic image voltage)."
    )


def _contract_slots(edges: Counter[Edge], slots: set[int]) -> Counter[Edge]:
    """Contract specific 2-coordinated vertices out of a quotient graph.

    The targeted cousin of _prune_and_contract's 2-coordination rule:
    each listed vertex's two half-edges are spliced into one direct
    edge between its neighbours, chaining the voltages. Used to bring
    a blueprint down to the form a build with deliberately emptied
    slots realizes (#179).
    """
    adjacency = _adjacency(edges)
    for slot in sorted(slots):
        halves = adjacency.get(slot)
        if halves is None or len(halves) != 2 or slot in {n for n, _ in halves}:
            raise NetMismatchError(
                f"Cannot contract slot {slot}: not a 2-coordinated "
                "vertex of the blueprint's quotient graph."
            )
        _splice_out(adjacency, slot)
    return _edges_from_adjacency(adjacency)


def _verify_rod_net(
    framework: Framework,
    topology: Topology,
    runs: Sequence[SlotRun | HelicalRun] | None = None,
) -> None:
    """Verify a rod framework against its blueprint's PoE form.

    A rod build (``build_rod``) records its continuation as direct
    point-of-extension edges (rod repeat -> next repeat) and lays down
    ``n_repeats`` copies along the axis, so its quotient is a supercell
    with rod-repeat and linker-placement vertices - it shares no slot
    labels with the blueprint, and it is not one crystallographic
    period. Both obstacles fall to a cell-choice-invariant signature
    comparison (the gcd reduction folds the supercell): the framework's
    uncontracted signature must equal the signature of the blueprint's
    rod-form quotient (``topology_rod_quotient_edges``, which contracts
    the run's axial edge centers into the same direct PoE edges) for at
    least one of the blueprint's runs. Uncontracted, so the linkers'
    2-connected decoration is checked, not blurred away.

    With ``runs`` given, the rod form is built on exactly those runs
    and nothing is detected: the caller laid the rod down on them, so
    they are the blueprint the build answers to. That is the only
    route for a self-blueprint (``rod_topology_from_deconstruction``):
    a P1 cell with one node slot per chemical repeat and no edge
    centers has nothing straight or helical for detection to find, and
    the corpus arm that leaned on detection recorded zero
    verifications out of 203 composition-exact rebuilds for that
    reason alone.

    Raises
    ------
    NetMismatchError
        When no run's PoE form matches - a mis-wired build (a dropped
        continuation, a linker bonded to the wrong unit) shifts the
        coordination sequences and no run agrees.
    """
    built = net_signature(framework_quotient_edges(framework), contract=False)
    # slots the build deliberately left empty (their neighbours bond
    # directly); contracted out of the blueprint alongside the runs' own
    # edge centers so the two forms are comparable
    empty_slots = framework.graph.graph.get("rod_empty_slots", ())
    candidates: list[list[SlotRun | HelicalRun]]
    if runs is not None:
        candidates = [list(runs)]
    else:
        # candidate rod-form quotients: helical runs grouped by screw
        # order (a net can carry several - unc has a 2_1 and a 4_1 over
        # the same nodes - and only one order is the rod's; a
        # cross-linked multi-rod net like etb has one rod per helix, all
        # the same order), or each straight axial run on its own
        # (pcu-family)
        by_order: dict[int, list[HelicalRun]] = {}
        seen: dict[int, set[frozenset[int]]] = {}
        for run in helical_runs(topology):
            nodes = frozenset(
                s
                for s in run.slots
                if len(topology.slots[s].atoms.indices_from_symbol("X")) > 2
            )
            if nodes in seen.setdefault(run.screw_order, set()):
                continue
            seen[run.screw_order].add(nodes)
            by_order.setdefault(run.screw_order, []).append(run)
        candidates = [list(group) for group in by_order.values()]
        candidates.extend([run] for run in axial_runs(topology))
    if not candidates:
        raise NetMismatchError(
            f"Topology {topology.name!r} has no axial or helical slot run; "
            f"rod framework {framework.name!r} cannot be verified against it."
        )
    for run_group in candidates:
        blueprint = net_signature(
            topology_rod_quotient_edges(topology, run_group, empty_slots),
            contract=False,
        )
        if built == blueprint:
            return
    where = "the given run(s)" if runs is not None else "any rod run of the blueprint"
    raise NetMismatchError(
        f"Rod framework {framework.name!r} does not realize topology "
        f"{topology.name!r}: its points-of-extension signature matches "
        f"{where} on none of {len(candidates)} candidate rod form(s)."
    )


# ---------------------------------------------------------------------
# net identification
# ---------------------------------------------------------------------

# shells of the coordination sequence used in net signatures. Ten is
# the CrystalNets/ToposPro convention: empirically enough to separate
# every net in the known archives
SIGNATURE_SHELLS = 10

Voltage = tuple[int, int, int]
# node -> outgoing (neighbor, voltage) half-edges, one per edge end,
# so len(adjacency[n]) is n's degree in the periodic graph
_Adjacency = dict[int, list[tuple[int, Voltage]]]


def _negate(voltage: Voltage) -> Voltage:
    return (-voltage[0], -voltage[1], -voltage[2])


def _add(a: Voltage, b: Voltage) -> Voltage:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _adjacency(edges: Counter[Edge]) -> _Adjacency:
    """Directed half-edge adjacency of a quotient edge multiset.

    Every quotient edge contributes one half-edge at each end (a
    self-edge contributes two at its node, one per voltage sign), so
    vertex degrees in the periodic graph fall out as list lengths.
    """
    adjacency: _Adjacency = defaultdict(list)
    for (node_a, node_b, voltage), multiplicity in edges.items():
        for _ in range(multiplicity):
            adjacency[node_a].append((node_b, voltage))
            adjacency[node_b].append((node_a, _negate(voltage)))
    return dict(adjacency)


def _splice_out(adjacency: _Adjacency, node: int) -> None:
    """Splice a 2-coordinated vertex out of the adjacency, in place.

    The vertex's two half-edges become one direct edge between its
    neighbors, seen from both ends; the contracted edge runs
    nb_a -> node -> nb_b, so its voltage chains the two hops. The
    caller has already checked the vertex is a plain 2-coordinated
    one (two half-edges, neither a self-loop).
    """
    (nb_a, v_a), (nb_b, v_b) = adjacency[node]
    adjacency[nb_a].remove((node, _negate(v_a)))
    adjacency[nb_b].remove((node, _negate(v_b)))
    adjacency[nb_a].append((nb_b, _add(_negate(v_a), v_b)))
    adjacency[nb_b].append((nb_a, _add(_negate(v_b), v_a)))
    del adjacency[node]


def _edges_from_adjacency(adjacency: _Adjacency) -> Counter[Edge]:
    """Canonical edge multiset of a half-edge adjacency.

    Every non-loop edge was seen from both ends and every self-loop
    from both voltage signs (canonicalized to one key), so the raw
    counts are halved.
    """
    edges: Counter[Edge] = Counter()
    for node, halves in adjacency.items():
        for neighbor, voltage in halves:
            edges[_canonical(node, neighbor, np.asarray(voltage))] += 1
    return Counter({edge: mult // 2 for edge, mult in edges.items()})


def _prune_and_contract(adjacency: _Adjacency, contract: bool = True) -> _Adjacency:
    """Reduce a quotient graph to its topology-bearing vertices.

    Iteratively removes 1-coordinated vertices (capping ligands and
    other dead ends carry no net information) and, when ``contract``
    is set, contracts 2-coordinated vertices into a single edge
    joining their neighbors (edge centers in blueprints and ditopic
    linkers in deconstructed frameworks are the same edge of the
    underlying net). A vertex whose two half-edges form a self-loop
    cannot be contracted and is left in place, so a pure-cycle
    component terminates the loop.
    """
    adjacency = {node: list(halves) for node, halves in adjacency.items()}
    changed = True
    while changed:
        changed = False
        for node in list(adjacency):
            halves = adjacency.get(node)
            if halves is None or node in {n for n, _ in halves}:
                continue
            if len(halves) == 1:
                ((neighbor, voltage),) = halves
                adjacency[neighbor].remove((node, _negate(voltage)))
                del adjacency[node]
                changed = True
            elif len(halves) == 2 and contract:
                _splice_out(adjacency, node)
                changed = True
    return adjacency


def contract_quotient_edges(
    edges: Counter[Edge], contract: bool = True
) -> Counter[Edge]:
    """Quotient edge multiset reduced to its topology-bearing vertices.

    Prunes 1-coordinated vertices and (by default) contracts
    2-coordinated ones, so a blueprint's edge centers and a
    deconstruction's ditopic linkers both collapse into the single net
    edge they subdivide (see _prune_and_contract). Two embeddings of
    the same net therefore reduce to comparable graphs whatever their
    decoration.

    Parameters
    ----------
    edges : Counter[Edge]
        Labeled quotient graph.
    contract : bool, optional
        Contract 2-coordinated vertices as well as pruning caps.

    Returns
    -------
    Counter[Edge]
        The reduced multiset, in the same canonical edge form as the
        input. Vertex ids are those of the surviving vertices.
    """
    return _edges_from_adjacency(
        _prune_and_contract(_adjacency(edges), contract=contract)
    )


def coordination_sequences(
    edges: Counter[Edge], shells: int = SIGNATURE_SHELLS
) -> dict[int, tuple[int, ...]]:
    """Coordination sequence of every quotient vertex.

    The coordination sequence of a vertex counts the vertices of the
    *periodic* graph (the infinite unfolding of the quotient graph) at
    each graph distance 1..shells - the classic per-vertex topology
    invariant of crystal chemistry. Computed by breadth-first search
    over (vertex, periodic image) states.

    Parameters
    ----------
    edges : Counter[Edge]
        Labeled quotient graph as produced by topology_quotient_edges
        or framework_quotient_edges.
    shells : int, optional
        Number of coordination shells to expand.

    Returns
    -------
    dict[int, tuple[int, ...]]
        Vertex id to its coordination sequence, one count per shell.
    """
    adjacency = _adjacency(edges)
    sequences: dict[int, tuple[int, ...]] = {}
    for source in adjacency:
        origin = (source, (0, 0, 0))
        visited: set[tuple[int, Voltage]] = {origin}
        frontier = [origin]
        counts = []
        for _ in range(shells):
            new_frontier = []
            for node, image in frontier:
                for neighbor, voltage in adjacency[node]:
                    state = (neighbor, _add(image, voltage))
                    if state not in visited:
                        visited.add(state)
                        new_frontier.append(state)
            counts.append(len(new_frontier))
            frontier = new_frontier
        sequences[source] = tuple(counts)
    return sequences


Signature = tuple[tuple[tuple[int, ...], int], ...]


def net_signature(
    edges: Counter[Edge], shells: int = SIGNATURE_SHELLS, contract: bool = True
) -> Signature:
    """Cell-choice-invariant signature of a quotient graph.

    1-coordinated vertices are pruned and (by default) 2-coordinated
    vertices contracted first (see _prune_and_contract), then the
    multiset of coordination sequences is collected with its counts
    reduced by their gcd: a supercell of the same net multiplies every
    count by the same integer, so reduced counts compare equal across
    cell choices. Not a proof of isomorphism - distinct nets sharing
    all coordination sequences would collide - but an almost-unique
    invariant across the known net archives (the CrystalNets result).

    Parameters
    ----------
    edges : Counter[Edge]
        Labeled quotient graph.
    shells : int, optional
        Coordination sequence depth.
    contract : bool, optional
        With contraction (default) the signature identifies the
        underlying net regardless of how its edges are subdivided.
        Without it, 2-coordinated vertices (blueprint edge centers,
        ditopic linkers) count as vertices of their own, which
        separates a net from its edge-decorated derivatives - the
        finer of the two matching tiers in identify_net.

    Returns
    -------
    Signature
        Sorted tuple of (coordination sequence, reduced count) pairs;
        empty when nothing remains after pruning.
    """
    quotient = contract_quotient_edges(edges, contract=contract)
    counts = Counter(coordination_sequences(quotient, shells=shells).values())
    if not counts:
        return ()
    divisor = math.gcd(*counts.values())
    return tuple(sorted((seq, mult // divisor) for seq, mult in counts.items()))


# Topology neither defines __eq__ nor __hash__, so the cache is keyed
# by object identity - correct because LazyTopologyLibrary caches
# materialized topologies for the session. Weak keys let entries die
# with their Topology, so a long session cycling custom libraries does
# not pin every library it ever identified against.
_SIGNATURE_CACHE: WeakKeyDictionary[Topology, dict[tuple[int, bool], Signature]] = (
    WeakKeyDictionary()
)


def _topology_signature_cached(
    topology: Topology, shells: int, contract: bool
) -> Signature:
    """Signature of a library topology, cached per Topology object."""
    cached = _SIGNATURE_CACHE.setdefault(topology, {})
    key = (shells, contract)
    if key not in cached:
        cached[key] = net_signature(
            topology_quotient_edges(topology), shells=shells, contract=contract
        )
    return cached[key]


def _degree_profile(degrees: list[int]) -> tuple[tuple[int, int], ...]:
    """Reduced multiset of topology-bearing vertex degrees.

    Degrees 1 and 2 are dropped (pruned/contracted away by the
    signature) and the remaining counts divided by their gcd, giving a
    supercell-invariant prefilter that is much cheaper than a
    signature: it needs only per-vertex connectivities, which the
    topology library exposes without materializing Topology objects.
    """
    counts = Counter(d for d in degrees if d > 2)
    if not counts:
        return ()
    divisor = math.gcd(*counts.values())
    return tuple(sorted((degree, mult // divisor) for degree, mult in counts.items()))


class NetMatches(list):
    """Sorted matching net names, with the matching tier attached.

    Behaves as a plain ``list[str]`` (existing callers are unaffected);
    ``tier`` records how identify_net matched: "exact" when the
    uncontracted signatures agreed (the net itself, distinct from its
    edge-decorated derivatives), "contracted" when only the
    contraction-blind fallback matched (the underlying net, however
    its edges are subdivided), None when nothing matched. List
    operations (slicing, concatenation) return plain lists and drop
    the attribute. ``undecided`` lists signature matches that
    ``identify_net(..., exact=True)`` could neither confirm nor refute
    (an unstable net, see autografs.net_exact); it is always empty
    without ``exact``.
    """

    tier: Literal["exact", "contracted"] | None
    undecided: list[str]

    def __init__(
        self,
        names: Iterable[str] = (),
        tier: Literal["exact", "contracted"] | None = None,
        undecided: Iterable[str] = (),
    ) -> None:
        super().__init__(names)
        self.tier = tier
        self.undecided = list(undecided)


def identify_net(
    edges: Counter[Edge],
    topologies: Mapping[str, Topology],
    shells: int = SIGNATURE_SHELLS,
    exact: bool = False,
) -> NetMatches:
    """Names of the library nets matching a quotient graph's signature.

    Candidates are prefiltered on the reduced degree multiset of their
    topology-bearing vertices (read from the library's raw payload
    when available, so the full RCSR library is scanned without
    materializing it), then matched in two tiers: first on the exact
    uncontracted signature (2-coordinated vertices counted, so a net
    and its edge-decorated derivatives stay distinct), and only if
    nothing matches exactly, on the contracted signature (the
    underlying net, however its edges are subdivided).

    Parameters
    ----------
    edges : Counter[Edge]
        Labeled quotient graph of the structure to identify.
    topologies : Mapping[str, Topology]
        Topology library to match against (e.g. Autografs.topologies).
    shells : int, optional
        Coordination sequence depth; both sides use the same value.
    exact : bool, optional
        Confirm every signature match with an exact periodic-graph
        isomorphism test (autografs.net_exact.nets_isomorphic) on the
        tier's reduced quotient graphs. Refuted candidates are dropped,
        undecidable ones (an unstable net) move to ``undecided``
        instead of the match list; a tier left with neither falls
        through to the next. Default False: signatures only, as before.

    Returns
    -------
    NetMatches
        Sorted names of the matching nets - usually one, empty when
        nothing in the library matches, several only if the library
        holds nets that share all coordination sequences. The result
        is a plain list of names carrying a ``tier`` attribute
        ("exact", "contracted", or None) that records which tier
        matched - worth checking before trusting a deconstruction:
        a contracted-tier answer is blind to edge decoration.
    """
    contracted = net_signature(edges, shells=shells, contract=True)
    if not contracted:
        return NetMatches()
    # the first coordination shell of a vertex is its degree; the
    # profile is contraction-invariant, so it prefilters both tiers
    target_profile = _degree_profile(
        [seq[0] for seq, mult in contracted for _ in range(mult)]
    )
    raw_items = getattr(topologies, "raw_items", None)
    if raw_items is not None:
        candidates = [
            name
            for name, payload in raw_items()
            if _degree_profile(
                [slot["species"].count("X") for slot in payload.get("slots", [])]
            )
            == target_profile
        ]
    else:
        candidates = [
            name
            for name, topology in topologies.items()
            if _degree_profile(
                [len(slot.atoms.indices_from_symbol("X")) for slot in topology.slots]
            )
            == target_profile
        ]
    uncontracted = net_signature(edges, shells=shells, contract=False)
    exact_matches = sorted(
        name
        for name in candidates
        if _topology_signature_cached(topologies[name], shells, False)
        == uncontracted
    )
    if exact:
        confirmed, undecided = _confirm_exactly(
            edges, exact_matches, topologies, shells, contract=False
        )
        if confirmed or undecided:
            logger.debug(f"identify_net: exact tier confirmed {confirmed}")
            return NetMatches(confirmed, tier="exact", undecided=undecided)
    elif exact_matches:
        logger.debug(f"identify_net: exact-tier match: {exact_matches}")
        return NetMatches(exact_matches, tier="exact")
    fallback = sorted(
        name
        for name in candidates
        if _topology_signature_cached(topologies[name], shells, True) == contracted
    )
    if exact:
        confirmed, undecided = _confirm_exactly(
            edges, fallback, topologies, shells, contract=True
        )
        logger.debug(f"identify_net: contracted tier confirmed {confirmed}")
        found = bool(confirmed or undecided)
        return NetMatches(
            confirmed, tier="contracted" if found else None, undecided=undecided
        )
    logger.debug(f"identify_net: contracted-tier match: {fallback or 'none'}")
    return NetMatches(fallback, tier="contracted" if fallback else None)


def _confirm_exactly(
    edges: Counter[Edge],
    names: list[str],
    topologies: Mapping[str, Topology],
    shells: int,
    contract: bool,
) -> tuple[list[str], list[str]]:
    """Split signature matches into exactly confirmed and undecided.

    Both sides are reduced as the tier's signature reduced them (caps
    pruned; 2-coordinated vertices contracted on the contracted tier
    only), then compared with net_exact.nets_isomorphic. Refuted names
    are dropped.
    """
    from autografs.net_exact import nets_isomorphic

    if not names:
        return [], []
    target = contract_quotient_edges(edges, contract=contract)
    confirmed: list[str] = []
    undecided: list[str] = []
    for name in names:
        reference = contract_quotient_edges(
            topology_quotient_edges(topologies[name]), contract=contract
        )
        verdict = nets_isomorphic(target, reference, shells=shells)
        if verdict is True:
            confirmed.append(name)
        elif verdict is None:
            undecided.append(name)
    return confirmed, undecided


@dataclass(frozen=True)
class SlotRun:
    """One straight axial slot run of a blueprint (rod Stage C).

    A run is a cyclic sequence of slots whose consecutive quotient
    steps are all parallel to one lattice direction and collinear -
    the chain of blueprint sites a straight rod building unit would
    occupy (node slots and the axial edge-center slots between them).
    Helical runs (tube-shaped, e.g. etb's points of extension) are out
    of scope here and stay with the MOF-74 work.

    Attributes
    ----------
    direction : tuple[int, int, int]
        The lattice generator the run closes on (net voltage of one
        period).
    slots : tuple[int, ...]
        Slot indices along the axis, one period, starting from the
        smallest index.
    period : float
        Length of one period along the axis (|direction @ cell|).
    nodes : tuple[int, ...] or None
        The run's point-of-extension slots, when the caller knows them.
        Detection leaves this None and rod building infers them from
        the blueprint convention (a node out-connects the 2-connected
        edge centers between them). A hand-built run - a structure's
        own blueprint, say - has no edge centers to tell apart and
        every slot on it is a node, which the convention cannot see.
    """

    direction: tuple[int, int, int]
    slots: tuple[int, ...]
    period: float
    nodes: tuple[int, ...] | None = None


def axial_runs(
    topology: Topology,
    tolerance: float = 1e-3,
    max_period: int = 8,
) -> list[SlotRun]:
    """Straight axial slot runs of a blueprint.

    Walks the blueprint's labeled quotient graph following steps whose
    cartesian displacement stays parallel to the starting step, until
    the walk returns to its starting slot with a nonzero net voltage -
    a straight rod channel. In pcu this finds the three node +
    axial-edge chains along a, b and c; zigzag nets (dia, srs, hcb)
    have none.

    Parameters
    ----------
    topology : Topology
        The blueprint to analyze.
    tolerance : float, optional
        Relative perpendicular deviation allowed per step, by default
        1e-3 (blueprint coordinates are near-exact).
    max_period : int, optional
        Longest run period considered, in slots.

    Returns
    -------
    list[SlotRun]
        Deduplicated runs, sorted by direction then slots. A run and
        its reverse are the same run (reported once, with the
        direction canonicalized lexicographically positive).
    """
    cell, wrapped, steps = _directed_steps(topology)

    found: dict[tuple, SlotRun] = {}
    for start in range(len(wrapped)):
        for first, first_offset, first_disp in steps[start]:
            axis = first_disp / np.linalg.norm(first_disp)
            walk = [start, first]
            voltage_sum = first_offset.copy()
            current = first
            for _ in range(max_period):
                options = []
                for nxt, offset, disp in steps[current]:
                    length = float(np.linalg.norm(disp))
                    along = float(disp @ axis)
                    perpendicular = np.linalg.norm(disp - along * axis)
                    if along > 0 and perpendicular <= tolerance * length:
                        options.append((nxt, offset))
                if len(options) != 1:
                    # a dead end, or an ambiguous branching along the
                    # same line - not a clean run
                    walk = []
                    break
                nxt, offset = options[0]
                voltage_sum += offset
                if nxt == start:
                    break
                walk.append(nxt)
                current = nxt
            else:
                walk = []
            if not walk or len(walk) != len(set(walk)):
                continue
            generator = np.round(voltage_sum).astype(int)
            if not np.any(generator):
                continue
            # canonical form: direction lexicographically positive,
            # slot cycle rotated to start at its smallest index
            direction = (int(generator[0]), int(generator[1]), int(generator[2]))
            slots = tuple(walk)
            if direction < (0, 0, 0):
                direction = (-direction[0], -direction[1], -direction[2])
                slots = (slots[0],) + tuple(reversed(slots[1:]))
            pivot = slots.index(min(slots))
            slots = slots[pivot:] + slots[:pivot]
            key = (direction, slots)
            if key in found:
                continue
            period = float(np.linalg.norm(np.asarray(direction, dtype=float) @ cell))
            found[key] = SlotRun(direction=direction, slots=slots, period=period)
    return sorted(found.values(), key=lambda r: (r.direction, r.slots))


@dataclass(frozen=True)
class HelicalRun:
    """One helical (screw) axial slot run of a blueprint (rod Stage C).

    Like :class:`SlotRun`, but the run's node slots spiral: consecutive
    node steps advance a constant amount along one lattice direction and
    rotate by a constant angle about a fixed axis line parallel to it.
    This is the channel a helical rod building unit occupies - the
    MOF-74 / etb class, where straight ``axial_runs`` finds nothing
    (etb's ditopic edge centers zig-zag around a 3_1 screw). A straight
    run (screw angle 0) is reported by ``axial_runs``, never here.

    The ``(screw_order, screw_angle)`` pair is the blueprint-side mirror
    of a harvested rod's ``RodRepeat.screw_order`` / ``.screw_angle``: a
    rod is placeable on a run only when they agree (same node count per
    period, same signed rotation - helicity included).

    Attributes
    ----------
    direction : tuple[int, int, int]
        The lattice generator the run closes on (net voltage of one
        crystallographic period), lexicographically positive.
    slots : tuple[int, ...]
        Slot indices along the run, one period (node slots and the
        axial edge-center slots between them), rotated to start at the
        smallest index.
    period : float
        Length of one crystallographic period along the axis.
    screw_angle : float
        Rotation about the axis (degrees, signed, in (-180, 180])
        accompanying one node-to-node step; the sign is the handedness.
    screw_order : int
        Node slots per crystallographic period (the screw closes after
        this many steps; ``screw_order * screw_angle`` is a whole turn).
    axis_point : tuple[float, float, float]
        A cartesian point the screw axis line passes through (the
        perpendicular centroid of one period's node slots).
    nodes : tuple[int, ...] or None
        The run's point-of-extension slots when the caller knows them;
        see :class:`SlotRun`.
    """

    direction: tuple[int, int, int]
    slots: tuple[int, ...]
    period: float
    screw_angle: float
    screw_order: int
    axis_point: tuple[float, float, float]
    nodes: tuple[int, ...] | None = None

    @property
    def primitive_screw_order(self) -> int:
        """Node steps for the screw to close one whole turn.

        ``screw_order`` counts node slots per crystallographic period,
        which in a centred conventional cell can span several turns: a
        dia [110] zig-zag has four nodes at 180 degrees per period, a 2_1
        screw. This is ``screw_order`` divided by gcd(order, turns), the
        quantity a harvested rod's own ``screw_order`` is compared with.
        """
        turns = round(self.screw_order * abs(self.screw_angle) / 360.0)
        return self.screw_order // math.gcd(self.screw_order, max(turns, 1))


def _directed_steps(
    topology: Topology,
) -> tuple[np.ndarray, np.ndarray, dict[int, list[tuple[int, np.ndarray, np.ndarray]]]]:
    """Directed slot-to-slot steps of the blueprint quotient graph.

    Returns the cell matrix, the home-cell-wrapped slot centers, and,
    per slot, the ``(neighbor, image offset, cartesian displacement)``
    of every non-degenerate quotient half-edge leaving it.
    """
    cell = topology.cell.matrix
    images = _topology_slot_images(topology)
    centers = np.array(
        [np.asarray(slot.atoms.cart_coords).mean(axis=0) for slot in topology.slots]
    )
    wrapped = centers - np.array([images[i] for i in range(len(centers))]) @ cell
    steps: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {
        i: [] for i in range(len(centers))
    }
    for (a, b, voltage), _count in topology_quotient_edges(topology).items():
        for u, v, sign in ((a, b, 1), (b, a, -1)):
            offset = sign * np.asarray(voltage, dtype=float)
            displacement = wrapped[v] + offset @ cell - wrapped[u]
            if np.linalg.norm(displacement) > 1e-9:
                steps[u].append((v, offset, displacement))
    return cell, wrapped, steps


def _fit_screw(
    node_positions: np.ndarray,
    axis_hat: np.ndarray,
    tolerance: float,
    angle_tolerance: float,
) -> tuple[float, int, np.ndarray] | None:
    """Fit a constant screw to a period's node-slot positions.

    ``node_positions`` are the unwrapped cartesian centers of the run's
    node slots over one period, in walk order. Returns
    ``(signed screw angle in degrees, node count, axis point)`` when the
    nodes lie on a common cylinder and rotate by a constant angle about
    its axis, or None when they are straight (no screw) or inconsistent.
    """
    order = len(node_positions)
    if order < 2:
        return None
    perp = node_positions - np.outer(node_positions @ axis_hat, axis_hat)
    center = perp.mean(axis=0)
    q = perp - center
    radii = np.linalg.norm(q, axis=1)
    if radii.min() < tolerance:
        return None  # a node on the axis has no defined azimuth
    if radii.max() - radii.min() > 10.0 * tolerance:
        return None  # not a common cylinder
    e1 = q[0] / radii[0]
    e2 = np.cross(axis_hat, e1)
    azimuth = np.arctan2(q @ e2, q @ e1)
    # per-step rotations, including the closing step back to the first
    # node one period up (which rotates by the same angle)
    steps_angle = np.diff(azimuth)
    steps_angle = (steps_angle + np.pi) % (2.0 * np.pi) - np.pi
    if steps_angle.size == 0:
        return None
    mean_angle = float(np.mean(steps_angle))
    if np.max(np.abs(steps_angle - mean_angle)) > angle_tolerance:
        return None  # rotation not constant
    if abs(np.degrees(mean_angle)) <= 1.0:
        return None  # straight run: axial_runs owns it
    # the screw must close a whole number of turns over the period
    turns = order * mean_angle / (2.0 * np.pi)
    if abs(turns - round(turns)) > angle_tolerance:
        return None
    angle = float(np.degrees(mean_angle))
    angle = (angle + 180.0) % 360.0 - 180.0
    return angle, order, center


#: The lattice diagonals ``helical_runs(..., diagonals=True)`` follows:
#: every integer direction with entries in {-1, 0, 1} and more than one
#: nonzero entry, lexicographically positive (a run and its reverse are
#: one run). The same family the straight diagonal runs of the library
#: fall in (<011>, <111>).
DIAGONAL_DIRECTIONS: tuple[tuple[int, int, int], ...] = (
    (0, 1, -1),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
)


def helical_runs(
    topology: Topology,
    tolerance: float = 1e-2,
    angle_tolerance: float = 0.09,
    max_period: int = 16,
    diagonals: bool = False,
) -> list[HelicalRun]:
    """Helical (screw) axial slot runs of a blueprint.

    Follows the quotient graph along one cell axis at a time, taking
    steps of constant positive axial advance, until the walk returns to
    its start with a nonzero net voltage along that axis. The run is
    kept only when its node slots fit a constant screw about a fixed
    axis line (see :func:`_fit_screw`): a common cylinder rotated by a
    constant angle per node step. In etb this finds the 3_1 metal-oxo
    channels (screw order 3, +-120 degrees); pcu and other straight
    nets yield nothing here (their runs are ``axial_runs``).

    With ``diagonals=True`` the same walk is also followed down every
    lattice diagonal in :data:`DIAGONAL_DIRECTIONS`, a run then closing
    on a positive multiple of that diagonal. This is what finds a
    **planar zig-zag** channel off the cell axes: dia's chains along
    <110> alternate two tetrahedral bonds, a 180-degree screw that the
    axis-only walk cannot see (along a cell axis every dia node has two
    equal-advance bonds, so the walk is ambiguous). In dia's F-centred
    conventional cell a [110] period holds four nodes, so those runs
    report ``screw_order`` 4 at 180 degrees - two turns, a 2_1 screw by
    :attr:`HelicalRun.primitive_screw_order`. Axis-direction runs are
    identical with the flag on or off; it only adds diagonal ones.
    Rod *compatibility* accepts them (``rod_fits_topology``), rod
    *building* refuses them explicitly. Off by default so every existing
    caller - the identifier's rod filter included - is unchanged.

    Parameters
    ----------
    topology : Topology
        The blueprint to analyze.
    tolerance : float, optional
        Cartesian slack (Angstrom) on the constant axial advance and
        the common-cylinder radius; blueprint coordinates are
        near-exact.
    angle_tolerance : float, optional
        Rotational slack (radians, ~5 degrees) on the constant screw
        angle and its whole-turn closure.
    max_period : int, optional
        Longest run period considered, in slots.
    diagonals : bool, optional
        Also detect runs along lattice diagonals, by default False.

    Returns
    -------
    list[HelicalRun]
        Deduplicated helical runs, sorted by direction then slots. A
        run and its reverse are the same run (reported once, with the
        direction canonicalized lexicographically positive and the
        screw angle signed to match that traversal).
    """
    if getattr(topology, "is_2d", False):
        # a layer net's c is frozen slab padding; an in-plane "screw"
        # is planar zig-zag, not a 3D channel a rod could occupy
        return []
    cell, wrapped, steps = _directed_steps(topology)
    is_node = [len(slot.atoms.indices_from_symbol("X")) > 2 for slot in topology.slots]
    found: dict[tuple, HelicalRun] = {}
    # (unit direction followed, cell axis index or None, lattice direction)
    followed: list[tuple[np.ndarray, int | None, np.ndarray]] = [
        (
            cell[axis_index] / np.linalg.norm(cell[axis_index]),
            axis_index,
            np.eye(3, dtype=int)[axis_index],
        )
        for axis_index in range(3)
    ]
    if diagonals:
        for diagonal in DIAGONAL_DIRECTIONS:
            vector = np.asarray(diagonal, dtype=float) @ cell
            followed.append(
                (vector / np.linalg.norm(vector), None, np.asarray(diagonal, dtype=int))
            )
    for axis_hat, axis_index, lattice_direction in followed:
        for start in range(len(topology.slots)):
            for first, first_offset, first_disp in steps[start]:
                advance = float(first_disp @ axis_hat)
                if advance <= tolerance:
                    continue
                walk = [start, first]
                positions = {
                    start: wrapped[start],
                    first: wrapped[start] + first_disp,
                }
                voltage_sum = first_offset.copy()
                current = first
                closed = False
                for _ in range(max_period):
                    options = [
                        (nxt, offset, disp)
                        for nxt, offset, disp in steps[current]
                        if abs(float(disp @ axis_hat) - advance) <= tolerance
                    ]
                    if len(options) != 1:
                        break
                    nxt, offset, disp = options[0]
                    voltage_sum = voltage_sum + offset
                    if nxt == start:
                        closed = True
                        break
                    if nxt in positions:
                        break
                    positions[nxt] = positions[current] + disp
                    walk.append(nxt)
                    current = nxt
                if not closed:
                    continue
                generator = np.round(voltage_sum).astype(int)
                if axis_index is not None:
                    # the run must close along this single cell axis only
                    if generator[axis_index] == 0 or np.count_nonzero(generator) != 1:
                        continue
                elif (
                    not np.any(generator)
                    or np.any(np.cross(generator, lattice_direction))
                    or int(generator @ lattice_direction) <= 0
                ):
                    # a diagonal run closes on a positive multiple of
                    # its own diagonal and nothing else
                    continue
                node_positions = np.array([positions[s] for s in walk if is_node[s]])
                fit = _fit_screw(node_positions, axis_hat, tolerance, angle_tolerance)
                if fit is None:
                    continue
                screw_angle, screw_order, axis_point = fit
                direction = (
                    int(generator[0]),
                    int(generator[1]),
                    int(generator[2]),
                )
                slots = tuple(walk)
                if direction < (0, 0, 0):
                    direction = (-direction[0], -direction[1], -direction[2])
                    slots = (slots[0],) + tuple(reversed(slots[1:]))
                    screw_angle = -screw_angle
                pivot = slots.index(min(slots))
                slots = slots[pivot:] + slots[:pivot]
                key = (direction, slots)
                if key in found:
                    continue
                period = float(
                    np.linalg.norm(np.asarray(direction, dtype=float) @ cell)
                )
                found[key] = HelicalRun(
                    direction=direction,
                    slots=slots,
                    period=period,
                    screw_angle=screw_angle,
                    screw_order=screw_order,
                    axis_point=(
                        float(axis_point[0]),
                        float(axis_point[1]),
                        float(axis_point[2]),
                    ),
                )
    return sorted(found.values(), key=lambda r: (r.direction, r.slots))


def topology_rod_quotient_edges(
    topology: Topology,
    run: SlotRun | HelicalRun | list[SlotRun | HelicalRun],
    empty_slots: Iterable[int] = (),
) -> Counter[Edge]:
    """The blueprint's rod-form labeled quotient graph on its rod run(s).

    The forward mirror of deconstruct's points-of-extension expansion:
    the run's axial edge-center slots (its members with two connections)
    are contracted into the run's node slots, turning the rod's chain of
    blueprint sites into direct point-of-extension continuation edges (in
    pcu, a node self-loop carrying the run's generator voltage). Lateral
    (linker) slots stay as their own vertices. The result is directly
    comparable to a built rod framework's quotient, whose continuation
    bonds are likewise recorded PoE-to-PoE rather than through an edge
    center - the basis of rod net verification (see _verify_rod_net).

    A cross-linked multi-rod net (etb) passes *all* its helical runs; the
    edge centers of every run are contracted, leaving each helix's node
    PoEs joined by the linkers that bridge different helices.

    ``empty_slots`` contracts *lateral* slots the same way. A build may
    leave a 2-connected blueprint slot empty so its two neighbours bond
    directly - what a real rod MOF needs, its metal-oxo rod binding
    straight onto a polytopic linker while the blueprint decorates that
    edge with a slot the structure has no unit for (#168).

    Parameters
    ----------
    topology : Topology
        The blueprint.
    run : SlotRun or HelicalRun or list
        The rod run(s) the framework occupies.
    empty_slots : iterable of int, optional
        Lateral slots the build deliberately left empty; contracted out
        of the blueprint like the runs' own edge centers.

    Returns
    -------
    Counter[Edge]
        The rod-form labeled quotient as a canonical edge multiset.
    """
    runs = run if isinstance(run, list) else [run]
    run_slots = {s for a_run in runs for s in a_run.slots}
    # a run that knows its own nodes is believed, exactly as in rod
    # building: under the two-connection convention a hand-built run's
    # node - a chemical repeat binding two laterals - reads as an edge
    # center and gets contracted away, which silently halves the bond
    # count the build is then measured against.
    node_slots = {
        s
        for a_run in runs
        for s in (
            a_run.nodes
            if a_run.nodes is not None
            else [
                t
                for t in a_run.slots
                if len(topology.slots[t].atoms.indices_from_symbol("X")) > 2
            ]
        )
    }
    adjacency = _adjacency(topology_quotient_edges(topology))
    for slot in (run_slots - node_slots) | set(empty_slots):
        halves = adjacency.get(slot)
        if halves is None or len(halves) != 2:
            continue  # not a plain 2-connected edge center; leave it be
        _splice_out(adjacency, slot)
    # a run with no edge centers at all - a structure's own blueprint,
    # one node slot per chemical repeat, every slot declared a node -
    # has no continuation anywhere in the blueprint's quotient: the
    # deconstruction cut only rod-to-lateral bonds, so the rod's own
    # chain never became a blueprint edge. Contraction above had
    # nothing to splice into it. Supply what the rod build realizes by
    # construction: each repeat bonds the next one step up the axis and
    # the last closes on the first across the run's generator (a single
    # repeat is a self-loop carrying that voltage, exactly pcu's
    # contracted form). The voltage is read from the slots' own
    # positions in the blueprint's gauge, not assumed zero: consecutive
    # repeats of a real crystal routinely sit in different home cells,
    # and a zero voltage there described a lower-periodic graph
    # (measured: two of twelve corpus self-rebuilds compared against a
    # 2-periodic blueprint and failed for that reason alone). A library
    # run always carries edge centers and is untouched here.
    self_runs = [r for r in runs if all(s in node_slots for s in r.slots)]
    if self_runs:
        cell = topology.cell.matrix
        inv_cell = np.linalg.inv(cell)
        images = _topology_slot_images(topology)
    for a_run in self_runs:
        chain = list(a_run.slots)
        step = np.asarray(a_run.direction, dtype=float) @ cell / len(chain)
        for near, far in zip(chain, chain[1:] + chain[:1], strict=True):
            # the bond leaves slot ``near`` in its home image and lands
            # on the image of ``far`` one axial step away
            drift = step + _slot_centre(topology, near) - _slot_centre(topology, far)
            shift = np.round(drift @ inv_cell).astype(int)
            voltage = _canonical(0, 1, shift + images[far] - images[near])[2]
            adjacency.setdefault(near, []).append((far, voltage))
            adjacency.setdefault(far, []).append((near, _negate(voltage)))
    return _edges_from_adjacency(adjacency)


def _slot_centre(topology: Topology, slot: int) -> np.ndarray:
    """Cartesian centre of a blueprint slot: its centre atom, else its
    dummy centroid (the two coincide for every slot the CGD parser or
    a self-blueprint constructs)."""
    atoms = topology.slots[slot].atoms
    centre: np.ndarray
    for site in atoms:
        if site.specie.symbol != "X":
            centre = np.array(site.coords, dtype=float)
            return centre
    centre = np.array(atoms.cart_coords, dtype=float).mean(axis=0)
    return centre
