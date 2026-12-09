"""Exact periodic-net isomorphism (autografs.net_exact)."""

import itertools
import os
from collections import Counter

import numpy as np
import pytest

from autografs.net import (
    _canonical,
    contract_quotient_edges,
    coordination_sequences,
    identify_net,
    topology_quotient_edges,
)
from autografs.net_exact import nets_isomorphic, periodic_net
from autografs.topology_io import load_topologies

FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)
FIXTURE_NETS = ["acs", "dia", "hcb", "pcu", "sql", "srs"]

# two lattice nets with IDENTICAL coordination sequences at every depth
# (the classic counterexample to signature identification): bcu joins
# each vertex to +-e1, +-e2, +-e3, +-(e1+e2+e3); hex to +-e1, +-e2, +-e3,
# +-(e1+e2).
BCU = Counter(
    {
        (0, 0, (0, 0, 1)): 1,
        (0, 0, (0, 1, 0)): 1,
        (0, 0, (1, 0, 0)): 1,
        (0, 0, (1, 1, 1)): 1,
    }
)
HEX = Counter(
    {
        (0, 0, (0, 0, 1)): 1,
        (0, 0, (0, 1, 0)): 1,
        (0, 0, (1, 0, 0)): 1,
        (0, 0, (1, 1, 0)): 1,
    }
)


@pytest.fixture(scope="module")
def library():
    return load_topologies(FIXTURE_PATH)


@pytest.fixture(scope="module")
def quotients(library):
    return {name: topology_quotient_edges(library[name]) for name in FIXTURE_NETS}


def _random_unimodular(rng: np.random.Generator) -> np.ndarray:
    """A random GL(3, Z) matrix: a product of elementary operations."""
    matrix = np.eye(3, dtype=int)
    for _ in range(8):
        i, j = rng.choice(3, size=2, replace=False)
        op = np.eye(3, dtype=int)
        op[i, j] = int(rng.choice([-2, -1, 1, 2]))
        matrix = op @ matrix
    if rng.random() < 0.5:
        matrix[0] = -matrix[0]
    perm = rng.permutation(3)
    matrix = matrix[perm]
    assert abs(round(np.linalg.det(matrix))) == 1
    return matrix


def _disguise(edges: Counter, seed: int) -> Counter:
    """Same net, written in another basis, gauge and vertex numbering."""
    rng = np.random.default_rng(seed)
    basis = _random_unimodular(rng)
    vertices = sorted({v for a, b, _ in edges for v in (a, b)})
    labels = [int(x) + 100 for x in rng.permutation(len(vertices))]
    relabel = dict(zip(vertices, labels, strict=True))
    gauge = {v: rng.integers(-2, 3, size=3) for v in vertices}
    out: Counter = Counter()
    for (a, b, voltage), mult in edges.items():
        shifted = np.asarray(voltage) + gauge[b] - gauge[a]
        out[_canonical(relabel[a], relabel[b], basis @ shifted)] += mult
    return out


def _diagonal_supercell(edges: Counter, size: tuple[int, int, int]) -> Counter:
    """Quotient graph of the same net in a size[0] x size[1] x size[2] cell."""
    out: Counter = Counter()
    cells = list(itertools.product(*(range(n) for n in size)))
    index = {cell: k for k, cell in enumerate(cells)}
    n_vertices = 1 + max(v for a, b, _ in edges for v in (a, b))
    for (a, b, voltage), mult in edges.items():
        for cell in cells:
            reached = [c + t for c, t in zip(cell, voltage, strict=True)]
            home = tuple(r % n for r, n in zip(reached, size, strict=True))
            image = np.array(
                [r // n for r, n in zip(reached, size, strict=True)], dtype=int
            )
            u = a + n_vertices * index[cell]
            w = b + n_vertices * index[home]
            out[_canonical(u, w, image)] += mult
    return out


class TestSelfIsomorphism:
    @pytest.mark.parametrize("name", FIXTURE_NETS)
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_disguised_copy_is_isomorphic(self, quotients, name, seed):
        edges = quotients[name]
        assert nets_isomorphic(edges, _disguise(edges, seed)) is True

    @pytest.mark.parametrize("name", FIXTURE_NETS)
    def test_contracted_disguised_copy_is_isomorphic(self, quotients, name):
        edges = contract_quotient_edges(quotients[name])
        assert nets_isomorphic(edges, _disguise(edges, 7)) is True

    @pytest.mark.parametrize(
        ("name", "size"),
        [
            ("pcu", (2, 1, 3)),
            ("dia", (2, 1, 3)),
            ("srs", (2, 1, 3)),
            ("sql", (2, 3, 1)),
        ],
    )
    def test_supercell_is_isomorphic(self, quotients, name, size):
        edges = contract_quotient_edges(quotients[name])
        supercell = _diagonal_supercell(edges, size)
        assert sum(supercell.values()) == 6 * sum(edges.values())
        assert nets_isomorphic(edges, supercell) is True
        assert nets_isomorphic(supercell, _disguise(edges, 3)) is True

    def test_layer_stack_supercell_is_disconnected(self, quotients):
        # three sql layers stacked along c are three separate nets, so
        # the quotient is disconnected: undecided, never a match
        edges = contract_quotient_edges(quotients["sql"])
        stacked = _diagonal_supercell(edges, (1, 1, 3))
        assert nets_isomorphic(edges, stacked) is None

    def test_interpenetrated_quotient_compares_one_component(self, quotients):
        # doubling every voltage describes 8 interpenetrating pcu copies
        # in one quotient: the connected component is still pcu
        edges = contract_quotient_edges(quotients["pcu"])
        doubled = Counter(
            {(a, b, tuple(2 * x for x in v)): m for (a, b, v), m in edges.items()}
        )
        assert nets_isomorphic(edges, doubled) is True

    def test_layer_net_in_a_3d_cell_is_2_periodic(self, quotients):
        net = periodic_net(contract_quotient_edges(quotients["sql"]))
        assert net.dimension == 2
        assert net.stable


class TestNonIsomorphism:
    @pytest.mark.parametrize("pair", list(itertools.combinations(FIXTURE_NETS, 2)))
    def test_fixture_nets_pairwise_distinct(self, quotients, pair):
        a, b = pair
        assert nets_isomorphic(quotients[a], quotients[b]) is False
        assert nets_isomorphic(quotients[a], _disguise(quotients[b], 5)) is False

    def test_pcu_acs_with_degree_only_pruning(self, quotients):
        # shells=1 compares degrees only, so the 6-c pcu/acs pair (and
        # its 2-c edge centres) passes the invariant filter and the
        # affine search alone must refute it
        pcu, acs = quotients["pcu"], quotients["acs"]
        cs_pcu = Counter(coordination_sequences(pcu, shells=1).values())
        cs_acs = Counter(coordination_sequences(acs, shells=1).values())
        assert set(cs_pcu) == set(cs_acs)
        assert nets_isomorphic(pcu, acs, shells=1) is False

    def test_equal_coordination_sequences_bcu_hex(self):
        # identical coordination sequences far past the signature depth
        cs_bcu = coordination_sequences(BCU, shells=16)
        cs_hex = coordination_sequences(HEX, shells=16)
        assert cs_bcu == cs_hex
        # independent proof they differ: an isomorphism of these
        # one-vertex lattice nets is a GL(3,Z) map carrying one edge-
        # vector set onto the other, and linear maps preserve the
        # 3-term relations a + b = c inside the set; hex has some,
        # bcu none
        assert _three_term_relations(BCU) == 0
        assert _three_term_relations(HEX) > 0
        assert nets_isomorphic(BCU, HEX) is False
        assert nets_isomorphic(BCU, _disguise(BCU, 11)) is True
        assert nets_isomorphic(HEX, _disguise(HEX, 12)) is True

    def test_different_dimension(self, quotients):
        assert nets_isomorphic(quotients["sql"], quotients["pcu"]) is False


def _three_term_relations(edges: Counter) -> int:
    vectors = set()
    for _, _, v in edges:
        vectors.add(tuple(v))
        vectors.add(tuple(-x for x in v))
    return sum(
        1
        for a, b in itertools.combinations(vectors, 2)
        if tuple(x + y for x, y in zip(a, b, strict=True)) in vectors
    )


class TestUndecided:
    def _collapsing(self) -> Counter:
        # pcu on vertex 0 plus two vertices 1 and 2 with the same three
        # neighbours: both sit at their neighbours' centroid
        edges = Counter({(0, 0, (1, 0, 0)): 1, (0, 0, (0, 1, 0)): 1})
        edges[(0, 0, (0, 0, 1))] = 1
        for extra in (1, 2):
            for voltage in ((0, 0, 0), (1, 0, 0), (0, 1, 0)):
                edges[_canonical(0, extra, np.array(voltage))] += 1
        return edges

    def test_unstable_net_is_undecided_not_a_match(self):
        edges = self._collapsing()
        assert not periodic_net(edges).stable
        assert nets_isomorphic(edges, edges) is None
        assert nets_isomorphic(edges, _disguise(edges, 4)) is None

    def test_invariant_mismatch_still_refutes_unstable_nets(self, quotients):
        # coordination sequences differ, which is a proof on its own
        assert nets_isomorphic(self._collapsing(), quotients["pcu"]) is False

    def test_finite_or_disconnected_quotients_are_undecided(self):
        finite = Counter({(0, 1, (0, 0, 0)): 1})
        assert nets_isomorphic(finite, finite) is None
        split = Counter({(0, 0, (1, 0, 0)): 1, (1, 1, (1, 0, 0)): 1})
        assert nets_isomorphic(split, split) is None


class TestIdentifyNetExact:
    @pytest.mark.parametrize("name", FIXTURE_NETS)
    def test_exact_confirms_signature_match(self, library, quotients, name):
        edges = _disguise(quotients[name], 21)
        plain = identify_net(edges, library)
        confirmed = identify_net(edges, library, exact=True)
        assert list(confirmed) == list(plain) == [name]
        assert confirmed.tier == plain.tier == "exact"
        assert confirmed.undecided == [] and plain.undecided == []

    def test_contracted_tier(self, library, quotients):
        edges = contract_quotient_edges(_disguise(quotients["dia"], 22))
        plain = identify_net(edges, library)
        confirmed = identify_net(edges, library, exact=True)
        assert list(confirmed) == list(plain) == ["dia"]
        assert confirmed.tier == plain.tier == "contracted"

    def test_exact_refutes_a_signature_collision(self):
        library = {"bcu": _one_vertex_topology(BCU), "hex": _one_vertex_topology(HEX)}
        plain = identify_net(BCU, library)
        assert sorted(plain) == ["bcu", "hex"]
        confirmed = identify_net(BCU, library, exact=True)
        assert list(confirmed) == ["bcu"]
        assert confirmed.tier == "exact"

    def test_no_match(self, library):
        confirmed = identify_net(BCU, library, exact=True)
        assert list(confirmed) == [] and confirmed.tier is None


def _one_vertex_topology(edges: Counter):
    """A blueprint whose quotient graph is a one-vertex lattice net."""
    from pymatgen.core import Lattice, Molecule

    from autografs.fragment import Fragment
    from autografs.topology import Topology

    cell = Lattice.cubic(10.0)
    centre = np.array([0.5, 0.5, 0.5])
    # one 8-c node with a dummy halfway along each edge, the tag shared
    # by the two halves of an edge (edge e: +v at tag e, -v at tag e)
    species, coords, tags = ["C"], [cell.get_cartesian_coords(centre)], [0]
    for tag, (_, _, voltage) in enumerate(sorted(edges), start=1):
        for sign in (1, -1):
            frac = centre + sign * 0.5 * np.asarray(voltage)
            species.append("X")
            coords.append(cell.get_cartesian_coords(frac))
            tags.append(tag)
    molecule = Molecule(species, coords, site_properties={"tags": tags})
    slot = Fragment(atoms=molecule, name="node")
    return Topology(name="lattice", slots=[slot], cell=cell)
