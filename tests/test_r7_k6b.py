"""Smoke tests for the round-7 K6b research scripts (research/paper/scripts).

The scripts are not package modules; they are imported via a path
insertion so CI catches breakage of the library APIs they lean on
(symmetry recovery, helical runs, contracted quotient graphs, the
deconstruction's guest removal). Net-level checks run on the reduced
test library, whose nets are all fully pinned - which is itself a known
answer: a pinned net's barycentric placement is its RCSR placement, and
its symmetry-preserving null is a tie by construction.
"""

import os
import sys

import numpy as np
import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "research", "paper", "scripts")
FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)

# research/ is excluded from the repository (.git/info/exclude), so a
# clean checkout has no scripts to import
pytestmark = pytest.mark.skipif(
    not os.path.isdir(SCRIPTS), reason="research/paper/scripts not present"
)


def _load(name):
    sys.path.insert(0, SCRIPTS)
    try:
        return __import__(name)
    finally:
        sys.path.pop(0)


@pytest.fixture(scope="module")
def library():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH).topologies


@pytest.mark.parametrize(
    "name",
    [
        "barycentric_null",
        "symmetry_validation",
        "helical_axis_probe",
        "composition_scan",
        "link_test",
    ],
)
def test_scripts_import(name):
    module = _load(name)
    assert callable(module.main)
    assert callable(module.code_version)


def test_link_test_auc_and_quartiles():
    link_test = _load("link_test")
    assert link_test.auc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert link_test.auc([1.0], [1.0]) == 0.5
    edges = link_test.quartile_edges([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    # ties at the lower edge stay together in the first bin
    assert link_test.quartile_of(0.0, edges) == 0
    assert link_test.quartile_of(5.0, edges) == 3


def test_link_test_join_same_net_and_tier():
    link_test = _load("link_test")
    embedding = {
        "best_net": "pcu",
        "tier": "exact",
        "buildable": True,
        "shape_error": 0.1,
        "size_error": 0.2,
        "nets": {"pcu": {"size_ratio": 1.2}},
    }
    census = {
        "outcome": "closed",
        "net": ["pcu"],
        "tier": "exact",
        "rebuilt_net": "pcu",
        "bond_residual": {"max": 0.3},
    }
    row = link_test.join_one(embedding, census)
    assert row["same_net_tier"] and row["worst_bond"] == 0.3
    assert row["size_bias"] == pytest.approx(0.2)
    census["rebuilt_net"] = "dia"
    assert not link_test.join_one(embedding, census)["same_net_tier"]


def test_symmetry_validation_on_pinned_nets(library):
    module = _load("symmetry_validation")
    module._LIBRARY = library
    assert module.table_order(225, False)[:2] == (192, 4)
    for net in ("dia", "pcu", "srs"):
        _, record = module.measure(net)
        assert record["error"] is None
        assert record["status"] == "match"
        assert record["spglib_agrees"] and record["n_free_agrees"]
    _, layer = module.measure("sql")
    assert layer["status"] == "match_flat_layer"


def test_helical_axis_probe_srs_axis_pinned(library):
    module = _load("helical_axis_probe")
    module._LIBRARY = library
    _, record = module.measure("srs")
    assert record["error"] is None
    assert record["runs"], "srs carries 4_1 helical runs"
    assert all(run["screw_order"] == 4 for run in record["runs"])
    assert not any(run["axis_free"] for run in record["runs"])


def test_barycentric_null_pinned_net_is_tie(library):
    module = _load("barycentric_null")
    module._LIBRARY = library
    module._OPTIONS.update(amplitudes=(0.05,), draws=20, seed=0, tie=0.005)
    structures = [
        {
            "name": "x.cif",
            "buildable": True,
            "size_ratio": 1.1,
            "mean_lambda_real": 1.1 * 0.8660254,
            "mean_lambda_ideal": 0.8660254,
        }
    ]
    _, record = module.measure(("dia", structures))
    assert record["error"] is None
    assert record["ideal_mean_lambda"] == pytest.approx(
        record["ideal_mean_lambda_check"]
    )
    assert record["barycentric"]["ratio_to_ideal"] == pytest.approx(1.0, abs=1e-9)
    assert record["null"]["0.05/both"]["p_tie"] == 1.0
    row = record["structures"][0]
    assert row["sign_ideal"] == 1 and row["sign_barycentric"] == 1


def test_barycentric_laplacian_two_vertex_chain():
    module = _load("barycentric_null")
    # two vertices joined through images 0 and +x: equilibrium puts
    # vertex 1 halfway, whatever its starting guess
    graph = module.ContractedGraph({(0, 1, (0, 0, 0)): 1, (1, 0, (1, 0, 0)): 1})
    positions, rank = graph.barycentric(np.zeros(3))
    assert rank == 1
    assert positions[1] == pytest.approx([0.5, 0.0, 0.0])


def test_composition_guest_rule():
    module = _load("composition_scan")
    assert module.classify_guest("NO3")["charge"] == -1
    assert module.classify_guest("C2H8N")["charge"] == 1
    assert module.classify_guest("Cl")["ionic"]
    assert module.classify_guest("F6Zr") == {
        "class": "inorganic_oxidation_states",
        "charge": -2,
        "ionic": True,
    }
    assert not module.classify_guest("H2O")["ionic"]
    assert not module.classify_guest("H2O2")["ionic"]
    assert not module.classify_guest("O")["ionic"]
    assert module.classify_guest("C2N")["class"] == "ion_if_protonated"
    assert module.variant_of("abc_FSR_pacman.cif") == "FSR"
