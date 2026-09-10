"""Round-7 self-template driver options (scripts/benchmarks/selftemplate.py).

Path-insertion smoke and unit tests for the ablations and the control arm:
save directory, bond-perception slack, deduplication, start cell, random
start, crystal-system cell restriction, names filter and output header.
The fixture is MOF-5 built on the reduced library's pcu, which closes on
its own blueprint (the existing driver smoke test asserts that).
"""

import json
import os
import sys

import numpy as np
import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts", "benchmarks")
FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)


def _load(name):
    sys.path.insert(0, SCRIPTS)
    try:
        return __import__(name)
    finally:
        sys.path.pop(0)


@pytest.fixture(scope="module")
def st():
    return _load("selftemplate")


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


@pytest.fixture(scope="module")
def mof5_cif(mofgen, tmp_path_factory):
    topology = mofgen.topologies["pcu"]
    mappings = {}
    for key in topology.mappings:
        conn = len(key.atoms.indices_from_symbol("X"))
        mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
    mof = mofgen.build(topology, mappings=mappings, max_rmsd=0.5)
    path = tmp_path_factory.mktemp("corpus") / "mof5.cif"
    mof.write_cif(path)
    return path


@pytest.fixture(scope="module")
def default_payload(st, mof5_cif):
    return st.run([mof5_cif], topofile=FIXTURE_PATH, n_jobs=1)


NEW_RECORD_FIELDS = {
    "saved",
    "save_error",
    "start_cell",
    "start_cell_reference",
    "experimental_cell",
    "cell_system",
    "cell_system_applied",
    "cell_restriction_conforms",
}


def test_default_run_is_unchanged(st, default_payload):
    record = default_payload["structures"]["mof5.cif"]
    assert record["outcome"] == "closed_self"
    # no round-7 field leaks into a default record
    assert not NEW_RECORD_FIELDS & set(record)
    assert default_payload["options"] == st.DEFAULT_OPTIONS
    assert default_payload["bond_length_slack"] == 1.25
    assert default_payload["deduplication_max_rmsd"] == 0.1
    assert "git_describe" in default_payload
    json.dumps(default_payload, default=str)


def test_process_options_apply_and_restore(st):
    deconstruct = st._DECONSTRUCT
    original_resolve = deconstruct._resolve_name
    restore = st.apply_process_options(
        {"bond_slack": 1.1, "dedup_tol": 0.3, "no_dedup": False}
    )
    try:
        assert deconstruct.BOND_LENGTH_SLACK == pytest.approx(1.25 * 1.1)
        assert deconstruct.DEDUPLICATION_MAX_RMSD == 0.3
        # applying twice scales the shipped value, never a scaled one
        st.apply_process_options({"bond_slack": 1.1})
        assert deconstruct.BOND_LENGTH_SLACK == pytest.approx(1.25 * 1.1)
    finally:
        restore()
    assert deconstruct.BOND_LENGTH_SLACK == 1.25
    assert deconstruct.DEDUPLICATION_MAX_RMSD == 0.1
    restore = st.apply_process_options({"no_dedup": True})
    try:
        assert deconstruct._resolve_name is st._resolve_name_without_dedup
    finally:
        restore()
    assert deconstruct._resolve_name is original_resolve


def test_options_validation(st):
    with pytest.raises(ValueError):
        st._options({"no_dedup": True, "dedup_tol": 0.3})
    with pytest.raises(ValueError):
        st._options({"not_an_option": 1})


def test_save_dir_and_bond_slack(st, mof5_cif, tmp_path):
    from autografs.framework import Framework

    payload = st.run(
        [mof5_cif],
        topofile=FIXTURE_PATH,
        options={"save_dir": str(tmp_path), "bond_slack": 1.1},
    )
    record = payload["structures"]["mof5.cif"]
    assert payload["bond_length_slack"] == pytest.approx(1.375)
    # the main process is restored after the run
    assert st._DECONSTRUCT.BOND_LENGTH_SLACK == 1.25
    assert record["outcome"] == "closed_self"
    saved = tmp_path / "self" / "mof5.cif.json"
    assert record["saved"] == str(saved)
    framework = Framework.load(saved)
    assert len(framework.structure) > 0


def test_no_dedup_places_every_instance(st, mof5_cif, default_payload):
    payload = st.run([mof5_cif], topofile=FIXTURE_PATH, options={"no_dedup": True})
    record = payload["structures"]["mof5.cif"]
    default = default_payload["structures"]["mof5.cif"]
    assert default["n_fragment_types"] < default["n_units"]
    assert record["n_fragment_types"] == record["n_units"] == default["n_units"]
    assert record["outcome"] == "closed_self"
    assert payload["deduplication_max_rmsd"] is None


def test_start_cell_scale_moves_the_start(st, mof5_cif):
    payload = st.run(
        [mof5_cif], topofile=FIXTURE_PATH, options={"start_cell_scale": 1.3}
    )
    record = payload["structures"]["mof5.cif"]
    reference = np.array(record["start_cell_reference"])
    start = np.array(record["start_cell"])
    np.testing.assert_allclose(start[:3], 1.3 * reference[:3])
    np.testing.assert_allclose(start[3:], reference[3:])
    assert len(record["experimental_cell"]) == 6


def test_random_start_is_seeded_and_bounded(st):
    first = st._start_override(st._options({"random_start": 7}), "a.cif")
    again = st._start_override(st._options({"random_start": 7}), "a.cif")
    other = st._start_override(st._options({"random_start": 7}), "b.cif")
    np.testing.assert_array_equal(first["factors"], again["factors"])
    assert not np.array_equal(first["factors"], other["factors"])
    assert np.all(np.abs(first["factors"] - 1.0) <= st.RANDOM_START_LENGTH)
    assert np.all(np.abs(first["offsets"]) <= st.RANDOM_START_ANGLE)
    assert st._start_override(st._options(None), "a.cif") is None


def test_start_cell_restores_build_plan(st):
    from autografs.alignment import BuildPlan

    original = BuildPlan.initial_parameters
    override = st._start_override(st._options({"start_cell_scale": 0.7}), "x")
    with st.start_cell(override, {}):
        assert BuildPlan.initial_parameters is not original
    assert BuildPlan.initial_parameters is original


def test_cell_restriction_with_random_start(st, mof5_cif):
    payload = st.run(
        [mof5_cif],
        topofile=FIXTURE_PATH,
        options={"cell_restriction": "crystal-system", "random_start": 3},
    )
    record = payload["structures"]["mof5.cif"]
    # the benzene ring orientations lower the pcu build below cubic
    # (spglib reads the fixture as orthorhombic); either way the metric is
    # orthogonal, the cell conforms, and the system is applied as read
    assert record["cell_system"] in {"cubic", "tetragonal", "orthorhombic"}
    assert record["cell_restriction_conforms"] is True
    assert record["cell_system_applied"] == record["cell_system"]
    a, b, c, alpha, beta, gamma = record["start_cell"]
    # a restricted start stays restricted: the random angle offsets never
    # reach an angle the system fixes
    assert (alpha, beta, gamma) == pytest.approx((90.0, 90.0, 90.0))
    assert record["outcome"] == "closed_self"


def test_cell_restriction_nonconforming_keeps_p1(st, mofgen, mof5_cif):
    from pymatgen.core import Lattice, Structure

    from autografs.extract_topology import topology_from_deconstruction

    topology, _ = topology_from_deconstruction(mofgen.deconstruct(mof5_cif))
    skewed = st._with_cell(
        topology, Lattice.from_parameters(15.0, 15.0, 15.0, 80.0, 85.0, 95.0), 1
    )
    orthorhombic = Structure(Lattice.orthorhombic(3.0, 4.0, 5.0), ["Cu"], [[0, 0, 0]])
    restricted, info = st.restrict_cell(skewed, orthorhombic)
    assert info["cell_system"] == "orthorhombic"
    assert info["cell_restriction_conforms"] is False
    assert info["cell_system_applied"] == "triclinic"
    assert restricted is skewed
    # a cubic crystal stored in its primitive rhombohedral cell keeps the
    # restriction that setting admits instead of dropping to P1
    rhombohedral_cell = st._with_cell(
        topology, Lattice.from_parameters(15.0, 15.0, 15.0, 60.0, 60.0, 60.0), 1
    )
    cubic = Structure(Lattice.cubic(3.0), ["Cu"], [[0, 0, 0]])
    restricted, info = st.restrict_cell(rhombohedral_cell, cubic)
    assert info["cell_system"] == "cubic"
    assert info["cell_restriction_conforms"] is False
    assert info["cell_system_applied"] == "rhombohedral"
    assert restricted.spacegroup_number == 143
    # a conforming lower system on the cubic cell is applied
    tetragonal = Structure(Lattice.tetragonal(3.0, 5.0), ["Cu"], [[0, 0, 0]])
    restricted, info = st.restrict_cell(topology, tetragonal)
    assert info["cell_system_applied"] == "tetragonal"
    assert restricted.spacegroup_number == 75
    np.testing.assert_allclose(
        restricted.slots[0].atoms.cart_coords.shape,
        topology.slots[0].atoms.cart_coords.shape,
    )


def test_names_filter(st, tmp_path):
    from pathlib import Path

    names = tmp_path / "names.txt"
    names.write_text("# comment\nA.cif\n\nB\n", encoding="utf-8")
    listed = st.read_names(names)
    corpus = [Path("x/A.cif"), Path("x/B.cif"), Path("x/C.cif")]
    assert [p.name for p in st.filter_names(corpus, listed)] == ["A.cif", "B.cif"]


def test_main_header_records_arguments(st, mof5_cif, tmp_path, monkeypatch):
    names = tmp_path / "names.txt"
    names.write_text("mof5.cif\n", encoding="utf-8")
    output = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "selftemplate.py",
            str(mof5_cif),
            "-o",
            str(output),
            "--topofile",
            FIXTURE_PATH,
            "--names",
            str(names),
            "--limit",
            "5",
            "--dedup-tol",
            "0.3",
        ],
    )
    st.main()
    payload = json.loads(output.read_text())
    assert payload["args"]["dedup_tol"] == 0.3
    assert payload["args"]["names"] == str(names)
    assert payload["options"]["dedup_tol"] == 0.3
    assert payload["deduplication_max_rmsd"] == 0.3
    assert payload["structures"]["mof5.cif"]["outcome"] == "closed_self"
