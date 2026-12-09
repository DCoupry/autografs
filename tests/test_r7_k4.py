"""Round-7 K4: the equal-budget control (I16) and its benchmark drivers.

The control separates the two things the closure-only guard candidate
changes at once relative to the fixed-slot reference - freed slot
displacements, and a restarted Nelder-Mead leg with a larger budget.
"""

import copy
import json
import os
import sys

import numpy as np
import pytest

from autografs import alignment
from autografs.builder import build_framework

TESTS = os.path.dirname(__file__)
SCRIPTS = os.path.join(TESTS, "..", "scripts", "benchmarks")
FIXTURE_PATH = os.path.join(TESTS, "data", "topologies_fixture.json")

sys.path.insert(0, TESTS)
from test_relax_embedding import (  # noqa: E402
    TestObjectiveScaling,
    _alternating_chain,
    _inter_sbu_gaps,
    _mappings,
)

sys.path.pop(0)


def _load(name):
    sys.path.insert(0, SCRIPTS)
    try:
        return __import__(name)
    finally:
        sys.path.pop(0)


@pytest.fixture
def single_parameter_relaxation(monkeypatch):
    """The chain has one free displacement; see test_relax_embedding."""
    monkeypatch.setattr(alignment, "MIN_FREE_DISPLACEMENTS", 1)


def _bent_mappings():
    mappings = dict(_mappings())
    mappings[1] = TestObjectiveScaling._bent_sbu("bent_long", half=2.0, offset=0.8)
    return mappings


def _coords(framework):
    return np.array(
        [framework.graph.nodes[n]["coord"] for n in sorted(framework.graph)]
    )


class TestEqualBudgetControl:
    @pytest.mark.parametrize("fixture", [_mappings, _bent_mappings])
    def test_flag_does_not_change_the_kept_build(
        self, single_parameter_relaxation, fixture
    ):
        """Bit-identical: the control is scored after the guard decides."""
        default = build_framework(
            _alternating_chain(), copy.deepcopy(fixture()), relax_embedding=True
        )
        flagged = build_framework(
            _alternating_chain(),
            copy.deepcopy(fixture()),
            relax_embedding=True,
            equal_budget_control=True,
        )
        assert np.array_equal(default.cell, flagged.cell)
        assert np.array_equal(_coords(default), _coords(flagged))
        before = default.graph.graph["relaxation"]
        after = flagged.graph.graph["relaxation"]
        assert after["kept"] == before["kept"]
        for name, score in before["closure_scores"].items():
            assert after["closure_scores"][name] == score

    def test_default_marker_has_no_control(self, single_parameter_relaxation):
        framework = build_framework(
            _alternating_chain(), _mappings(), relax_embedding=True
        )
        scores = framework.graph.graph["relaxation"]["closure_scores"]
        assert set(scores) == {"relaxed", "closure-only", "fixed-slot"}

    def test_flag_records_the_control_score(self, single_parameter_relaxation):
        framework = build_framework(
            _alternating_chain(),
            _bent_mappings(),
            relax_embedding=True,
            equal_budget_control=True,
        )
        scores = framework.graph.graph["relaxation"]["closure_scores"]
        assert set(scores) == {
            "relaxed",
            "closure-only",
            "fixed-slot",
            "equal-budget-control",
        }
        assert np.isfinite(scores["equal-budget-control"])

    def test_closure_only_gain_is_the_freedom_not_the_restart(
        self, single_parameter_relaxation
    ):
        """On the alternating chain no cell closes both unequal edges, so
        the restart alone must stay at the fixed-slot closure (0.75 A
        measured) while the closure-only candidate, with the one free
        displacement, closes to ~0.004 A from the same start and budget."""
        framework = build_framework(
            _alternating_chain(),
            _mappings(),
            relax_embedding=True,
            equal_budget_control=True,
        )
        scores = framework.graph.graph["relaxation"]["closure_scores"]
        assert scores["equal-budget-control"] == pytest.approx(
            scores["fixed-slot"], abs=0.01
        )
        assert scores["closure-only"] < 0.05
        assert scores["closure-only"] < scores["equal-budget-control"] - 0.5

    def test_keep_returns_the_control_solution(self, single_parameter_relaxation):
        framework = build_framework(
            _alternating_chain(),
            _mappings(),
            relax_embedding=True,
            equal_budget_control="keep",
        )
        marker = framework.graph.graph["relaxation"]
        assert marker["kept"] == "equal-budget-control"
        assert max(_inter_sbu_gaps(framework)) == pytest.approx(
            marker["closure_scores"]["equal-budget-control"], abs=1e-6
        )

    def test_requires_relax_embedding(self):
        with pytest.raises(ValueError, match="relax_embedding"):
            build_framework(
                _alternating_chain(), _mappings(), equal_budget_control=True
            )

    def test_rejects_unknown_mode(self):
        with pytest.raises(ValueError, match="equal_budget_control"):
            build_framework(
                _alternating_chain(),
                _mappings(),
                relax_embedding=True,
                equal_budget_control="yes",
            )

    def test_autografs_build_plumbs_the_option(self):
        """Pinned fixture net: nothing to compare, the marker says so."""
        from autografs import Autografs

        mofgen = Autografs(topofile=FIXTURE_PATH)
        topology = mofgen.topologies["pcu"]
        mappings = {}
        for key in topology.mappings:
            conn = len(key.atoms.indices_from_symbol("X"))
            mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
        framework = mofgen.build(
            topology,
            mappings=mappings,
            max_rmsd=0.5,
            relax_embedding=True,
            equal_budget_control=True,
        )
        assert framework.graph.graph["relaxation"]["kept"] == "fixed-slot"
        with pytest.raises(ValueError):
            mofgen.build(topology, mappings=mappings, equal_budget_control=True)


# ----------------------------------------------------------------------
# driver smoke tests (path insertion, so CI catches API breakage)
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixture_mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


@pytest.fixture(scope="module")
def mof5_cif(fixture_mofgen, tmp_path_factory):
    topology = fixture_mofgen.topologies["pcu"]
    mappings = {}
    for key in topology.mappings:
        conn = len(key.atoms.indices_from_symbol("X"))
        mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
    mof = fixture_mofgen.build(topology, mappings=mappings, max_rmsd=0.5)
    path = tmp_path_factory.mktemp("corpus") / "mof5.cif"
    mof.write_cif(path)
    return path


class TestRelaxVsCrystalDriver:
    def test_eligible_names_reads_both_census_arms(self):
        driver = _load("relax_vs_crystal")
        marker = {"n_slot_free": 2, "kept": "relaxed", "closure_scores": {}}
        relaxed = {
            "a.cif": {"outcome": "closed", "relaxation": marker},
            "b.cif": {"outcome": "closed", "relaxation": {**marker, "n_slot_free": 1}},
            "c.cif": {"outcome": "rebuild_failed", "relaxation": marker},
            "d.cif": {"outcome": "closed", "relaxation": marker},
        }
        fixed = {
            "a.cif": {"outcome": "closed"},
            "b.cif": {"outcome": "closed"},
            "c.cif": {"outcome": "closed"},
            "d.cif": {"outcome": "closed_wrong_composition"},
        }
        assert driver.eligible_names(relaxed, fixed) == ["a.cif"]

    def test_signed_rank_statistics(self):
        driver = _load("relax_vs_crystal")
        stats = driver._signed_rank([1.0, 2.0, 3.0, -0.5])
        assert stats["n"] == 4
        # ranks of |d|: 0.5->1, 1->2, 2->3, 3->4; W+ = 9, W- = 1
        assert stats["r_rb"] == pytest.approx((9 - 1) / 10)
        assert 0 < stats["p"] <= 1
        assert driver._signed_rank([])["r_rb"] is None

    def test_heavy_atom_rms_of_a_structure_against_itself(self, fixture_mofgen):
        driver = _load("relax_vs_crystal")
        topology = fixture_mofgen.topologies["pcu"]
        mappings = {}
        for key in topology.mappings:
            conn = len(key.atoms.indices_from_symbol("X"))
            mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
        structure = fixture_mofgen.build(topology, mappings=mappings).structure
        rms = driver.heavy_atom_rms(structure, structure)
        assert rms["rms_tier"] == "strict"
        assert rms["rms"] == pytest.approx(0.0, abs=1e-6)
        assert rms["rms_absolute"] == pytest.approx(0.0, abs=1e-6)

    def test_compare_one_without_force_field(self, fixture_mofgen, mof5_cif, tmp_path):
        driver = _load("relax_vs_crystal")
        record = driver.compare_one(
            fixture_mofgen,
            mof5_cif,
            {"rebuilt_net": "pcu", "empty_slots": [], "bond_residual": None},
            save_dir=tmp_path,
            run_ff=False,
        )
        assert record["outcome"] == "compared"
        assert set(record["arms"]) == {"fixed", "relaxed", "control"}
        for arm in ("fixed", "relaxed", "control"):
            asbuilt = record["arms"][arm]["asbuilt"]
            assert asbuilt["volume_ratio"] > 0
            assert (tmp_path / arm / "mof5.cif.json").exists()
        summary = driver.summarise({"mof5.cif": record})
        assert summary["n_compared"] == 1

    def test_main_writes_eligible_names(self, tmp_path):
        driver = _load("relax_vs_crystal")
        census = {"structures": {"a.cif": {"outcome": "closed"}}}
        relaxed = {
            "structures": {
                "a.cif": {"outcome": "closed", "relaxation": {"n_slot_free": 3}}
            }
        }
        (tmp_path / "fixed.json").write_text(json.dumps(census))
        (tmp_path / "relaxed.json").write_text(json.dumps(relaxed))
        out = tmp_path / "eligible.txt"
        driver.main(
            [
                "--fixed-json",
                str(tmp_path / "fixed.json"),
                "--relaxed-json",
                str(tmp_path / "relaxed.json"),
                "--write-eligible",
                str(out),
            ]
        )
        assert out.read_text().split() == ["a.cif"]


class TestCalibrateDirectionWeightDriver:
    def test_arm_specs_cover_every_weight(self):
        driver = _load("calibrate_direction_weight")
        labels = [label for label, _, _ in driver.arm_specs()]
        assert labels[0] == "unseeded-0.5"
        assert labels[1:] == [f"seeded-{w}" for w in driver.WEIGHTS]

    def test_heldout_split_is_structure_and_net_disjoint(self):
        from pathlib import Path

        driver = _load("calibrate_direction_weight")
        corpus = [Path(f"/c/{n}.cif") for n in "abcdef"]
        census = {
            "a.cif": {"outcome": "closed", "rebuilt_net": "pcu"},
            "b.cif": {"outcome": "rod"},
            "d.cif": {"outcome": "closed", "rebuilt_net": "pcu"},
            "e.cif": {"outcome": "closed", "rebuilt_net": "hwx"},
            "f.cif": {"outcome": "no_mapping"},
        }
        split = driver.heldout_names(corpus, census, n_calibration=3)
        assert split["calibration_nets"] == ["pcu"]
        assert split["structure_disjoint"] == ["d.cif", "e.cif"]
        assert split["net_disjoint"] == ["e.cif"]

    def test_calibrate_one_records_every_cell(self, fixture_mofgen, mof5_cif):
        driver = _load("calibrate_direction_weight")
        record = driver.calibrate_one(fixture_mofgen, mof5_cif, max_rmsd=0.5)
        assert record["outcome"] == "calibrated"
        assert set(record["arms"]) == {"fixed"} | {
            label for label, _, _ in driver.arm_specs()
        }
        for arm in record["arms"].values():
            assert set(arm["bond_residual"]) >= {"median", "max", "n_bonds"}
            assert "closure_scores" in arm
        # pinned net: every arm byte-identical, the sweep's internal check
        volumes = {arm["volume_ratio"] for arm in record["arms"].values()}
        assert len(volumes) == 1
