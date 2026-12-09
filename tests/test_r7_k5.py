"""Round-7 K5: quotient graph export and the checkpointed netid driver.

The drivers are scripts, imported by path insertion so CI catches
breakage of the library internals they lean on (``quotient_export``
wraps ``deconstruct._unit_quotient`` and calls ``_merged_poe_maps``).
"""

import json
import os
import sys
from collections import Counter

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


class TestPeriodicGraphString:
    def test_renumbers_drops_zero_loops_and_counts_parallels(self):
        qe = _load("quotient_export")
        edges = Counter(
            {
                (4, 7, (0, 0, 1)): 2,  # parallel pair, written once
                (7, 7, (1, 0, 0)): 1,
                (4, 4, (0, 0, 0)): 1,  # not representable
            }
        )
        described = qe.periodic_graph_string(edges)
        assert described["graph"] == "3 1 2 0 0 1 2 2 1 0 0"
        assert described["n_vertices"] == 2
        assert described["n_edges"] == 2
        assert described["n_parallel"] == 1
        assert described["n_zero_loops"] == 1
        assert qe.parse_periodic_graph_string(described["graph"]) == Counter(
            {(1, 2, (0, 0, 1)): 1, (2, 2, (1, 0, 0)): 1}
        )

    def test_empty_graph_is_none(self):
        qe = _load("quotient_export")
        assert qe.periodic_graph_string(Counter({(0, 0, (0, 0, 0)): 1})) is None
        with pytest.raises(ValueError):
            qe.parse_periodic_graph_string("2 1 1 0 1")


class TestQuotientExport:
    def test_mof5_exports_pcu_graphs(self, mofgen, mof5_cif):
        from autografs import deconstruct as _deconstruct

        qe = _load("quotient_export")
        original = _deconstruct._unit_quotient
        record = qe.export_one(mofgen, mof5_cif)
        assert _deconstruct._unit_quotient is original  # recorder restored
        assert record["outcome"] == "exported"
        assert record["net"] == ["pcu"]
        assert record["rod"] is False and record["fold"] == 1
        assert record["components_cover_quotient"] is True
        (component,) = record["components"]
        graphs = component["graphs"]
        assert "poe_grouped_contracted" not in graphs
        contracted = graphs["contracted"]
        assert contracted["n_vertices"] == 1 and contracted["n_edges"] == 3
        # three axes, one self-loop each: the pcu quotient
        voltages = {
            tuple(sorted(abs(x) for x in voltage))
            for (_, _, voltage) in qe.parse_periodic_graph_string(contracted["graph"])
        }
        assert voltages == {(0, 0, 1)}
        uncontracted = graphs["uncontracted"]
        assert uncontracted["n_vertices"] == 4 and uncontracted["n_edges"] == 6
        json.dumps(record)

    def test_run_checkpoints_and_resumes(self, mofgen, mof5_cif, tmp_path, monkeypatch):
        qe = _load("quotient_export")
        checkpoint = tmp_path / "export.jsonl"
        first = qe.run([mof5_cif], mofgen, checkpoint=checkpoint)
        assert first["outcomes"] == {"exported": 1}
        assert first["code"] is None or isinstance(first["code"], str)

        def boom(*args, **kwargs):
            raise AssertionError("resumed structure was re-exported")

        monkeypatch.setattr(qe, "export_one", boom)
        second = qe.run([mof5_cif], mofgen, checkpoint=checkpoint)
        assert second["structures"] == first["structures"]
        assert len(checkpoint.read_text(encoding="utf-8").splitlines()) == 1

    def test_select_names_intersects_filters(self, tmp_path):
        qe = _load("quotient_export")
        census = tmp_path / "census.json"
        census.write_text(
            json.dumps(
                {
                    "structures": {
                        "a.cif": {"outcome": "unidentified"},
                        "b.cif": {"outcome": "no_mapping"},
                        "c.cif": {"outcome": "closed"},
                    }
                }
            )
        )
        names = tmp_path / "names.txt"
        names.write_text("b.cif\nc.cif\n")
        chosen = qe.select_names(None, str(census), "unidentified,no_mapping")
        assert chosen == {"a.cif", "b.cif"}
        assert qe.select_names(str(names), str(census), "unidentified,no_mapping") == {
            "b.cif"
        }
        assert qe.select_names(None, None, None) is None
        with pytest.raises(SystemExit):
            qe.select_names(None, str(census), None)


class TestNetIdDriver:
    def test_header_records_code_and_rod_filter(self, mofgen, mof5_cif):
        netid = _load("netid")
        payload = netid.run([mof5_cif], mofgen, {"mof5.cif": "pcu"})
        assert payload["outcomes"] == {"agree": 1}
        assert "code" in payload
        assert payload["rod_filter"]["active"] is True
        assert payload["rod_filter"]["requested"] is True
        record = payload["structures"]["mof5.cif"]
        assert record["n_rods"] == 0
        assert record["topological_candidates"] == ["pcu"]

    def test_checkpoint_resume(self, mofgen, mof5_cif, tmp_path, monkeypatch):
        netid = _load("netid")
        checkpoint = tmp_path / "netid.jsonl"
        first = netid.run(
            [mof5_cif], mofgen, {"mof5.cif": "pcu"}, checkpoint=checkpoint
        )

        def boom(*args, **kwargs):
            raise AssertionError("resumed structure was re-identified")

        monkeypatch.setattr(netid, "identify_one", boom)
        second = netid.run(
            [mof5_cif], mofgen, {"mof5.cif": "pcu"}, checkpoint=checkpoint
        )
        assert second["structures"] == first["structures"]

    def test_filter_switch_is_reported(self, mofgen, mof5_cif):
        netid = _load("netid")
        status = netid.rod_filter_status(False)
        if not status["switch_supported"]:
            pytest.skip("this checkout predates the filter_rod_nets switch")
        assert status["active"] is False
        record = netid.identify_one(
            mofgen, str(mof5_cif), {"mof5.cif": "pcu"}, rod_filter=False
        )
        assert record["outcome"] == "agree"
