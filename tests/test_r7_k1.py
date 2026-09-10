"""Round-7 K1: roundtrip.py's per-mapping log, saved rebuilds, --bond-slack
and --names (items I8-I11, library arm).

The driver is a script, imported via a path insertion like the other
benchmark smoke tests. The two corpus structures are self-built on the
fixture library: MOF-5 closes, and a 2:1 mixed-linker pcu verifies on
every mapping but never reproduces its formula (the wrong-composition
bucket the mapping log exists to attribute).
"""

import json
import os
import sys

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
def roundtrip():
    return _load("roundtrip")


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


@pytest.fixture(scope="module")
def corpus(mofgen, tmp_path_factory):
    directory = tmp_path_factory.mktemp("k1corpus")
    topology = mofgen.topologies["pcu"]
    mappings = {
        key: {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[
            len(key.atoms.indices_from_symbol("X"))
        ]
        for key in topology.mappings
    }
    mofgen.build(topology, mappings=mappings, max_rmsd=0.5).write_cif(
        directory / "mof5.cif"
    )
    mappings[3] = "Phenazine_linear"
    mofgen.build(topology, mappings=mappings, max_rmsd=0.5).write_cif(
        directory / "mixed.cif"
    )
    return directory


@pytest.fixture(scope="module")
def plain(roundtrip, mofgen, corpus):
    return roundtrip.run(
        [corpus / "mof5.cif", corpus / "mixed.cif"], mofgen, max_rmsd=0.5
    )


@pytest.fixture(scope="module")
def flagged(roundtrip, mofgen, corpus, tmp_path_factory):
    out = tmp_path_factory.mktemp("k1flagged")
    payload = roundtrip.run(
        [corpus / "mof5.cif", corpus / "mixed.cif"],
        mofgen,
        max_rmsd=0.5,
        mapping_log=out / "mappings.jsonl",
        save_dir=out / "saved",
        save_wrongcomp=True,
    )
    lines = [
        json.loads(line)
        for line in (out / "mappings.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return payload, lines, out


def test_restrict_keeps_listed_names_and_stems(tmp_path):
    corpus_module = _load("_corpus")
    paths = [tmp_path / name for name in ("a.cif", "b.cif", "c.cif")]
    names = tmp_path / "names.txt"
    names.write_text("a.cif\n# a comment\nc\n\n", encoding="utf-8")
    assert corpus_module.restrict(paths, names) == [paths[0], paths[2]]


def test_gate_outcome_classifies_each_gate(roundtrip):
    from autografs.exceptions import AlignmentError, NetMismatchError, OverlapError

    shape = AlignmentError("2 of 4 slots exceed max_rmsd=0.500 (worst: 0.7)")
    assert roundtrip.gate_outcome(shape) == "shape_gated"
    assert roundtrip.gate_outcome(AlignmentError("Cannot match 3 arms")) == (
        "build_error"
    )
    assert roundtrip.gate_outcome(NetMismatchError("no")) == "verification_failed"
    assert roundtrip.gate_outcome(OverlapError("close")) == "build_error"


def test_sieve_report_names_every_blocked_slot_type(roundtrip, mofgen, corpus):
    result = mofgen.deconstruct(corpus / "mof5.cif")
    topology = mofgen.topologies["pcu"]
    ditopic = {
        key: fragment
        for key, fragment in result.fragments.items()
        if len(fragment.atoms.indices_from_symbol("X")) == 2
    }
    report: dict = {}
    assert list(roundtrip.candidate_mappings(topology, ditopic, 0.5, report)) == []
    assert report["blocked"] and all(label.isdigit() for label in report["blocked"])
    assert report["n_total"] == 0 and report["budget_hit"] is False

    report = {}
    with_report = list(
        roundtrip.candidate_mappings(topology, result.fragments, 0.5, report)
    )
    without = list(roundtrip.candidate_mappings(topology, result.fragments, 0.5))
    assert len(with_report) == len(without) >= 1
    assert report["blocked"] == []
    assert report["budget"] == roundtrip.MAX_MAPPINGS_PER_NET
    assert report["budget_hit"] == (report["n_total"] > report["budget"])


def test_new_flags_leave_records_unchanged(plain, flagged):
    payload, _lines, _out = flagged
    assert plain["outcomes"] == {"closed": 1, "closed_wrong_composition": 1}
    ignore = {"seconds", "saved"}
    for name, record in plain["structures"].items():
        assert "saved" not in record and "_mapping_log" not in record
        other = payload["structures"][name]
        assert "_mapping_log" not in other
        assert {k: v for k, v in record.items() if k not in ignore} == {
            k: v for k, v in other.items() if k not in ignore
        }


def test_mapping_log_attributes_every_attempt(mofgen, corpus, flagged):
    _payload, lines, _out = flagged
    assert {line["structure"] for line in lines} == {"mof5.cif", "mixed.cif"}
    fragment_names = set(mofgen.deconstruct(corpus / "mixed.cif").fragments)
    for line in lines:
        assert line["arm"] == "fixed" and line["pass"] == "standard"
        assert line["net"] == "pcu"
        assert line["budget"] == 16 and isinstance(line["budget_hit"], bool)
        assert line["n_mappings_total"] >= 1
        assert line["outcome"] in {
            "sieve_rejected",
            "shape_gated",
            "build_error",
            "verified",
            "verification_failed",
        }
    mof5 = [line for line in lines if line["structure"] == "mof5.cif"]
    assert mof5[-1]["outcome"] == "verified"
    assert mof5[-1]["composition"] == "match"
    assert mof5[-1]["built_formula"] == mof5[-1]["target_formula"]
    mixed = [line for line in lines if line["structure"] == "mixed.cif"]
    verified = [line for line in mixed if line["outcome"] == "verified"]
    assert verified and all(line["composition"] == "wrong" for line in verified)
    for line in mixed:
        assert set(line["mapping"].values()) <= fragment_names | {None}
    # every attempt within the budget is logged, one line each
    assert len(mixed) == min(mixed[0]["n_mappings_total"], mixed[0]["budget"])


def test_save_dir_writes_closed_and_wrongcomp(corpus, flagged):
    from pymatgen.core.structure import Structure

    from autografs.framework import Framework

    payload, _lines, out = flagged
    closed = out / "saved" / "fixed" / "mof5.cif.json"
    wrong = out / "saved" / "fixed-wrongcomp" / "mixed.cif.json"
    assert payload["structures"]["mof5.cif"]["saved"] == str(closed)
    assert payload["structures"]["mixed.cif"]["saved"] == str(wrong)

    def formula(structure):
        return structure.composition.reduced_formula

    assert formula(Framework.load(closed).structure) == formula(
        Structure.from_file(corpus / "mof5.cif")
    )
    # a verified pcu rebuild, but not the mixed-linker material
    assert formula(Framework.load(wrong).structure) != formula(
        Structure.from_file(corpus / "mixed.cif")
    )


def test_wrongcomp_not_saved_without_flag(roundtrip, mofgen, corpus, tmp_path):
    payload = roundtrip.run(
        [corpus / "mixed.cif"], mofgen, max_rmsd=0.5, save_dir=tmp_path
    )
    assert "saved" not in payload["structures"]["mixed.cif"]
    assert not (tmp_path / "fixed-wrongcomp").exists()


def test_bond_slack_scales_shipped_cap_and_is_restored(
    roundtrip, mofgen, corpus, monkeypatch
):
    from autografs import deconstruct

    shipped = roundtrip.DEFAULT_BOND_LENGTH_SLACK
    seen = []
    original = roundtrip.roundtrip_one

    def spy(*args, **kwargs):
        seen.append(deconstruct.BOND_LENGTH_SLACK)
        return original(*args, **kwargs)

    monkeypatch.setattr(roundtrip, "roundtrip_one", spy)
    payload = roundtrip.run([corpus / "mof5.cif"], mofgen, max_rmsd=0.5, bond_slack=1.1)
    assert seen == [pytest.approx(shipped * 1.1)]
    assert payload["bond_slack_factor"] == 1.1
    assert payload["bond_length_slack"] == pytest.approx(shipped * 1.1)
    assert deconstruct.BOND_LENGTH_SLACK == shipped

    # the worker initialiser path applies the same scaling
    try:
        roundtrip._apply_options({"bond_slack": 0.9})
        assert deconstruct.BOND_LENGTH_SLACK == pytest.approx(shipped * 0.9)
    finally:
        roundtrip._apply_options(None)
        deconstruct.BOND_LENGTH_SLACK = shipped


def test_mapping_log_resume_keeps_only_checkpointed(
    roundtrip, mofgen, corpus, tmp_path
):
    checkpoint = tmp_path / "ck.jsonl"
    log = tmp_path / "maps.jsonl"
    roundtrip.run(
        [corpus / "mof5.cif"],
        mofgen,
        max_rmsd=0.5,
        checkpoint=checkpoint,
        mapping_log=log,
    )
    first = log.read_text(encoding="utf-8").splitlines()
    assert first
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"structure": "ghost.cif"}) + "\n")
        handle.write('{"structure": "trunc')
    roundtrip.run(
        [corpus / "mof5.cif"],
        mofgen,
        max_rmsd=0.5,
        checkpoint=checkpoint,
        mapping_log=log,
    )
    assert log.read_text(encoding="utf-8").splitlines() == first


def test_main_header_records_args_and_names(roundtrip, corpus, tmp_path, monkeypatch):
    names = tmp_path / "names.txt"
    names.write_text("mof5\n", encoding="utf-8")
    out = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "roundtrip.py",
            str(corpus),
            "-o",
            str(out),
            "--names",
            str(names),
            "--topofile",
            FIXTURE_PATH,
            "--bond-slack",
            "1.0",
            "--limit",
            "5",
        ],
    )
    roundtrip.main()
    payload = json.loads(out.read_text())
    assert list(payload["structures"]) == ["mof5.cif"]
    assert "code" in payload
    assert payload["args"]["names"] == str(names)
    assert payload["args"]["argv"][0] == str(corpus)
    assert payload["bond_slack_factor"] == 1.0
    assert payload["max_mappings_per_net"] == 16


def test_save_wrongcomp_requires_save_dir(roundtrip, tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["roundtrip.py", str(tmp_path), "--save-wrongcomp"]
    )
    with pytest.raises(SystemExit):
        roundtrip.main()
