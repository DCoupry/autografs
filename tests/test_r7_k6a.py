"""Round-7 K6a drivers: built-side embedding, re-deconstruction, fidelity.

Path-insertion smoke tests (the drivers are scripts, not package modules)
on an idealized MOF-5 build saved the way the census saves closures:
``<save-dir>/<arm>/<structure name>.json``, with its own CIF as the
"experimental" structure. On that pair every measurement has an exact
answer - zero size and shape error, a consistent re-perception, zero RMS -
so a driver that reads provenance, gauges or site mappings wrongly fails
here rather than in a corpus run.
"""

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
BENCHMARKS = os.path.join(HERE, "..", "scripts", "benchmarks")
PAPER_SCRIPTS = os.path.join(HERE, "..", "research", "paper", "scripts")
FIXTURE_PATH = os.path.join(HERE, "data", "topologies_fixture.json")


def _import(directory, name):
    sys.path.insert(0, directory)
    try:
        return __import__(name)
    finally:
        sys.path.pop(0)


@pytest.fixture(scope="module")
def embedding():
    return _import(BENCHMARKS, "embedding")


@pytest.fixture(scope="module")
def redecon():
    return _import(BENCHMARKS, "redeconstruct_control")


@pytest.fixture(scope="module")
def fidelity():
    # research/ is excluded from the repository (.git/info/exclude): a
    # clone without it skips the paper-script tests instead of failing
    if not os.path.isdir(PAPER_SCRIPTS):
        pytest.skip("research/paper/scripts not present")
    return _import(PAPER_SCRIPTS, "geometric_fidelity")


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


@pytest.fixture(scope="module")
def saved(mofgen, tmp_path_factory):
    """(save root, corpus dir) holding one saved MOF-5 closure."""
    topology = mofgen.topologies["pcu"]
    mappings = {}
    for key in topology.mappings:
        conn = len(key.atoms.indices_from_symbol("X"))
        mappings[key] = {6: "Zn_mof5_octahedral", 2: "Benzene_linear"}[conn]
    framework = mofgen.build(topology, mappings=mappings, max_rmsd=0.5)
    root = tmp_path_factory.mktemp("k6a")
    (root / "fixed").mkdir()
    framework.save(root / "fixed" / "mof5.cif.json")
    corpus = root / "corpus"
    corpus.mkdir()
    framework.write_cif(corpus / "mof5.cif")
    return root, corpus


# --- shared plumbing -------------------------------------------------------


def test_structure_keys_accept_both_name_forms(embedding, tmp_path):
    assert embedding.structure_key("ABC_pacman.cif") == "ABC_pacman"
    assert embedding.structure_key("ABC_pacman") == "ABC_pacman"
    names = tmp_path / "names.txt"
    names.write_text("some/dir/B.cif\nC\n\n", encoding="utf-8")
    wanted = embedding.read_names(names)
    assert wanted == {"B", "C"}
    assert embedding.select_names(["C.cif", "A.cif", "B.cif"], wanted, None) == [
        "B.cif",
        "C.cif",
    ]
    assert embedding.select_names(["C.cif", "A.cif", "B.cif"], None, 1) == ["A.cif"]


def test_checkpoint_skips_headers_and_truncated_lines(embedding, tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(
        json.dumps({"header": {"code": "x"}})
        + "\n"
        + json.dumps({"name": "a.cif", "record": {"outcome": "measured"}})
        + '\n{"name": "b.cif", "rec',
        encoding="utf-8",
    )
    assert embedding.load_checkpoint(path) == {"a.cif": {"outcome": "measured"}}


def test_saved_frameworks_strip_both_suffixes(embedding, tmp_path):
    (tmp_path / "self").mkdir()
    (tmp_path / "self" / "a.cif.json").write_text("{}")
    (tmp_path / "self" / "b.cif.json.gz").write_bytes(b"")
    (tmp_path / "self" / "notes.txt").write_text("")
    assert sorted(embedding.saved_frameworks(tmp_path, "self")) == ["a.cif", "b.cif"]


# --- I13: embedding on the built side -------------------------------------


def test_built_embedding_of_an_idealized_build_is_exact(embedding, mofgen, saved):
    root, corpus = saved
    payload = embedding.run_built(
        root, "fixed", str(corpus), mofgen=mofgen, verbose=False
    )
    record = payload["structures"]["mof5.cif"]
    assert record["outcome"] == "measured", record
    # a fixed-slot build on a pinned net keeps the blueprint proportions
    assert record["built_vs_ideal"]["size_error"] < 1e-3
    assert record["built_vs_ideal"]["shape_error"] < 1e-3
    # and its own CIF is its real side, edge for edge
    assert record["built_vs_real"]["size_error"] < 1e-3
    assert record["built_vs_real"]["shape_error"] < 1e-3
    assert record["edge_length_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert record["volume_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert record["fold_built"] == 1
    assert record["crystal_system"] == "cubic"
    assert payload["summary"]["built_vs_ideal"]["by_system"]["cubic"]


def test_built_embedding_resumes_from_its_checkpoint(
    embedding, mofgen, saved, tmp_path, monkeypatch
):
    root, corpus = saved
    checkpoint = tmp_path / "built.jsonl"
    header = {"code": "test", "arguments": {"arm": "fixed"}}
    first = embedding.run_built(
        root,
        "fixed",
        str(corpus),
        mofgen=mofgen,
        checkpoint=checkpoint,
        header=header,
        verbose=False,
    )
    lines = checkpoint.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"header": header}

    def _refuse(*args, **kwargs):
        raise AssertionError("a checkpointed structure was measured again")

    monkeypatch.setattr(embedding, "measure_built", _refuse)
    second = embedding.run_built(
        root, "fixed", str(corpus), mofgen=mofgen, checkpoint=checkpoint, verbose=False
    )
    assert second["structures"] == first["structures"]
    empty = embedding.run_built(
        root, "fixed", str(corpus), mofgen=mofgen, names={"other"}, verbose=False
    )
    assert empty["n_structures"] == 0


def test_recipe_centers_agree_with_real_centers_on_a_compact_cell(
    embedding, mofgen, saved
):
    """The opt-in centres reproduce the legacy ones where the legacy
    unwrap is valid (no unit spans half a cell), so turning them on moves
    only the structures the legacy unwrap misplaces."""
    _, corpus = saved
    result = mofgen.deconstruct(corpus / "mof5.cif")
    structure = result.structure
    kwargs = dict(
        edges=result.quotient_edges,
        matrix=structure.lattice.matrix,
        volume=structure.volume,
    )
    legacy = embedding.reduced_lengths(embedding.real_centers(result), **kwargs)
    recipe = embedding.reduced_lengths(embedding.recipe_centers(result), **kwargs)
    assert np.allclose(legacy, recipe, atol=1e-6)


# --- I12: re-deconstruction control ---------------------------------------


def test_redeconstruction_of_an_idealized_build_is_consistent(
    redecon, mofgen, saved, tmp_path
):
    root, corpus = saved
    payload = redecon.run(
        root,
        "fixed",
        str(corpus),
        mofgen=mofgen,
        cif_dir=tmp_path / "cifs",
        verbose=False,
    )
    record = payload["structures"]["mof5.cif"]
    assert record["outcome"] == "consistent", record
    assert record["blueprint_net_match"] is True
    assert record["original_net_match"] is True
    assert record["blocks_re_eq_original"] is True
    assert record["units_unmatched"] == []
    assert record["fold_match"] and record["rod_match"] and record["formula_match"]
    assert (tmp_path / "cifs" / "mof5.cif").exists()
    assert payload["summary"]["outcomes"] == {"consistent": 1}


# --- I14: geometric fidelity ----------------------------------------------


def test_bond_classes(fidelity):
    assert fidelity._bond_class("C", "C") == "C-C"
    assert fidelity._bond_class("O", "Zn") == "M-O"
    assert fidelity._bond_class("Cu", "N") == "M-N"
    assert fidelity._bond_class("C", "O") == "other"
    assert fidelity._bond_class("Zn", "Zn") == "other"


def test_fidelity_of_an_idealized_build_is_exact(fidelity, mofgen, saved):
    root, corpus = saved
    payload = fidelity.run(root, "fixed", str(corpus), mofgen=mofgen, verbose=False)
    record = payload["structures"]["mof5.cif"]
    assert record["outcome"] == "measured", record
    superposition = record["superposition"]
    assert superposition["matched"] and superposition["tier"] == "strict"
    assert superposition["rms_angstrom"] < 1e-3
    assert superposition["centroid_displacement"]["max"] < 1e-3
    assert superposition["centroid_displacement"]["min_purity"] == 1.0
    assert superposition["cell"]["volume_ratio"] == pytest.approx(1.0, abs=1e-6)
    inter_unit = record["bonds"]["inter_unit"]
    assert set(inter_unit) <= set(fidelity.BOND_CLASSES) and inter_unit
    assert record["spacegroup_built"] is not None
    assert payload["summary"]["matched_by_tier"] == {"strict": 1}


def test_identity_basis_candidate_recovers_a_scrambled_translated_copy(fidelity, saved):
    """A same-basis build is scored by the lower of the matcher and an
    identity-basis assignment; a translated, site-shuffled copy must come
    back at zero RMS whichever candidate wins."""
    from pymatgen.core import Structure

    _, corpus = saved
    experimental = Structure.from_file(corpus / "mof5.cif")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(experimental))
    moved = Structure(
        experimental.lattice,
        [experimental[i].specie for i in order],
        (experimental.frac_coords[order] + [0.13, -0.07, 0.21]) % 1.0,
    )
    out = fidelity.superpose(
        experimental,
        [0] * len(experimental),
        moved,
        [0] * len(moved),
        same_basis=True,
    )
    assert out["matched"]
    assert "identity_basis" in out["rms_candidates"]
    assert out["rms_candidates"]["identity_basis"] < 1e-6
    assert out["rms_angstrom"] < 1e-6
