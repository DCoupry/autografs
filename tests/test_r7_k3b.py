"""Import-level smoke for the round-7 K3b paper drivers (I21, I27, I30).

The drivers live in ``research/paper/scripts``, not the package. Importing
them catches breakage of the library APIs they lean on, and their pure
helpers (composition classification, sample selection, tallies) are
checked on hand-made inputs - no corpus, no topology library, no build.
"""

import importlib
import os
import sys

import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "research", "paper", "scripts")
# research/ is excluded from the repository (.git/info/exclude), so a
# clone without it must skip these tests rather than fail them
pytestmark = pytest.mark.skipif(
    not os.path.isdir(SCRIPTS), reason="research/paper/scripts not present"
)
DRIVERS = (
    "mil53_poe_graph",
    "gate_sample",
    "diagonal_builds",
    "rod_positive_control",
    "rod_screw_inventory",
)


def _load(name):
    sys.path.insert(0, SCRIPTS)
    try:
        return importlib.import_module(name)
    finally:
        sys.path.pop(0)


@pytest.mark.parametrize("name", DRIVERS)
def test_driver_imports(name):
    module = _load(name)
    assert callable(module.main)


def test_mil53_composition_classifier():
    mil53 = _load("mil53_poe_graph")
    assert mil53.classify_mil53({"Al": 4, "C": 32, "O": 20, "H": 20}) == ("Al", 5.0)
    # PACMAN formulas often drop H: still M(OH)(bdc) by C and O
    assert mil53.classify_mil53({"Cr": 2, "C": 16, "O": 10}) == ("Cr", 0.0)
    assert mil53.classify_mil53({"Cu": 1, "C": 8, "O": 5, "H": 4}) is None
    assert mil53.classify_mil53({"Zn": 2, "C": 8, "O": 6, "H": 2}) is None


def test_cif_composition_reads_formula_and_p1_sites(tmp_path):
    mil53 = _load("mil53_poe_graph")
    formula = tmp_path / "a.cif"
    formula.write_text("data_a\n_chemical_formula_sum   'Zn24.0008 H192 C288'\n")
    assert mil53.cif_composition(formula) == pytest.approx(
        {"Zn": 24.0008, "H": 192.0, "C": 288.0}
    )
    sites = tmp_path / "b.cif"
    sites.write_text(
        "data_b\n_symmetry_Int_Tables_number 1\nloop_\n_atom_site_label\n"
        "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n"
        "_atom_site_fract_z\nFe1 Fe 0 0 0\nO1 O 0.5 0 0\nO2 O 0 0.5 0\n"
    )
    assert mil53.cif_composition(sites) == {"Fe": 1.0, "O": 2.0}


def test_positive_control_families():
    control = _load("rod_positive_control")
    metals = ("Mg", "Zn", "Co")
    assert (
        control.classify({"Zn": 6, "C": 24, "O": 18, "H": 6}, "x.cif", metals)["family"]
        == "MOF-74"
    )
    assert (
        control.classify({"Fe": 6, "C": 24, "O": 18, "H": 6}, "x.cif", metals) is None
    )
    assert (
        control.classify(
            {"Fe": 6, "C": 24, "O": 18, "H": 6}, "CAXVOO_clean.cif", metals
        )["family"]
        == "CAXVOO"
    )
    assert (
        control.classify({"V": 4, "C": 32, "O": 20, "H": 16}, "x.cif", metals)["family"]
        == "MIL-47"
    )
    assert (
        control.classify({"Ga": 2, "C": 16, "O": 10, "H": 10}, "x.cif", metals)[
            "family"
        ]
        == "MIL-53"
    )


def test_gate_sample_takes_the_ordered_prefix():
    gate = _load("gate_sample")
    order = ["a", "b", "c", "d", "e"]
    records = {
        "a": {"name": "a", "outcome": "built", "worst_bond": 0.2},
        "b": {"name": "b", "outcome": "shape_gate"},
        "c": {"name": "c", "outcome": "built", "worst_bond": 0.6},
        "d": {"name": "d", "outcome": "built", "worst_bond": 9.9},
    }
    summary = gate.summarize(order, records, target=2)
    assert [s["name"] for s in summary["sample"]] == ["a", "c"]
    assert summary["n_examined"] == 3
    assert summary["statistics"]["worst_bond_median"] == pytest.approx(0.4)
    assert summary["statistics"]["complete"] is True


def test_diagonal_tally_reads_contact_gated_builds_as_closed():
    diagonal = _load("diagonal_builds")
    records = [
        {
            "name": "a",
            "outcome": "contact_gate",
            "verified": True,
            "n_slots": 10,
            "n_diagonal_runs": 1,
        },
        {
            "name": "b",
            "outcome": "closure_gate",
            "worst_residual": 0.5,
            "n_slots": 50,
            "n_diagonal_runs": 2,
        },
        {"name": "c", "outcome": "no_diagonal_run", "n_diagonal_runs": 0},
    ]
    summary = diagonal.summarize(records)
    full = summary["all_diagonal_nets"]
    assert full["n_nets"] == 2
    assert full["outcomes_ignoring_contact"] == {"closed": 1, "closure_gate": 1}
    assert summary["under_40_slots_supercell_free"]["n_nets"] == 1
