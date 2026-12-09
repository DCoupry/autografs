"""
Tests for the wizard menus that reach rod building, batch harvest,
SBU suggestion/assessment, twisted stacking, charges and porosity.

Pure helpers are tested directly; each new prompt flow gets one
scripted run (questionary monkeypatched, as in test_cli.py) guarding
its wiring against the fixture library and a synthetic rod MOF.
"""

import os

import pytest

import autografs.cli as cli
from autografs.cli import (
    Session,
    assessment_table,
    charge_summary,
    harvest_tables,
    porosity_descriptors,
    rod_compatible_topologies,
    rod_formula,
    rod_label,
    suggestion_table,
    twist_summary,
)

from .test_deconstruct import _rod_pillar_structure

FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)


def _mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


@pytest.fixture(scope="module")
def mofgen():
    """Read-only instance: tests that mutate the library use their own."""
    return _mofgen()


@pytest.fixture(scope="module")
def pillar_harvest(mofgen):
    """The -Zn-O- pillar rod MOF, harvested: one rod, one pyrazine."""
    return mofgen.harvest([_rod_pillar_structure()])


@pytest.fixture(scope="module")
def pillar_rod(pillar_harvest):
    return pillar_harvest.rods["rod_OZn"]


@pytest.fixture(scope="module")
def pillar_framework(mofgen, pillar_harvest, pillar_rod):
    linker = next(
        pillar_harvest.fragments[name]
        for name, kind in pillar_harvest.kinds.items()
        if kind == "linker"
    )
    return mofgen.build_rod(mofgen.topologies["pcu"], pillar_rod, linker)


@pytest.fixture
def pillar_dir(tmp_path):
    folder = tmp_path / "cifs"
    folder.mkdir()
    _rod_pillar_structure().to(filename=str(folder / "pillar.cif"))
    return folder


class _Answer:
    def __init__(self, value):
        self.value = value

    def ask(self):
        return self.value


def _script(monkeypatch, **by_kind):
    """Monkeypatch questionary.<kind> to return scripted answers in order;
    running out of answers fails the test (an unexpected extra prompt)."""
    for kind, values in by_kind.items():
        iterator = iter(values)

        def stub(*_args, _it=iterator, _kind=kind, **_kwargs):
            try:
                return _Answer(next(_it))
            except StopIteration:
                raise AssertionError(f"unexpected extra {_kind} prompt") from None

        monkeypatch.setattr(cli.questionary, kind, stub)


def _rendered(renderable) -> str:
    from rich.console import Console

    console = Console(width=200, record=True)
    console.print(renderable)
    return console.export_text()


# ----------------------------------------------------------------------
# pure helpers
# ----------------------------------------------------------------------


class TestRodHelpers:
    def test_label_and_formula(self, pillar_rod):
        assert rod_formula(pillar_rod) == "O1Zn1"
        label = rod_label("rod_OZn", pillar_rod)
        assert label.startswith("rod_OZn: O1Zn1, no screw")
        assert "repeat" in label and "connection" in label

    def test_compatible_topologies_on_fixture(self, mofgen, pillar_rod):
        names = sorted(mofgen.topologies)
        compatible = rod_compatible_topologies(mofgen.topologies, names, pillar_rod)
        # the pillar's own net hosts it; layer nets are never offered
        assert "pcu" in compatible
        assert "hcb" not in compatible and "sql" not in compatible
        # the helper is the builder's own predicate, nothing looser
        from autografs.rod_build import rod_fits_topology

        for name in compatible:
            assert rod_fits_topology(
                mofgen.topologies[name],
                pillar_rod.repeat.screw_order,
                pillar_rod.repeat.screw_angle,
            )

    def test_harvest_tables(self, pillar_harvest):
        text = "".join(_rendered(t) for t in harvest_tables(pillar_harvest))
        assert "building units from 1 structures" in text
        assert "rod_OZn" in text
        for name in pillar_harvest.building_units:
            assert name in text


class TestAssessmentHelpers:
    def test_suggestion_and_assessment_tables(self, mofgen):
        topology = mofgen.topologies["pcu"]
        mappings, spread = mofgen.suggest_mappings(topology)
        assert mappings
        text = _rendered(suggestion_table(topology, mappings, spread))
        for sbu in mappings.values():
            assert sbu.name in text
        assessment = mofgen.assess(topology, mappings)
        text = _rendered(assessment_table(assessment))
        assert assessment.confidence in text
        assert "slot fit" in text
        assert "edge-scale spread" in text


class TestPostBuildHelpers:
    def test_porosity_descriptors(self, pillar_framework):
        values = porosity_descriptors(pillar_framework, spacing=0.5)
        assert len(values) == 3
        void, lcd, pld = values.values()
        assert 0.0 <= void <= 1.0
        assert 0.0 <= pld <= lcd + 1e-9
        # the dict is exactly what the Framework methods report
        assert lcd == pillar_framework.largest_cavity_diameter(spacing=0.5)

    def test_charge_summary(self, pillar_framework):
        assert charge_summary(pillar_framework) is None
        charged = pillar_framework.assign_charges()
        summary = charge_summary(charged)
        assert summary is not None and summary.startswith("eqeq:")
        assert f"{len(charged)} atoms" in summary

    def test_twist_summary_absent_on_untwisted(self, pillar_framework):
        assert twist_summary(pillar_framework) is None


# ----------------------------------------------------------------------
# scripted flows
# ----------------------------------------------------------------------


class TestChooseSbus:
    def test_suggested_set_with_assessment(self, monkeypatch, mofgen, capsys):
        topology = mofgen.topologies["pcu"]
        suggested, _ = mofgen.suggest_mappings(topology)
        _script(monkeypatch, select=["suggested"], confirm=[True])
        chosen = cli.choose_sbus(Session(_gen=mofgen), topology)
        assert {k: v.name for k, v in chosen.items()} == {
            k: v.name for k, v in suggested.items()
        }
        out = capsys.readouterr().out
        assert "Suggested building units" in out
        assert "Pre-build assessment" in out

    def test_declining_loops_back(self, monkeypatch, mofgen):
        topology = mofgen.topologies["pcu"]
        # decline the first set, accept the suggestion the second time
        _script(
            monkeypatch,
            select=["suggested", "suggested"],
            confirm=[False, True],
        )
        calls = []
        original = mofgen.suggest_mappings

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(mofgen, "suggest_mappings", counted)
        assert cli.choose_sbus(Session(_gen=mofgen), topology)
        # the proposal is computed once, not again on every loop-back
        assert len(calls) == 1

    def test_cancel(self, monkeypatch, mofgen):
        _script(monkeypatch, select=[None])
        assert cli.choose_sbus(Session(_gen=mofgen), mofgen.topologies["pcu"]) is None


class TestTwistedStacking:
    def test_twisted_bilayer(self, monkeypatch, mofgen, capsys):
        hcb = mofgen.topologies["hcb"]
        mappings = {
            key: {3: "Boroxine_triangle", 2: "Benzene_linear"}[
                len(key.atoms.indices_from_symbol("X"))
            ]
            for key in hcb.mappings
        }
        layer = mofgen.build(hcb, mappings=mappings, max_rmsd=0.5)
        _script(
            monkeypatch,
            confirm=[True],
            select=["twisted"],
            text=["21.8", "1.0", "0", "3.4"],
        )
        moire = cli.maybe_stack(layer, hcb)
        assert moire is not layer
        assert len(moire) == 2 * 7 * len(layer)
        assert twist_summary(moire).startswith("twist angle 21.787")
        assert "Commensurate twist angle" in capsys.readouterr().out

    def test_unreachable_angle_keeps_layer(self, monkeypatch, mofgen, capsys):
        hcb = mofgen.topologies["hcb"]
        mappings = {
            key: {3: "Boroxine_triangle", 2: "Benzene_linear"}[
                len(key.atoms.indices_from_symbol("X"))
            ]
            for key in hcb.mappings
        }
        layer = mofgen.build(hcb, mappings=mappings, max_rmsd=0.5)
        # no commensurate angle lies within 0.1 deg of 0.5 deg at the
        # default search bound: StackingError, caught, layer kept
        _script(
            monkeypatch,
            confirm=[True],
            select=["twisted"],
            text=["0.5", "0.1", "0", "3.4"],
        )
        assert cli.maybe_stack(layer, hcb) is layer
        out = capsys.readouterr().out
        assert "Stacking failed" in out and "commensurate" in out


class TestExportStepAnalyses:
    def test_charges_then_porosity(self, monkeypatch, pillar_framework, capsys):
        seen = []
        real = cli.show_porosity

        def spy(framework):
            seen.append(framework)
            real(framework)

        monkeypatch.setattr(cli, "show_porosity", spy)
        _script(
            monkeypatch,
            select=[
                "Assign partial charges",
                "Show porosity descriptors",
                "Done",
            ],
            text=["1.2", "0.5"],
        )
        cli.export_step(pillar_framework, "pillar.cif")
        out = capsys.readouterr().out
        assert "Charges: eqeq:" in out
        assert "pore limiting diameter" in out
        # porosity ran on the charged framework the edit produced
        assert seen and seen[0].charges is not None


class TestHarvestWizard:
    def test_harvest_directory(self, monkeypatch, pillar_dir, tmp_path):
        session = Session(_gen=_mofgen())
        xyz = tmp_path / "out_sbus.xyz"
        rods_json = tmp_path / "out_rods.json"
        _script(
            monkeypatch,
            path=[str(pillar_dir)],
            # add units to library, write XYZ, write rods
            confirm=[True, True, True],
            text=[str(xyz), str(rods_json)],
        )
        cli.harvest_wizard(session)
        assert "rod_OZn" in session.rods
        assert xyz.is_file() and rods_json.is_file()
        from autografs.rods import load_rods

        assert "rod_OZn" in load_rods(rods_json)
        assert any(name.startswith("linker_") for name in session.gen.sbu), (
            "harvested linker should be selectable"
        )

    def test_empty_directory(self, monkeypatch, tmp_path, capsys):
        _script(monkeypatch, path=[str(tmp_path)])
        cli.harvest_wizard(Session(_gen=_mofgen()))
        assert "No .cif files" in capsys.readouterr().out


class TestRodBuildWizard:
    @pytest.fixture
    def session(self, pillar_harvest):
        """A fresh library carrying the harvested pyrazine linker."""
        session = Session(_gen=_mofgen())
        session.gen.sbu.update(pillar_harvest.building_units)
        return session

    @pytest.fixture
    def linker_name(self, pillar_harvest):
        return next(n for n, k in pillar_harvest.kinds.items() if k == "linker")

    def _capture_export(self, monkeypatch):
        built = []
        monkeypatch.setattr(cli, "export_step", lambda fw, name: built.append(fw))
        return built

    def test_from_rods_file(
        self, monkeypatch, session, pillar_harvest, linker_name, tmp_path
    ):
        path = pillar_harvest.write_rods(tmp_path / "rods.json")
        built = self._capture_export(monkeypatch)
        _script(
            monkeypatch,
            path=[str(path)],
            # rod, nets filter (3D, any connectivity), topology
            select=["rod_OZn", "3d", "any", "pcu"],
            autocomplete=[linker_name],
            confirm=[True],  # verify_net
        )
        cli.rod_build_wizard(session)
        assert len(built) == 1
        framework = built[0]
        assert framework.is_rod
        assert framework.symbols.count("Zn") == 2
        assert "rod_OZn" in session.rods

    def test_from_session_rods(self, monkeypatch, session, pillar_rod, linker_name):
        session.rods["rod_OZn"] = pillar_rod
        built = self._capture_export(monkeypatch)
        _script(
            monkeypatch,
            select=["session", "rod_OZn", "all", "any", "pcu"],
            autocomplete=[linker_name],
            confirm=[False],
        )
        cli.rod_build_wizard(session)
        assert len(built) == 1 and built[0].is_rod

    def test_bad_rods_file(self, monkeypatch, session, tmp_path, capsys):
        bad = tmp_path / "bad.json"
        bad.write_text('{"format_version": -1, "rods": {}}')
        _script(monkeypatch, path=[str(bad)])
        cli.rod_build_wizard(session)
        assert "Could not load rods" in capsys.readouterr().out

    def test_build_failure_is_reported(self, monkeypatch, session, pillar_rod, capsys):
        # a 3-connected SBU cannot fill pcu's 2-connected lateral slots
        session.rods["rod_OZn"] = pillar_rod
        built = self._capture_export(monkeypatch)
        _script(
            monkeypatch,
            select=["session", "rod_OZn", "all", "any", "pcu"],
            autocomplete=["Boroxine_triangle"],
            confirm=[False],
        )
        cli.rod_build_wizard(session)
        assert not built
        assert "Rod build failed" in capsys.readouterr().out
