"""Round-7 K3a: diagonal helical runs (I18) and the rodtrip driver (I19, I20).

Diagonal helical detection is opt-in (``helical_runs(..., diagonals=True)``)
so every existing caller, the identifier's rod filter included, is
unchanged by default. The oracles are library nets: dia's <110> planar
zig-zag chains are the 2_1 runs the axis-only walk cannot see, and the
axis-direction runs of srs/etb/unc/bmn/twt/pcu must not move.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from .test_deconstruct import _helical_rod_structure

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
def library():
    from autografs.topology_io import default_library_path, load_topologies

    installed = default_library_path()
    if not installed.exists():
        pytest.skip("Requires the installed topology library")
    return load_topologies(installed)


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


def _is_diagonal(run) -> bool:
    return np.count_nonzero(np.asarray(run.direction)) > 1


class TestDiagonalHelicalRuns:
    def test_direction_family(self):
        from autografs.net import DIAGONAL_DIRECTIONS

        assert len(DIAGONAL_DIRECTIONS) == 10
        assert len(set(DIAGONAL_DIRECTIONS)) == 10
        for d in DIAGONAL_DIRECTIONS:
            assert set(d) <= {-1, 0, 1}
            assert np.count_nonzero(d) > 1
            assert d > (0, 0, 0)
            assert tuple(-v for v in d) not in DIAGONAL_DIRECTIONS

    def test_dia_gains_two_one_zigzag_runs(self, library):
        from autografs.net import helical_runs

        dia = library["dia"]
        # default unchanged: the axis-only walk finds nothing on dia
        assert helical_runs(dia) == []
        runs = helical_runs(dia, diagonals=True)
        assert runs
        assert all(_is_diagonal(r) for r in runs)
        # the <110> face diagonals, both chains of each
        assert {tuple(sorted(map(abs, r.direction))) for r in runs} == {(0, 1, 1)}
        assert len({r.direction for r in runs}) == 6
        for run in runs:
            # a planar zig-zag: 180 degrees per node, a 2_1 screw; the
            # F-centred [110] period holds two of its turns
            assert abs(abs(run.screw_angle) - 180.0) < 1.0
            assert run.primitive_screw_order == 2
            assert run.screw_order == 4
            nodes = [
                s
                for s in run.slots
                if len(dia.slots[s].atoms.indices_from_symbol("X")) > 2
            ]
            assert len(nodes) == run.screw_order

    @pytest.mark.parametrize("name", ["srs", "etb", "unc", "bmn", "twt", "pcu"])
    def test_axis_runs_unchanged(self, library, name):
        from autografs.net import helical_runs

        topology = library[name]
        default = helical_runs(topology)
        with_diagonals = helical_runs(topology, diagonals=True)
        assert [r for r in with_diagonals if not _is_diagonal(r)] == default

    def test_default_screws_unchanged(self, library):
        from autografs.net import helical_runs

        def screws(name):
            return {
                (r.direction, r.screw_order, round(r.screw_angle))
                for r in helical_runs(library[name])
            }

        assert {(o, abs(a)) for _d, o, a in screws("etb")} == {(3, 120)}
        assert {(o, a) for _d, o, a in screws("srs")} == {(4, 90)}
        assert helical_runs(library["pcu"]) == []

    def test_srs_gains_three_one_body_diagonals(self, library):
        # measured side effect, pinned so it is not rediscovered: srs's
        # 3-fold screws run down <111>, six nodes over two turns
        from autografs.net import helical_runs

        diagonal = [
            r for r in helical_runs(library["srs"], diagonals=True) if _is_diagonal(r)
        ]
        assert diagonal
        assert {tuple(map(abs, r.direction)) for r in diagonal} == {(1, 1, 1)}
        assert {r.primitive_screw_order for r in diagonal} == {3}

    def test_primitive_screw_order(self):
        from autografs.net import HelicalRun

        def run(order, angle):
            return HelicalRun(
                direction=(1, 1, 0),
                slots=(0,),
                period=1.0,
                screw_angle=angle,
                screw_order=order,
                axis_point=(0.0, 0.0, 0.0),
            )

        assert run(4, -180.0).primitive_screw_order == 2
        assert run(2, 180.0).primitive_screw_order == 2
        assert run(3, 120.0).primitive_screw_order == 3
        assert run(6, 60.0).primitive_screw_order == 6
        assert run(6, -120.0).primitive_screw_order == 3
        # a 5_2 screw closes after five steps, not 5/2
        assert run(5, 144.0).primitive_screw_order == 5


class TestDiagonalCompatibility:
    def test_dia_accepts_two_one_rods_only_when_asked(self, library, monkeypatch):
        import autografs.rod_build as rod_build
        from autografs.rod_build import rod_fits_topology

        dia = library["dia"]
        assert rod_fits_topology(dia, 2, 180.0) is False
        assert rod_fits_topology(dia, 2, 180.0, diagonal_helices=True) is True
        assert rod_fits_topology(dia, 2, -180.0, diagonal_helices=True) is True
        assert rod_fits_topology(dia, 3, 120.0, diagonal_helices=True) is False
        # the module default is what deconstruct's filter reads
        monkeypatch.setattr(rod_build, "DIAGONAL_HELICAL_COMPATIBILITY", True)
        assert rod_fits_topology(dia, 2, 180.0) is True
        assert rod_fits_topology(dia, 2, 180.0, diagonal_helices=False) is False

    @pytest.mark.parametrize("name", ["etb", "unc", "bmn", "twt", "pcu"])
    def test_unchanged_on_nets_without_diagonal_helices(self, library, name):
        from autografs.rod_build import rod_fits_topology

        topology = library[name]
        for order, angle in [(1, 0.0), (2, 180.0), (3, 120.0), (4, 90.0), (6, 60.0)]:
            assert rod_fits_topology(topology, order, angle) == rod_fits_topology(
                topology, order, angle, diagonal_helices=True
            )


class TestDiagonalBuild:
    def test_injected_diagonal_helical_run_is_not_refused(self, library, mofgen):
        # The rod self-template injects runs along lattice diagonals of its
        # P1 cell, and those builds close and verify. An explicit refusal of
        # the direction itself rejected 17 such corpus structures, so the
        # builder must not refuse a diagonal helical run passed as run=
        # (it may still fail on this synthetic fixture for other reasons).
        from autografs.exceptions import AlignmentError
        from autografs.net import helical_runs
        from autografs.rod_build import build_rod_framework

        rod = next(iter(mofgen.harvest([_helical_rod_structure()]).rods.values()))
        assert rod.repeat.screw_order == 2
        dia = library["dia"]
        run = helical_runs(dia, diagonals=True)[0]
        try:
            build_rod_framework(dia, rod, {}, run=run)
        except AlignmentError as error:
            assert "follows a lattice diagonal" not in str(error)

    def test_selection_never_picks_a_diagonal_helix(self, library, mofgen):
        # build_rod's own run selection keeps the axis-only detector, so a
        # 2_1 rod on dia is refused for lack of a run, as before
        from autografs.exceptions import AlignmentError
        from autografs.rod_build import build_rod_framework

        rod = next(iter(mofgen.harvest([_helical_rod_structure()]).rods.values()))
        with pytest.raises(AlignmentError, match="no straight axial slot run"):
            build_rod_framework(library["dia"], rod, {})


class TestRodtripDriver:
    def test_new_options_default_off(self):
        rodtrip = _load("rodtrip")
        args = rodtrip._build_parser().parse_args(["corpus"])
        assert args.names is None
        assert args.no_contact_gate is False
        assert args.save_dir is None
        assert args.diagonal_helices is False
        args = rodtrip._build_parser().parse_args(
            [
                "corpus",
                "--names",
                "n.txt",
                "--no-contact-gate",
                "--save-dir",
                "out",
                "--diagonal-helices",
                "--limit",
                "5",
                "--n-jobs",
                "2",
                "--checkpoint",
                "c.jsonl",
            ]
        )
        assert (args.names, args.no_contact_gate, args.save_dir) == (
            "n.txt",
            True,
            "out",
        )
        assert args.diagonal_helices and args.limit == 5 and args.n_jobs == 2

    def test_names_file_accepts_paths_and_stems(self, tmp_path):
        rodtrip = _load("rodtrip")
        names = tmp_path / "names.txt"
        names.write_text(
            "C:" + chr(92) + "core" + chr(92) + "A_pacman.cif\n"
            "/posix/B_pacman.cif\n\n# comment\nC_pacman\n",
            encoding="utf-8",
        )
        wanted = rodtrip._read_names(names)
        corpus = [Path(f"/x/{n}_pacman.cif") for n in "ABCD"]
        kept = rodtrip._select_names(corpus, wanted)
        assert [p.name for p in kept] == [
            "A_pacman.cif",
            "B_pacman.cif",
            "C_pacman.cif",
        ]

    def test_filter_counts_within_one_run(self):
        rodtrip = _load("rodtrip")
        records = {
            "a": {"n_rods": 1, "topological_net": ["etb"], "net": None},
            "b": {"n_rods": 1, "topological_net": ["dia", "sra"], "net": ["sra"]},
            "c": {"n_rods": 1, "topological_net": ["pcu"], "net": ["pcu"]},
            "d": {"n_rods": 1, "topological_net": None, "net": None},
            "e": {"n_rods": 0, "topological_net": ["pcu"], "net": ["pcu"]},
        }
        assert rodtrip._filter_counts(records) == {
            "n_with_rods": 4,
            "n_prefilter_assigned": 3,
            "n_postfilter_assigned": 2,
            "n_rod_incompatible": 1,
            "n_partially_filtered": 1,
            "n_nets_removed": 2,
        }

    def test_run_records_pre_and_post_filter(self, tmp_path):
        rodtrip = _load("rodtrip")
        cif = tmp_path / "helix.cif"
        _helical_rod_structure().to(filename=str(cif))
        payload = rodtrip.run(
            [cif],
            topofile=FIXTURE_PATH,
            checkpoint=tmp_path / "ck.jsonl",
            min_distance=0.0,
            save_dir=tmp_path / "saved",
            header={"git_describe": "test"},
        )
        record = payload["structures"]["helix.cif"]
        for key in ("net", "topological_net", "filter_removed", "outcome"):
            assert key in record
        assert payload["min_distance"] == 0.0
        assert payload["header"] == {"git_describe": "test"}
        assert set(payload["rod_filter_counts"]) >= {"n_rod_incompatible"}
        if record["outcome"] == "closed":
            assert Path(record["saved"]).exists()
        # resumable by structure name
        lines = (tmp_path / "ck.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(lines[0])["name"] == "helix.cif"
