"""build_all parity with build(): pass-through options and spread ranking."""

import hashlib
import json
import os

import numpy as np
import pytest

FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "data", "topologies_fixture.json"
)

NODE = "Zn_mof5_octahedral"
LINKERS = ["Benzene_linear", "Acetylene_linear", "Pyrene_linear"]


@pytest.fixture(scope="module")
def mofgen():
    from autografs import Autografs

    return Autografs(topofile=FIXTURE_PATH)


@pytest.fixture(scope="module")
def pcu_options(mofgen):
    """pcu's slot types and a few SBU names per type, from the sieve."""
    available = mofgen.list_building_units(sieve="pcu", verbose=False)
    slot_types = list(available)
    options = []
    for slot_type in slot_types:
        names = available[slot_type]
        if len(slot_type.atoms.indices_from_symbol("X")) == 6:
            options.append([NODE])
        else:
            linkers = [n for n in LINKERS if n in names]
            assert len(linkers) >= 2, "fixture SBU library lost its linkers"
            options.append(linkers)
    return slot_types, options


def _choices(options):
    import itertools

    return list(itertools.product(*options))


class TestSpreadScoring:
    def test_matches_edge_scales(self, mofgen, pcu_options):
        """The cached per-slot path reproduces validation.edge_scales exactly."""
        from autografs.enumeration import combination_spreads
        from autografs.validation import edge_scales, scale_spread

        topology = mofgen.topologies["pcu"]
        slot_types, options = pcu_options
        choices = _choices(options)
        spreads = combination_spreads(topology, slot_types, choices, mofgen.sbu)
        for choice, spread in zip(choices, spreads, strict=True):
            resolved = {}
            for slot_type, name in zip(slot_types, choice, strict=True):
                for index in topology.mappings[slot_type]:
                    resolved[index] = mofgen.sbu[name]
            assert spread == scale_spread(edge_scales(topology, resolved))

    def test_matches_edge_scales_multinodal(self, mofgen):
        """Same identity on a polytopic multinodal net (arm matching on)."""
        from autografs.enumeration import combination_spreads
        from autografs.validation import edge_scales, scale_spread

        topology = mofgen.topologies["acs"]
        available = mofgen.list_building_units(sieve="acs", verbose=False)
        slot_types = list(available)
        options = [sorted(available[k])[:3] for k in slot_types]
        choices = _choices(options)
        spreads = combination_spreads(topology, slot_types, choices, mofgen.sbu)
        for choice, spread in zip(choices, spreads, strict=True):
            resolved = {
                index: mofgen.sbu[name]
                for slot_type, name in zip(slot_types, choice, strict=True)
                for index in topology.mappings[slot_type]
            }
            assert spread == scale_spread(edge_scales(topology, resolved))

    def test_ranking_is_not_trivial_on_the_fixture(self, mofgen):
        """Even an edge-transitive net separates unevenly armed units."""
        from autografs.enumeration import combination_spreads, rank_combinations

        topology = mofgen.topologies["pcu"]
        available = mofgen.list_building_units(sieve="pcu", verbose=False)
        slot_types = list(available)
        choices = _choices([sorted(available[k])[:6] for k in slot_types])
        spreads = combination_spreads(topology, slot_types, choices, mofgen.sbu)
        assert len({round(s, 6) for s in spreads if s is not None}) > 1
        ranked = rank_combinations(topology, slot_types, choices, mofgen.sbu)
        assert ranked != choices

    def test_rank_orders_and_prunes(self, mofgen, pcu_options):
        from autografs.enumeration import combination_spreads, rank_combinations

        topology = mofgen.topologies["pcu"]
        slot_types, options = pcu_options
        choices = _choices(options)
        ranked = rank_combinations(topology, slot_types, choices, mofgen.sbu)
        assert sorted(ranked) == sorted(choices)
        spreads = combination_spreads(topology, slot_types, ranked, mofgen.sbu)
        finite = [s for s in spreads if s is not None]
        assert finite == sorted(finite)
        # None (incomparable) sorts last
        assert spreads[: len(finite)] == finite
        best = rank_combinations(topology, slot_types, choices, mofgen.sbu, keep_best=1)
        assert best == ranked[:1]
        with pytest.raises(ValueError, match="keep_best"):
            rank_combinations(topology, slot_types, choices, mofgen.sbu, keep_best=0)


class TestBuildAllPassThrough:
    KWARGS = dict(
        topology_subset=["pcu"],
        sbu_subset=[NODE, "Benzene_linear"],
        refine_cell=False,
    )

    def test_defaults_build_identically(self, mofgen):
        """Explicit defaults change nothing, bit for bit."""
        plain = mofgen.build_all(**self.KWARGS)
        explicit = mofgen.build_all(
            verify_net=False,
            relax_embedding=False,
            bond_tolerance=None,
            strict=False,
            bond_target_scale=1.0,
            relieve=False,
            rank_by_spread=False,
            keep_best=None,
            **self.KWARGS,
        )
        assert len(plain) == len(explicit) == 1
        np.testing.assert_array_equal(plain[0].cart_coords, explicit[0].cart_coords)
        np.testing.assert_array_equal(plain[0].cell, explicit[0].cell)

    def test_options_reach_build_framework(self, mofgen, monkeypatch):
        import autografs.builder as builder_module

        seen = []

        def capture(topology, mappings, **kwargs):
            seen.append(kwargs)
            return None

        monkeypatch.setattr(builder_module, "build_framework", capture)
        mofgen.build_all(
            strict=True,
            relieve=True,
            bond_tolerance=0.4,
            relax_embedding=True,
            bond_target_scale=1.5,
            verify_net=True,
            **self.KWARGS,
        )
        assert len(seen) == 1
        assert seen[0]["strict"] is True
        assert seen[0]["relieve"] is True
        assert seen[0]["bond_tolerance"] == 0.4
        assert seen[0]["relax_embedding"] is True
        assert seen[0]["bond_target_scale"] == 1.5
        assert seen[0]["verify_net"] is True

    def test_worker_chunk_honours_options(self, mofgen, monkeypatch):
        """The process-pool path forwards the same options."""
        import autografs.builder as builder_module

        seen = []

        def capture(topology, mappings, **kwargs):
            seen.append(kwargs)
            return None

        monkeypatch.setattr(builder_module, "build_framework", capture)
        options = {"strict": True, "relieve": True}
        builder_module._build_chunk(
            (mofgen.topologies["pcu"], [{}, {}], False, None, None, options)
        )
        assert [kw["strict"] for kw in seen] == [True, True]
        assert [kw["relieve"] for kw in seen] == [True, True]

    @pytest.mark.parametrize("error", ["ValidationError", "NetMismatchError"])
    def test_new_gate_rejections_are_counted(self, monkeypatch, error):
        import autografs.builder as builder_module
        import autografs.exceptions

        exc = getattr(autografs.exceptions, error)

        def reject(*args, **kwargs):
            raise exc("rejected")

        monkeypatch.setattr(builder_module, "build_framework", reject)
        result = builder_module._build_one(
            topology=type("T", (), {"name": "fake"})(),
            mappings={},
            refine_cell=False,
            max_rmsd=None,
            min_distance=None,
            build_options={"strict": True},
        )
        assert result is None

    def test_relieve_marker_survives_build_all(self, mofgen):
        """A real pass-through: relieve leaves the build's relief marker."""
        topology = mofgen.topologies["pcu"]
        mappings = {
            key: NODE if len(key.atoms.indices_from_symbol("X")) == 6 else LINKERS[0]
            for key in topology.mappings
        }
        direct = mofgen.build(topology, mappings, refine_cell=False, relieve=True)
        (swept,) = mofgen.build_all(relieve=True, **self.KWARGS)
        assert ("relief" in direct.graph.graph) == ("relief" in swept.graph.graph)
        np.testing.assert_array_equal(direct.cart_coords, swept.cart_coords)

    def test_strict_matches_build(self, mofgen):
        """strict in build_all keeps exactly what build(strict=True) keeps."""
        from autografs.exceptions import AutografsError

        topology = mofgen.topologies["pcu"]
        mappings = {
            key: NODE if len(key.atoms.indices_from_symbol("X")) == 6 else LINKERS[0]
            for key in topology.mappings
        }
        try:
            mofgen.build(topology, mappings, refine_cell=False, strict=True)
            expected = 1
        except AutografsError:
            expected = 0
        assert len(mofgen.build_all(strict=True, **self.KWARGS)) == expected


class TestCheckpointKeys:
    def test_default_key_unchanged(self):
        from autografs.builder import _Checkpoint

        legacy = hashlib.sha256(json.dumps(["pcu", "a", "b"]).encode()).hexdigest()
        assert _Checkpoint.key("pcu", ("a", "b")) == legacy
        assert _Checkpoint.key("pcu", ("a", "b"), {}) == legacy
        assert _Checkpoint.key("pcu", ("a", "b"), {"strict": True}) != legacy

    def test_changed_options_are_not_restored(self, mofgen, tmp_path, monkeypatch):
        kwargs = dict(TestBuildAllPassThrough.KWARGS, checkpoint_dir=tmp_path / "c")
        first = mofgen.build_all(**kwargs)
        assert len(first) == 1

        calls = []
        import autografs.builder as builder_module

        original = builder_module._build_one

        def counting(*args, **kw):
            calls.append(kw.get("build_options"))
            return original(*args, **kw)

        monkeypatch.setattr(builder_module, "_build_one", counting)
        # same settings: restored, nothing rebuilt
        mofgen.build_all(**kwargs)
        assert calls == []
        # a changed pass-through option is a different outcome: rebuilt
        mofgen.build_all(relieve=True, **kwargs)
        assert len(calls) == 1 and calls[0]["relieve"] is True


class TestBuildAllRanking:
    def test_keep_best_builds_lowest_spread(self, mofgen, pcu_options):
        from autografs.enumeration import rank_combinations

        topology = mofgen.topologies["pcu"]
        slot_types, options = pcu_options
        (best,) = rank_combinations(
            topology, slot_types, _choices(options), mofgen.sbu, keep_best=1
        )
        kwargs = dict(
            topology_subset=["pcu"], sbu_subset=[NODE, *LINKERS], refine_cell=False
        )
        built = mofgen.build_all(keep_best=1, **kwargs)
        assert len(built) == 1
        expected = mofgen.build(
            topology, dict(zip(slot_types, best, strict=True)), refine_cell=False
        )
        assert built[0].formula == expected.formula

    def test_rank_reorders_but_keeps_everything(self, mofgen):
        kwargs = dict(
            topology_subset=["pcu"], sbu_subset=[NODE, *LINKERS], refine_cell=False
        )
        plain = mofgen.build_all(**kwargs)
        ranked = mofgen.build_all(rank_by_spread=True, **kwargs)
        assert sorted(fw.formula for fw in plain) == sorted(fw.formula for fw in ranked)

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True])
    def test_invalid_keep_best(self, mofgen, bad):
        with pytest.raises(ValueError, match="keep_best"):
            mofgen.build_all(topology_subset=["pcu"], keep_best=bad)
