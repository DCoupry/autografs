#!/usr/bin/env python3
"""
Generate the committed topology test fixture (tests/data/topologies_fixture.json).

Six textbook nets, written here from their defining structures - nothing
is copied from RCSR or any other database. Each is the maximum-symmetry
arrangement with unit edge length, so every number below follows from
the space group, one Wyckoff position and elementary geometry:

- pcu  primitive cubic lattice (alpha-Po): Pm-3m, vertex at the origin,
       a = 1.
- sql  square lattice: p4mm, vertex at the origin, a = 1.
- hcb  honeycomb (graphene): p6mm, vertices on the two three-fold
       points, a = sqrt(3).
- dia  diamond: Fd-3m (origin at the inversion centre), vertices on 8a
       at (1/8, 1/8, 1/8), bond = a*sqrt(3)/4, so a = 4/sqrt(3).
- srs  the (10,3)-a net of the Si sublattice of SrSi2: I4_1 32,
       vertices on 8a at (1/8, 1/8, 1/8), bond = a*sqrt(2)/4, so
       a = 2*sqrt(2).
- acs  trigonal-prismatic 6-c net: P6_3/mmc, vertices on a two-fold
       position at z = 1/4; unit edges with regular prisms give
       a = sqrt(2), c = 2/sqrt(3).

The names are the three-letter symbols these nets go by in the
literature. The '# EDGE_CENTER' lines look commented out but are not:
the CGD parser strips the first two characters of every line, which
uncomments them - edge centres create the 2-connected slots that linear
SBUs occupy.

Run from the repository root:

    python scripts/make_test_fixture.py
"""

import logging
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from autografs import topology_io  # noqa: E402
from autografs.cgd import read_cgd_data  # noqa: E402

logging.basicConfig(level=logging.INFO)


def _entry(name, group, cell, vertex, connectivity, neighbour) -> str:
    """One CGD record: a vertex, one edge to a neighbour, its midpoint."""
    centre = [(a + b) / 2 for a, b in zip(vertex, neighbour, strict=True)]

    def row(values) -> str:
        return " ".join(f"{v:.5f}" for v in values)

    return (
        "CRYSTAL\n"
        f"  NAME {name}\n"
        f"  GROUP {group}\n"
        f"  CELL {row(cell)}\n"
        f"  NODE 1 {connectivity}  {row(vertex)}\n"
        f"  EDGE  {row(vertex)}   {row(neighbour)}\n"
        f"# EDGE_CENTER  {row(centre)}\n"
        "END\n"
    )


A_DIA = 4 / math.sqrt(3)
A_SRS = 2 * math.sqrt(2)
A_HCB = math.sqrt(3)
A_ACS, C_ACS = math.sqrt(2), 2 / math.sqrt(3)

FIXTURE_CGD = "".join(
    [
        _entry("pcu", "Pm-3m", (1, 1, 1, 90, 90, 90), (0, 0, 0), 6, (1, 0, 0)),
        _entry(
            "srs",
            "I4132",
            (A_SRS, A_SRS, A_SRS, 90, 90, 90),
            (1 / 8, 1 / 8, 1 / 8),
            3,
            (3 / 8, 1 / 8, -1 / 8),
        ),
        _entry(
            "dia",
            "Fd-3m:2",
            (A_DIA, A_DIA, A_DIA, 90, 90, 90),
            (1 / 8, 1 / 8, 1 / 8),
            4,
            (-1 / 8, 3 / 8, 3 / 8),
        ),
        _entry(
            "acs",
            "P63/mmc",
            (A_ACS, A_ACS, C_ACS, 90, 90, 120),
            (1 / 3, 2 / 3, 1 / 4),
            6,
            (2 / 3, 1 / 3, -1 / 4),
        ),
        _entry("hcb", "p6mm", (A_HCB, A_HCB, 120), (2 / 3, 1 / 3), 3, (1 / 3, 2 / 3)),
        _entry("sql", "p4mm", (1, 1, 90), (0, 0), 4, (1, 0)),
    ]
)


def main() -> None:
    topologies = read_cgd_data(FIXTURE_CGD)
    expected = {"pcu", "srs", "dia", "acs", "hcb", "sql"}
    missing = expected - topologies.keys()
    if missing:
        raise SystemExit(f"Fixture generation failed for: {sorted(missing)}")
    for name, topology in sorted(topologies.items()):
        types = {
            f"{key.pointgroup} {len(key.atoms.indices_from_symbol('X'))}-c": len(
                indices
            )
            for key, indices in topology.mappings.items()
        }
        print(f"{name}: {len(topology)} slots, sg {topology.spacegroup_number}")
        print(f"   slot types: {types}")
    out_path = REPO_ROOT / "tests" / "data" / "topologies_fixture.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    topology_io.save_topologies(topologies, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
