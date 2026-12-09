# Deconstruction: from a crystal structure back to SBUs + net

*Part of the [AuToGraFS documentation](../README.md#documentation).*

The inverse pipeline. `deconstruct` takes an experimental structure (a
CIF file or a pymatgen `Structure`), detects bonds with the same
strategy the builder uses, removes free guests, clusters atoms into
building units, places a dummy at every cut bond, and matches the
resulting quotient graph against the topology library by
coordination-sequence signature. Clustering follows the *metal-oxo*
convention for MOFs (metal clusters keep their inorganic coordination
sphere and their carboxylate / phosphonate / sulfonate binding groups)
and a *branch-point* convention for metal-free frameworks (COFs) —
rigid ring systems and non-ring atoms collapse to super-vertices, and
a super-vertex's external connection count sets its role (≥3 a node, 2
a linker, 1 a cap):

```python
result = mofgen.deconstruct("IRMOF-1.cif")

result.net_candidates       # ['pcu']
result.fragments            # {'node_C6O13Zn4_6X': ..., 'linker_C6H4_2X': ...}
result.units                # every placed unit: kind (node/linker/cap),
                            # atom indices, connection count
result.guest_formulas       # compositions of removed free solvent
result.write_xyz("harvested_sbus.xyz")   # library-ready SBU file
```

The extracted fragments are ordinary `Fragment` objects with `X`
dummies at the cut-bond midpoints, so they feed straight back into the
build pipeline — `Autografs(xyzfile="harvested_sbus.xyz")` or passing
them directly in `build` mappings both work, which makes a full
deconstruct → rebuild → `verify_net` round trip possible.

Net identification is signature-based (the multiset of per-vertex
coordination sequences, computed on the quotient graph with capping
ligands pruned): an almost-unique invariant matched in two tiers,
first with ditopic linkers counted as vertices (separating a net from
its edge-decorated derivatives), then against the underlying
2-coordination-suppressed net. The returned list carries the tier on
its `.tier` attribute (`"exact"`, `"contracted"`, or `None`) — worth
checking before trusting a result, since a contracted-tier match is
blind to edge decoration; the per-subframework entries in
`subframework_nets` carry it too. Multiple candidates are returned as a
list rather than silently picking one.

Signatures are an invariant, not a proof: `bcu` and `hex` share every
coordination sequence, so a library holding both returns both. For an
exact answer, `identify_net(edges, topologies, exact=True)` confirms
each signature match with `autografs.net_exact.nets_isomorphic`, a
Systre-style test (Delgado-Friedrichs & O'Keeffe 2003): each quotient
graph is reduced to one connected d-periodic net (gauge along a
spanning tree, integer basis of the cycle lattice), placed
barycentrically in exact rational arithmetic, and an isomorphism is
searched for as an affine map of the placements, every candidate
verified exactly. The answer does not depend on the cell, lattice
basis (any GL(3,Z) change, or a supercell), vertex gauge or numbering
either side is written in; interpenetrated quotients compare one
component. It is `True`/`False` only for **stable** nets: when two
vertices of the periodic graph collide in the barycentric placement
the method proves nothing and the result is `None`, which
`identify_net` reports in `NetMatches.undecided`, never in the match
list (refuted names are dropped; a tier left with neither falls
through to the next). Disconnected or non-periodic quotients are
`None` too. Off by default, so plain identification is unchanged;
nothing yet calls it with `exact=True`, and it has been exercised on
the six fixture nets, the `bcu`/`hex` pair and synthetic cases only,
not on the full library.

```python
from autografs.net import contract_quotient_edges, identify_net
from autografs.net_exact import nets_isomorphic

matches = identify_net(edges, mofgen.topologies, exact=True)
matches, matches.tier, matches.undecided
nets_isomorphic(contract_quotient_edges(edges_a), contract_quotient_edges(edges_b))
```

Caps (1-coordinated vertices) sit on their neighbour in any
barycentric placement, so a quotient carrying them is unstable as
given: prune it with `contract_quotient_edges(edges, contract=False)`
first (`identify_net` does this at each tier).

Interpenetrated (catenated) structures are handled: each periodic
subframework is a separate connected component, identified on its own,
so `n_periodic_components` gives the fold and `subframework_nets` the
per-net results. `net_candidates` is their consensus, and
`is_catenated` is a convenience flag:

```python
result = mofgen.deconstruct("IRMOF-9.cif")   # 2-fold interpenetrated pcu
result.n_periodic_components   # 2
result.subframework_nets       # [['pcu'], ['pcu']]
result.net_candidates          # ['pcu']   (consensus)
result.is_catenated            # True
```

Both MOFs and COFs are handled; the COF path uses the single-node
convention, so a node bundled differently in the original SBU library
(e.g. a triphenylamine core cut at its central atom) may come back more
finely divided, but the recovered net is the same.

Rod MOFs (1-periodic building units, e.g. the MOF-74 family) are
detected and reported rather than rejected: a rod has no finite
fragment, so it appears in `rod_units` (axis, crystallographic repeat,
points of extension, cut vectors) instead of `fragments`, and in the
quotient graph the rod is replaced by its points of extension joined
along the axis — the O'Keeffe PoE convention — before net
identification. Because that expansion carries no blueprint edge
centers, rod nets typically match on the contracted tier (check
`subframework_nets[i].tier`). A bare 1-periodic polymer with no
framework connections still raises `DeconstructionError`, as do
2-periodic (layer) building units.

One opt-in convention changes what a building unit is. Real crystals
often join two nodes by a **pair of parallel identical linkers**; the
net has one edge there, and identification counts it once, but the
doubled node's fragment carries twice the arms and fits no slot of the
identified net. `deconstruct(..., fuse_parallel_bridges=True)` fuses
such a bundle into one composite unit with one connection per end —
both molecules kept, so composition is exact; the merged end realizes
a single bond in a rebuilt framework, as a documented convention. Off
by default; `result.fused_bridges` counts the bundles when on.

Two refinements to rod identification are worth knowing about. First,
candidates are filtered for **rod compatibility**: a matched net whose
every channel the harvested rod's screw cannot occupy is removed from
`net_candidates` (the buildable answer), but stays visible in
`topological_candidates` (the quotient-graph answer) — the distinction
between "matched but geometrically impossible for this rod" and
"matched nothing". `deconstruct(source, topologies=...,
filter_rod_nets=False)` switches the filter off to measure what it
removes: `net_candidates` then equals `topological_candidates`. That is
a measurement switch, not a setting to build with. Second, when the per-atom PoE convention finds
nothing rod-compatible, identification retries with a **grouped-PoE
fallback**: cut endpoints of one rod at the same axial height merged
into a single point of extension (a paddlewheel ring's four
carboxylate carbons become one PoE, which is how O'Keeffe counts
them); `result.poe_merged` records that the fallback answered. The
fallback never moves a structure the primary convention answers.

**Disordered input.** A structure with partially occupied sites is
refused by default (`DeconstructionError`). `deconstruct(...,
resolve_disorder=True)` (also on `Autografs.deconstruct`) orders it
first with `autografs.disorder.resolve_disorder`, from occupancy and
geometry alone (pymatgen does not carry CIF disorder-group tags): a
substitutional site takes its majority element; a partial site too close
to a fully occupied one is dropped; the remaining partial sites group
into *parts* (bonded sites of equal occupancy — one refined orientation
of a linker); a part with no bond to any fully occupied site is
partially occupied solvent and dropped; parts that clash are resolved
to the highest-occupancy alternative (the common two-orientation ring
flip); a lone attached part is kept above half occupancy and dropped
below (a part with any rival already lost to a higher-occupancy one —
and, transitively, every part clashing with it — is treated as lone,
never promoted). Whatever it cannot settle without
guessing — alternatives tied in occupancy that clash, two such lone
parts both above half occupancy that clash, a mixed site with
no majority, a part that clashes with itself (e.g. 0.5/0.5 orientations
bonded into one group), a lone half-occupied part, a minority part that
bridges two or more ordered sites with no kept part bridging the same
sites (alternatives too far apart to clash, such as three ring
orientations 60° apart), a partial site clashing with its own periodic
image — raises `DeconstructionError`.
`result.disorder` (a `DisorderResolution`, None for ordered input)
records every dropped site with its reason (`clash`, `alternative`,
`solvent`, `minority`) and every substitution. Note that a pendant group
disordered over several non-clashing positions below half occupancy
(e.g. –NH2 at 0.25 on each of four ring carbons, IRMOF-3 / UiO-66-NH2
style) has no clashing alternative, so every position is dropped as
`minority` and the linker comes out unfunctionalised — check
`result.disorder` for such drops. The thresholds
(`CLASH_FACTOR`, `H_H_CLASH`, `BOND_SLACK`, `OCCUPANCY_TOLERANCE`) are
module constants; they are tested on synthetic and constructed
(disordered MOF-5) structures, not calibrated on an experimental
corpus.

Rods get a canonical, screw-aware identity and a buildable form, and
they can be **built forward again** — for straight and helical rods
alike, including general (non-180°) screws such as MOF-74's. That is a
topic of its own: see **[Rod MOFs](rods.md)** for the full pipeline
(`canonical_rod`, `RodFragment`, `build_rod`, screw detection, and net
verification).

**Layer (2-periodic) building units — opt-in, inverse side only.**
Pillared-layer structures (an inorganic sheet joined by organic
pillars) raise `DeconstructionError` by default, exactly as before.
`deconstruct(source, topologies=..., allow_layers=True)` (also
`Autografs.deconstruct(..., allow_layers=True)`) reports each sheet as
a `LayerUnit` in `result.layer_units` instead (module
`autografs.layer_units`): its atoms, the unit normal of its plane, an
integer basis of its own translation lattice (the rank-2 lattice of
bond-image mismatches, Lagrange–Gauss reduced) with its cartesian form
and 2D cell area, its points of extension (layer atoms carrying cut
bonds), cut vectors and internal bonds. In the quotient graph the
layer is replaced, as a rod is, by its points of extension, joined
*within the layer* through the layer's own bond graph: the rest of the
sheet's heavy atoms splits into connected components, a finite one
(a bridging oxo, a ring) collapsing to one vertex and a periodic one
(e.g. a metal-hydroxide sheet whose points of extension are
carboxylate carbons; flagged `periodic_interior`) entering atom by
atom. Identification then matches on the contracted tier, where caps
are pruned and 2-coordinated vertices (a μ-2 oxo) contract into edges.
This is a convention, not a theorem: an interior vertex of the sheet
with three or more connections survives contraction as a branch point
of the net. Tested only on synthetic pillared square layers (both
conventions identify `pcu`), not yet on a real-structure corpus.
Layer deconstructions have no self-template blueprint
(`topology_from_deconstruction` raises) and no assembly fingerprint.
**Forward building of layer units is out of scope**: nothing in the
build pipeline places a 2-periodic unit, so a layer structure can be
analysed but not rebuilt from its LayerUnit.

## Harvesting a library from many structures

`harvest` runs `deconstruct` over a batch — a directory of CIFs, a
glob, or an iterable of paths/Structures — and merges the building
units into one deduplicated, library-ready fragment set. The same
paddlewheel appearing in fifty MOFs becomes one fragment tagged with
every source it came from; deconstruction failures are recorded rather
than aborting the run, so a real success rate falls out:

```python
result = mofgen.harvest("core_mof_subset/")

result.report()          # 'harvested 34 fragments (...) from 47/50 structures, 3 failed'
result.building_units    # nodes + linkers (bound-solvent caps excluded)
result.provenance        # {'node_C4O8Zn2_4X': ['HKUST-1', 'MOF-505', ...], ...}
result.nets              # {'HKUST-1': ['tbo'], ...}  per-source net candidates
result.failures          # {'disordered_entry': 'DeconstructionError: ...', ...}
result.rods              # {'rod_OZn': RodFragment(...)} rod families (see above)
result.write_rods('rods.json')  # buildable rod library (JSON sidecar)
result.rod_provenance    # {'rod_OZn': ['MOF-74-Zn', ...]}

result.write_xyz("harvested_sbus.xyz")          # nodes + linkers by default
mofgen2 = Autografs(xyzfile="harvested_sbus.xyz")   # build with the harvest
```

Monotopic organic units (a single connection point — bound solvent,
modulators, capping residues) are classified `cap` and excluded from
the default `write_xyz` output and the `building_units` view.

## Assembly fingerprints: is this combination realized?

`autografs.fingerprint` labels an assembly as the hashable triple
(nets, building-block multiset, interpenetration fold), with block
identity expressed in one shared vocabulary — a harvest's deduplicated
fragment library. A framework *built from* that library fingerprints
equal to the experimental structure it came from, so screening an
enumeration against a corpus is a set lookup:

```python
from autografs import fingerprint

harvest = mofgen.harvest("corpus/")
realized = {
    fingerprint.from_deconstruction(mofgen.deconstruct(cif),
                                    library=harvest.fragments)
    for cif in corpus_cifs
}
for framework in mofgen.build_all(...):        # built from the harvest
    if fingerprint.from_framework(framework) not in realized:
        ...                                     # an unrealized combination
```

Block counts are gcd-reduced (supercells fingerprint identically), caps
are excluded (same convention as harvesting), and blocks with no match
in the vocabulary carry an `unmatched:` marker that never collides with
a buildable combination.
