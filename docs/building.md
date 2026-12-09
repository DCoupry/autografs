# Building frameworks (Python API)

*Part of the [AuToGraFS documentation](../README.md#documentation).*

For the mechanics behind these calls — the sieve, alignment, and cell
optimization — see [How it works](internals.md).

## Exploring the libraries

```python
from autografs import Autografs

mofgen = Autografs()

mofgen.list_topologies()                        # all RCSR symbols
mofgen.list_topologies(sieve="Benzene_linear")  # nets this SBU fits

# building units compatible with a net, grouped by slot type;
# slot types with no compatible SBU are absent from the dict
mofgen.list_building_units(sieve="srs")

# raw access
sbu = mofgen.sbu["Zn_mof5_octahedral"]          # a Fragment
topology = mofgen.topologies["tbo"]             # a Topology (lazy library)
zeolite = mofgen.topologies["FAU"]              # IZA framework codes work too

print(len(topology))                  # number of slots
print(topology.cell.abc)              # blueprint cell
print(topology.spacegroup_number)     # 225
print(topology.is_2d)                 # False
for slot_type, indices in topology.mappings.items():
    print(slot_type, "fills slots", indices)
```

55 IZA zeolite framework type codes (FAU, LTA, CHA, SOD, RHO, ...) resolve
as lookup-only aliases onto the RCSR nets that carry them in lowercase —
`mofgen.topologies["FAU"]` and `mofgen.topologies["fau"]` are the same
entry, and enumeration (`build_all`, coverage counts) never sees a net
twice. The mapping ships in `data/iza_aliases.json` (regenerate with
`scripts/make_iza_aliases.py`); `mofgen.topologies.aliases` lists it.

## Building

`build` takes a topology and a mapping from slot types (or explicit slot
indices) to SBUs, given as library names or `Fragment` objects:

```python
mof = mofgen.build(
    topology,
    mappings={node_type: "Zn_mof5_octahedral", edge_type: "Benzene_linear"},
    refine_cell=True,   # optimize cell parameters (default)
    max_rmsd=0.3,       # reject builds with bad shape matches
    min_distance=1.0,   # reject builds with overlapping atoms
    bond_tolerance=0.35,  # reject builds whose bonds do not close
)
```

- **`max_rmsd`** gates the *directional* mismatch between an SBU's connection
  vectors and its slot's (dimensionless; 0 is a perfect shape match).
  Incompatible geometry raises `autografs.AlignmentError` instead of returning
  a distorted structure.
- **`min_distance`** screens the built structure: if any two non-bonded atoms
  (all periodic images included) are closer than this many Å,
  `autografs.OverlapError` is raised instead of returning overlapping or
  interpenetrating output. The same check is available on any result as
  `Framework.min_contact()`.
- **`bond_tolerance`** gates *closure*: the deviation of each inter-SBU bond
  from its covalent target, in Å. The other two gates cannot see this
  failure — `max_rmsd` measures each SBU's shape against its slot and
  `min_distance` measures overlap, and a framework whose units are correctly
  shaped and comfortably spaced can still have every bond between them half an
  Å too long.

  **Off by default, and that is a measurement rather than caution.** An
  arbitrary SBU on an arbitrary net frequently cannot close: over a 120-net
  library sample of builds that pass `max_rmsd=0.5` today, the worst-bond
  deviation has median 0.43 Å and 90th percentile 1.14 Å. Any default value
  would silently change which builds the library produces, so the choice is
  left to you. Set it when closure matters — screening, round-trip work,
  anything using `relax_embedding` — and read the realized value under
  `verbose` either way.
- **Slot indices** (integers) may be used as mapping keys to place a specific
  SBU on a specific slot, overriding the slot-type choice:

```python
mappings = {node_type: "sbu_A", edge_type: "linker_1", 7: "linker_2"}
```

## Knowing whether the result makes sense

`build` returning a `Framework` is not by itself evidence of a sensible
structure. The gates above are independent and several are off by default, so
by default nothing is checked beyond connection counts. Measured over 1895
builds with stock settings: **1105 do not close and 521 overlap**, and all of
them come back as successes. Even on blueprints whose every slot is pinned by
site symmetry, only about a quarter pass all three checks.

Two calls close that gap.

### Before building: `assess`

```python
report = mofgen.assess(topology, mappings)
report.confidence      # 'infeasible' | 'low' | 'medium' | 'high'
report.n_free          # the blueprint's symmetry-allowed slot displacements
report.worst_slot      # the slot that fits worst, and by how much
print(report)          # 'pcu: high (every slot fits and the blueprint is fully pinned)'
```

No alignment and no cell optimization run, so this is cheap enough to screen
with. Three things decide it: each SBU's directional shape RMSD against its
slot (so a comfortable fit is distinguishable from one that merely clears the
sieve), the blueprint's own symmetry freedom, and `report.scale_spread` — how
badly the blueprint's edges disagree about the cell scale.

That last one is the packing predictor, and it is the dominant failure mode.
Two slots sharing a connection have their dummies at the same point, so an
edge's centre separation is `slot_arm_A + slot_arm_B` while the units on it
demand `sbu_arm_A + sbu_arm_B`. Every edge therefore wants its own scale, the
cell has one, and the losers either stretch their bonds or drive their units
into each other — which is exactly what clashing builds do, overlapping
between *bonded* slots rather than distant ones. Measured over 355 builds:

| edge-scale spread | median closest contact | clash-free |
|---|---|---|
| 1.00–1.05 | 0.81 Å | 30% |
| 1.30–1.60 | 0.41 Å | 4% |
| above 1.60 | 0.29 Å | 0.6% |

It remains a screen rather than a guarantee: it works from the units and the
blueprint, while the realized packing also depends on the cell the optimizer
settles on. Confirm with `validate()`.

### Letting the library choose the units: `suggest_mappings`

A poor spread is usually fixable rather than fatal, because it comes from an
arbitrary choice nobody meant to make:

```python
mappings, spread = mofgen.suggest_mappings(topology)
mof = mofgen.build(topology, mappings, strict=True)
```

The sieve tells you which SBUs *fit* a slot by matching arm **directions**. It
never looks at length — and for a 2-connected slot it is vacuous, since any two
arms seen from their own centroid are antiparallel. A 30-atom linker and a
6-atom one are equally "compatible" with the same edge, so taking the first
name off the list is a coin flip.

`suggest_mappings` picks instead. An edge's required scale is a weighted
average of the two slots' own ratios `sbu_arm / slot_arm`, so choosing units
whose ratios are *uniform* makes every edge agree at once — a per-slot
criterion rather than a combinatorial search. A/B over 59 nets against the
first-compatible-name pick, everything else held fixed:

| | arbitrary | balanced |
|---|---|---|
| fully valid (`validate().ok`) | 0 | **11** |
| clash-free | 0 | **12** |
| median closest contact | 0.42 Å | **0.86 Å** |

Better on 41 nets, worse on 14: it optimizes the *predicted* spread, so it is
an improvement in distribution, not a per-net guarantee.

### After building: `validate`

```python
report = mof.validate()
report.ok                    # the single verdict
report.failures              # which checks failed, with their numbers
report["contact"].value      # 2.037
report.descriptors           # measured quantities either way
```

Closure, overlap, free molecules and coincident atoms in one report, each
carrying its measured value beside the threshold it was judged against — a
bare boolean would throw away exactly what you need to decide whether a
relaxation can rescue the structure.

### Having the build refuse: `strict=True`

```python
mof = mofgen.build(topology, mappings, strict=True)
```

Turns the gates on together (`bond_tolerance=0.5`, `min_distance=1.5` unless
you passed your own) and adds the two checks with no gate of their own: free
(0-periodic) molecules floating in the cell, and coincident atoms. Failures
raise `AlignmentError`, `OverlapError` or `ValidationError`.

`strict` is **off by default so existing scripts are unaffected**, but it is
the right setting for anyone who wants confidence rather than output.

### Opening up a clash: `relieve=True`

When two slots of a net want different cell scales, their units are driven
together and no cell parameter can separate them — the cell has only one scale.
What *can* separate them is a rotation the structure is already free in: a
2-connected linker spun about the line through its own two anchors. Both anchors
stay exactly where they were, so every bond keeps its length and the net is
unchanged; only the way the linker presents its ring plane to its neighbours
turns.

```python
mof = mofgen.build(topology, mappings, relieve=True)
mof.graph.graph["relief"]     # {"contact_before": ..., "contact_after": ...}
```

One angle per crystallographic orbit, so the symmetry survives, and the result is
kept only if it improves — the pass cannot make a structure worse. Measured
against the same builds without it, over 102 library nets: closest contact better
on 71 and worse on none, median 0.58 → 0.88 Å, and of the 82 builds already
clashing under 1.0 Å, 68 improved (median 0.49 → 0.75 Å). Closure changed on
none of them.

It is off by default so existing builds reproduce, and it will not fix
everything: a node has no such axis, and where a clash is between two polytopic
units there is nothing to turn.

### Empty slots

Many blueprints subdivide their edges with 2-connected slots (RCSR's
`EDGE_CENTER` convention), but real materials often bond node to linker
directly — HKUST-1 bonds its Cu paddlewheels straight onto BTC, while the
`tbo` blueprint decorates every edge. Mapping a slot (or a whole slot type) to
`None` leaves it deliberately empty: its two neighbours bond directly, and the
cell optimizer targets one covalent bond between their anchors.

```python
tbo = mofgen.topologies["tbo"]
mappings = {four_c: "my_paddlewheel", three_c: "my_btc", two_c: None}
mof = mofgen.build(tbo, mappings=mappings, verify_net=True)
```

Only 2-connected slots may be emptied. `verify_net` compares against the
blueprint with the emptied slots contracted, so the topological gate still
applies, and the marker survives save/load and supercells. This is the finite
mirror of the rod pipeline's contracted lateral slots, and it is what lets
structures that identify on the *contracted* tier (the tell-tale of an absent
edge decoration) rebuild as the materials they are.

### Embedding relaxation

A build normally places every SBU at its blueprint slot centre and varies only
the cell's free parameters, so the *proportions* of the structure are whatever
the net's idealized (maximum-symmetry, near-equal-edge) embedding chose. For
high-symmetry nets those are exact by symmetry — pcu, dia, fcu and friends
have nothing to choose — but lower-symmetry nets inherit proportions that can
be measurably wrong for real chemistry: no single cell parameter can give a
long linker and a short one each the room they need.

```python
mof = mofgen.build(topology, mappings, relax_embedding=True)
```

frees the slot centres as extra optimization degrees of freedom — one
displacement per crystallographic orbit, restricted to the directions the
site's symmetry allows, so the net's declared symmetry is preserved by
construction — and adds anchor-direction terms to the objective so each bond
leaves its anchors along the direction the SBU's own chemistry points. The
topology of the output is unchanged (`verify_net` applies as usual) while the
packing follows the SBUs instead of the idealization. Off by default; the
geometry of default builds is unchanged.

**The defect is real, and that part is not in doubt.** The idealized
embedding can be compared against experiment without building anything, by
reducing both to a contracted quotient graph and comparing scale-free edge
lengths. Over 1134 CoRE MOF structures on which a build would be possible,
the signed size bias is positive for **90.6%** of them (95% CI 88.7–92.1,
sign test *p* < 10⁻¹⁸⁰; Wilcoxon *p* < 10⁻¹³⁰, median +0.068). The
idealization is not merely imperfect, it is wrong in a *consistent
direction* — units sit further apart, relative to the cell, than in the real
material — and it predicts a built cell about 22% too large by volume. A
single cell scale cannot repair a fractional coordinate.

**What relaxation buys is less well established.** On the 272 corpus
structures that round-trip through both the net and composition gates, the
paired improvement is confined to nets with two or more free displacements
and amounts to 15 structures at *p* = 0.064 (median density error
0.103 → 0.055, rank-biserial +0.55, 12 of 15 improved). That is suggestive,
not conclusive, and the honest summary is: the problem is demonstrated at
scale, the cure is not.

An earlier version of this document quoted a 3.3× improvement from a
35-structure subset. The full corpus does not support a factor that large;
treat the subset figure as superseded.

**What it does not buy.** Fully pinned blueprints — every slot on a special
position, nothing symmetry-allowed to move — build bit-for-bit identically
with the flag on or off. That is by construction, and it is worth knowing that
such nets are the *exception*: over a 185-net sample of the shipped library
only three are fully pinned. Conversely, a low-symmetry net can carry tens of
free parameters (the sample's largest is 52), and the optimizer is Nelder-Mead,
so relaxation on such a net is slower and its result less reliable than on a
net with two or three.

**Nets with a single free displacement also fall back**
(`alignment.MIN_FREE_DISPLACEMENTS = 2`). Over the *full* 4764-structure CoRE
MOF corpus, on the 272 rebuilds passing both the net and the composition
gate, paired fixed-vs-relaxed on the density error:

| free displacements | structures | fixed | relaxed | *p* | *r*<sub>rb</sub> | improved |
|---|---|---|---|---|---|---|
| 0 (pinned) | 202 | 0.255 | 0.255 | — | — | exact |
| 1 | 55 | 0.234 | 0.306 | 0.70 | −0.06 | 30/55 |
| 2–5 | 12 | 0.095 | **0.051** | 0.043 | +0.67 | 10/12 |
| >5 | 3 | 0.154 | 0.106 | 0.75 | +0.33 | 2/3 |
| ≥2 pooled | 15 | 0.103 | **0.055** | 0.064 | +0.55 | 12/15 |

(Wilcoxon signed-rank, rank-biserial effect size.)

Read the test, not the median. At one free parameter the median moves the
wrong way, but the paired distribution is symmetric — *p* = 0.70, median
paired change −0.001, 30 of 55 improved. That shift comes from a few large
worsenings in the tail, not a systematic regression. The case for the
threshold is therefore negative rather than positive: one free scalar buys
nothing measurable, and falling back makes those builds bit-identical to the
default path at no cost.

Be aware of the corresponding limit on the positive side: the evidence that
relaxation *helps* rests on 15 structures at *p* = 0.064 — suggestive, not
established. What is firmly established is that the defect is real (the
signed-bias result above, *p* < 10⁻¹⁸⁰). If your nets matter to you, measure
on your own set.

The threshold is a population default with a known counterexample — a net
whose one free parameter is exactly the proportion needing repair does
benefit, and nothing at build time distinguishes that case. Set
`MIN_FREE_DISPLACEMENTS = 1` to restore the previous behaviour.

**Closure is protected by a guard, not by the objective.** Freeing the slots
lets the optimizer trade bond closure against the anchor-direction terms, and
on a net whose SBU-versus-slot shape mismatch is large that trade can go badly.
Every relaxed build is therefore scored against two references — closure alone
over the same free parameters (started from the fixed-slot solution, which its
feasible set contains, so it can only refine that solution), and the fixed-slot
solution the flag-off build would give — and the relaxed result is kept only if
its worst bond stays within 0.2 Å of the best of them. The budget is
deliberately not zero: a modest closure cost bought with a large packing gain
is exactly what the feature is for. If you need a hard closure guarantee, set
`bond_tolerance` as well.

To check that the closure-only reference wins because of the freed
displacements rather than because it gets a second, larger optimization, pass
`equal_budget_control=True` (it requires `relax_embedding=True`): the
fixed-slot solve is restarted from its own endpoint with the same re-seeded
simplex and iteration budget but no displacements, and its worst bond is
recorded as `closure_scores["equal-budget-control"]` in the `relaxation`
marker. The build itself is unchanged; `equal_budget_control="keep"` returns
the control solution instead. On a blueprint with no effective freedom nothing
is computed.

Two interactions worth knowing. **Empty slots pin their displacements**: an
orbit whose every slot is empty has no placement to move, so an edge-decorated
net built with its 2-connected slots empty usually falls below
`MIN_FREE_DISPLACEMENTS` and relaxation silently does not run — check the
`relaxation` graph marker (`framework.graph.graph["relaxation"]`), which
records the effective free-displacement count, which candidate the guard kept,
and the per-candidate worst-bond scores. And the guard's decision is made at
the pre-`finalize` arm assignment; the `verbose` bond report re-solves the
assignment at the final cell, so the two can differ on hard structures.

## Batch enumeration

`build_all` attempts every compatible SBU combination on every (or a subset
of) topology:

```python
frameworks = mofgen.build_all(
    topology_subset=["pcu", "dia", "srs"],
    sbu_subset=None,          # default: whole SBU library
    max_rmsd=0.3,
    min_distance=1.0,
    max_per_topology=50,      # cap the combinatorial explosion...
    seed=42,                  # ...with a reproducible random sample
    n_jobs=4,                 # parallel builds (near-linear speedup)
)
```

Failed builds are counted and skipped, not raised. Multinodal nets have
combinatorially many SBU choices; when the full product exceeds
`max_per_topology`, a seeded sample of distinct combinations is built instead.
Passing `max_per_topology=-1` (or `None`, the default) disables the cap and
enumerates exhaustively. Either way the total combination count over all
buildable topologies is logged before the first build starts, so an
exhaustive run can be cost-estimated — and aborted — while still cheap.

Long runs can checkpoint: with `checkpoint_dir="ckpt/"` every finished
combination is recorded on disk atomically (built frameworks as `.json.gz`,
gate rejections as `.failed` markers), and rerunning with the same arguments
and the same directory skips them, reloading their outcomes instead of
rebuilding — an interrupted enumeration resumes where it stopped. The ledger
records outcomes, not settings, so rerun with the same gates and seed.

`build_all` also forwards `build()`'s other options to every build, serial or
in worker processes, with the same meaning and defaults: `strict`, `relieve`,
`bond_tolerance`, `relax_embedding`, `bond_target_scale` and `verify_net`.
Rejections by the `strict` and `verify_net` gates count as failures like the
others. Any of these set to a non-default value becomes part of each
checkpoint entry's key, so a `strict=True` rerun never restores a non-strict
outcome; a run with every option at its default keeps the keys it always had.

To spend an enumeration on the best-proportioned combinations first, pass
`rank_by_spread=True`: each topology's combinations are ordered by their
predicted edge-scale spread (`validation.scale_spread`, the steric-balance
measure `suggest_mappings` optimizes; 1.0 means one cell scale suits every
edge). `keep_best=k` (which implies ranking) builds only the `k` lowest-spread
combinations per topology:

```python
frameworks = mofgen.build_all(
    topology_subset=["pcu", "dia"],
    keep_best=5,      # per topology, the 5 most evenly proportioned
    strict=True,      # and refuse what does not close or overlaps
)
```

Both act on the combinations that would be enumerated anyway, i.e. after
`max_per_topology` sampling, which consumes the seeded generator exactly as
an unranked run does; to prune the full product, leave the cap off. The
spread is computed from the blueprint and units alone (no build), with the
per-(slot, SBU) part cached across combinations. It is a packing *proxy*, not
a measured quality order: the lowest-spread combination is not guaranteed to
be the best structure, and pruning by it has not been validated against
realized outcomes on a corpus — treat `keep_best` as a cost control and
confirm with `strict=True` or `Framework.validate()`. Both are off by default.

## Working with the result

`build` returns a `Framework`:

```python
mof.structure          # pymatgen Structure (wrapped; site props: tags, ufftype)
mof.graph              # networkx bond graph: symbols, coords, UFF4MOF
                       # atom types, bond orders, tags (source of truth)
mof.formula            # 'Zn4 H12 C24 O13'
mof.lattice            # pymatgen Lattice
mof.bonds              # [(i, j, bond_order), ...]
mof.mmtypes            # UFF4MOF atom types, node order
mof.min_contact()      # closest non-bonded contact (all images)
mof.slots              # {slot index: SBU name} for every placed unit

mof.density                     # g/cm3 (MOF-5: ~0.6)
mof.void_fraction()             # geometric; probe_radius=1.2 for a He probe
mof.largest_cavity_diameter()   # LCD, Angstrom (MOF-5: ~15)
mof.pore_limiting_diameter()    # PLD, Angstrom (MOF-5: ~8) - the channel bottleneck

mof.write_cif("out.cif", symprec=None)   # symprec symmetrizes if set
atoms = mof.to_ase()                     # periodic ase.Atoms
mof.view()                               # ASE viewer
gulp_input = mof.to_gulp()               # UFF4MOF optimization input for GULP
```

CIF export is for downstream tools; it loses the bond graph and the
per-atom provenance that post-build editing needs. To keep a framework
editable across sessions, save it to the versioned JSON format instead:

```python
mof.save("mof5.json.gz")                 # bond graph, tags, provenance, energy
mof = Framework.load("mof5.json.gz")     # editable exactly like the original
defective = mof.supercell(2).defects(fraction=0.1, seed=42)
```

See [Editing](editing.md) for supercells, defects, and functionalization.

### Surface area, pocket volume and pore sizes

Three opt-in descriptors extend the void fraction / LCD / PLD trio
(none of them changes those three):

```python
asa = mof.accessible_surface_area()                 # N2 probe, 1.82 A
asa.area, asa.m2_per_g, asa.m2_per_cm3              # A^2/cell, m^2/g, m^2/cm^3
mof.accessible_surface_area(accessible_only=True)   # channel-facing part only

vol = mof.accessible_volume()                       # probe-centre volume, split
vol.accessible_fraction, vol.pocket_fraction        # channels vs closed pockets
vol.accessible_cm3_per_g, vol.pocket_cm3_per_g

psd = mof.pore_size_distribution(bin_width=0.25)    # geometric PSD
psd.bin_edges, psd.volume_fraction, psd.cumulative, psd.dominant_diameter

report = mof.porosity_report(extended=True)         # everything, one grid
```

- **Surface area** is the probe-centre surface (the boundary of the
  union of vdW + probe spheres), sampled with `samples_per_atom`
  golden-spiral points per atom (default 1000, fixed-seed orientation per
  atom, so results are reproducible). With `accessible_only=True` each
  surface point is classified on the distance grid as facing a
  percolating channel or a closed pocket; points the grid cannot resolve
  (no probe-open grid point next to them) are reported as
  `unresolved_area`, not silently assigned.
- **Accessible vs pocket volume**: the probe-centre region
  (`void_fraction(probe_radius)`) partitioned by whether its open grid
  component wraps onto its own periodic image. The two fractions sum to
  that void fraction exactly.
- **Pore size distribution** (Gelb-Gubbins convention): each void point
  gets the diameter of the largest void sphere containing it, computed as
  a granulometry (morphological opening) on the same grid. `cumulative`
  is the fraction of the void in pores at least as wide as each lower
  bin edge; the top populated bin holds the LCD.

Measured accuracy on analytic cases (`tests/test_porosity_extras.py`):
an isolated atom's area is exact (sphere, rel. 1e-9); two overlapping
atoms match the two-cap union to 0.14% at 1000 samples; a slit made of a
dense atom sheet, where each atom exposes only a ~0.5 A^2 cap, comes out
3.3% low at 1000 samples and within 0.4% at 16000 - the sampling error
grows as the exposed fraction per atom shrinks, so raise
`samples_per_atom` for buried surfaces. Grid quantities (LCD, PSD
diameters, volume fractions) are within about one `spacing` of the
analytic value (slit width 11.8 A: LCD 11.55, PSD bin [11.5, 11.75) at
`spacing=0.25`). A spherical pocket reports zero accessible area and
volume and all of its volume as pocket; a cylindrical channel the
reverse. On the MOF-5 fixture build (53 atoms) the extended report takes
about 0.6 s and gives 3550 m^2/g, the order of published geometric
values. These are geometric descriptors for ranking, not a replacement
for Zeo++-grade analysis.

### More export formats

`autografs.exports` adds formats for other codes; each is a thin
`Framework` method and none changes the existing CIF/ASE/GULP/JSON output:

```python
data = mof.write_lammps("mof5.data")         # LAMMPS data file, atom_style full,
data.styles                                   # bond/angle/... styles to declare; UFF4MOF (or force_field="UFF") coefficients
                                              # from our own bond graph; needs [relax]
mof.write_extxyz("mof5.extxyz")              # lattice + per-atom mmtype (+ charges as
                                              # ASE initial_charges); ase.io.read reads it back
mof.write_mol2("mof5.mol2")                  # Tripos mol2: bond graph, CRYSIN cell, charges
mof.write_mol2("mof5.mol2", periodic_bonds="omit")   # for molecular viewers
pattern = mof.xrd(wavelength="CuKa", two_theta_range=(2, 40))
pattern.x, pattern.y, pattern.hkls           # pymatgen XRDCalculator, unchanged
charged.write_cif("sym.cif", symprec=0.1, symmetrized_charges=True)
```

mol2 bonds carry no periodic image, so boundary-crossing bonds are made
explicit: each is listed in the `COMMENT` record as
`periodic_bond <bond id> <atom 1> <atom 2> <na> <nb> <nc>` (atom 2 shifted by
that lattice translation is the partner of atom 1), and
`periodic_bonds="omit"` drops them from the `BOND` record (bond id 0 in the
comment) so viewers do not draw them across the cell. Coordinates are written
in the standard orientation the six `CRYSIN` parameters imply. SYBYL atom
types are derived from the UFF4MOF types (metals keep their element symbol).

A symmetrized CIF (`symprec` set) drops charges by default, as before. With
`symmetrized_charges=True` each asymmetric-unit row gets the mean charge of
its crystallographic orbit (spglib `equivalent_atoms` at the same `symprec`),
which conserves the total charge exactly; a warning is logged when the charges
inside one orbit differ by more than `charge_tolerance` (0.01 e by default),
because the CIF then claims a symmetry the charge distribution does not have.

## UFF4MOF relaxation

`relax` optimizes the geometry and cell with the UFF4MOF force field through
LAMMPS, in-process, and returns a new `Framework` with the same bond graph:

```bash
pip install "autografs[relax]"
```

```python
relaxed = mof.relax()          # UFF4MOF, alternating cell + FIRE
relaxed.energy                 # kcal/mol per unit cell
relaxed.write_cif("relaxed.cif")
```

Cells smaller than the non-bonded cutoff (12.5 Å by default) are relaxed as an
internal supercell and folded back transparently. `"UFF"` and `"Dreiding"` are
also accepted as `force_field`.

Treat the result as a **clash fixer, not a refinement**. UFF's own equilibrium
bond lengths are shorter than experiment for metal–ligand pairs, so a relaxation
contracts the cell by a few percent even on a structure the builder already
placed at experimental geometry (MOF-5 relaxes from a = 12.90 Å to 12.63 Å).
Always compare the relaxed cell against the as-built one before reporting it as
an improvement.

### When the relaxation cannot start: `bond_target_scale`

A strained build can place two atoms close enough that the Lennard-Jones term
overflows, and the minimizer fails immediately rather than pulling them apart.
Building the same combination with deliberately over-long bonds gives it a start
it can descend from:

```python
relaxed = mofgen.build_relaxed(topology, mappings, retry_scales=(2.0,))
relaxed.graph.graph.get("relax_retry_scale")   # set only if a retry produced it
```

The retry lives on `Autografs` rather than on `Framework.relax` because a built
framework keeps no record of the blueprint and units it came from, so it cannot
rebuild itself.

Two limits worth knowing. Where the relaxation already converges this changes
nothing — MOF-5 relaxes to the same a = 12.63 Å at every scale from 1.0 to 2.0 —
but on a strained build it reaches a **different and systematically larger**
minimum, so report only the re-relaxed structure, never the inflated build
itself. And it is not a general cure for clashes: when the overlap comes from
units whose arm lengths disagree with each other rather than from the cell being
too small, no single scale helps. `assess` reports that case as a large
`scale_spread`, and `suggest_mappings` avoids it at selection time.

### Higher levels: any ASE calculator

Passing `calculator` switches `relax` to a thin ASE bridge — the higher rungs
of a multi-fidelity funnel. Use a name or any ASE calculator instance:

```python
relaxed = mof.relax(calculator="gfn-ff")   # periodic GFN-FF (xtb-python)
relaxed = mof.relax(calculator="gfn1")     # GFN1-xTB (pip install tblite)
relaxed = mof.relax(calculator="dftb")     # DFTB+ (binary + SK files)
relaxed = mof.relax(calculator=my_ase_calculator, fmax=0.01, steps=1000)
```

The bond graph is preserved exactly as on the LAMMPS path, energies land in
`Framework.energy` in the same kcal/mol-per-cell convention, and
`relax_cell=False` keeps the cell fixed (cell relaxation needs a calculator
that provides stress). `"gfn2"` is rejected up front: GFN2-xTB has no
periodic implementation.

## Partial charges

`assign_charges` puts per-atom point charges on the bond graph — the input
GCMC adsorption codes need. The built-in scheme is EQeq (extended charge
equilibration, Wilmer et al. 2012): periodic, parameter-free beyond two
published dials, no DFT required, one linear solve. The implementation is a
numpy port validated against the reference C++ code:

```python
charged = mof.assign_charges("eqeq")   # returns a new Framework
charged.charges                        # per-atom array, sums to 0
charged.write_cif("charged.cif")       # gains _atom_site_charge (RASPA-style)
charged.to_ase()                       # charges become ASE initial charges
charged.save("charged.json.gz")        # charges survive save/load and editing
```

Other schemes (DDEC from DFT output, ML charge models) plug in through a
registry:

```python
from autografs.charges import register_charge_method

@register_charge_method("mymodel")
def my_charges(framework, **options):
    return model.predict(framework)    # one charge per atom, node order

charged = mof.assign_charges("mymodel")
```

Treat the scheme as a controlled variable in any adsorption study — EQeq and
DDEC charges differ systematically, and uptake predictions inherit that
difference.

## Elastic constants

`elastic_properties` computes the 6×6 stiffness tensor at the same force-field
level (same optional install), by central finite differences of the LAMMPS
stress under the six Voigt strains after a full relaxation — the protocol of
the LAMMPS `ELASTIC` example, run in-process:

```python
props = mof.elastic_properties()   # relaxes first; UFF4MOF by default
props.stiffness                    # 6x6 Voigt matrix, GPa, symmetrized
props.bulk_hill, props.shear_hill  # Voigt/Reuss/Hill averages
props.young_hill, props.poisson_hill
props.young_min, props.young_max   # directional extrema (anisotropy)
props.young_modulus([1, 1, 0])     # along a specific direction
props.is_stable                    # Born stability (positive definite)
```

The tensor is projected onto the framework's crystal system (averaged over its
point-group rotations), so a cubic framework reports the exact 3-constant
cubic pattern. Note that the detected symmetry is that of the *built model*,
which can be lower than the net's: MOF-5 built on **pcu** keeps each benzene
ring in a fixed plane and comes out orthorhombic (real MOF-5 is cubic only
through ring disorder). Treat the numbers as screening-level: UFF4MOF
stiffnesses carry force-field error; rankings across candidates are the
reliable output. For 2D layer frameworks only the in-plane components are
physical — the padded c axis is not.

## Error handling

All library exceptions derive from `autografs.AutografsError`:

```python
from autografs import AlignmentError, OverlapError
from autografs.exceptions import StackingError, RelaxationError, ValidationError

try:
    mof = mofgen.build(topology, mappings, strict=True)
except AlignmentError:   # shape mismatch, or bonds that do not close
    ...
except OverlapError:     # non-bonded contact below the gate
    ...
except ValidationError:  # free molecules, or coincident atoms
    ...
```
