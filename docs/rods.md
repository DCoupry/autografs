# Rod MOFs: 1-periodic building units (MOF-74 & friends)

Most framework generators — AuToGraFS 2.x included — assume every
building block is a *finite* molecule: a node or a linker with a handful
of connection points. A large and important class of materials breaks
that assumption. In **rod MOFs** the inorganic building unit is an
*infinite chain* — a metal-oxide rod running through the crystal, with
organic linkers hung off it. The MOF-74 / CPO-27 family (M₂(dobdc)), many
metal carboxylates, and metal formates are all rod MOFs. Their rods are
often **helical**: the metal-oxo chain spirals with a screw symmetry
(MOF-74 is a 3₁ screw), and helicity is chiral.

A rod has no finite fragment, so it cannot be a `Fragment` and cannot
round-trip through the finite builder. AuToGraFS 3.x handles rods as a
first-class case, both directions:

- **deconstruct** a rod MOF into its rod(s) + linkers and identify the net;
- **harvest** rod families across many structures with a canonical,
  screw-aware identity;
- **build** a rod framework forward from a harvested rod + a linker — for
  **straight and helical rods alike**, including general (non-180°)
  screws;
- **verify** that a built rod framework realizes its blueprint net.

Forward building of helical rods is, to our knowledge, not available in
other open framework assemblers.

---

## Deconstructing a rod MOF

`deconstruct` detects a 1-periodic building unit automatically and
reports it in `rod_units` instead of `fragments`:

```python
from autografs import Autografs

mofgen = Autografs()
result = mofgen.deconstruct("MOF-74-Zn.cif")

result.net_candidates      # ['etb']   (MOF-74's net)
result.rod_units           # [RodUnit(axis=..., repeat_length=..., ...)]
result.fragments           # the organic linker(s) only
rod = result.rod_units[0]
rod.axis, rod.repeat_length, rod.generator     # the chain's direction + period
rod.n_connections                              # cut bonds per crystallographic repeat
```

In the quotient graph the rod is replaced by its **points of extension**
(the atoms that bond out to the rest of the framework), joined along the
axis — the O'Keeffe PoE convention, under which MOF-74 identifies as
`etb`. Because that expansion carries no blueprint edge centers, rod nets
usually match on the *contracted* tier — check
`result.subframework_nets[i].tier`. A bare 1-periodic polymer with no
framework connections still raises `DeconstructionError` (it is not a
framework), as do 2-periodic (layer) building units.

### Candidates are filtered on screw compatibility

The contracted tier compares **connectivity alone**. The rod's screw —
the property deciding whether it can occupy a given channel — is
discarded before the comparison, so on its own that match will propose
blueprints the structure cannot realise. Measured over CoRE MOF 2014
before this was fixed: of 21 structures assigned `etb`, whose channels
are 3₁ helices, **17 had no three-fold axis in their space group at
all**, one of them P1.

`deconstruct` therefore drops candidates no harvested rod can occupy,
using the same run-matching `build_rod` applies:

```python
from autografs.rod_build import rod_fits_topology

rod_fits_topology(mofgen.topologies["etb"], screw_order=1, screw_angle=0.0)
# False - etb's channels are helical; a screwless rod cannot fill one
rod_fits_topology(mofgen.topologies["etb"], screw_order=3, screw_angle=120.0)
# True
```

The filter is conservative: a rod whose canonical form cannot be derived
vetoes nothing, and a candidate survives if *any* of the structure's rods
fits it. If every candidate is incompatible, the structure is reported
unidentified rather than assigned an impossible net — so a rod MOF that
used to come back with a confident wrong answer may now come back with
none. That is the intended change.

## Canonical rod identity (screw-aware)

A rod's identity is its *chemical* repeat, modulo everything the crystal
embedding chooses freely — rotation about the axis, axial phase,
translation, and the proper flip. `autografs.rods.canonical_rod` reduces
a detected rod to one chemical repeat in a cylindrical frame about its
axis:

```python
from autografs.rods import canonical_rod

repeat = canonical_rod(result.structure, rod)
repeat.formula          # 'O2Zn2'  (one chemical repeat)
repeat.repeat_length    # the chemical repeat along the axis (Å)
repeat.screw_order      # chemical repeats per crystallographic repeat (1 = straight)
repeat.screw_angle      # signed rotation per chemical repeat, degrees (0 = straight)
```

The screw is detected by self-matching the atoms under an (axial shift,
rotation): a MOF-74-style rod whose crystallographic repeat is three
chemical repeats around a 120° screw reduces to `screw_order = 3`,
`screw_angle = ±120`. The **sign** matters — it is the handedness, and it
is frame-invariant once the axial step is normalized positive, so
`RodRepeat.matches` treats enantiomeric screws (+120° vs −120°) as
**different** building units. No proper isometry relates them; merging
them would be a chemistry error. A 2× supercell of the same rod, by
contrast, dedupes back to the 1× chemical repeat.

## Harvesting rod families

`harvest` collects rods across a batch just like it collects finite SBUs,
deduplicating them by canonical identity with per-source provenance:

```python
result = mofgen.harvest("mof74_family/")

result.rods                 # {'rod_O2Zn2': RodFragment(...), ...}
result.rod_provenance       # {'rod_O2Zn2': ['MOF-74-Zn', 'CPO-27-Zn', ...]}
result.write_rods("rods.json")     # a buildable rod library (JSON sidecar)
```

Rods can't join the XYZ SBU format (no finite molecule), so they get
their own versioned JSON sidecar — `save_rods` / `load_rods`, or
`HarvestResult.write_rods`. A `RodFragment` carries the identity
(`repeat`), the local-frame atom template (`positions`), the connection
arms (`arms`, from the cut-bond midpoints), and the internal bond graph
(`bonds`, including the screw-image continuation) — everything the
forward builder needs.

## Building a rod framework forward

A harvested rod goes back through the builder with `build_rod`:

```python
harvest = mofgen.harvest("mof74_family/")
rod = harvest.rods["rod_O2Zn2"]

mof = mofgen.build_rod(mofgen.topologies["pcu"], rod, "Benzene_linear")
mof.write_cif("built.cif")
```

The rod is placed on one of the blueprint's **slot runs** and finite SBUs
fill every other slot. Two structural facts fall out of a rod being
one-periodic, and both differ from the finite pipeline:

- **The rod pins a cell parameter.** The run-axis length is fixed to
  `n_repeats × chemical repeat`, never a free parameter. The remaining
  freedom is one in-plane scale, optimized together with the rod's own
  axis rotation and axial phase against covalent bond-length targets.
- **Inter-unit bonds are explicit graph edges,** not the tag pairs finite
  SBUs use — a rod anchor (the metal) carries several connections on one
  atom. Every connection point in the build, rod arm tip and SBU dummy
  alike, is paired against every other by shortest periodic separation. A
  relief pass then rotates each straight ditopic linker about its own arm
  axis (which leaves the anchors, hence the bonds, fixed) to clear steric
  clashes.

Closure, alignment RMSD, and `min_distance` are hard gates;
out-of-scope inputs raise `AlignmentError` with the reason.

### Mixed rod / finite mappings

The third argument takes a **mapping**, exactly like `build`: one
Fragment (or SBU name) for every lateral slot, or a `{slot type: SBU}` /
`{slot index: SBU}` dict when the blueprint's non-run slots are not all
alike. Lateral SBUs may be of any connectivity — and a polytopic one
bonds to its lateral *neighbours* as well as to the rod, which is what
real rod MOFs need: MOF-74's DOBDC is a 4-connected bridge, not a ditopic
linker, and no library net with a rod run has polytopic laterals that
touch only run nodes.

```python
etbe = mofgen.topologies["etb-e"]        # etb's edge net: 2-c and 4-c laterals
mof = mofgen.build_rod(etbe, rod, {ditopic_slot_type: "Benzene_linear",
                                   tetratopic_slot_type: dobdc})
```

How many lateral arms a rod needs is read off the run itself — a node
slot's degree minus the connections the run's own continuation consumes —
so a blueprint node of any local geometry is handled.

Which slots may bond is the blueprint's business, not geometry's: the
optimizer spends one bond budget per bonded slot pair of the blueprint,
and geometry only picks which individual ports (and periodic images)
realize them. Pairing purely by proximity looked simpler but made the
objective multi-modal — its *global* minimum could be a spurious pairing
at a badly inflated cell, where unrelated connection points happen to
meet.

### Leaving a slot empty

A 2-connected slot mapped to `None` is left **empty**: nothing is placed
and its two neighbours bond to each other directly.

```python
mof = mofgen.build_rod(etbe, rod, {decoration_slot_type: None,
                                   tetratopic_slot_type: dobdc})
```

Real rod MOFs need this. A MOF-74 metal-oxo rod binds *straight* onto its
4-connected DOBDC, but the blueprint decorates every edge with a
2-connected slot the structure has no unit for — which is also why such
structures identify on the contracted tier when deconstructed. Net
verification knows about it: the emptied slots are contracted out of the
blueprint before the comparison, exactly as a run's own axial edge
centers are.

### Straight vs helical runs

Which run a rod occupies is chosen automatically from its screw:

- A **straight** rod builds on a straight axial run
  (`autografs.net.axial_runs`) — a `pcu`-family chain with one
  point-of-extension slot per period, supercelled along the axis.
- A **helical** rod builds on a helical run
  (`autografs.net.helical_runs`) — a spiralling channel whose
  `screw_order` node slots are filled 1:1 by the rod's chemical repeats,
  laid down by the screw operation about the run's axis line. The run
  must agree with the rod on node count *and signed angle*, so a
  left-handed net never hosts a right-handed rod.

```python
from autografs.net import axial_runs, helical_runs

axial_runs(mofgen.topologies["pcu"])     # three straight runs (a, b, c)
helical_runs(mofgen.topologies["etb"])   # MOF-74's 3₁ screw (order 3, ±120°)
helical_runs(mofgen.topologies["srs"])   # the 4₁ chiral net (order 4, +90°)
```

A 2₁ (180°) screw is a special case: a ditopic linker's arm sign-flip is
a no-op, so it still builds on a straight `pcu` run. A general screw
(3₁, 4₁, …) rotates the linkers to genuinely new directions and needs a
spiralling blueprint. For example, `unc` is a 4₁ single-helix net; a
four-repeat −Zn–O– helix builds on it, and a round-trip recovers it:

```python
mof = mofgen.build_rod(unc_topology, rod_4_1, linker, verify_net=True)
mof.min_contact()                        # a clean, un-clashed structure
mofgen.deconstruct(mof.structure).net_candidates   # ['unc'] — the same net
```

### Cross-linked multi-rod nets (etb / MOF-74 proper)

MOF-74's own net, `etb`, is not a single helix but **six interleaved 3₁
helices** per cell, joined by ditopic linkers that bridge one helix to
another. `build_rod` handles this directly: it finds every helical run,
places one rod on each helix, and lets the linkers cross-link them. Two
things make it work from a *single* harvested rod:

- **Both handednesses.** `etb` is centrosymmetric — three helices spiral
  each way. The opposite-hand helices are filled with the rod's
  **enantiomer** (a reflection of the template), which is a proper copy
  for an achiral metal-oxo rod, so one harvested rod fills all six.
- **The linkers bridge rods, not repeats.** Every non-run slot connects a
  node on one helix to a node on another; the optimizer's global port
  pairing wires them across rods.

A −Zn–O− rod built on `etb` gives six cross-linked helices that
`verify_net(etb)` accepts and that identify as `etb`. (The idealized net
is small, so a synthetic rod crowds it — `relax()` cleans the packing;
the topology is exact.)

`etb-e`, the same six helices with 4-connected nodes and a tetratopic
lateral linker, is the mixed-mapping version of the same structure — the
MOF-74 arrangement as it actually bonds, rod → ditopic → tetratopic
bridge → ditopic → rod. It builds with two lateral species, clears the
default contact gate unrelaxed, and identifies as `etb-e`.

### Several nodes per period

A straight run usually carries one point-of-extension node per period,
and the rod is supercelled along it. 66 library nets instead **chain
several** — `cds` alternates two 4-connected nodes per period — and each
of those nodes holds one of the rod's chemical repeats, so the blueprint
period already contains *k* of them and no supercell may be needed at
all.

Two things have to line up, and both are checked:

- the nodes must be **evenly spaced** along the axis, because a rod's
  chemical repeats are;
- consecutive nodes must be related by a **constant rotation** about the
  axis, and the rod's own screw must match it. This is subtler than it
  looks: a run can be perfectly straight — its slot *centres* collinear —
  while the slots' *orientations* turn. `cds` turns 90° per node, so it
  wants a 4₁ rod even though nothing about the run's geometry is helical.

```python
mof = mofgen.build_rod(mofgen.topologies["cds"], rod_4_1, linker)
mof.verify_net(mofgen.topologies["cds"])
```

Where a rod does not fit a multi-node run, `build_rod` offers it the
blueprint's other runs rather than refusing outright — `cds` also carries
two one-node runs, which a screwless rod fills happily.

### Woven (multi-axis) packings

Some nets spiral along several cell axes at once. `bmn` is the clean
case: six 4₁ helices per cubic cell, **two along each axis**, together
covering every one of its 24 node slots without sharing one. `build_rod`
places a rod on all six.

```python
mof = mofgen.build_rod(mofgen.topologies["bmn"], rod_4_1, linker)
mof.structure.lattice.abc     # cubic — all three axes pinned by the rod
```

Each axis carries its own placement freedoms (a rotation about it and an
axial phase), and each is **pinned** to `n_repeats × chemical repeat`.
A fully woven packing therefore determines the whole cell: there is
nothing left for the in-plane scale of a single-axis build to vary. That
also sets the limit — one rod pins every axis it runs along to the *same*
length, so runs of different periods cannot be woven together. Where a
net offers several (`bbe` spirals 2₁ along `a` and `b` with different
periods), the busiest period is built and the other runs' slots stay
lateral, needing linkers like any other slot.

### Channels that close on several cells

A helix need not come back onto itself after one cell. `twt`'s channel
advances `c`/3 and turns 60° per node, so translating it by `c` lands on
a *half-turn-rotated* copy of itself; it only closes after **two** cells,
and its run direction is ⟨002⟩ rather than ⟨001⟩. `fnt`, `uom`, `uoo`,
`fne`, `src` and `twt-e` do the same; `mdf`-family nets close on three.

Nothing about the cell parametrization changes — the channel still runs
along a single cell axis — but the pinned parameter is the run period
**divided by** that multiple:

```python
mof = mofgen.build_rod(mofgen.topologies["twt"], rod_6_1, linker)
mof.structure.lattice.abc[2]   # 6 × chemical repeat ÷ 2, not × 6
```

The picture behind the division: one cell holds *all six* of the run's
node slots, filled by **two interleaved passes** of the same rod half a
turn apart, rather than one pass of a rod six repeats long. Because the
two passes are a lattice translation apart in height but not in azimuth,
neither is the other's periodic image, and the six repeats stay distinct.

Some nets describe one channel *both* ways — `nlr` reports a ⟨001⟩ and a
⟨002⟩ walk over the same node slots — and run selection deduplicates by
node set, keeping the shorter description, so those build exactly as
before. Where the two are genuinely different channels (`mdf`'s ⟨003⟩
helices do not share nodes with its ⟨001⟩ ones), the usual policy
applies: the busiest set of runs is built, ties going to the shorter
period, and `run=` forces the other.

### Runs along a lattice diagonal

Some nets run their rod channels down a lattice diagonal rather than a
cell axis — ⟨011⟩ mostly, then ⟨111⟩ and a scattering of ⟨112⟩ and
⟨012⟩; 112 library nets in all. `bcu`'s eight-connected nodes chain
along all four body diagonals of its cubic cell.

Here the pinned quantity `|direction @ cell|` is a **combination** of
cell parameters, not one of them, so it cannot be substituted into a
cell row. Instead the whole cell is stretched along the run's own
direction to the rod's length, leaving one free scale perpendicular to
it:

```python
mof = mofgen.build_rod(mofgen.topologies["bcu"], rod, linker)
mof.structure.lattice.angles   # rhombohedral — the cubic blueprint distorted
```

That distortion is the honest answer, not a defect: a rod running down
one body diagonal genuinely singles that diagonal out, and the cell
should stop being cubic. The map keeps two properties the rest of the
pipeline relies on — the run's period is exactly the rod's length at
*every* scale, and the run *direction* never moves, so the transverse
frame, the screw axis and the arm embedding stay scale-invariant.

The diagonal runs `build_rod` places are always straight, and 91% of
them chain enough points-of-extension per period that no supercell is
needed. The rest are refused: stacking periods along a diagonal is a
supercell **transformation** — a sublattice basis — rather than the axis
path's row scale.

#### Helical runs along a diagonal (detection only)

By default `helical_runs` walks one cell axis at a time, which misses
screw channels that run down a diagonal. `helical_runs(topology,
diagonals=True)` also follows every lattice diagonal with entries in
{−1, 0, 1} (`autografs.net.DIAGONAL_DIRECTIONS`): constant advance along
the diagonal, closure on a positive multiple of it, node slots fitting a
constant screw about a fixed axis line. Axis-direction runs are
identical with the flag on or off.

The motivating case is `dia`. Its chains along ⟨110⟩ are **planar
zig-zags** — a 180° screw, i.e. 2₁ — that the axis walk cannot see
(along a cell axis every dia node has two equal-advance bonds, so the
walk is ambiguous). In dia's F-centred conventional cell a [110] period
holds four nodes, so the run reports `screw_order` 4 at 180°, two turns;
`HelicalRun.primitive_screw_order` (the node steps for one whole turn) is
2, and that is what a rod's own screw order is compared with:

```python
from autografs.net import helical_runs
from autografs.rod_build import rod_fits_topology

helical_runs(mofgen.topologies["dia"])                   # []
runs = helical_runs(mofgen.topologies["dia"], diagonals=True)
{(r.screw_order, r.primitive_screw_order) for r in runs}  # {(4, 2)}
rod_fits_topology(mofgen.topologies["dia"], 2, 180.0)                         # False
rod_fits_topology(mofgen.topologies["dia"], 2, 180.0, diagonal_helices=True)  # True
```

The flag also finds `srs`'s 3₁ screws down ⟨111⟩ (six nodes over two
turns), so a 3₁ rod becomes compatible with `srs` when it is on. Over the
30 largest library nets the extra directions cost about 2× the axis-only
walk (8.9 s → 18.3 s in total).

This is **compatibility only**. `rod_fits_topology(...,
diagonal_helices=True)` accepts such runs, so the identifier's rod filter
can stop vetoing nets whose only channel is a diagonal helix (its default,
`rod_build.DIAGONAL_HELICAL_COMPATIBILITY`, is False). `build_rod` never
selects a diagonal helical run itself, but it builds one passed explicitly
as `run=`: the rod self-template injects exactly such runs when a rod's
axis is a lattice diagonal of its P1 cell, and net verification checks
those builds.

An axis-parallel and a diagonal family cannot be mixed in one build: a
diagonal pin stretches the whole cell along its own direction, which
cannot also leave a cell row free for the other to pin.

### Several rod species

A net with several rod channels can hold a different rod in each. Pass the
species instead of a single rod, either as a list (each species takes every
helical run its screw fits) or as an explicit mapping from a run, or a tuple
of runs, to the rod that fills it:

```python
from autografs.net import helical_runs

runs = [r for r in helical_runs(srs) if r.direction == (0, 0, 1)]
mof = mofgen.build_rod(srs, {runs[0]: zn_rod, runs[1]: cu_rod}, linker,
                       verify_net=True)
# or by screw: each species takes the runs its screw order/angle fits
mof = mofgen.build_rod(noj, [rod_2_1, rod_4_1], linker)
```

Each species gets its own rotation and axial phase (two different rods share
no frame convention), and a species spanning both hands of a centrosymmetric
net (`etb`) is reflected on the opposite-hand runs with its rotation mirrored
too, so its local frame does not matter. Species are told apart by object
identity, not name. The rules:

- every run along one direction shares one cell length, so the species on it
  must pin it alike: `n_repeats x repeat_length` may differ by at most
  `MULTI_ROD_PIN_TOLERANCE` (0.05 Å; the cell takes the mean), otherwise the
  build is refused rather than strained;
- a list is refused when two species fit the same run (which channel holds
  which is then a choice, not geometry; use the mapping) or a species fits
  no helical run;
- a mapping's runs must be disjoint, and each helical run's screw must fit
  its rod;
- several species are placed on **helical** runs only, one blueprint period
  per build. A straight run is supercelled around a single rod.

A one-element list, or a mapping of one rod onto one run, is exactly the
single-rod call (`run=` that run). The single-rod path itself is unchanged,
bit for bit. Verification compares against exactly the mapped runs. Tested on
the fixture's `srs` (two 4_1 helices along c, verify + identify), and with the
installed library on `etb` (one species per hand, or groups mixing hands),
`noj` (a 2_1 and a 4_1 species assigned by screw), `bmn` (one species per
weaving axis) and `etb-e` (mixed 4-c/2-c laterals, with and without
`relax_embedding`). These are synthetic rods; no real two-metal rod MOF has
been rebuilt yet.

### Relaxing the embedding

Like the finite pipeline, a rod build places its finite units at the
blueprint's idealized slot centres, so their *proportions* are whatever the
net's maximum-symmetry embedding chose. `relax_embedding=True` frees the
**lateral** slot positions as extra optimizer degrees of freedom, one
displacement per crystallographic orbit restricted to the directions that
orbit's site symmetry allows:

```python
mof = mofgen.build_rod(topology, rod, linkers, relax_embedding=True)
```

Only the laterals are freed, and that is forced by the geometry rather than
chosen:

- a helical run's **axis line is a screw axis of the net** — a symmetry
  element — and a rotation of order ≥ 2 fixes no transverse vector, so axis
  lines cannot move at all. Rod-to-rod spacing is set by the cell, which the
  build already optimizes.
- a **run node's** remaining freedom is transverse (its nodes sit off the
  axis), but that changes the *helix radius*, and a harvested rod is rigid:
  placement reads a node's azimuth and height, never its radius. The azimuth
  part is already the build's `theta`.
- a run's **edge centers** are contracted into the rod's own continuation and
  never placed.

Nets whose laterals are symmetry-pinned (`etb`, whose free orbits are all run
slots) build identically with the flag on. Where the laterals do carry freedom
— `etb-e` has three parameters, exactly where MOF-74's node-to-linker
proportion was measured wrong — a linker whose span does not suit the
idealized separation closes markedly better: stretching a ditopic linker 25%
past what the idealized separation wants takes the worst bond deviation from
0.0149 Å to 0.0037 Å, a 4× improvement. Off by default.

Note one difference from the [finite pipeline](building.md#embedding-relaxation):
the rod objective gains **no anchor-direction terms** and needs no closure
guard. It is simply better conditioned — the rods are symmetry-pinned anchors
at both ends of every lateral, so a linker between them is fixed by closure
alone, whereas a freed finite net is generically floppy and needs the
direction terms to choose among the many closures it admits.

### Verifying the built net

Passing `verify_net=True` (or calling `mof.verify_net(topology)` after
the fact) checks that the build actually realizes the blueprint's net.
Rod frameworks are verified against the blueprint's **points-of-extension
form** — the forward mirror of the deconstruction expansion — rather than
by the exact slot-multiset comparison the finite pipeline uses, because a
rod's slots are its repeats and linker placements, not blueprint slots. A
mis-wired build (a dropped continuation, a linker on the wrong unit)
raises `NetMismatchError`.

By default the verifier compares against every straight and helical run it
detects on the blueprint. When you chose the run yourself
(`build_rod(..., run=my_run, verify_net=True)`, or
`mof.verify_net(topology, runs=[my_run])`) it compares against exactly that
run instead. That matters for a structure's **own** blueprint
(`rod_topology_from_deconstruction`): a P1 cell with one node slot per
chemical repeat and no edge centres has nothing detection can read, and its
cut list never held the rod's own continuation, so the verifier supplies the
continuation from the run — consecutive repeats bonded within the period, the
last closing on the first across the run's generator.

A structure holding **several rods of one species** in one periodic
component has its own blueprint too:
`rod_topology_from_deconstruction_multi(result)` returns
`(topology, runs, lateral_mapping, rod_fragment)` with one run per rod, each
rod treated exactly as the single-rod path treats its one (on a one-rod
structure it is that path, with `runs == [run]`). Both hands of a helix
count as one species, and each run keeps its own rod's signed screw. Check
it with `mof.verify_net(topology, runs=runs)`; a supercell's multi-rod
blueprint has the same rod-form signature as the primitive cell's one-rod
blueprint, and a primitive build verifies against it. Building on it is not
wired up (`build_rod_framework` takes one `run`, and places several rods on
helical runs only), and interpenetrated structures are refused.

## Editing rod frameworks

`Framework.is_rod` flags a rod build. Because rods carry explicit
inter-unit bonds and no anchor tags — and because "removing one SBU" from
an infinite rod would leave dangling chain ends with no cap chemistry —
the tag/anchor-based edits (`defects`, `rotate`, `flip`) refuse rod
frameworks with a clear error. `supercell` still works (it extends the
rod and stays marked as a rod). `functionalize` works on the finite
lateral linkers only — rod atoms and connection points are refused; to
decorate the rod itself, edit the source structure and rebuild. See
[Editing](editing.md).

## Assembly fingerprints for rod MOFs

`autografs.fingerprint` has no finite block multiset for a rod MOF and
refuses one. `autografs.rod_fingerprint` is its rod-aware counterpart: a
`RodAssemblyFingerprint` is (nets, rods, lateral blocks, fold), where a
rod's identity is its canonical `RodRepeat` matched with exactly
`RodRepeat.matches` (signed screw included, so enantiomeric helices
differ), counted in **chemical repeats per cell**, and rods + blocks
share one gcd reduction so supercells fingerprint identically. As for
finite fingerprints, names mean something only inside one vocabulary — a
harvest's `rods` and `fragments`:

```python
from autografs import rod_fingerprint

harvest = mofgen.harvest(["rod-mof.cif"])
experimental = rod_fingerprint.from_deconstruction(
    mofgen.deconstruct("rod-mof.cif"),
    rods=harvest.rods, library=harvest.fragments)
built = mofgen.build_rod(topology, harvest.rods["rod_OZn"], linker)
experimental == rod_fingerprint.from_framework(built, rods=harvest.rods)
```

`from_framework` counts each rod-repeat slot as one chemical repeat (it
reads the rod name from slot 0, where `build_rod` puts the first rod
repeat) and takes the net from the `<topology>_<rod>` name; pass `nets=`
for renamed frameworks. Rods absent from the vocabulary appear as
`unmatched:rod_<formula>`. The finite `AssemblyFingerprint` is unchanged
and never equals a rod fingerprint. Tested on the synthetic Zn–O pillar
(deconstruction ↔ build ↔ re-deconstruction, 1× and 2× cells) and on
hand-built 4_1 helices of both hands; not yet measured on a corpus.

**Both hands in one build.** On a centrosymmetric multi-rod net (`etb`,
`etb-e` — the MOF-74 class) `build_rod` places the *reflected* template
on the opposite-handed runs but records the library rod's name on every
repeat, so the name alone would report a racemic build as one rod.
`rod_fingerprint.rod_handedness(framework)` measures each repeat's helix
sense from the geometry instead (+1/−1, 0 for a straight rod or a
half-turn screw), and `from_framework(..., rods=harvest.rods)` renames the
mirrored repeats to the vocabulary entry matching
`mirrored_repeat(rod)` — or `unmatched:<base>` when the vocabulary holds
one hand only, as `from_deconstruction` would. Without `rods=`, a
two-handed build is split into `<name>(+)` / `<name>(-)` (which hand is
the library rod is not recorded); pass the vocabulary when comparing
against a deconstruction. Checked on the synthetic `etb` build (three
rods of each hand) and hand-made two-helix frameworks; supercells keep
the split. When the lateral slots are emptied (`linkers=None`) the rods
bond to each other directly, so a repeat has more than two rod
neighbours; its own chain is then the neighbour pair related to it by
one proper rigid motion (the screw), and the sense is read from that
motion — on the synthetic `etb` build with empty laterals the per-repeat
hands equal the linker build's. A repeat whose chain cannot be resolved
is reported as `None` (unresolved, distinct from achiral 0), and
`from_framework` raises rather than guess its hand when the rod is chiral
or no vocabulary says it is not.

The framework fingerprint reads build provenance, so a functionalized
framework fingerprints the same as the one it was made from (as for
finite frameworks): decoration does not change the assembly.

## Scope & limitations

Rod building covers straight (single-node and multi-node), single-helix,
cross-linked multi-rod (`etb`) and multi-axis woven (`bmn`) runs, along
a **cell axis** or a **lattice diagonal**, with one rod species per net
or [several on helical runs](#several-rod-species).
A channel may close only after several cells along its axis (`twt`).
Lateral slots take a per-slot mapping of finite SBUs of any
connectivity, or `None` to leave a 2-connected slot empty.

What is left out:

- a run needing a supercell **along a diagonal** — a sublattice basis
  rather than a row scale (9% of the library's diagonal runs);
- mixing an axis-parallel and a diagonal family in one build;
- a *straight* run closing on several cells — none exists in the library
  (every axis-multiple run is helical), and the straight path supercells
  whole blueprint periods, so it is refused rather than mis-built;
- several rod species on straight runs, or on runs needing a supercell.

Detection is also deliberately conservative about 2D layer nets (an
in-plane zig-zag is not a 3D rod channel and is skipped).

A diagonal build has only one free cell parameter, so whether it closes
depends on the blueprint's proportions across the run. Driven from one
generic synthetic rod recipe, the 19 supercell-free diagonal runs of the
library nets under 40 slots come out: **13** build, verify and identify;
**2** close but realize a *different* net — the greedy pairing picks
periodic images the blueprint does not, which is exactly what
`verify_net=True` is there to catch — and **4** miss the closure gate by
0.4–0.6 Å. Pass `verify_net=True` on diagonal builds.

For the reverse direction and the rest of the inverse pipeline, see
[Deconstruction](deconstruction.md).
