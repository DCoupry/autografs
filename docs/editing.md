# Editing building blocks and frameworks

*Part of the [AuToGraFS documentation](../README.md#documentation).*

## Editing building blocks (pre-build)

`Fragment` carries pre-build editing methods — modify a copy of a library SBU,
then build with the modified object:

```python
linker = mofgen.sbu["Benzene_linear"].copy()

linker.rotate(3.14159 / 2)        # around the dummy-dummy axis (2-connected)
linker.flip()                     # apply a mirror operation, if one exists
linker.functionalize(index=3, functional_group="amine")  # H -> NH2 etc.
# available groups: pymatgen.core.structure.FunctionalGroups

mof = mofgen.build(topology, mappings={edge_type: linker, node_type: "Zn_mof5_octahedral"})
```

## Post-build editing

A built `Framework` records which placed SBU every atom belongs to
(`mof.slots` lists them), so a structure can keep being edited after the
build. All editing methods return a new `Framework` and leave the input
untouched, so they chain:

```python
mof = mofgen.build(topology, mappings)

# supercells: bonds crossing the cell boundary are remapped onto the
# correct periodic image, so the supercell bond graph is exact
big = mof.supercell(2)                    # 2x2x2
big = mof.supercell((2, 2, 1))

# statistical defects: remove whole SBUs, cap the dangling connection
# points with hydrogen (missing-linker / missing-node defects)
defective = big.defects(fraction=0.1, sbu="Benzene_linear", seed=42)
defective = big.defects(slots=[5, 13])    # explicit choice instead
defective = big.defects(fraction=0.1, cap=None)   # open metal sites

# re-orient one placed unit (see mof.slots for the indices):
# rotate a 2-connected linker around its bond axis, or mirror a unit
# through a plane that keeps its connection points fixed
mof = mof.rotate(slot=1, theta=3.14159 / 2)
mof = mof.flip(slot=1)

# graft functional groups onto the framework itself - site by site,
# including sites made inequivalent by a supercell or a defect
sites = mof.functionalizable_sites()               # terminal H atoms
tagged = mof.functionalize(sites[0], "amine")      # one site
tagged = mof.functionalize(sites[:4], "methyl")    # several at once
```

`functionalize` accepts every group in
`pymatgen.core.structure.FunctionalGroups` or any pymatgen `Molecule`
with exactly one `X` dummy marking the attachment point. Defect capping
and group placement both use tabulated covalent bond lengths, and new
atoms get UFF4MOF types from their local environment — edited
frameworks stay valid inputs for `relax()`, `min_contact()` and every
export. Since defects and grafts distort nothing else, a final
`relax()` is the recommended clean-up for production structures.

### Substituting SBUs and exchanging metals (multivariate frameworks)

```python
# mixed-linker (MTV-MOF style): swap a seeded random half of the BDC
# linkers of a 2x2x2 supercell for an aminated copy
amino = mofgen.sbu["Benzene_linear"].copy()
h = next(i for i, s in enumerate(amino.atoms) if s.specie.symbol == "H")
amino.functionalize(index=h, functional_group="amine")
amino.name = "Aminobenzene_linear"
mtv = mof.supercell(2).substitute("Benzene_linear", amino, fraction=0.5, seed=7)

# or explicit slots (indices from mof.slots)
linkers = [s for s, name in mof.slots.items() if name == "Benzene_linear"]
one = mof.substitute("Benzene_linear", amino, slots=linkers[:1])

# mixed-metal: element swap on metal sites, UFF4MOF types re-derived
cuzn = mof.supercell(2).exchange_metal("Zn", "Cu", fraction=0.25, seed=1)
```

`substitute(old, new, fraction=... | slots=..., seed=None, max_rmsd=0.35,
bond_tolerance=None)` replaces placed units named `old` by the Fragment
`new`. The replacement is matched to the bonds the old unit made with
the builder's own arm matching (`alignment.match_directions`, proper
rotations only), then rigidly Kabsch-fitted so each of its dummies puts
a covalent-length bond onto the old partner atom; for a ditopic linker
(collinear connections) the spin about the bond axis is matched to the
old unit's plane, and of the two half-turn-related spins that match it
(different placements for a bent or asymmetric linker) the one that
best overlays the old unit is kept. Bonds to the
neighbours, anchor tags, slot provenance (`sbu` becomes `new.name`),
contiguous node ids and UFF4MOF typing are preserved. Substituting a
unit by itself is **not** an exact identity in general, because the fit
targets covalent bond lengths along each anchor→dummy direction rather
than the build's own compromise: it is exact for MOF-5's symmetric BDC
and Zn4O units, and on well-closed six-net fixture builds it moved bent
linkers by up to 0.12 Å (benzil, pcu), 0.27 Å (pormake_E95, dia) and
0.55 Å (pormake_E91, hcb); on a build whose bonds are already strained
it can move the unit further and worsen them. **The fit is rigid**: no
neighbour moves and the cell does not change, so a replacement with a
different arm span leaves strained bonds — the worst deviation is
logged, `bond_tolerance` turns it into an `AlignmentError`, and
`relax()` is the clean-up. A unit bonded to its own periodic image is
refused (take a supercell first).

`exchange_metal(old, new, fraction=None, seed=None)` changes the element
of all (or a seeded fraction of) the `old` metal atoms and re-derives
their UFF4MOF types from their bonded neighbours with the build-time
rule; geometry is untouched, and atom `sbu` provenance keeps the library
name. Both edits return new Frameworks and drop partial charges (reassign
with `assign_charges()`).

### Rod frameworks

Frameworks built with `build_rod` (`Framework.is_rod`) hold their
inter-unit bonds as explicit edges and carry no anchor tags, so the
tag/anchor-based edits — `defects`, `rotate`, `flip`, `substitute`,
`exchange_metal` — refuse them with a clear error (removing "one SBU" from an infinite rod would leave
dangling rod ends with no cap chemistry). `supercell` still works: it
extends the rod, and the result stays marked as a rod framework. See
[Rod MOFs](rods.md) for building rods in the first place.

`functionalize` needs no tags, so it works on the finite **lateral
linkers** of a rod framework: `functionalizable_sites()` lists only
their terminal atoms, and grafting refuses (before changing anything)
any rod atom and any atom whose bond crosses into another unit — with no
anchor tags, that explicit inter-unit edge is how a connection point is
recognised. The result keeps the `rod_build` / `rod_empty_slots` markers
and the per-atom provenance (grafted atoms join their linker's slot), so
the editing guards and `rod_fingerprint.from_framework` still apply.
Decorating the rod itself still means editing the source structure and
rebuilding.

```python
rod_mof = mofgen.build_rod(topology, rod, linker)
sites = rod_mof.functionalizable_sites()     # lateral-linker H atoms only
tagged = rod_mof.functionalize(sites[0], "methyl")
```
