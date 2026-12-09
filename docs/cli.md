# Command line

*Part of the [AuToGraFS documentation](../README.md#documentation).*

Two console commands are installed with the package.

## `autografs` — interactive wizard

```bash
autografs                       # the installed topology library + shipped SBUs
autografs --xyz my_sbus.xyz     # add custom building blocks
autografs --topofile my_topologies.json.gz
```

A guided session covers the whole workflow without writing a script:

- **Build a structure** — filter the nets (3D / 2D, by slot connectivity),
  type-to-search a topology, inspect its cell / symmetry / slot types, pick a
  compatible SBU per slot type (only compatible candidates are offered), set
  the build options, and export. Failed alignments drop into a recovery loop
  (relax the gate, or swap SBUs) instead of dying.
- **Deconstruct a structure** — read a CIF (or anything pymatgen parses),
  recover its building units and net, and either write the harvested SBUs to an
  XYZ file or add them straight into the session library so they are selectable
  in the next build. Rod (1-periodic) building units are detected and
  reported; genuine refusals (disordered, molecular, bare 1-periodic
  polymers) are reported too, not crashes.
- **Browse topologies** — summary table per net plus every compatible SBU per
  slot type.
- **Browse building units** — composition, connectivity, dummy point group,
  and how many nets the SBU fits.
- **Batch build** — a front-end for `build_all`: pick a topology subset, cap
  the combinations per topology (-1 disables the cap), and write every
  resulting CIF to a directory.
- 2D layer builds offer **COF stacking** (AA / AB / serrated / staggered,
  chosen interlayer spacing) before export.
- The final menu is an **edit/export loop**: make a supercell, add statistical
  defects, functionalize sites, rotate a placed linker, interpenetrate
  (catenate), or relax with UFF4MOF — each edit feeds the next — then export.
- Export formats: CIF, GULP input (UFF4MOF optimization), or straight into the
  ASE viewer.
- **SBU selection shows the confidence layer**: before the per-slot prompts the
  wizard shows `Autografs.suggest_mappings`' balanced proposal (with its
  edge-scale spread) and offers to use it; whichever set is chosen,
  `Autografs.assess` is printed (confidence class, reasons, spread, per-slot
  shape fit) and you confirm before building. Both are screens, not
  guarantees — see [Building](building.md).
- **Twisted stacking**: the 2D stacking step also offers `twisted` — a
  commensurate moiré bilayer at a requested angle (snapped to the nearest
  coincidence-site-lattice angle within a tolerance, optional strain absorbed
  by the top layer). The realized angle and strain are reported; a refusal
  keeps the single layer.
- **Partial charges and porosity** in the edit/export loop: *Assign partial
  charges* runs a registered scheme (EQeq built in; a menu appears once more
  are registered) and the CIF export then carries `_atom_site_charge`; *Show
  porosity descriptors* prints void fraction (chosen probe radius), largest
  cavity and pore-limiting diameters at a chosen grid spacing.
- **Harvest a directory of CIFs** — `Autografs.harvest` over every `.cif` in a
  folder: tables of the deduplicated building units, rods and failures; add
  the units to the session library, and write them to XYZ and the rods to a
  JSON sidecar. Harvested rods stay available to the rod menu for the rest of
  the session.
- **Build a rod framework** — pick a rod (harvested this session, or loaded
  with `rods.load_rods` from a rods JSON), filter the nets as usual, and the
  wizard offers only the 3D nets `rod_build.rod_fits_topology` accepts (a
  necessary condition — closure and contact still gate the build; scanning the
  whole library materializes every net, so filter first). One linker SBU fills
  every slot off the rod's run; optionally verify the net. Per-slot-type
  lateral mappings, emptied slots and `relax_embedding` remain Python-API only.
  The result enters the same edit/export loop (anchor-based edits refuse rod
  frameworks with a message).

Non-interactive `--topology`/`--sbu` flags are deliberately not provided:
addressing slot types from a flag is ambiguous on nets with several
same-connectivity orbits, and scripted use is what the Python API and
`build_all` are for.

## `autografs-topologies` — topology library generator

```bash
# build and install the default library (RCSR): shows the source's terms,
# asks for acceptance, converts locally, writes ~/.autografs/topologies.json.gz
autografs-topologies --use_rcsr
autografs-topologies --use_rcsr --accept-licenses     # scripts, CI

# write somewhere else instead of installing
autografs-topologies --use_rcsr -o topologies.json.gz

# convert your own CGD nets (optionally merged with RCSR)
autografs-topologies -i my_nets.cgd -o my_topologies.json.gz
autografs-topologies -i my_nets.cgd --use_rcsr -o combined.json.gz

# admit vertices above the default 24-connected cap
autografs-topologies --use_rcsr --max-connectivity 32 -o big.json.gz
```

AuToGraFS ships no third-party net data. Every external source goes through
this one command and one acceptance gate: `--use_rcsr`, `--use_iza` and
`--use_epinet` each print the source's terms before anything is requested, and
`--accept-licenses` accepts all the requested ones for a non-interactive run.
Downloads are cached under `~/.autografs/cache/<source>`. Without `-o` the
result becomes the default library `Autografs()` loads; set
`AUTOGRAFS_TOPOLOGIES` to keep it elsewhere. With no library installed,
`Autografs()` raises `MissingLibraryError` naming this command.

See [Extending the libraries](extending.md#custom-topologies) for the input
format.
