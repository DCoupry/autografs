# Extending the libraries

*Part of the [AuToGraFS documentation](../README.md#documentation).*

## Custom building blocks (SBUs)

SBUs are defined in (multi-)XYZ files. Connection points are dummy atoms with
the symbol `X`; the comment line carries the name:

```text
5
name=My_Tetrahedral pbc="F F F"
Si         0.0000        0.0000        0.0000
X          1.0000        1.0000        1.0000
X          1.0000       -1.0000       -1.0000
X         -1.0000        1.0000       -1.0000
X         -1.0000       -1.0000        1.0000
```

```python
mofgen = Autografs(xyzfile="my_sbus.xyz")    # or: autografs --xyz my_sbus.xyz
```

Rules of thumb:

- **One dummy per bond to a neighboring SBU.** Place each `X` roughly where
  the neighboring block's anchor atom will sit, i.e. along the outgoing bond
  direction from the atom that carries the connection (the *anchor*). During
  the build, the dummy is removed and a bond is created between the two anchor
  atoms it paired.
- **Directions matter, distances don't.** Compatibility and alignment use only
  the unit vectors from the dummy centroid to each dummy; the cell is sized
  from covalent radii, not from your dummy distances.
- Several blocks can live in one file (standard multi-XYZ concatenation); each
  needs a `name=...` in its comment line.
- Custom SBUs with the same name as bundled ones override them; otherwise the
  two libraries merge. The sieve, wizard, and builder treat custom SBUs
  exactly like bundled ones.
- A block is usable on any slot with the same number of connections and a
  matching connection-vector shape — point-group symmetry is diagnostic
  metadata, not a requirement.

A ready-made way to obtain custom SBUs is to
[deconstruct or harvest](deconstruction.md) them from existing structures;
`write_xyz` emits exactly this format.

### Importing molecules without dummies

`autografs.sbu_import` builds the same kind of `Fragment` from an ordinary
molecule — a pymatgen `Molecule`, any file `Molecule.from_file` reads, or a
SMILES string — placing one `X` per recognised binding group:

| group | anchor | dummy direction |
|---|---|---|
| carboxylate / carboxylic acid | backbone C (the whole `-COO(H)` is removed) | backbone C → carboxyl C |
| pyridyl (ring N bonded to two C, six-ring) | N | along the lone pair |
| nitrile (terminal N≡C) | N | continues C → N |
| `anchors=[i, ...]` | atom `i` | replaces its lowest-index H, else its open valence |
| `dummies=[i, ...]` | — | atom `i` itself becomes `X` |

Removing the carboxylate follows the shipped convention: the carboxylate
carbons belong to the metal node (`Zn_mof5_octahedral`), so terephthalic acid
imports as the bare ring, connection-for-connection `Benzene_linear`, and pairs
with the shipped carboxylate nodes. Each automatic dummy sits one covalent
radius from its anchor (the cut-bond midpoint `deconstruct` uses); only its
direction matters. Bonds are perceived by a plain covalent-radius rule.

```python
from autografs import Autografs
from autografs.fragment import Fragment

bdc = Fragment.from_file("terephthalic_acid.xyz", name="my_bdc")
mofgen = Autografs()
mofgen.add_building_unit(bdc)            # now visible to the sieve and build()
# SMILES needs the optional extra: pip install "autografs[smiles]"
bpy = Fragment.from_smiles("c1cc(ccn1)-c1ccncc1", name="my_bpy")
```

SMILES goes through RDKit (ETKDG embedding with a fixed seed, then MMFF94, UFF
as fallback); anchor indices then refer to RDKit's atom order after adding
hydrogens. `find_binding_sites(molecule)` reports what would be detected
without building anything. Only these groups are detected: anything else
(phosphonates, azolates, amines, metal clusters) needs `anchors=`/`dummies=`
or a hand-written XYZ. Tested: an imported terephthalate builds MOF-5 on the
fixture `pcu` (net verified, `validate()` clean, a ≈ 12.9 Å).

Caveats: the pyridyl rule matches *any* six-ring N between two carbons, so
triazine, pyrimidine and pyrazine ring N are detected too — a TATB-like
triazine tricarboxylate imports 6-connected unless you pass
`binding_groups=("carboxylate",)`. An explicit anchor may not be a hydrogen
(anchor its heavy-atom neighbour, or make the H itself the dummy with
`dummies=`), nor an atom a detector already uses or removes; overlapping sites
raise `ValueError`. Two carboxylates on one backbone carbon (malonate-like)
give two dummies on the same anchor, by design.

## Custom topologies

The topology library is a **versioned JSON format** (diffable, safe to share —
unlike pickles, loading it cannot execute code, and it survives pymatgen
upgrades). No net data ships with the package: the default library is built
on your machine from the [RCSR](http://rcsr.net) bulk release, after you
accept the source's terms, and your own nets convert the same way:

```bash
autografs-topologies --use_rcsr                 # install the default library
autografs-topologies -i my_nets.cgd -o my_topologies.json.gz
```

RCSR states no license for its bulk file, so AuToGraFS does not redistribute
it; the converted library is for your own use. Cite O'Keeffe, Peskov, Ramsden
& Yaghi, *Acc. Chem. Res.* 2008, 41, 1782 when you use it.

```python
mofgen = Autografs(topofile="my_topologies.json.gz")
```

Input is the [CGD format](http://rcsr.anu.edu.au/help/cgd) used by RCSR and
Systre: a crystal record with a space group (or plane group, for layer nets)
and the asymmetric unit's vertices and edge centers. The converter expands the
symmetry, extracts one slot per vertex/edge with dummy atoms marking the
connections, and groups slots into crystallographic orbits — two slots with
the same local shape but different orbits remain independently mappable.

### Zeolite framework types (IZA)

The full set of IZA zeolite framework types can be added as buildable
topologies — locally, on your machine:

```bash
autografs-topologies --use_rcsr --use_iza -o with_zeolites.json.gz
autografs-topologies --use_iza --accept-licenses -o zeolites.json.gz  # batch
```

`--use_iza` downloads the idealized SiO₂ CIFs from
[iza-structure.org](https://www.iza-structure.org/databases/) into a resumable
cache (`~/.autografs/cache/iza`, override with `--cache-dir`) after showing
the database's terms — interactively, or accepted up front with
`--accept-licenses` for scripts. Each framework is converted with the
tetrahedral extractor (`autografs.extract_topology`): T atoms become
4-connected node slots, bridging oxygens become edge-center slots, exactly the
convention CGD-imported nets use, so extracted zeolites are ordinary library
entries under their official uppercase codes (`FAU`, `LTA`, `SOD`, ...).
Interrupted frameworks (the `-` codes) are skipped with a reason — they are
not tetrahedral nets.

Nothing IZA-derived ships with AuToGraFS itself: the wheel only carries the
55 lookup aliases (code names, no geometry) onto RCSR nets with the same
topology, which resolve once the RCSR library is installed. Use of the
downloaded data is governed by the IZA-SC database terms (in particular,
commercial use and redistribution need the Structure Commission's consent).

### EPINET s-nets

The [EPINET](https://epinet.anu.edu.au) catalogue of 14,645 s-nets — nets
enumerated from tilings of triply-periodic minimal surfaces, most of them in
no other database — can likewise be added locally:

```bash
autografs-topologies --use_epinet -o epinet.json.gz
autografs-topologies --use_rcsr --use_epinet --accept-licenses -o combined.json.gz
```

`--use_epinet` downloads the EPINET dataset release from the ANU Open
Research repository (one ~13 MB archive,
[doi:10.25911/hq20-mj54](https://doi.org/10.25911/hq20-mj54)) into
`~/.autografs/cache/epinet` after the same license gate, then converts each
net's maximal-symmetry embedding into an ordinary library entry under its
`sqc` name. `--epinet-max-id N` converts only the first part of the catalogue
for quick experiments.

The release is CC BY-NC-SA 4.0: the converted library is for non-commercial
use, and sharing it requires crediting EPINET and keeping the same license.
AuToGraFS bundles nothing derived from EPINET.

Converted nets keep their EPINET `sqcN` names. The EPINET authors ask for
exactly that, so a net stays cross-referenced with its earlier uses and
citations; do not rename them. Work that uses these nets should cite the
dataset release ([doi:10.25911/hq20-mj54](https://doi.org/10.25911/hq20-mj54))
and the EPINET papers:

- S. J. Ramsden, V. Robins, S. T. Hyde, "Three-dimensional Euclidean nets
  from two-dimensional hyperbolic tilings: kaleidoscopic examples",
  *Acta Cryst. A* **65**, 81–108 (2009),
  [doi:10.1107/S0108767308040592](https://doi.org/10.1107/S0108767308040592).
- V. Robins, S. J. Ramsden, O. Delgado-Friedrichs, "Twenty years of the
  EPINET database", *Interface Focus* **16**, 20250087 (2026),
  [doi:10.1098/rsfs.2025.0087](https://doi.org/10.1098/rsfs.2025.0087).

Programmatic (de)serialization lives in `autografs.topology_io`:

```python
from autografs.topology_io import load_topologies, save_topologies

library = load_topologies("topologies.json.gz")   # lazy: entries materialize
save_topologies(dict(library), "copy.json.gz")    # on first access
```

Legacy dill pickles (`.pkl`) still load, with a warning — convert them once
with `save_topologies` and forget about them.
