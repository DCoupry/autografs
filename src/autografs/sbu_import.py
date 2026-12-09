"""Building units from ordinary molecules: automatic dummy placement.

The SBU libraries are XYZ files whose connection points are explicit
``X`` dummy atoms. This module builds the same kind of
:class:`~autografs.fragment.Fragment` from a molecule that has no
dummies — a pymatgen ``Molecule``, any molecule file pymatgen reads,
or (with the optional ``rdkit`` dependency, ``pip install
autografs[smiles]``) a SMILES string — by recognising binding groups
and placing one dummy per connection.

Conventions (those of the shipped libraries and of ``deconstruct``):

- **carboxylate / carboxylic acid** — the whole ``-COO(H)`` group is
  removed and the dummy sits on the former backbone-C -> carboxyl-C
  bond. The carboxylate belongs to the metal node, exactly as in
  ``data/defaults.xyz`` (``Zn_mof5_octahedral`` carries the carboxylate
  carbons, ``Benzene_linear`` is the bare ring) and as ``deconstruct``
  cuts a MOF (at the carboxylate-C <-> backbone-C bond). So an imported
  terephthalic acid becomes the ``Benzene_linear``-shaped unit that
  pairs with the shipped carboxylate nodes.
- **pyridyl (azine) N** — a two-connected N in a six-membered ring,
  bonded to two carbons; the dummy points along the lone pair (opposite
  the sum of the two ring-bond directions), as in ``Bipyridine_linear``.
- **nitrile** — a terminal N triple-bonded to a two-connected C; the
  dummy continues the C -> N axis.
- **explicit anchors** — ``anchors=[i, ...]`` (indices into the input
  molecule): if the atom carries a hydrogen, the lowest-index one is
  replaced by the dummy (along the same bond); otherwise the dummy
  points along the atom's open valence (opposite the mean of its unit
  bond directions).
- **explicit dummies** — ``dummies=[i, ...]`` turns those atoms into
  ``X`` in place (e.g. a placeholder atom you put in the molecule).

Every automatically placed dummy sits one Cordero covalent radius of
its anchor out along the connection direction: the midpoint of a
homonuclear bond, i.e. the cut-bond midpoint ``deconstruct`` uses, and
what the shipped libraries hold (PORMAKE's C-anchored dummies have a
median anchor distance of 0.75 A; ``Benzene_linear`` 0.70,
``Bipyridine_linear`` 0.68). Only the dummy *directions* enter
compatibility and alignment; the cell is sized from the anchors'
covalent radii, so the exact distance is a convention, not a parameter.

Bond perception here is a plain covalent-radius rule (two atoms are
bonded below ``r_i + r_j + BOND_PERCEPTION_TOLERANCE``), deterministic
and independent of the library's EconNN typing, which runs later on
the finished fragment as for any other SBU.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from os import PathLike

import networkx as nx
import numpy as np
from pymatgen.analysis.local_env import CovalentRadius
from pymatgen.core.structure import Molecule

from autografs.fragment import Fragment

__all__ = [
    "BINDING_GROUPS",
    "BindingSite",
    "find_binding_sites",
    "fragment_from_file",
    "fragment_from_molecule",
    "fragment_from_smiles",
    "molecule_from_smiles",
]

# recognised automatic binding groups, in detection order
BINDING_GROUPS: tuple[str, ...] = ("carboxylate", "pyridyl", "nitrile")

# two atoms are bonded below r_i + r_j + this (A)
BOND_PERCEPTION_TOLERANCE = 0.45

# an N-C distance below this is a triple bond (C#N 1.16, C=N 1.28)
NITRILE_MAX_CN = 1.22

# fallback covalent radius for elements missing from the Cordero table
_FALLBACK_RADIUS = 1.5


def _radius(symbol: str) -> float:
    return float(CovalentRadius.radius.get(symbol, _FALLBACK_RADIUS))


@dataclass(frozen=True)
class BindingSite:
    """One connection point found on a molecule.

    Attributes
    ----------
    kind : str
        ``"carboxylate"``, ``"pyridyl"``, ``"nitrile"`` or ``"anchor"``.
    anchor : int
        Index (in the input molecule) of the atom that bonds to the
        neighbouring unit.
    direction : tuple[float, float, float]
        Unit vector from the anchor towards the dummy.
    removed : tuple[int, ...]
        Input indices deleted along with placing the dummy (the
        ``-COO(H)`` atoms, or the replaced hydrogen).
    """

    kind: str
    anchor: int
    direction: tuple[float, float, float]
    removed: tuple[int, ...] = ()


def _bond_graph(symbols: Sequence[str], coords: np.ndarray) -> nx.Graph:
    radii = np.array([_radius(s) for s in symbols])
    diff = coords[:, None, :] - coords[None, :, :]
    distances = np.linalg.norm(diff, axis=-1)
    cutoff = radii[:, None] + radii[None, :] + BOND_PERCEPTION_TOLERANCE
    graph = nx.Graph()
    graph.add_nodes_from(range(len(symbols)))
    i, j = np.nonzero(np.triu(distances < cutoff, k=1))
    graph.add_edges_from(zip(i.tolist(), j.tolist(), strict=True))
    return graph


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        raise ValueError("cannot define a connection direction (zero vector)")
    return vector / norm


def _as_direction(vector: np.ndarray) -> tuple[float, float, float]:
    unit = _unit(vector)
    return (float(unit[0]), float(unit[1]), float(unit[2]))


def _carboxylates(symbols, coords, graph) -> list[BindingSite]:
    sites = []
    for c in graph.nodes:
        if symbols[c] != "C":
            continue
        neighbours = list(graph.neighbors(c))
        oxygens = [n for n in neighbours if symbols[n] == "O"]
        others = [n for n in neighbours if symbols[n] != "O"]
        if len(neighbours) != 3 or len(oxygens) != 2 or len(others) != 1:
            continue
        backbone = others[0]
        if symbols[backbone] != "C":
            continue
        removed = {c, *oxygens}
        ok = True
        for o in oxygens:
            extra = [n for n in graph.neighbors(o) if n != c]
            # carboxylate O is terminal; an acid O carries one H only
            # (an ester / anhydride O bonds onward and is not a binder)
            if len(extra) > 1 or any(symbols[n] != "H" for n in extra):
                ok = False
                break
            removed.update(extra)
        if not ok:
            continue
        sites.append(
            BindingSite(
                kind="carboxylate",
                anchor=backbone,
                direction=_as_direction(coords[c] - coords[backbone]),
                removed=tuple(sorted(removed)),
            )
        )
    return sites


def _ring_size(graph: nx.Graph, atom: int, a: int, b: int) -> int | None:
    """Size of the smallest ring through ``a - atom - b``."""
    sub = graph.copy()
    sub.remove_node(atom)
    try:
        return int(nx.shortest_path_length(sub, a, b)) + 2
    except nx.NetworkXNoPath:
        return None


def _pyridyls(symbols, coords, graph) -> list[BindingSite]:
    sites = []
    for n in graph.nodes:
        if symbols[n] != "N":
            continue
        neighbours = list(graph.neighbors(n))
        if len(neighbours) != 2 or any(symbols[k] != "C" for k in neighbours):
            continue
        if _ring_size(graph, n, *neighbours) != 6:
            continue
        bisector = np.sum([_unit(coords[k] - coords[n]) for k in neighbours], axis=0)
        sites.append(
            BindingSite(kind="pyridyl", anchor=n, direction=_as_direction(-bisector))
        )
    return sites


def _nitriles(symbols, coords, graph) -> list[BindingSite]:
    sites = []
    for n in graph.nodes:
        if symbols[n] != "N" or graph.degree(n) != 1:
            continue
        (c,) = graph.neighbors(n)
        if symbols[c] != "C" or graph.degree(c) != 2:
            continue
        if np.linalg.norm(coords[n] - coords[c]) > NITRILE_MAX_CN:
            continue
        sites.append(
            BindingSite(
                kind="nitrile",
                anchor=n,
                direction=_as_direction(coords[n] - coords[c]),
            )
        )
    return sites


def _explicit_anchor(symbols, coords, graph, index: int) -> BindingSite:
    neighbours = sorted(graph.neighbors(index))
    hydrogens = [k for k in neighbours if symbols[k] == "H"]
    if hydrogens:
        h = hydrogens[0]
        return BindingSite(
            kind="anchor",
            anchor=index,
            direction=_as_direction(coords[h] - coords[index]),
            removed=(h,),
        )
    if not neighbours:
        raise ValueError(
            f"anchor atom {index} has no bonded neighbours: its connection "
            "direction is undefined (pass the dummy position via dummies=)"
        )
    mean = np.sum([_unit(coords[k] - coords[index]) for k in neighbours], axis=0)
    if float(np.linalg.norm(mean)) < 1e-3:
        raise ValueError(
            f"anchor atom {index} has no open valence (its bonds cancel); "
            "put a placeholder atom where the connection goes and pass "
            "its index via dummies="
        )
    return BindingSite(kind="anchor", anchor=index, direction=_as_direction(-mean))


def _species_coords(molecule: Molecule) -> tuple[list[str], np.ndarray]:
    symbols = [site.specie.symbol for site in molecule]
    if "X" in symbols:
        raise ValueError(
            "molecule already has X dummies: build it with "
            "Fragment(atoms=molecule) directly"
        )
    return symbols, np.asarray(molecule.cart_coords, dtype=float)


def find_binding_sites(
    molecule: Molecule,
    binding_groups: Iterable[str] = BINDING_GROUPS,
    anchors: Iterable[int] = (),
) -> list[BindingSite]:
    """Recognise the connection points of a dummy-free molecule.

    Parameters
    ----------
    molecule : Molecule
        The molecule, without ``X`` dummies.
    binding_groups : iterable of str, optional
        Which automatic detectors to run (subset of ``BINDING_GROUPS``);
        pass ``()`` to rely on ``anchors`` alone.
    anchors : iterable of int, optional
        Explicit anchor atom indices, see the module docstring.

    Returns
    -------
    list[BindingSite]
        In detector order, then the explicit anchors in the order given.

    Raises
    ------
    ValueError
        On an unknown group name, an out-of-range or duplicated anchor,
        or two sites that would delete the same atom.
    """
    groups = tuple(binding_groups)
    unknown = sorted(set(groups) - set(BINDING_GROUPS))
    if unknown:
        raise ValueError(
            f"unknown binding group(s) {unknown}; known: {list(BINDING_GROUPS)}"
        )
    symbols, coords = _species_coords(molecule)
    graph = _bond_graph(symbols, coords)
    detectors = {
        "carboxylate": _carboxylates,
        "pyridyl": _pyridyls,
        "nitrile": _nitriles,
    }
    sites: list[BindingSite] = []
    for group in BINDING_GROUPS:
        if group in groups:
            sites.extend(detectors[group](symbols, coords, graph))
    anchor_list = [int(i) for i in anchors]
    if len(set(anchor_list)) != len(anchor_list):
        raise ValueError(f"duplicate anchor indices in {anchor_list}")
    detected_removed = {i for site in sites for i in site.removed}
    detected_anchors = {site.anchor for site in sites}
    for index in anchor_list:
        if not 0 <= index < len(symbols):
            raise ValueError(
                f"anchor index {index} out of range for {len(symbols)} atoms"
            )
        if symbols[index] == "H":
            raise ValueError(
                f"anchor atom {index} is a hydrogen: anchor its heavy-atom "
                "neighbour (the H is replaced by the dummy), or turn the H "
                "into the dummy itself via dummies="
            )
        if index in detected_removed:
            raise ValueError(
                f"binding sites overlap on atom(s) [{index}]: a detected "
                "group removes it; restrict binding_groups or the anchors"
            )
        if index in detected_anchors:
            # the detector already places this atom's connection: a second
            # dummy would be a duplicate (at the same point for a pyridyl
            # N), silently raising the unit's connectivity
            raise ValueError(
                f"anchor atom {index} is already a detected binding site; "
                "drop it from anchors (or restrict binding_groups)"
            )
        sites.append(_explicit_anchor(symbols, coords, graph, index))
    # order-independent consistency: no site may delete an atom another
    # site anchors on or deletes as well
    clash: set[int] = set()
    for a, site in enumerate(sites):
        for b, other in enumerate(sites):
            if a == b:
                continue
            clash.update(set(other.removed).intersection((site.anchor, *site.removed)))
    if clash:
        raise ValueError(
            f"binding sites overlap on atom(s) {sorted(clash)}; "
            "restrict binding_groups or the anchors"
        )
    return sites


def fragment_from_molecule(
    molecule: Molecule,
    name: str = "",
    binding_groups: Iterable[str] = BINDING_GROUPS,
    anchors: Iterable[int] = (),
    dummies: Iterable[int] = (),
) -> Fragment:
    """Build a Fragment from a dummy-free molecule.

    Parameters
    ----------
    molecule : Molecule
        The molecule (hydrogens included), without ``X`` dummies.
    name : str, optional
        Name of the resulting building unit.
    binding_groups : iterable of str, optional
        Automatic detectors to run, default all of ``BINDING_GROUPS``.
    anchors : iterable of int, optional
        Explicit anchor atom indices (input molecule numbering).
    dummies : iterable of int, optional
        Atoms (input numbering) to turn into ``X`` dummies in place.

    Returns
    -------
    Fragment
        Real atoms first (input order, removed atoms dropped), dummies
        last; translated so the dummy centroid sits at the origin.

    Raises
    ------
    ValueError
        If no connection point results, or on any inconsistency
        reported by :func:`find_binding_sites`.
    """
    sites = find_binding_sites(molecule, binding_groups, anchors)
    symbols, coords = _species_coords(molecule)
    in_place = [int(i) for i in dummies]
    for index in in_place:
        if not 0 <= index < len(symbols):
            raise ValueError(
                f"dummy index {index} out of range for {len(symbols)} atoms"
            )
    touched = {i for site in sites for i in (site.anchor, *site.removed)}
    if touched.intersection(in_place) or len(set(in_place)) != len(in_place):
        raise ValueError("dummies= overlaps the detected/explicit binding sites")
    removed = {i for site in sites for i in site.removed}
    dummy_set = set(in_place)
    kept = [i for i in range(len(symbols)) if i not in removed and i not in dummy_set]
    if not kept:
        raise ValueError("no real atoms left after placing the dummies")
    dummy_coords = [coords[i] for i in in_place]
    for site in sites:
        offset = _radius(symbols[site.anchor]) * np.asarray(site.direction)
        dummy_coords.append(coords[site.anchor] + offset)
    if not dummy_coords:
        raise ValueError(
            "no binding group recognised: pass anchors= (or dummies=) to "
            "mark the connection points explicitly"
        )
    all_coords = np.vstack([coords[kept], np.asarray(dummy_coords)])
    all_coords -= np.mean(dummy_coords, axis=0)
    species = [symbols[i] for i in kept] + ["X"] * len(dummy_coords)
    return Fragment(atoms=Molecule(species, all_coords), name=name)


def fragment_from_file(
    path: str | PathLike[str],
    name: str | None = None,
    **kwargs,
) -> Fragment:
    """Build a Fragment from any molecule file pymatgen reads.

    ``Molecule.from_file`` dispatches on the extension (xyz, gjf, mol,
    pdb, json, ...; some formats need openbabel). ``name`` defaults to
    the file stem; other keywords go to :func:`fragment_from_molecule`.
    """
    from pathlib import Path

    molecule = Molecule.from_file(str(path))
    if not isinstance(molecule, Molecule):  # IMolecule -> mutable Molecule
        molecule = Molecule.from_sites(molecule.sites)
    if name is None:
        name = Path(path).stem
    return fragment_from_molecule(molecule, name=name, **kwargs)


def molecule_from_smiles(smiles: str, seed: int = 42) -> Molecule:
    """A 3D molecule (explicit hydrogens) from SMILES via RDKit.

    ETKDG embedding with a fixed ``seed`` (deterministic), then an MMFF94
    optimization (UFF when MMFF lacks parameters). Needs the optional
    ``rdkit`` dependency: ``pip install autografs[smiles]``.
    """
    symbols, coords = _smiles_species_coords(smiles, seed)
    return Molecule(symbols, coords)


def _smiles_species_coords(smiles: str, seed: int) -> tuple[list[str], np.ndarray]:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ImportError(
            "SMILES import needs RDKit: pip install autografs[smiles] "
            "(or pip install rdkit)"
        ) from exc
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES {smiles!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise ValueError(f"RDKit could not embed SMILES {smiles!r} in 3D")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    coords = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    return symbols, coords


def fragment_from_smiles(
    smiles: str,
    name: str = "",
    seed: int = 42,
    **kwargs,
) -> Fragment:
    """Build a Fragment from SMILES (optional ``rdkit`` dependency).

    The molecule is embedded by :func:`molecule_from_smiles`, then
    passed to :func:`fragment_from_molecule` with ``kwargs``. Anchor and
    dummy indices refer to RDKit's atom order after ``AddHs`` (heavy
    atoms in SMILES order, then the hydrogens). Acids and their
    deprotonated forms (``[O-]C(=O)...``) are both recognised.
    """
    return fragment_from_molecule(
        molecule_from_smiles(smiles, seed=seed), name=name, **kwargs
    )
