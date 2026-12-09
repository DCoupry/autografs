"""
Convert CGD crystallographic topology files into AuToGraFS libraries.

Reads nets in the CGD format used by the RCSR database and Systre,
generates the periodic blueprint for each (spacegroup expansion, slot
extraction, orbit equivalence classes), and writes the topology
library in the JSON format read by Autografs.

Installed as the ``autografs-topologies`` console command::

    autografs-topologies --use_rcsr -o topologies.json.gz
    autografs-topologies -i custom.cgd -o my_topologies.json.gz
    autografs-topologies --use_rcsr --use_iza -o with_zeolites.json.gz

``--use_iza`` fetches the IZA idealized zeolite CIFs to a local cache
(after a license-acceptance gate; nothing IZA-derived ships with the
package) and converts them through
``extract_topology.topology_from_tetrahedral``; entries are stored
under their official uppercase framework codes alongside the RCSR
nets.

Notes
-----
The CGD format is documented at http://rcsr.anu.edu.au/help/cgd.
'# EDGE_CENTER' lines in RCSR files look commented out, but the parser
strips the first two characters of every line, deliberately
uncommenting them: edge centers create the 2-connected slots that
linear building blocks occupy. Preserve that behavior when refactoring.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import pkgutil
import warnings
from collections import Counter
from pathlib import Path

import dill
import numpy as np
import pymatgen.symmetry
import requests
from pymatgen.core.lattice import Lattice
from pymatgen.core.periodic_table import Element, Species, get_el_sp
from pymatgen.core.structure import Molecule, Structure
from pymatgen.symmetry.analyzer import PointGroupAnalyzer, SpacegroupAnalyzer
from pymatgen.symmetry.groups import SpaceGroup
from tqdm.auto import tqdm

from autografs import plane_groups, topology_io
from autografs.exceptions import TopologyExtractionError
from autografs.fragment import Fragment
from autografs.topology import Topology

logger = logging.getLogger(__name__)

# kept for callers of download_cgd(); the CLI goes through the gated
# autografs.fetch.fetch_rcsr_cgd instead
RCSR_URL = "http://rcsr.net/downloads/RCSRnets-2019-06-01.cgd"

# Nets with vertices above this connectivity are skipped: some RCSR
# entries have enormous coordination figures that are not usable as
# slots. 24 keeps the highest-connectivity MOF chemistry (e.g. the
# 24-c rht net); override with --max-connectivity.
MAX_FRAGMENT_SITES = 24

# Placeholder species for dummies during spglib analysis: dummies have
# Z=0 which spglib cannot handle, and He is already taken (it encodes
# 2-coordinated edge centers). Rn cannot occur as a node species since
# node elements encode coordination numbers <= MAX_FRAGMENT_SITES.
DUMMY_PLACEHOLDER = "Rn"

# GROUP symbols pymatgen cannot parse as written. RCSR still uses the
# pre-2002 glide notation for No. 64; the nonstandard monoclinic
# setting symbols (I12/a1, P121/n1, ...) parse natively and need no
# entry here - their operators were checked against ITA.
GROUP_SYNONYMS = {"Cmca": "Cmce"}


def build_group_lookup() -> dict[str, str]:
    """Map de-underscored spacegroup symbols to their canonical symbols.

    RCSR writes screw axes without underscores (I4132), pymatgen uses
    them (I4_132). Removing underscores from every pymatgen symbol
    yields a collision-free reverse lookup (verified over the full
    encoding table). Without this translation, over half of the RCSR
    nets fail the spacegroup lookup and are silently dropped.
    """
    symm_data = pkgutil.get_data(pymatgen.symmetry.__name__, "symm_data.json")
    if symm_data is None:
        raise RuntimeError("pymatgen symm_data.json package data not found.")
    spacegroups = json.loads(symm_data)["space_group_encoding"]
    lookup: dict[str, str] = {}
    for key in spacegroups:
        lookup.setdefault(key.replace("_", ""), key)
    return lookup


def normalize_group_symbol(symbol: str, group_lookup: dict[str, str]) -> str:
    """Translate an RCSR GROUP symbol into a pymatgen SpaceGroup symbol.

    Underscores are restored in the base symbol (I4132 -> I4_132) and
    setting suffixes (':2' for origin choice, ':H'/':R' for
    rhombohedral axes) are preserved: pymatgen's SpaceGroup supports
    them natively, and origin choice matters - feeding origin-2
    coordinates to origin-1 operators generates a wrong net.
    """
    base, _, suffix = symbol.partition(":")
    base = GROUP_SYNONYMS.get(base, base)
    base = group_lookup.get(base.replace("_", ""), base)
    return f"{base}:{suffix}" if suffix else base


def download_cgd(url: str = RCSR_URL) -> str:
    """Download a CGD file with a progress bar and return its text."""
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with (
        io.BytesIO() as buffer,
        tqdm(total=total, unit="iB", unit_scale=True, unit_divisor=1024) as bar,
    ):
        for chunk in response.iter_content(chunk_size=1024):
            bar.update(buffer.write(chunk))
        return buffer.getvalue().decode("utf-8")


def topology_from_string(
    cgd: str, group_lookup: dict[str, str]
) -> tuple[str, Structure | None, int, bool]:
    """Parse one CGD entry into a periodic pymatgen Structure.

    Returns (name, structure, group number, is_2d); structure is None
    when the GROUP symbol cannot be translated, with the raw symbol in
    the name position. For 2D entries the group number is the ITA
    plane-group number (1-17) and is_2d is True.
    """
    lines = [line[2:].split() for line in cgd.splitlines() if len(line) > 2]
    elements: list[Element | Species] = []
    xyz = []
    name: str | None = None
    is_2d = False
    plane_group: str | None = None
    # entries missing a GROUP or CELL line must fail as ValueError so
    # read_cgd_data counts them as parse errors instead of crashing on
    # an unbound local
    lattice: Lattice | None = None
    groupname: str | None = None
    spacegroup: SpaceGroup | None = None
    for tokens in lines:
        # keys are matched case-insensitively: a few RCSR entries
        # write 'Name' instead of 'NAME'
        key = tokens[0].upper()
        if key.startswith("NAME"):
            name = tokens[1].strip()
        elif key.startswith("GROUP"):
            raw_groupname = tokens[1].strip()
            # plane groups first: layer nets are expanded with explicit
            # 2D operators, never through a 3D setting (see the module
            # docstring of autografs.plane_groups for why)
            if raw_groupname in plane_groups.PLANE_GROUPS:
                plane_group = raw_groupname
                continue
            groupname = normalize_group_symbol(raw_groupname, group_lookup)
            try:
                spacegroup = SpaceGroup(groupname)
            except ValueError:
                # e.g. nonstandard monoclinic settings
                return raw_groupname, None, 0, False
        elif key.startswith("CELL"):
            parameters = [float(p) for p in tokens[1:]]
            if len(parameters) == 3:
                # 2D net, only one angle and two vectors.
                # need to be completed up to 6 parameters
                parameters = parameters[0:2] + [10.0, 90.0, 90.0] + parameters[2:]
                is_2d = True
            lattice = Lattice.from_parameters(*parameters)
        elif key.startswith("NODE"):
            # the element encodes the coordination number (Z = CN)
            elements.append(get_el_sp(int(tokens[2])))
            xyz.append(np.array(tokens[3:], dtype=float))
        elif key.startswith("EDGE_CENTER"):
            # NB: this branch must stay BEFORE the EDGE one - both
            # prefixes match startswith("EDGE")
            # add a linear connector, represented by He
            elements.append(get_el_sp(2))
            xyz.append(np.array(tokens[1:], dtype=float))
        elif key.startswith("EDGE"):
            # append two dummies at the quarter points of the edge
            midpoint = int((len(tokens) + 1) / 2)
            ends = np.stack(
                [
                    np.array(tokens[1:midpoint], dtype=float),
                    np.array(tokens[midpoint:], dtype=float),
                ]
            )
            center = ends.mean(axis=0)
            quarter_points = center + 0.5 * (ends - center)
            dummy_element = get_el_sp("X")
            xyz += [quarter_points[0], quarter_points[1]]
            elements += [dummy_element, dummy_element]
    if name is None:
        raise ValueError("CGD entry without a NAME line.")
    if lattice is None:
        raise ValueError(f"CGD entry {name} without a CELL line.")
    if not xyz:
        raise ValueError(f"CGD entry {name} without NODE or EDGE lines.")
    coords = np.stack(xyz, axis=0)
    if is_2d:
        # node coordinates need to be padded to 3D
        coords = np.pad(coords, ((0, 0), (0, 1)), "constant", constant_values=0.0)
    if plane_group is not None:
        if not is_2d:
            raise ValueError(f"Plane group {plane_group} on a 3D CELL in entry {name}.")
        topology = plane_groups.structure_from_plane_group(
            symbol=plane_group, lattice=lattice, species=elements, frac_coords=coords
        )
        group_number = plane_groups.PLANE_GROUPS[plane_group].number
    else:
        if is_2d:
            raise ValueError(f"2D CELL without a plane group in entry {name}.")
        if groupname is None or spacegroup is None:
            raise ValueError(f"CGD entry {name} without a GROUP line.")
        # generate the crystal. Pass the normalized symbol string: it
        # keeps the setting suffix, which both SpaceGroup(...).symbol
        # and the group's int number would silently drop (reverting
        # e.g. Fd-3m:2 to origin choice 1 and generating a wrong net).
        topology = Structure.from_spacegroup(
            sg=groupname, lattice=lattice, species=elements, coords=coords.tolist()
        )
        group_number = spacegroup.int_number
    # remove any duplicate sites
    if len(topology) > LARGE_NET_SITES:
        _merge_duplicate_sites(topology, tol=1e-3)
    else:
        topology.merge_sites(tol=1e-3, mode="delete")
    return name, topology, group_number, is_2d


# Above this many generated sites a net takes the memory-bounded paths.
# pymatgen's merge_sites builds the full n x n distance matrix (several
# copies of it): measured peak ~38 n^2 bytes, which is 0.4 GB for a
# 3,280-site net and 26 GB for fav's 26,304 - enough to get the whole
# conversion killed on a 16 GB machine. Below the limit merge_sites is
# kept, because it also permutes the sites (cluster ids follow the
# linkage dendrogram) and the library's slot order for those nets must
# not change. The ~15 largest RCSR nets take the sparse path instead and
# keep their sites in generation order.
LARGE_NET_SITES = 6000

# cap on one block of the centre-to-dummy distance computation in
# analyze(): rows x dummies x 3 float64 for the shortest-vector array
_DISTANCE_BLOCK_ELEMENTS = 8_000_000


def _merge_duplicate_sites(structure: Structure, tol: float) -> None:
    """Delete duplicate sites in place without an n x n distance matrix.

    The memory-bounded counterpart of ``merge_sites(mode="delete")``:
    sites closer than ``tol`` under the periodic boundary are chained
    into clusters (single linkage, as the hierarchical clustering there
    does at that cut) and the first site of each cluster is kept. Site
    order is preserved.
    """
    from scipy.spatial import cKDTree

    frac = np.mod(structure.frac_coords, 1.0)
    frac[frac >= 1.0] = 0.0  # mod can return exactly 1.0 for tiny negatives
    matrix = structure.lattice.matrix
    # a pair within tol in space differs by at most tol / sigma_min in
    # fractional coordinates, so that radius finds every candidate
    radius = tol / float(np.linalg.svd(matrix, compute_uv=False).min())
    pairs = cKDTree(frac, boxsize=1.0).query_pairs(radius, output_type="ndarray")
    if len(pairs):
        delta = frac[pairs[:, 0]] - frac[pairs[:, 1]]
        delta -= np.round(delta)
        close = np.linalg.norm(delta @ matrix, axis=1) <= tol
        pairs = pairs[close]
    if not len(pairs):
        return
    parent = np.arange(len(frac))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for a, b in pairs:
        root_a, root_b = find(int(a)), find(int(b))
        if root_a != root_b:
            # the smaller index is the cluster's representative
            parent[max(root_a, root_b)] = min(root_a, root_b)
    duplicates = [i for i in range(len(frac)) if find(i) != i]
    structure.remove_sites(duplicates)


def analyze(
    topology: Structure,
    skin: float = 5e-3,
    max_sites: int = MAX_FRAGMENT_SITES,
) -> list[Fragment]:
    """Extract one slot Fragment per non-dummy site of the net."""
    fragments = []
    dummies = np.array(topology.indices_from_symbol("X"))
    dummy_set = set(dummies.tolist())
    not_dummies = np.array([i for i in range(len(topology)) if i not in dummy_set])
    # initialize and set tags
    tags = np.zeros(len(topology), dtype=int)
    tags[dummies] = dummies + 1
    topology.add_site_property(property_name="tags", values=tags)
    # Distances between centers and connections, one block of centers at
    # a time: the full site-by-site distance matrix this used to slice is
    # quadratic in the net's size (see LARGE_NET_SITES). Each block holds
    # the same values the full matrix did, so the cutoffs are unchanged.
    coordinations = np.array(topology.atomic_numbers)[not_dummies]
    frac = topology.frac_coords
    block = max(1, _DISTANCE_BLOCK_ELEMENTS // max(1, 3 * len(dummies)))
    cutoffs = np.empty(len(not_dummies))
    for start in range(0, len(not_dummies), block):
        rows = not_dummies[start : start + block]
        distances = topology.lattice.get_all_distances(frac[rows], frac[dummies])
        partitions = np.argsort(distances, axis=1)
        for offset, best_dummies in enumerate(partitions):
            coordination = coordinations[start + offset]
            if coordination < len(best_dummies):
                best_dummies = best_dummies[:coordination]
            cutoffs[start + offset] = distances[offset][best_dummies].max() + skin
    for center_idx in range(len(not_dummies)):
        cutoff = cutoffs[center_idx]
        # now extract the corresponding fragment
        fragment_center = topology.sites[not_dummies[center_idx]]
        fragment_sites = topology.get_neighbors(fragment_center, r=cutoff)
        # some topologies in the RCSR have a crazy size: skip them
        if len(fragment_sites) > max_sites:
            raise TopologyExtractionError(
                f"Fragment size {len(fragment_sites)} larger than limit of {max_sites}."
            )
        # store as molecule to use the point group analysis
        fragment = Molecule.from_sites(fragment_sites)
        # symmetry detection runs on a normalized copy: RCSR cells are
        # scaled to unit edge length, so raw arms (~0.25 A) are smaller
        # than the analyzer's distance tolerance and the point group
        # misdetects (e.g. O instead of Td on dia nodes). He stands in
        # for the massless dummies, which break symmetrization.
        centered = fragment.cart_coords - fragment.cart_coords.mean(axis=0)
        arm = np.linalg.norm(centered, axis=1).mean()
        if arm < 1e-6:
            raise TopologyExtractionError("Degenerate fragment geometry.")
        normalized = Molecule(["He"] * len(fragment), centered / arm)
        # the point group is metadata only: slot/SBU compatibility is
        # geometric (directional matching), so low-symmetry (C1)
        # vertices are perfectly usable and do not reject the net
        try:
            pg = PointGroupAnalyzer(normalized, tolerance=0.1)
        except ValueError:
            # pymatgen's spherical-top branch can find no rotation axes
            # at all and crash on max() of an empty sequence (hit on
            # EPINET s-nets, never on RCSR). Since the symbol is
            # metadata, fall back to C1 instead of rejecting the net --
            # the serialized library only keeps the label anyway.
            fragments.append(Fragment(atoms=fragment, pointgroup="C1", name="slot"))
            continue
        fragments.append(Fragment(atoms=fragment, symmetry=pg, name="slot"))
    return fragments


def orbit_equivalence_classes(
    topology: Structure, center_indices: list[int]
) -> list[int]:
    """Crystallographic orbit id for each slot center.

    Runs spglib through pymatgen's SpacegroupAnalyzer on the generated
    net and maps every center site to its symmetry orbit. Slots in one
    orbit are truly equivalent; two orbits that merely share a point
    group and size stay distinct (they may host different SBUs).

    Returns an empty list when the analysis fails, in which case the
    Topology falls back to grouping by point group and size.
    """
    try:
        analyzable = topology.copy()
        analyzable.replace_species({"X": DUMMY_PLACEHOLDER})
        sga = SpacegroupAnalyzer(analyzable, symprec=1e-3)
        dataset = sga.get_symmetry_dataset()
        equivalent = getattr(dataset, "equivalent_atoms", None)
        if equivalent is None:  # older pymatgen returned a dict
            equivalent = dataset["equivalent_atoms"]
    except Exception as exc:
        logger.debug(f"Orbit analysis failed: {exc!r}")
        return []
    classes: list[int] = []
    remap: dict[int, int] = {}
    for idx in center_indices:
        representative = int(equivalent[idx])
        classes.append(remap.setdefault(representative, len(remap)))
    return classes


def epinet_entries(text: str) -> str:
    """One EPINET ``.cgd`` file rewritten into the RCSR dialect.

    EPINET's per-net files differ from RCSR's in four ways: a
    ``PERIODIC_GRAPH`` block precedes the crystal data; several
    ``CRYSTAL`` blocks describe the same net (a maximal-symmetry
    barycentric embedding plus relaxed variants); blocks are keyed
    ``ID``/``ATOM`` where RCSR writes ``NAME``/``NODE``; and payload
    rows continue a keyword on tab-led lines instead of repeating it.
    This picks the ``*_maximal`` embedding (the analogue of the RCSR
    convention the builder consumes) and emits one RCSR-dialect entry
    that ``read_cgd_data`` parses unchanged. Returns an empty string
    when no crystal block is found.
    """
    keywords = {"ID", "GROUP", "CELL", "ATOM", "EDGE"}
    blocks: list[dict] = []
    block: dict | None = None
    key: str | None = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped == "CRYSTAL":
            block = {"ID": [], "GROUP": [], "CELL": [], "ATOM": [], "EDGE": []}
            blocks.append(block)
            key = None
            continue
        if stripped == "END":
            block = None
            key = None
            continue
        if block is None:
            continue  # PERIODIC_GRAPH block and anything else
        tokens = stripped.split()
        if tokens[0].upper() in keywords:
            key = tokens[0].upper()
            payload = tokens[1:]
        else:
            payload = tokens
        if key is not None and payload:
            block[key].append(payload)
    if not blocks:
        return ""
    chosen = next(
        (
            candidate
            for candidate in blocks
            if candidate["ID"] and candidate["ID"][0][0].endswith("_maximal")
        ),
        blocks[0],
    )
    if not (chosen["ID"] and chosen["GROUP"] and chosen["CELL"]):
        return ""
    name = chosen["ID"][0][0].removesuffix("_maximal")
    lines = [
        "CRYSTAL",
        f"  NAME {name}",
        f"  GROUP {chosen['GROUP'][0][0]}",
        f"  CELL {' '.join(chosen['CELL'][0])}",
    ]
    lines += [f"  NODE {' '.join(row)}" for row in chosen["ATOM"]]
    lines += [f"  EDGE {' '.join(row)}" for row in chosen["EDGE"]]
    # EPINET writes no EDGE_CENTER lines, but the importer's slot
    # stitching depends on them: a node's quarter-point dummy pairs
    # with a 2-connected edge-center slot's coincident dummy, and
    # without the center the two facing node dummies sit half an edge
    # apart and pair with nothing (zero quotient edges). Emitting the
    # midpoints also lands EPINET nets in the same edge-decorated
    # convention as every RCSR import.
    for row in chosen["EDGE"]:
        half = len(row) // 2
        ends = np.array(
            [[float(x) for x in row[:half]], [float(x) for x in row[half:]]]
        )
        midpoint = ends.mean(axis=0)
        lines.append(f"  EDGE_CENTER {' '.join(f'{x:.6f}' for x in midpoint)}")
    lines.append("END")
    return "\n".join(lines)


def read_cgd_data(cgd: str, max_sites: int = MAX_FRAGMENT_SITES) -> dict[str, Topology]:
    """Convert the entries of a CGD file into Topology objects."""
    topologies: dict[str, Topology] = {}
    # keep track of weird behaviours
    unknown_symbols = []
    parse_error_counter = 0
    extraction_errors: dict[str, str] = {}
    group_lookup = build_group_lookup()
    # split the file by topology; removeprefix, NOT strip: strip("CRYSTAL")
    # would eat any leading/trailing C/R/Y/S/T/A/L characters
    split_cgd = [t.strip().removeprefix("CRYSTAL") for t in cgd.split("END")]
    for cgd_string in tqdm(split_cgd, desc="Creating topologies"):
        if not cgd_string:
            continue
        # read from the template.
        try:
            name, struct, sg_number, is_2d = topology_from_string(
                cgd=cgd_string, group_lookup=group_lookup
            )
        except (KeyError, ValueError, IndexError) as exc:
            # malformed entries: empty coordinates, bad fields, ...
            parse_error_counter += 1
            logger.debug(f"Could not parse a CGD entry: {exc!r}")
            continue
        if struct is None:
            # name holds the unrecognized spacegroup symbol here
            unknown_symbols.append(name)
            continue
        try:
            fragments = analyze(struct, skin=5e-3, max_sites=max_sites)
        except TopologyExtractionError as exc:
            extraction_errors[name] = str(exc)
            continue
        dummies = set(struct.indices_from_symbol("X"))
        centers = [i for i in range(len(struct)) if i not in dummies]
        equivalence_classes = orbit_equivalence_classes(struct, centers)
        topologies[name] = Topology(
            name=name,
            slots=fragments,
            cell=struct.lattice,
            equivalence_classes=equivalence_classes or None,
            spacegroup_number=sg_number,
            is_2d=is_2d,
        )
    logger.info(f"{len(split_cgd)} Topologies treated with:")
    logger.info(f"  + {len(topologies)} successful treatments.")
    logger.info(f"  + {len(unknown_symbols)} bad international symbols errors.")
    for bad_symbol, count in Counter(unknown_symbols).most_common():
        logger.info(f"    - {bad_symbol} : {count}")
    logger.info(f"  + {parse_error_counter} unparseable entries.")
    logger.info(f"  + {len(extraction_errors)} fragment extraction errors:")
    for net_name, reason in sorted(extraction_errors.items()):
        logger.info(f"    - {net_name} : {reason}")
    return topologies


def main(argv: list[str] | None = None) -> None:
    """Console entry point: autografs-topologies."""
    parser = argparse.ArgumentParser(
        prog="autografs-topologies",
        description=(
            "Build an AuToGraFS topology library on this machine. The "
            "package ships no third-party net data: every external source "
            "(RCSR, IZA, EPINET) is fetched here after its terms are shown "
            "and accepted. Without -o the result is installed as the "
            "default library that Autografs() loads."
        ),
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default=None,
        help="path to a cgd format file. See http://rcsr.anu.edu.au.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help=(
            "output path for the topology library. Use .json or "
            ".json.gz (recommended); legacy .pkl writes a dill pickle. "
            "Default: install as the library Autografs() loads "
            "(~/.autografs/topologies.json.gz, or $AUTOGRAFS_TOPOLOGIES)."
        ),
    )
    parser.add_argument(
        "--use_rcsr",
        action="store_true",
        help=(
            "fetch the RCSR bulk net release (license gate, local cache) "
            "and convert it. This is the default source when no other "
            "is named."
        ),
    )
    parser.add_argument(
        "--use_iza",
        action="store_true",
        help=(
            "fetch the IZA idealized zeolite CIFs (license gate, local "
            "cache) and convert them into buildable topologies under "
            "their framework codes."
        ),
    )
    parser.add_argument(
        "--use_epinet",
        action="store_true",
        help=(
            "fetch the EPINET s-net dataset release (license gate, one "
            "~13 MB archive from the ANU Open Research repository, "
            "doi:10.25911/hq20-mj54, cached locally) and convert its "
            "maximal-symmetry embeddings into topologies under their sqc "
            "names. The release is CC BY-NC-SA: the resulting library is "
            "for non-commercial use, and sharing it requires crediting "
            "EPINET and keeping the same license."
        ),
    )
    parser.add_argument(
        "--epinet-max-id",
        type=int,
        default=None,
        help=(
            "only convert sqc ids up to this value - a subset filter for "
            "quick runs (default: the full catalogue)."
        ),
    )
    parser.add_argument(
        "--accept-licenses",
        action="store_true",
        help=(
            "accept every requested source's terms non-interactively "
            "(batch use). The same flag covers RCSR, IZA and EPINET."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="download cache directory (default: ~/.autografs/cache/<source>).",
    )
    parser.add_argument(
        "--max-connectivity",
        type=int,
        default=MAX_FRAGMENT_SITES,
        help=(
            "skip nets whose vertices exceed this connectivity "
            f"(default {MAX_FRAGMENT_SITES}; the rht net needs 24)."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore")

    topologies: dict[str, Topology] = {}
    if args.use_rcsr or (
        args.input is None and not args.use_iza and not args.use_epinet
    ):
        from autografs.fetch import fetch_rcsr_cgd

        rcsr_path = fetch_rcsr_cgd(
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            accept_licenses=args.accept_licenses,
        )
        cgd = rcsr_path.read_bytes().decode("utf8")
        topologies.update(read_cgd_data(cgd, max_sites=args.max_connectivity))
    if args.input is not None:
        input_path = Path(args.input)
        if not input_path.is_file():
            raise SystemExit(f"Input file not found: {input_path}")
        cgd = input_path.read_bytes().decode("utf8")
        topologies.update(read_cgd_data(cgd, max_sites=args.max_connectivity))
    if args.use_iza:
        from autografs.extract_topology import topologies_from_tetrahedral_cifs
        from autografs.fetch import fetch_iza_cifs

        cifs = fetch_iza_cifs(
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            accept_licenses=args.accept_licenses,
        )
        topologies.update(topologies_from_tetrahedral_cifs(cifs))
    if args.use_epinet:
        from autografs.fetch import fetch_epinet_cgds

        cgds = fetch_epinet_cgds(
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            accept_licenses=args.accept_licenses,
            max_id=args.epinet_max_id,
        )
        logger.info(f"Converting {len(cgds)} EPINET s-nets (maximal embeddings).")
        entries = "\n".join(
            entry
            for path in sorted(cgds.values())
            if (entry := epinet_entries(path.read_text(encoding="utf-8")))
        )
        topologies.update(read_cgd_data(entries, max_sites=args.max_connectivity))
        logger.warning(
            "The output library now contains EPINET-derived entries "
            "(CC BY-NC-SA): non-commercial use only, and if you share "
            "it, credit EPINET (doi:10.25911/hq20-mj54) and keep the "
            "same license."
        )

    if args.output is None:
        target = topology_io.default_library_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        args.output = str(target)
        logger.info(
            f"Installing {len(topologies)} topologies as the default library: {target}"
        )
    if args.output.endswith((".json", ".json.gz")):
        topology_io.save_topologies(topologies, args.output)
    else:
        logger.warning(
            "Writing a dill pickle; prefer .json.gz (safe to share, "
            "survives pymatgen upgrades)."
        )
        with open(args.output, "wb") as handle:
            dill.dump(topologies, handle)


if __name__ == "__main__":
    main()
