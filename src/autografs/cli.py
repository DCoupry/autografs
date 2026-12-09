"""
Interactive command-line wizard for building MOF and COF structures.

Console entry point: ``autografs``. A guided session walks through the
common workflow - pick a topology, pick an SBU for each slot type,
build, stack 2D layers into a COF, export - without writing a script.
Browsing menus expose the topology and SBU libraries with the same
compatibility sieve the builder uses. Further menus reach rod
building (harvested rod + linker on a net whose slot run fits the
rod's screw), batch harvesting of a CIF directory, and - inside the
build flow - ``suggest_mappings``/``assess`` during SBU selection,
twisted (moire) stacking, partial charges and porosity descriptors.

Non-interactive building (``--topology``/``--sbu`` flags) is a known
follow-up, deliberately left out: addressing slot types from a flag is
ambiguous on nets with several same-connectivity orbits, and scripted
use is already served by the Python API and ``Autografs.build_all``.

Examples
--------
$ autografs
$ autografs --xyz my_sbus.xyz
$ autografs --topofile tests/data/topologies_fixture.json
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import questionary
from rich.console import Console
from rich.table import Table

# the autografs package itself (and pymatgen behind it) is imported
# inside functions: Session.gen defers the expensive library setup
# until a menu actually needs it
if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from autografs.builder import Autografs
    from autografs.fragment import Fragment
    from autografs.framework import Framework
    from autografs.harvest import HarvestResult
    from autografs.rods import RodFragment
    from autografs.topology import Topology
    from autografs.validation import BuildAssessment

logger = logging.getLogger(__name__)

console = Console()

# above this many candidates, an arrow-key select becomes unusable and
# the prompt switches to type-to-search autocompletion
MAX_SELECT_CHOICES = 15

STRICT_MAX_RMSD = 0.5


class _Cancelled:
    """Sentinel type for a cancelled prompt, distinct from None
    (which already means 'no gate' in the max-RMSD prompt)."""


CANCELLED = _Cancelled()


# ----------------------------------------------------------------------
# pure helpers (unit-tested, no prompts)
# ----------------------------------------------------------------------


def connectivity(fragment: Fragment) -> int:
    """Number of connection points (dummy atoms) of a fragment."""
    return len(fragment.atoms.indices_from_symbol("X"))


def slot_label(fragment: Fragment, n_slots: int, show_orbit: bool = False) -> str:
    """Human-readable description of a slot type, e.g.
    ``3-connected, D3h - 2 slots``."""
    plural = "slot" if n_slots == 1 else "slots"
    label = (
        f"{connectivity(fragment)}-connected, {fragment.pointgroup}"
        f" - {n_slots} {plural}"
    )
    if show_orbit and fragment.equivalence_class is not None:
        label += f" (orbit {fragment.equivalence_class})"
    return label


def sorted_slot_types(topology: Topology) -> list[Fragment]:
    """Slot types in prompt order: high connectivity first (nodes
    before linkers), then point group and orbit for stability."""
    return sorted(
        topology.mappings,
        key=lambda f: (-connectivity(f), f.pointgroup, f.equivalence_class or 0),
    )


def slot_labels(topology: Topology) -> dict[Fragment, str]:
    """One label per slot type, with the orbit id appended whenever two
    slot types would otherwise read identically."""
    keys = sorted_slot_types(topology)
    shapes = Counter((connectivity(key), key.pointgroup) for key in keys)
    return {
        key: slot_label(
            key,
            len(topology.mappings[key]),
            show_orbit=shapes[(connectivity(key), key.pointgroup)] > 1,
        )
        for key in keys
    }


def default_output_name(topology_name: str, sbu_names: list[str]) -> str:
    """Suggested CIF filename for a build, filesystem-safe."""
    parts = [topology_name, *dict.fromkeys(sbu_names)]
    stem = "_".join(re.sub(r"[^\w.-]", "_", part) for part in parts)
    return f"{stem}.cif"


@dataclass(frozen=True)
class TopoInfo:
    """Cheap searchable metadata about one library topology."""

    name: str
    is_2d: bool
    connectivities: tuple[int, ...]


def build_topology_index(topologies: Mapping[str, Topology]) -> list[TopoInfo]:
    """Metadata index of a topology library, for filtering prompts.

    A LazyTopologyLibrary (see autografs.topology_io) exposes the
    parsed JSON payload through ``raw_items()``; scanning that costs
    nothing, whereas materializing ~2500 Topology objects takes ~10 s.
    Plain dicts (legacy pickle libraries) are iterated as-is.
    """
    raw_items = getattr(topologies, "raw_items", None)
    infos = []
    if raw_items is not None:
        for name, data in raw_items():
            conns = {slot["species"].count("X") for slot in data["slots"]}
            infos.append(
                TopoInfo(name, bool(data.get("is_2d", False)), tuple(sorted(conns)))
            )
    else:
        for name, topology in topologies.items():
            conns = {connectivity(slot_type) for slot_type in topology.mappings}
            infos.append(TopoInfo(name, bool(topology.is_2d), tuple(sorted(conns))))
    return sorted(infos, key=lambda info: info.name)


def topology_summary_table(topology: Topology) -> Table:
    """Rich table describing one topology: cell, symmetry, slot types."""
    a, b, c, alpha, beta, gamma = topology.cell.parameters
    table = Table(title=f"Topology {topology.name}", show_header=False)
    table.add_column(style="bold")
    table.add_column()
    if topology.is_2d:
        table.add_row("dimensionality", "2D layer (c is slab padding)")
        table.add_row("plane group", str(topology.spacegroup_number))
    else:
        table.add_row("dimensionality", "3D")
        table.add_row("space group", str(topology.spacegroup_number))
    table.add_row("cell", f"a={a:.2f} b={b:.2f} c={c:.2f} Angstrom")
    table.add_row("angles", f"alpha={alpha:.1f} beta={beta:.1f} gamma={gamma:.1f} deg")
    for label in slot_labels(topology).values():
        table.add_row("slot type", label)
    return table


def assessment_table(assessment: BuildAssessment) -> Table:
    """Rich table of a pre-build ``Autografs.assess`` verdict.

    Shows the confidence class with its reasons, the edge-scale spread
    (the packing predictor) and the per-slot shape fit, so the user can
    see *which* slot is the weak one before spending a build on it.
    """
    table = Table(title=f"Pre-build assessment on {assessment.net}", show_header=False)
    table.add_column(style="bold")
    table.add_column()
    table.add_row("confidence", assessment.confidence)
    for reason in assessment.reasons:
        table.add_row("reason", reason)
    spread = assessment.scale_spread
    table.add_row(
        "edge-scale spread",
        "n/a (too few paired edges)" if spread is None else f"x{spread:.2f}",
    )
    for slot in assessment.slots:
        table.add_row("slot fit", str(slot))
    return table


def suggestion_table(
    topology: Topology,
    mappings: Mapping[Fragment, Fragment],
    spread: float | None,
) -> Table:
    """Rich table of an ``Autografs.suggest_mappings`` proposal."""
    labels = slot_labels(topology)
    title = "Suggested building units"
    if spread is not None:
        title += f" (edge-scale spread x{spread:.2f})"
    table = Table(title=title)
    table.add_column("slot type")
    table.add_column("SBU")
    for slot_type in sorted_slot_types(topology):
        sbu = mappings.get(slot_type)
        table.add_row(labels[slot_type], "-" if sbu is None else sbu.name)
    return table


def rod_formula(rod: RodFragment) -> str:
    """Element counts of one chemical repeat, e.g. ``O1Zn1``."""
    counts = Counter(rod.symbols)
    return "".join(f"{element}{counts[element]}" for element in sorted(counts))


def rod_label(name: str, rod: RodFragment) -> str:
    """Human-readable description of a harvested rod."""
    repeat = rod.repeat
    if repeat.screw_order > 1:
        screw = f"screw order {repeat.screw_order} ({repeat.screw_angle:+.1f} deg)"
    else:
        screw = "no screw"
    return (
        f"{name}: {rod_formula(rod)}, {screw}, repeat {repeat.repeat_length:.2f} A, "
        f"{repeat.n_connections} connection(s) per repeat"
    )


def rod_compatible_topologies(
    topologies: Mapping[str, Topology], names: list[str], rod: RodFragment
) -> list[str]:
    """The subset of ``names`` whose blueprint can host ``rod``.

    Applies ``rod_build.rod_fits_topology`` - the same screw/run test
    ``build_rod`` selects runs with - to every 3D net in ``names``
    (layer nets hold no 3D rod channel). It is a necessary condition:
    closure and contact still gate the build. Each net is materialized,
    so scanning the whole library is slow.
    """
    from autografs.rod_build import rod_fits_topology

    compatible = []
    for name in names:
        topology = topologies[name]
        if topology.is_2d:
            continue
        try:
            fits = rod_fits_topology(
                topology, rod.repeat.screw_order, rod.repeat.screw_angle
            )
        except ValueError as exc:  # degenerate blueprint geometry
            logger.debug(f"rod compatibility of {name} undecidable: {exc}")
            continue
        if fits:
            compatible.append(name)
    return compatible


def harvest_tables(result: HarvestResult) -> list[Table]:
    """Rich tables summarizing a batch harvest: units, rods, failures."""
    tables = []
    units = result.building_units
    table = Table(
        title=f"{len(units)} building units from {result.n_processed} structures"
    )
    table.add_column("fragment")
    table.add_column("kind")
    table.add_column("connections", justify="right")
    table.add_column("sources", justify="right")
    for name in sorted(units):
        table.add_row(
            name,
            result.kinds.get(name, "?"),
            str(connectivity(units[name])),
            str(len(result.provenance.get(name, []))),
        )
    tables.append(table)
    if result.rods:
        rods = Table(title=f"{len(result.rods)} rod building units")
        rods.add_column("rod")
        rods.add_column("sources", justify="right")
        for name in sorted(result.rods):
            rods.add_row(
                rod_label(name, result.rods[name]),
                str(len(result.rod_provenance.get(name, []))),
            )
        tables.append(rods)
    if result.failures:
        failures = Table(title=f"{len(result.failures)} structures not harvested")
        failures.add_column("source")
        failures.add_column("reason")
        for source in sorted(result.failures):
            failures.add_row(source, result.failures[source])
        tables.append(failures)
    return tables


def porosity_descriptors(
    framework: Framework, probe_radius: float = 0.0, spacing: float = 0.4
) -> dict[str, float]:
    """Geometric porosity of a framework (see ``autografs.porosity``)."""
    return {
        f"void fraction (probe radius {probe_radius:g} A)": framework.void_fraction(
            probe_radius=probe_radius, spacing=spacing
        ),
        "largest cavity diameter (A)": framework.largest_cavity_diameter(
            spacing=spacing
        ),
        "pore limiting diameter (A)": framework.pore_limiting_diameter(spacing=spacing),
    }


def charge_summary(framework: Framework) -> str | None:
    """One-line summary of assigned partial charges; None if unset."""
    charges = framework.charges
    if charges is None or not len(charges):
        return None
    method = framework.graph.graph.get("charge_method", "unknown method")
    return (
        f"{method}: {len(charges)} atoms, net {charges.sum():+.3f} e, "
        f"range {charges.min():+.3f} to {charges.max():+.3f} e"
    )


def twist_summary(framework: Framework) -> str | None:
    """The realized twist of a moire bilayer; None if not twisted."""
    angle = framework.graph.graph.get("twist_angle")
    if angle is None:
        return None
    strain = framework.graph.graph.get("twist_strain", 0.0) or 0.0
    return f"twist angle {angle:.3f} deg, strain {strain:.4f}"


# ----------------------------------------------------------------------
# prompt plumbing
# ----------------------------------------------------------------------


def _number_validator(
    cast: Callable[[str], float],
    parse_message: str,
    accept: Callable[[float], bool] | None = None,
    accept_message: str = "",
) -> Callable[[str], bool | str]:
    """A questionary validator: parse with ``cast``, then check
    ``accept`` (returns True, or the message to show)."""

    def validate(text: str) -> bool | str:
        try:
            value = cast(text)
        except ValueError:
            return parse_message
        if accept is None:
            return True
        return accept(value) or accept_message

    return validate


_validate_float = _number_validator(float, "Enter a number")
_validate_positive_float = _number_validator(
    float, "Enter a number", lambda v: v > 0, "Enter a positive number"
)
_validate_nonnegative_float = _number_validator(
    float, "Enter a number", lambda v: v >= 0, "Enter a number >= 0"
)
_validate_positive_int = _number_validator(
    int, "Enter an integer", lambda v: v > 0, "Enter a positive integer"
)
_validate_combination_cap = _number_validator(
    int,
    "Enter an integer",
    lambda v: v > 0 or v == -1,
    "Enter a positive integer, or -1 for no cap",
)


def _pick_name(message: str, names: list[str]) -> str | None:
    """Type-to-search prompt over a list of names; None on cancel."""
    answer: str | None = questionary.autocomplete(
        message,
        choices=names,
        match_middle=True,
        validate=lambda text: text in names or "Pick one of the suggested names",
    ).ask()
    return answer


def _pick_max_rmsd() -> float | None | _Cancelled:
    """Prompt for the alignment gate; returns CANCELLED on Ctrl-C/ESC
    (None already means 'no gate')."""
    pick = questionary.select(
        "Alignment quality gate (max RMSD)?",
        choices=[
            questionary.Choice("No limit - always build (default)", value="none"),
            questionary.Choice(
                f"{STRICT_MAX_RMSD} - strict, rejects distorted fits", value="strict"
            ),
            questionary.Choice("Custom...", value="custom"),
        ],
    ).ask()
    if pick is None:
        return CANCELLED
    if pick == "none":
        return None
    if pick == "strict":
        return STRICT_MAX_RMSD
    text = questionary.text(
        "max RMSD (0 = perfect shape match, 2 = opposite):",
        validate=_validate_positive_float,
    ).ask()
    if text is None:
        return CANCELLED
    return float(text)


# ----------------------------------------------------------------------
# session
# ----------------------------------------------------------------------


@dataclass
class Session:
    """Lazily initialized Autografs instance plus derived caches."""

    xyzfile: str | None = None
    topofile: str | None = None
    _gen: Autografs | None = field(default=None, repr=False)
    _index: list[TopoInfo] | None = field(default=None, repr=False)
    #: rod building units harvested in this session, offered by the
    #: rod-building menu without a round trip through a rods JSON file
    rods: dict[str, RodFragment] = field(default_factory=dict, repr=False)

    @property
    def gen(self) -> Autografs:
        if self._gen is None:
            from autografs import Autografs, AutografsError

            try:
                with console.status(
                    "Loading SBU and topology libraries (about 10 s)..."
                ):
                    self._gen = Autografs(xyzfile=self.xyzfile, topofile=self.topofile)
            except (OSError, ValueError, AutografsError) as exc:
                console.print(f"[red]Could not load the libraries:[/red] {exc}")
                console.print(
                    "Build the default topology library once with "
                    "[bold]autografs-topologies --use_rcsr[/bold] (it shows "
                    "the source's terms and asks you to accept them), or "
                    "point at your own with [bold]--topofile[/bold]."
                )
                raise SystemExit(1) from exc
        return self._gen

    @property
    def index(self) -> list[TopoInfo]:
        if self._index is None:
            self._index = build_topology_index(self.gen.topologies)
        return self._index


# ----------------------------------------------------------------------
# wizard steps
# ----------------------------------------------------------------------


def filter_topology_names(session: Session) -> list[str] | None:
    """Dimensionality + connectivity filter; None on cancel."""
    infos = session.index
    n_2d = sum(info.is_2d for info in infos)
    dim = questionary.select(
        "Which nets?",
        choices=[
            questionary.Choice(f"All ({len(infos)})", value="all"),
            questionary.Choice(f"3D only ({len(infos) - n_2d})", value="3d"),
            questionary.Choice(
                f"2D layers only ({n_2d}) - stackable into COFs", value="2d"
            ),
        ],
    ).ask()
    if dim is None:
        return None
    if dim == "3d":
        infos = [info for info in infos if not info.is_2d]
    elif dim == "2d":
        infos = [info for info in infos if info.is_2d]
    all_conns = sorted({c for info in infos for c in info.connectivities})
    pick = questionary.select(
        "Filter by slot connectivity?",
        choices=[questionary.Choice("Any connectivity", value="any")]
        + [questionary.Choice(f"has a {c}-connected slot", value=c) for c in all_conns],
    ).ask()
    if pick is None:
        return None
    if pick != "any":
        infos = [info for info in infos if pick in info.connectivities]
    return [info.name for info in infos]


def _select_topology(session: Session) -> Topology | None:
    """Filter, search, and summarize one topology; None on cancel.

    The shared head of choose_topology and browse_topologies, so the
    two prompts cannot drift apart.
    """
    while True:
        names = filter_topology_names(session)
        if names is None:
            return None
        if not names:
            console.print("[yellow]No topology matches those filters.[/yellow]")
            continue
        name = _pick_name("Topology name (type to search):", names)
        if name is None:
            return None
        topology = session.gen.topologies[name]
        console.print(topology_summary_table(topology))
        return topology


def choose_topology(session: Session) -> Topology | None:
    """Filter, search, inspect, confirm; None on cancel."""
    while True:
        topology = _select_topology(session)
        if topology is None:
            return None
        use = questionary.confirm("Use this topology?", default=True).ask()
        if use is None:
            return None
        if use:
            return topology


def choose_sbus(
    session: Session, topology: Topology
) -> dict[Fragment | int, Fragment | str] | None:
    """One SBU per slot type, from the compatibility sieve; None on
    cancel or when a slot type has no compatible SBU at all."""
    options = session.gen.list_building_units(sieve=topology.name)
    labels = slot_labels(topology)
    unfillable = [
        labels[slot_type]
        for slot_type in sorted_slot_types(topology)
        if not options.get(slot_type)
    ]
    if unfillable:
        console.print("[yellow]No SBU in the library fits these slot types:[/yellow]")
        for label in unfillable:
            console.print(f"  - {label}")
        console.print("Add candidates with [bold]--xyz your_sbus.xyz[/bold].")
        return None
    proposal = _suggest(session, topology)
    while True:
        suggested = _offer_suggestion(topology, *proposal)
        if isinstance(suggested, _Cancelled):
            return None
        chosen: dict[Fragment | int, Fragment | str] = {}
        if suggested:
            for slot_type, sbu in suggested.items():
                chosen[slot_type] = sbu
        else:
            for slot_type in sorted_slot_types(topology):
                candidates = options[slot_type]
                message = f"SBU for {labels[slot_type]}:"
                if len(candidates) <= MAX_SELECT_CHOICES:
                    pick = questionary.select(message, choices=candidates).ask()
                else:
                    pick = _pick_name(f"{message} (type to search)", candidates)
                if pick is None:
                    return None
                chosen[slot_type] = pick
        show_assessment(session, topology, chosen)
        proceed = questionary.confirm("Build with these SBUs?", default=True).ask()
        if proceed is None:
            return None
        if proceed:
            return chosen


def _suggest(
    session: Session, topology: Topology
) -> tuple[dict[Fragment, Fragment], float | None]:
    """``suggest_mappings``' proposal, computed once per SBU selection.

    An empty mapping means no suggestion (also when it raises).
    """
    from autografs import AutografsError

    try:
        with console.status("Balancing SBU proportions (suggest_mappings)..."):
            return session.gen.suggest_mappings(topology)
    except (AutografsError, ValueError) as exc:
        console.print(f"[yellow]No suggestion available:[/yellow] {exc}")
        return {}, None


def _offer_suggestion(
    topology: Topology,
    suggested: dict[Fragment, Fragment],
    spread: float | None,
) -> dict[Fragment, Fragment] | None | _Cancelled:
    """Show a ``suggest_mappings`` proposal and ask whether to use it.

    Returns the suggested mapping, None to pick by hand (also when no
    suggestion exists), or CANCELLED.
    """
    if not suggested:
        return None
    console.print(suggestion_table(topology, suggested, spread))
    pick = questionary.select(
        "How do you want to choose the SBUs?",
        choices=[
            questionary.Choice("Use the suggested set", value="suggested"),
            questionary.Choice("Pick each slot type myself", value="manual"),
        ],
    ).ask()
    if pick is None:
        return CANCELLED
    return suggested if pick == "suggested" else None


def show_assessment(
    session: Session,
    topology: Topology,
    mappings: Mapping[Fragment | int, Fragment | str],
) -> None:
    """Print ``Autografs.assess`` for a chosen mapping; never raises."""
    from autografs import AutografsError

    try:
        assessment = session.gen.assess(topology, dict(mappings))
    except (AutografsError, ValueError) as exc:
        console.print(f"[yellow]Could not assess this combination:[/yellow] {exc}")
        return
    console.print(assessment_table(assessment))


def choose_build_options() -> tuple[bool, float | None] | None:
    """(refine_cell, max_rmsd); None on cancel."""
    refine_cell: bool | None = questionary.confirm(
        "Refine the cell parameters? (recommended)", default=True
    ).ask()
    if refine_cell is None:
        return None
    max_rmsd = _pick_max_rmsd()
    if isinstance(max_rmsd, _Cancelled):
        return None
    return refine_cell, max_rmsd


def run_build(
    session: Session,
    topology: Topology,
    mappings: dict[Fragment | int, Fragment | str],
    refine_cell: bool,
    max_rmsd: float | None,
) -> tuple[Framework, dict[Fragment | int, Fragment | str]] | None:
    """Build with an interactive recovery loop on alignment failure.

    Returns the framework together with the mappings actually used
    (the recovery path can swap SBUs), or None on abort.
    """
    from autografs import AlignmentError, AutografsError

    while True:
        try:
            with console.status(f"Building on {topology.name}..."):
                framework = session.gen.build(
                    topology,
                    mappings=mappings,
                    refine_cell=refine_cell,
                    max_rmsd=max_rmsd,
                )
            console.print(f"[green]Built[/green] {framework!r}")
            return framework, mappings
        except AlignmentError as exc:
            console.print(f"[red]Alignment failed:[/red] {exc}")
            choices = []
            if max_rmsd is not None:
                choices.append("Retry without the max RMSD gate")
            choices += ["Pick different SBUs", "Back to main menu"]
            action = questionary.select("What now?", choices=choices).ask()
            if action == "Retry without the max RMSD gate":
                max_rmsd = None
            elif action == "Pick different SBUs":
                new_mappings = choose_sbus(session, topology)
                if new_mappings is None:
                    return None
                mappings = new_mappings
            else:
                return None
        except (AutografsError, ValueError) as exc:
            console.print(f"[red]Build failed:[/red] {exc}")
            return None


def maybe_stack(framework: Framework, topology: Topology) -> Framework:
    """Offer COF stacking for 2D layer builds; failures keep the layer."""
    if not topology.is_2d:
        return framework
    from autografs.exceptions import StackingError
    from autografs.framework import DEFAULT_INTERLAYER

    do_stack = questionary.confirm(
        "This is a 2D layer - stack it into a bulk COF crystal?", default=True
    ).ask()
    if not do_stack:
        return framework
    mode = questionary.select(
        "Stacking mode:",
        choices=[
            questionary.Choice("AA - eclipsed (most common)", value="AA"),
            questionary.Choice("AB - offset by (1/3, 2/3)", value="AB"),
            questionary.Choice("serrated - offset by (1/2, 0)", value="serrated"),
            questionary.Choice("staggered - offset by (1/2, 1/2)", value="staggered"),
            questionary.Choice(
                "twisted - commensurate moire bilayer at a chosen angle",
                value="twisted",
            ),
        ],
    ).ask()
    if mode is None:
        return framework
    twist: dict[str, float] = {}
    if mode == "twisted":
        options = _twist_options()
        if options is None:
            return framework
        twist = options
    text = questionary.text(
        "Interlayer spacing in Angstrom (typical COFs: 3.3-3.6):",
        default=str(DEFAULT_INTERLAYER),
        validate=_validate_positive_float,
    ).ask()
    if text is None:
        return framework
    try:
        with console.status("Stacking..."):
            if twist:
                stacked = framework.stack(
                    mode=mode,
                    interlayer=float(text),
                    angle=twist["angle"],
                    angle_tolerance=twist["angle_tolerance"],
                    max_strain=twist["max_strain"],
                )
            else:
                stacked = framework.stack(mode=mode, interlayer=float(text))
    except (StackingError, ValueError) as exc:
        console.print(
            f"[yellow]Stacking failed, keeping the single layer:[/yellow] {exc}"
        )
        return framework
    console.print(f"[green]Stacked[/green] {stacked!r}")
    summary = twist_summary(stacked)
    if summary is not None:
        console.print(f"Commensurate {summary}")
    return stacked


def _twist_options() -> dict[str, float] | None:
    """Angle, snap tolerance and strain for a twisted bilayer; None on cancel.

    The requested angle snaps to the nearest coincidence-site-lattice
    angle of the layer (see ``autografs.twist``); the realized angle and
    strain are reported after stacking.
    """
    angle = questionary.text(
        "Twist angle in degrees (snapped to the nearest commensurate one):",
        default="21.79",
        validate=_validate_float,
    ).ask()
    if angle is None:
        return None
    tolerance = questionary.text(
        "Largest acceptable snap distance in degrees:",
        default="1.0",
        validate=_validate_positive_float,
    ).ask()
    if tolerance is None:
        return None
    strain = questionary.text(
        "Max strain absorbed by the top layer (0 = exactly commensurate):",
        default="0",
        validate=_validate_nonnegative_float,
    ).ask()
    if strain is None:
        return None
    return {
        "angle": float(angle),
        "angle_tolerance": float(tolerance),
        "max_strain": float(strain),
    }


# ----------------------------------------------------------------------
# post-build editing (pure helpers first, prompts below)
# ----------------------------------------------------------------------


def parse_multipliers(text: str) -> tuple[int, int, int]:
    """Parse '2' or '2 2 1' (spaces or commas) into three positive ints."""
    parts = [p for p in re.split(r"[,\s]+", text.strip()) if p]
    if len(parts) == 1:
        parts = parts * 3
    if len(parts) != 3:
        raise ValueError("give one multiplier or three (a b c)")
    a, b, c = (int(p) for p in parts)
    if min(a, b, c) < 1:
        raise ValueError("multipliers must be >= 1")
    return (a, b, c)


def parse_indices(text: str) -> list[int]:
    """Parse comma/space-separated atom indices into a sorted list."""
    parts = [p for p in re.split(r"[,\s]+", text.strip()) if p]
    if not parts:
        raise ValueError("no indices given")
    return sorted({int(p) for p in parts})


def rotatable_slots(framework: Framework) -> list[int]:
    """Placed SBUs with exactly two connection points (rotatable linkers)."""
    anchors = Counter(
        data["slot"]
        for _, data in framework.graph.nodes(data=True)
        if data.get("tag", 0) > 0 and "slot" in data
    )
    return sorted(slot for slot, count in anchors.items() if count == 2)


def _edit_supercell(framework: Framework) -> Framework | None:
    text = questionary.text("Multipliers (one value or 'a b c'):", default="2").ask()
    if text is None:
        return None
    try:
        return framework.supercell(parse_multipliers(text))
    except ValueError as exc:
        console.print(f"[red]Supercell failed:[/red] {exc}")
        return None


def _edit_defects(framework: Framework) -> Framework | None:
    names = sorted(set(framework.slots.values()))
    if not names:
        console.print("[yellow]No placed SBUs to remove.[/yellow]")
        return None
    target = questionary.select("Remove which SBU?", choices=["any"] + names).ask()
    if target is None:
        return None
    fraction_text = questionary.text(
        "Fraction to remove (0-1):",
        default="0.1",
        validate=_validate_positive_float,
    ).ask()
    if fraction_text is None:
        return None
    seed_text = questionary.text("Random seed (empty = unseeded):").ask()
    if seed_text is None:
        return None
    try:
        return framework.defects(
            fraction=float(fraction_text),
            sbu=None if target == "any" else target,
            seed=int(seed_text) if seed_text.strip() else None,
        )
    except ValueError as exc:
        console.print(f"[red]Defect generation failed:[/red] {exc}")
        return None


def _edit_functionalize(framework: Framework) -> Framework | None:
    from pymatgen.core.structure import FunctionalGroups

    symbol = questionary.text("Element to replace:", default="H").ask()
    if symbol is None:
        return None
    sites = framework.functionalizable_sites(symbol=symbol.strip())
    if not sites:
        console.print(f"[yellow]No functionalizable {symbol} sites.[/yellow]")
        return None
    group = questionary.select(
        f"Functional group for {len(sites)} candidate sites:",
        choices=sorted(FunctionalGroups),
    ).ask()
    if group is None:
        return None
    which = questionary.select(
        "Which sites?",
        choices=[f"All {len(sites)} sites", "Enter site indices..."],
    ).ask()
    if which is None:
        return None
    chosen = sites
    if which.startswith("Enter"):
        text = questionary.text(f"Indices (candidates: {sites}):").ask()
        if text is None:
            return None
        try:
            chosen = parse_indices(text)
        except ValueError as exc:
            console.print(f"[red]Bad indices:[/red] {exc}")
            return None
    try:
        return framework.functionalize(chosen, group)
    except ValueError as exc:
        console.print(f"[red]Functionalization failed:[/red] {exc}")
        return None


def _edit_rotate(framework: Framework) -> Framework | None:
    candidates = rotatable_slots(framework)
    if not candidates:
        console.print("[yellow]No 2-connected placed SBU to rotate.[/yellow]")
        return None
    labels = {f"slot {s} ({framework.slots[s]})": s for s in candidates}
    pick = questionary.select("Rotate which linker?", choices=list(labels)).ask()
    if pick is None:
        return None
    angle_text = questionary.text(
        "Angle in degrees:", default="90", validate=_validate_float
    ).ask()
    if angle_text is None:
        return None
    try:
        return framework.rotate(labels[pick], math.radians(float(angle_text)))
    except ValueError as exc:
        console.print(f"[red]Rotation failed:[/red] {exc}")
        return None


def _edit_interpenetrate(framework: Framework) -> Framework | None:
    n_text = questionary.text(
        "Number of interlocked nets:", default="2", validate=_validate_positive_int
    ).ask()
    if n_text is None:
        return None
    try:
        catenated = framework.interpenetrate(n=int(n_text))
        contact = catenated.min_contact()
        console.print(f"Closest contact in the catenated result: {contact:.2f} A")
        return catenated
    except ValueError as exc:
        console.print(f"[red]Interpenetration failed:[/red] {exc}")
        return None


def _edit_relax(framework: Framework) -> Framework | None:
    from autografs.exceptions import RelaxationError

    try:
        with console.status("Relaxing with UFF4MOF via LAMMPS..."):
            relaxed = framework.relax()
        console.print(
            f"[green]Relaxed[/green] {relaxed!r} "
            f"(energy {relaxed.energy:.1f} kcal/mol per cell)"
        )
        return relaxed
    except RelaxationError as exc:
        console.print(f"[red]Relaxation failed:[/red] {exc}")
        return None


def _edit_charges(framework: Framework) -> Framework | None:
    from autografs.charges import CHARGE_METHODS

    methods = sorted(CHARGE_METHODS)
    if not methods:
        console.print("[yellow]No charge scheme is registered.[/yellow]")
        return None
    if len(methods) == 1:
        method: str | None = methods[0]
    else:
        method = questionary.select("Charge scheme:", choices=methods).ask()
    if method is None:
        return None
    try:
        with console.status(f"Assigning {method} charges..."):
            charged = framework.assign_charges(method=method)
    except (ValueError, ArithmeticError) as exc:
        console.print(f"[red]Charge assignment failed:[/red] {exc}")
        return None
    console.print(f"Charges: {charge_summary(charged)}")
    console.print("[dim]CIF export now writes _atom_site_charge (P1).[/dim]")
    return charged


def show_porosity(framework: Framework) -> None:
    """Prompt for a probe and grid, then print the porosity descriptors."""
    probe = questionary.text(
        "Probe radius in Angstrom for the void fraction "
        "(0 = geometric, 1.2 ~ helium, 1.86 ~ nitrogen):",
        default="0",
        validate=_validate_nonnegative_float,
    ).ask()
    if probe is None:
        return
    spacing = questionary.text(
        "Grid spacing in Angstrom (smaller = more accurate, slower):",
        default="0.4",
        validate=_validate_positive_float,
    ).ask()
    if spacing is None:
        return
    try:
        with console.status("Computing porosity descriptors..."):
            values = porosity_descriptors(
                framework, probe_radius=float(probe), spacing=float(spacing)
            )
    except (ValueError, MemoryError) as exc:
        console.print(f"[red]Porosity analysis failed:[/red] {exc}")
        return
    table = Table(title=f"Porosity of {framework.name}", show_header=False)
    table.add_column(style="bold")
    table.add_column(justify="right")
    for label, value in values.items():
        table.add_row(label, f"{value:.3f}")
    console.print(table)


def export_step(framework: Framework, default_name: str) -> None:
    """Edit / export loop: post-build editing and exports until Done.

    Every edit produces a new framework that the loop continues with;
    a failed edit keeps the current one.
    """
    edits = {
        "Make a supercell": _edit_supercell,
        "Add statistical defects": _edit_defects,
        "Functionalize sites": _edit_functionalize,
        "Rotate a placed linker": _edit_rotate,
        "Interpenetrate (catenate)": _edit_interpenetrate,
        "Relax with UFF4MOF": _edit_relax,
        "Assign partial charges": _edit_charges,
    }
    while True:
        action = questionary.select(
            "Edit or export:",
            choices=[
                "Write CIF",
                "Write GULP input (UFF4MOF optimization)",
                "Open in the ASE viewer",
                *edits,
                "Show porosity descriptors",
                "Done",
            ],
        ).ask()
        if action is None or action == "Done":
            return
        if action == "Show porosity descriptors":
            show_porosity(framework)
            continue
        if action in edits:
            edited = edits[action](framework)
            if edited is not None:
                framework = edited
                console.print(f"[green]Now editing[/green] {framework!r}")
            continue
        if action == "Write CIF":
            path = questionary.text("Output path:", default=default_name).ask()
            if not path:
                continue
            try:
                written = framework.write_cif(path)
            except OSError as exc:
                console.print(f"[red]Could not write {path}:[/red] {exc}")
                continue
            console.print(f"Wrote [bold]{written.resolve()}[/bold]")
        elif action.startswith("Write GULP"):
            framework.to_gulp(write_to_file=True)
            console.print(
                f"Wrote [bold]{Path.cwd() / (framework.name + '.gin')}[/bold]"
            )
        else:
            try:
                framework.view()
            except Exception as exc:  # viewer backends fail in many ways
                console.print(f"[yellow]Could not open the viewer:[/yellow] {exc}")


def build_wizard(session: Session) -> None:
    """The main flow: topology -> SBUs -> options -> build -> stack -> export."""
    topology = choose_topology(session)
    if topology is None:
        return
    mappings = choose_sbus(session, topology)
    if mappings is None:
        return
    options = choose_build_options()
    if options is None:
        return
    refine_cell, max_rmsd = options
    result = run_build(session, topology, mappings, refine_cell, max_rmsd)
    if result is None:
        return
    framework, mappings = result
    framework = maybe_stack(framework, topology)
    sbu_names = [sbu if isinstance(sbu, str) else sbu.name for sbu in mappings.values()]
    export_step(framework, default_output_name(topology.name, sbu_names))


def browse_topologies(session: Session) -> None:
    """Inspect topologies: summary plus compatible SBUs per slot type."""
    while True:
        topology = _select_topology(session)
        if topology is None:
            return
        options = session.gen.list_building_units(sieve=topology.name)
        labels = slot_labels(topology)
        table = Table(title="Compatible building units")
        table.add_column("slot type")
        table.add_column("SBUs")
        for slot_type in sorted_slot_types(topology):
            sbus = options.get(slot_type, [])
            table.add_row(
                labels[slot_type], ", ".join(sbus) if sbus else "[red]none[/red]"
            )
        console.print(table)
        if not questionary.confirm("Look at another topology?", default=True).ask():
            return


def browse_sbus(session: Session) -> None:
    """Inspect SBUs: composition, connectivity, compatible net count."""
    names = sorted(session.gen.sbu)
    while True:
        name = _pick_name("SBU name (type to search):", names)
        if name is None:
            return
        sbu = session.gen.sbu[name]
        table = Table(title=f"SBU {name}", show_header=False)
        table.add_column(style="bold")
        table.add_column()
        table.add_row("composition", sbu.atoms.composition.formula)
        table.add_row("connection points", str(connectivity(sbu)))
        table.add_row("dummy point group", sbu.pointgroup)
        console.print(table)
        with console.status("Sieving the topology library (slow the first time)..."):
            compatible = session.gen.list_topologies(sieve=name)
        console.print(
            f"Fits [bold]{len(compatible)}[/bold] of "
            f"{len(session.gen.topologies)} topologies."
        )
        if not questionary.confirm("Look at another SBU?", default=True).ask():
            return


def batch_build(session: Session) -> None:
    """Minimal front-end for Autografs.build_all: subset, cap, export."""
    text = questionary.text(
        "Topologies to attempt (comma-separated, empty = all):"
    ).ask()
    if text is None:
        return
    subset = [name.strip() for name in text.split(",") if name.strip()] or None
    if subset:
        unknown = [name for name in subset if name not in session.gen.topologies]
        if unknown:
            console.print(f"[red]Unknown topologies:[/red] {', '.join(unknown)}")
            return
    per_topology = questionary.text(
        "Max SBU combinations per topology (-1 = no cap):",
        default="5",
        validate=_validate_combination_cap,
    ).ask()
    if per_topology is None:
        return
    max_rmsd = _pick_max_rmsd()
    if isinstance(max_rmsd, _Cancelled):
        return
    outdir = questionary.text("Output directory:", default="frameworks").ask()
    if outdir is None:
        return
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # build_all reports its own tqdm progress; no spinner around it
    frameworks = session.gen.build_all(
        topology_subset=subset,
        max_per_topology=int(per_topology),
        max_rmsd=max_rmsd,
        n_jobs=1,
    )
    if not frameworks:
        console.print("[yellow]No structure could be built.[/yellow]")
        return
    table = Table(title=f"{len(frameworks)} structures written to {outdir}")
    table.add_column("topology")
    table.add_column("formula")
    table.add_column("file")
    for i, framework in enumerate(frameworks):
        # frameworks are named after their topology alone; the counter
        # keeps different SBU combinations from overwriting each other
        path = outdir / f"{framework.name}_{i}.cif"
        framework.write_cif(path)
        table.add_row(framework.name, framework.formula, str(path))
    console.print(table)


def deconstruct_wizard(session: Session) -> None:
    """Deconstruct a CIF into SBUs + net, then optionally harvest them."""
    from autografs import AutografsError

    path = questionary.path("Structure file (CIF or anything pymatgen reads):").ask()
    if not path:
        return
    if not Path(path).is_file():
        console.print(f"[red]No such file:[/red] {path}")
        return
    try:
        with console.status(f"Deconstructing {Path(path).name}..."):
            result = session.gen.deconstruct(path)
    except AutografsError as exc:
        # metal-free, rod, disordered, molecular crystal: expected refusals
        console.print(f"[yellow]Could not deconstruct:[/yellow] {exc}")
        return
    except (OSError, ValueError) as exc:
        console.print(f"[red]Could not read the structure:[/red] {exc}")
        return

    net = ", ".join(result.net_candidates) if result.net_candidates else "unidentified"
    tiers = {nets.tier for nets in result.subframework_nets if nets}
    if result.net_candidates and "contracted" in tiers:
        net += "  (contracted-tier match)"
    if result.n_periodic_components > 1:
        net += f"  ({result.n_periodic_components}-fold interpenetrated)"
    console.print(f"\n[bold]Net:[/bold] {net}")
    if result.guest_formulas:
        console.print(
            f"[dim]Removed guests:[/dim] {', '.join(sorted(set(result.guest_formulas)))}"
        )

    table = Table(title="Building units")
    table.add_column("fragment")
    table.add_column("kind")
    table.add_column("connections", justify="right")
    table.add_column("count", justify="right")
    counts = Counter(unit.name for unit in result.units)
    kinds = {unit.name: unit.kind for unit in result.units}
    conns = {unit.name: unit.n_connections for unit in result.units}
    for name in sorted(counts):
        table.add_row(name, kinds[name], str(conns[name]), str(counts[name]))
    console.print(table)

    building_units = {
        name: fragment
        for name, fragment in result.fragments.items()
        if kinds.get(name) in ("node", "linker")
    }
    if not building_units:
        return
    if questionary.confirm(
        f"Add these {len(building_units)} building units to the session library "
        "for building?",
        default=False,
    ).ask():
        session.gen.sbu.update(building_units)
        console.print(
            f"[green]Added[/green] {', '.join(sorted(building_units))} - "
            "now selectable when building."
        )
    if questionary.confirm(
        "Write the building units to an XYZ file?", default=True
    ).ask():
        default_name = f"{Path(path).stem}_sbus.xyz"
        out = questionary.text("Output path:", default=default_name).ask()
        if out:
            from autografs.deconstruct import write_fragments_xyz

            written = write_fragments_xyz(building_units, out)
            console.print(f"[green]Wrote[/green] {written}")


def harvest_wizard(session: Session) -> None:
    """Batch-harvest a directory of CIFs into SBU and rod libraries."""
    directory = questionary.path(
        "Directory of CIF files to harvest:", only_directories=True
    ).ask()
    if not directory:
        return
    folder = Path(directory)
    if not folder.is_dir():
        console.print(f"[red]No such directory:[/red] {directory}")
        return
    n_cifs = len(sorted(folder.glob("*.cif")))
    if not n_cifs:
        console.print(f"[yellow]No .cif files in[/yellow] {folder}")
        return
    with console.status(f"Harvesting {n_cifs} structures (one deconstruction each)..."):
        result = session.gen.harvest(folder)
    for table in harvest_tables(result):
        console.print(table)

    units = result.building_units
    if (
        units
        and questionary.confirm(
            f"Add these {len(units)} building units to the session library for "
            "building?",
            default=False,
        ).ask()
    ):
        session.gen.sbu.update(units)
        console.print(f"[green]Added[/green] {len(units)} building units.")
    if result.rods:
        session.rods.update(result.rods)
        console.print(
            f"{len(result.rods)} rod(s) are now offered by "
            "[bold]Build a rod framework[/bold]."
        )
    stem = re.sub(r"[^\w.-]", "_", folder.resolve().name) or "harvest"
    if (
        units
        and questionary.confirm(
            "Write the building units to an XYZ file?", default=True
        ).ask()
    ):
        out = questionary.text("Output path:", default=f"{stem}_sbus.xyz").ask()
        if out:
            try:
                console.print(f"[green]Wrote[/green] {result.write_xyz(out)}")
            except OSError as exc:
                console.print(f"[red]Could not write {out}:[/red] {exc}")
    if (
        result.rods
        and questionary.confirm(
            "Write the rods to a JSON file (reload with Build a rod framework)?",
            default=True,
        ).ask()
    ):
        out = questionary.text("Output path:", default=f"{stem}_rods.json").ask()
        if out:
            try:
                console.print(f"[green]Wrote[/green] {result.write_rods(out)}")
            except OSError as exc:
                console.print(f"[red]Could not write {out}:[/red] {exc}")


def _choose_rod(session: Session) -> tuple[str, RodFragment] | None:
    """Pick a rod from this session's harvest or a rods JSON file."""
    from autografs.rods import load_rods

    source = "file"
    if session.rods:
        source = questionary.select(
            "Which rod library?",
            choices=[
                questionary.Choice(
                    f"Rods harvested this session ({len(session.rods)})",
                    value="session",
                ),
                questionary.Choice("Load a rods JSON file...", value="file"),
            ],
        ).ask()
        if source is None:
            return None
    if source == "session":
        rods = session.rods
    else:
        path = questionary.path(
            "Rods JSON file (written by a harvest, .json or .json.gz):"
        ).ask()
        if not path:
            return None
        try:
            rods = load_rods(path)
        except (OSError, ValueError, KeyError) as exc:
            console.print(f"[red]Could not load rods from {path}:[/red] {exc}")
            return None
        if not rods:
            console.print(f"[yellow]{path} holds no rods.[/yellow]")
            return None
        session.rods.update(rods)
    names = sorted(rods)
    pick = questionary.select(
        "Rod:",
        choices=[questionary.Choice(rod_label(n, rods[n]), value=n) for n in names],
    ).ask()
    if pick is None:
        return None
    return pick, rods[pick]


def rod_build_wizard(session: Session) -> None:
    """Rod framework flow: rod -> compatible net -> linker -> build_rod."""
    from autografs import AutografsError

    picked = _choose_rod(session)
    if picked is None:
        return
    rod_name, rod = picked
    names = filter_topology_names(session)
    if names is None:
        return
    with console.status(
        f"Checking {len(names)} nets for a run that can host {rod_name} "
        "(slow on the full library)..."
    ):
        compatible = rod_compatible_topologies(session.gen.topologies, names, rod)
    if not compatible:
        console.print(
            f"[yellow]No 3D net among the {len(names)} filtered has a slot run "
            f"this rod's screw fits.[/yellow]"
        )
        return
    console.print(f"{len(compatible)} compatible net(s).")
    if len(compatible) <= MAX_SELECT_CHOICES:
        topo_name = questionary.select("Topology:", choices=compatible).ask()
    else:
        topo_name = _pick_name("Topology name (type to search):", compatible)
    if topo_name is None:
        return
    topology = session.gen.topologies[topo_name]
    console.print(topology_summary_table(topology))
    linkers = sorted(
        name for name, sbu in session.gen.sbu.items() if connectivity(sbu) >= 2
    )
    message = "Linker SBU for every slot off the rod's run:"
    if len(linkers) <= MAX_SELECT_CHOICES:
        linker = questionary.select(message, choices=linkers).ask()
    else:
        linker = _pick_name(f"{message} (type to search)", linkers)
    if linker is None:
        return
    verify = questionary.confirm(
        "Verify the result realizes the blueprint net?", default=False
    ).ask()
    if verify is None:
        return
    try:
        with console.status(f"Building {rod_name} on {topo_name}..."):
            framework = session.gen.build_rod(
                topology, rod, linker, verify_net=bool(verify)
            )
    except (AutografsError, ValueError) as exc:
        console.print(f"[red]Rod build failed:[/red] {exc}")
        return
    console.print(f"[green]Built[/green] {framework!r}")
    export_step(framework, default_output_name(topo_name, [rod_name, linker]))


def main_menu(session: Session) -> None:
    while True:
        choice = questionary.select(
            "What would you like to do?",
            choices=[
                "Build a structure",
                "Build a rod framework (harvested rod + linker)",
                "Deconstruct a structure (CIF to SBUs + net)",
                "Harvest a directory of CIFs (SBU + rod libraries)",
                "Browse topologies",
                "Browse building units",
                "Batch build (all compatible combinations)",
                "Quit",
            ],
        ).ask()
        if choice is None or choice == "Quit":
            return
        if choice == "Build a structure":
            build_wizard(session)
        elif choice.startswith("Build a rod"):
            rod_build_wizard(session)
        elif choice.startswith("Harvest"):
            harvest_wizard(session)
        elif choice.startswith("Deconstruct"):
            deconstruct_wizard(session)
        elif choice == "Browse topologies":
            browse_topologies(session)
        elif choice == "Browse building units":
            browse_sbus(session)
        else:
            batch_build(session)


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("AuToGraFS")
    except PackageNotFoundError:
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    """Console entry point: autografs."""
    parser = argparse.ArgumentParser(
        prog="autografs",
        description="Interactively generate MOF and COF structures.",
    )
    parser.add_argument(
        "--xyz",
        type=str,
        default=None,
        help="XYZ file with custom SBUs; same-name entries override defaults.",
    )
    parser.add_argument(
        "--topofile",
        type=str,
        default=None,
        help=(
            "topology library (.json / .json.gz / legacy .pkl); "
            "defaults to the packaged RCSR library."
        ),
    )
    parser.add_argument("--version", action="version", version=_version())
    args = parser.parse_args(argv)
    # the wizard narrates through prompts; keep library logging quiet
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    session = Session(xyzfile=args.xyz, topofile=args.topofile)
    console.print("[bold]AuToGraFS[/bold] - interactive framework generator")
    try:
        main_menu(session)
    except (KeyboardInterrupt, EOFError):
        console.print()
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
