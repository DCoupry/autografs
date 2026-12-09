"""Typed exceptions for AuToGraFS.

Using dedicated exception classes lets callers distinguish expected
generation failures (an SBU that does not fit a slot) from genuine
bugs, instead of relying on asserts or blanket exception handlers.
"""

from __future__ import annotations


class AutografsError(Exception):
    """Base class for all AuToGraFS errors."""


class AlignmentError(AutografsError):
    """Raised when aligning SBUs onto topology slots exceeds tolerance."""


class TopologyExtractionError(AutografsError):
    """Raised when a net cannot be converted into an AuToGraFS topology."""


class StackingError(AutografsError):
    """Raised when a framework cannot be stacked as 2D layers."""


class OverlapError(AutografsError):
    """Raised when a built framework has non-bonded atoms closer than
    the requested minimum distance (overlapping or interpenetrating
    output)."""


class NetMismatchError(AutografsError):
    """Raised when a built framework's quotient graph does not realize
    the blueprint topology (mis-paired anchors or a bond through the
    wrong periodic image)."""


class DeconstructionError(AutografsError):
    """Raised when a structure cannot be deconstructed into building
    units (no metal atoms, disordered input, or rod-like/polymeric
    units that have no molecular fragment representation)."""


class RelaxationError(AutografsError):
    """Raised when the optional LAMMPS relaxation backend is missing
    or a framework cannot be relaxed."""


class ValidationError(AutografsError):
    """Raised by ``build(..., strict=True)`` when a built framework
    fails a post-build check that has no more specific exception -
    free (0-periodic) molecules, or coincident atoms. Closure and
    overlap keep raising AlignmentError and OverlapError so existing
    handlers still catch them."""


class MissingLibraryError(AutografsError, FileNotFoundError):
    """No topology library is installed on this machine.

    The wheel ships no third-party net data; ``autografs-topologies``
    fetches and converts it locally after the source's terms are
    accepted. Also a ``FileNotFoundError`` so generic handlers catch it.
    """
