"""Auto-fit governor for the i-SURFV resolvent post-pass.

The dominant per-energy-chunk allocation is **four bands** (``lower_3d``,
``diag_3d``, ``upper_3d``, ``rhs_chunk``), each shaped ``(B, nb, Nr)``
complex128:

    bands_bytes(B) = 4 * B * nb * Nr * 16

plus a 1 GiB headroom for persistent state (``phi``, ``rhs``, ``g_at_Rl``,
``gp_at_Rl``, ``h0`` band tuples, op scratch, cuSPARSE/RawKernel workspace).

The governor halves ``B`` until the closed-form fits ``free_vram_bytes``.
Hard floor is 1 (single-energy solves are still valid, just slow); soft
floor is 4 (below this batched-GEMM arithmetic intensity drops
appreciably).

This is a *proactive* governor. A reactive halving-on-OOM loop is kept
downstream as a safety net for allocator fragmentation, op scratch, and
other transients a closed-form estimate cannot see.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Optional

log = logging.getLogger(__name__)


CHUNK_SIZE_SOFT_FLOOR = 4    # below this, batched tri solve loses intensity
CHUNK_SIZE_HARD_FLOOR = 1    # cannot subdivide further; single-energy solves
HEADROOM_BYTES = 1 * 1024**3  # 1 GiB persistent state + transients
MAX_CHUNK_CELLS = 2**31      # 32-bit indexing ceiling of both tridiag backends


class IsurfvOutOfMemoryError(MemoryError):
    """Raised when the governor cannot fit i-SURFV in the VRAM budget."""


@dataclasses.dataclass(frozen=True)
class IsurfvConfig:
    """Resolved i-SURFV runtime parameters.

    Returned by :func:`autofit_isurfv` and written to
    ``isurfv_runtime.json`` for post-hoc audit.
    """

    chunk_size: int
    peak_bytes_estimate: int
    notes: list[str]

    def to_json_dict(self) -> dict:
        return {
            "chunk_size": int(self.chunk_size),
            "peak_bytes_estimate": int(self.peak_bytes_estimate),
            "notes": list(self.notes),
        }


def estimate_isurfv_peak_bytes(
    *,
    chunk_size: int,
    nb: int,
    Nr: int,
) -> int:
    """Closed-form upper bound on GPU memory during one resolvent solve chunk.

    The four batched tridiagonal bands (``lower_3d``, ``diag_3d``,
    ``upper_3d``, ``rhs_chunk``) dominate at production geometries; smaller
    persistent state (``phi``, ``rhs``, ``g_at_Rl``, ``gp_at_Rl``, h0
    bands) is folded into the 1 GiB headroom pad.
    """
    chunk_size = int(chunk_size)
    nb = int(nb)
    Nr = int(Nr)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if nb < 1:
        raise ValueError(f"nb must be >= 1, got {nb}")
    if Nr < 1:
        raise ValueError(f"Nr must be >= 1, got {Nr}")
    c128 = 16
    bands_bytes = 4 * chunk_size * nb * Nr * c128
    return bands_bytes + HEADROOM_BYTES


def autofit_isurfv(
    *,
    requested_chunk_size: int,
    nb: int,
    Nr: int,
    free_vram_bytes: int,
) -> IsurfvConfig:
    """Pick the largest ``chunk_size`` that fits the budget.

    Requested value acts as an upper bound — governor only shrinks.
    Reduction: halve ``chunk_size`` until the closed-form fits (and the chunk
    stays under the ``2**31``-cell 32-bit indexing ceiling of the tridiagonal
    backends) or the hard floor (1) is reached. If still over budget at the
    floor, raise :class:`IsurfvOutOfMemoryError`.
    """
    requested = int(requested_chunk_size)
    if requested < 1:
        raise ValueError(
            f"requested_chunk_size must be >= 1, got {requested}"
        )
    cs = requested
    notes: list[str] = []
    soft_floor_logged = False

    def fits(_cs):
        # Both tridiagonal backends index the chunk in 32 bits (raw kernel
        # offsets; cuSPARSE gtsv2's 2**31-element size query), so cell
        # count is a hard ceiling on top of the byte budget.
        if _cs * int(nb) * int(Nr) >= MAX_CHUNK_CELLS:
            return False
        return estimate_isurfv_peak_bytes(
            chunk_size=_cs, nb=nb, Nr=Nr,
        ) <= free_vram_bytes

    while cs > CHUNK_SIZE_HARD_FLOOR and not fits(cs):
        cs_new = max(CHUNK_SIZE_HARD_FLOOR, cs // 2)
        notes.append(
            f"chunk_size reduced {cs} -> {cs_new} (resolvent band pressure)"
        )
        cs = cs_new
        if cs < CHUNK_SIZE_SOFT_FLOOR and not soft_floor_logged:
            notes.append(
                f"chunk_size now below soft floor {CHUNK_SIZE_SOFT_FLOOR}; "
                "expect reduced batched-tridiag throughput"
            )
            soft_floor_logged = True

    if not fits(cs):
        peak = estimate_isurfv_peak_bytes(chunk_size=cs, nb=nb, Nr=Nr)
        raise IsurfvOutOfMemoryError(
            f"i-SURFV cannot fit at the governor floor "
            f"(chunk_size={cs}): projected peak "
            f"{peak / 1024**3:.2f} GB > {free_vram_bytes / 1024**3:.2f} GB free. "
            f"Notes: {notes}"
        )

    peak = estimate_isurfv_peak_bytes(chunk_size=cs, nb=nb, Nr=Nr)
    return IsurfvConfig(
        chunk_size=cs, peak_bytes_estimate=peak, notes=notes,
    )
