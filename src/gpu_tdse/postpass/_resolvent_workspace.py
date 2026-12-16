"""Persistent scratch for the i-SURFV chunked resolvent solve.

Tries to fit ``B = requested_B`` on construction; on
``cupy.cuda.memory.OutOfMemoryError`` halves ``B`` and retries until
``B=1``. The outer retry loop in ``isurfv.py`` remains as a safety net
for the bracket assembly (post-solve).
"""

from __future__ import annotations

import logging

import cupy as cp

log = logging.getLogger(__name__)


class ResolventWorkspace:
    """Numerov tridiagonal-band scratch reused across energy chunks.

    Buffers are allocated once in ``(B, nb, Nr)`` layout; ``for_chunk``
    returns views narrowed along axis 0 and the matching flat
    ``(B*nb, Nr)`` views the tridiagonal kernels operate on.
    """

    def __init__(self, *, requested_B: int, nb: int, Nr: int, dtype=cp.complex128):
        requested_B = int(requested_B)
        if requested_B < 1:
            raise ValueError(f"requested_B must be >= 1, got {requested_B}")
        if int(nb) < 1 or int(Nr) < 1:
            raise ValueError(f"nb={nb} and Nr={Nr} must both be >= 1")
        nb = int(nb)
        Nr = int(Nr)
        B = requested_B
        while True:
            try:
                self.lower_3d = cp.empty((B, nb, Nr), dtype=dtype)
                self.diag_3d = cp.empty_like(self.lower_3d)
                self.upper_3d = cp.empty_like(self.lower_3d)
                self.rhs_chunk_3d = cp.empty_like(self.lower_3d)
                self.B = B
                self.nb = nb
                self.Nr = Nr
                if B != requested_B:
                    log.warning(
                        "ResolventWorkspace: halved B from %d to %d due to OOM",
                        requested_B,
                        B,
                    )
                return
            except cp.cuda.memory.OutOfMemoryError:
                for attr in ("lower_3d", "diag_3d", "upper_3d", "rhs_chunk_3d"):
                    if hasattr(self, attr):
                        delattr(self, attr)
                cp.get_default_memory_pool().free_all_blocks()
                if B == 1:
                    raise
                B = max(1, B // 2)

    def for_chunk(self, B: int):
        """Return ``(lower_3d, diag_3d, upper_3d, lower_flat, diag_flat,
        upper_flat, rhs_chunk_3d, rhs_chunk_flat)`` views for a chunk of
        size ``B``.

        Raises ``ValueError`` if ``B`` exceeds the resident workspace
        capacity (``self.B``).
        """
        B = int(B)
        if B < 1:
            raise ValueError(f"chunk size must be >= 1, got {B}")
        if B > self.B:
            raise ValueError(f"chunk size {B} exceeds workspace.B={self.B}")
        lower_view = self.lower_3d[:B]
        diag_view = self.diag_3d[:B]
        upper_view = self.upper_3d[:B]
        rhs_view = self.rhs_chunk_3d[:B]
        # Flat (B*nb, Nr) views the tridiagonal kernels operate on.
        # Views are guaranteed contiguous because the leading slice keeps
        # the inner ``(nb, Nr)`` stride pattern intact.
        lower_flat = lower_view.reshape(B * self.nb, self.Nr)
        diag_flat = diag_view.reshape(B * self.nb, self.Nr)
        upper_flat = upper_view.reshape(B * self.nb, self.Nr)
        rhs_flat = rhs_view.reshape(B * self.nb, self.Nr)
        return (
            lower_view,
            diag_view,
            upper_view,
            lower_flat,
            diag_flat,
            upper_flat,
            rhs_view,
            rhs_flat,
        )
