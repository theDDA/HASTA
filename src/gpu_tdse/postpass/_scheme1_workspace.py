"""Persistent scratch for ``tsurff_amplitude_scheme1``.

Shapes pinned by ``(chunk_k, N_t, L, n_i2)`` at construction. The Volkov
phase/window buffers (``phase``, ``w``, ``wA``) and the partial-``l``
intermediates are complex128 throughout, matching the fused phase
RawKernel's ``cuDoubleComplex`` output.

The three GEMM outputs (``I3``, ``I4``, ``I2``) support an opt-in
``gemm_dtype`` (default ``complex128``); setting it to ``complex64``
switches the dominant cuBLAS call to ``cgemm`` for the
``--postpass-precision c64`` mode, trading accuracy for throughput. The
c64 operands are cast from the c128 ``w``/``wA`` into dedicated
``w_c64``/``wA_c64`` scratch so both precisions reuse the same
phase-kernel output; the ``gemm_dtype=complex128`` path is unaffected.

Replaces the per-``(j_th, k0)`` allocations with views into pre-sized
device buffers; :meth:`for_chunk` narrows them for the partial-tail case.
Companion to ``_resolvent_workspace.ResolventWorkspace`` (i-SURFV), with
an intentionally similar public API.
"""
from __future__ import annotations


class Scheme1Workspace:
    """Pre-allocated buffers reused across ``(j_th, k0)`` iterations.

    Construction takes the *maximum* shapes; :meth:`for_chunk(B)` returns
    narrowed views for the partial-tail case where ``B < chunk_k``.

    Phase/window buffers are C-contiguous complex128 for the fused phase
    RawKernel. The GEMM outputs (``I3``/``I4``/``I2``) and c64 scratch use
    ``gemm_dtype`` so ``xp.matmul(..., out=...)`` writes directly into
    them.
    """

    def __init__(
        self, xp, *, chunk_k: int, N_t: int, L: int, n_i2: int, gemm_dtype=None
    ):
        chunk_k = int(chunk_k)
        N_t = int(N_t)
        L = int(L)
        n_i2 = int(n_i2)
        if chunk_k < 1:
            raise ValueError(f"chunk_k must be >= 1, got {chunk_k}")
        if N_t < 1:
            raise ValueError(f"N_t must be >= 1, got {N_t}")
        if L < 1:
            raise ValueError(f"L must be >= 1, got {L}")
        if n_i2 < 1:
            raise ValueError(f"n_i2 must be >= 1, got {n_i2}")
        self.xp = xp
        self.chunk_k = chunk_k
        self.N_t = N_t
        self.L = L
        self.n_i2 = n_i2
        if gemm_dtype is None:
            gemm_dtype = xp.complex128
        gemm_dtype = xp.dtype(gemm_dtype)
        if gemm_dtype not in (xp.dtype(xp.complex64), xp.dtype(xp.complex128)):
            raise ValueError(
                f"gemm_dtype must be complex64 or complex128, got {gemm_dtype}"
            )
        self.gemm_dtype = gemm_dtype
        self._c64_gemm = gemm_dtype == xp.dtype(xp.complex64)
        # Volkov phase + window-weighted source buffers; complex128
        # unconditionally (fused phase kernel emits cuDoubleComplex).
        # `.phase` is unused on the CuPy path (folded into
        # scheme1_phase_window_apply) but kept for a uniform workspace
        # shape across xp dispatch.
        self.phase = xp.empty((chunk_k, N_t), dtype=xp.complex128)
        self.w = xp.empty((chunk_k, N_t), dtype=xp.complex128)
        self.wA = xp.empty((chunk_k, N_t), dtype=xp.complex128)
        # c64 GEMM-operand scratch (only allocated for the c64 path). The
        # c128 ``w`` / ``wA`` are cast into these just before the matmul.
        if self._c64_gemm:
            self.w_c64 = xp.empty((chunk_k, N_t), dtype=xp.complex64)
            self.wA_c64 = xp.empty((chunk_k, N_t), dtype=xp.complex64)
        else:
            self.w_c64 = None
            self.wA_c64 = None
        # Three matmul outputs (contiguous so ``out=`` works), in gemm_dtype.
        self.I3 = xp.empty((chunk_k, L), dtype=gemm_dtype)
        self.I4 = xp.empty((chunk_k, L), dtype=gemm_dtype)
        self.I2 = xp.empty((chunk_k, n_i2), dtype=gemm_dtype)
        # Upcast targets for the c64 GEMM outputs (so downstream stays c128).
        if self._c64_gemm:
            self.I3_c128 = xp.empty((chunk_k, L), dtype=xp.complex128)
            self.I4_c128 = xp.empty((chunk_k, L), dtype=xp.complex128)
            self.I2_c128 = xp.empty((chunk_k, n_i2), dtype=xp.complex128)
        else:
            self.I3_c128 = None
            self.I4_c128 = None
            self.I2_c128 = None
        # Partial-l intermediates (always complex128).
        self.kin_l = xp.empty((chunk_k, L), dtype=xp.complex128)
        self.cross1_l = xp.empty((chunk_k, L), dtype=xp.complex128)
        self.cross2_l = xp.empty((chunk_k, L), dtype=xp.complex128)
        self.b_l = xp.empty((chunk_k, L), dtype=xp.complex128)

    def for_chunk(self, B: int):
        """Return narrowed views for a chunk of size ``B <= chunk_k``.

        Returns the tuple
        ``(phase, w, wA, I3, I4, I2, kin_l, cross1_l, cross2_l, b_l)``
        with leading axis sliced to ``[:B]``. The returned views share
        storage with the workspace buffers — no copy is made.

        For the c128 GEMM path the ``I3`` / ``I4`` / ``I2`` views are the
        complex128 matmul outputs consumed directly downstream. For the
        c64 GEMM path the caller fetches the c64 operand / output scratch
        via :meth:`gemm_scratch_for_chunk`.
        """
        B = int(B)
        if B < 1:
            raise ValueError(f"chunk size {B} must be positive")
        if B > self.chunk_k:
            raise ValueError(f"chunk size {B} exceeds workspace.chunk_k={self.chunk_k}")
        return (
            self.phase[:B],
            self.w[:B],
            self.wA[:B],
            self.I3[:B],
            self.I4[:B],
            self.I2[:B],
            self.kin_l[:B],
            self.cross1_l[:B],
            self.cross2_l[:B],
            self.b_l[:B],
        )

    def gemm_scratch_for_chunk(self, B: int):
        """Return narrowed c64 GEMM scratch views for a chunk of size ``B``.

        Returns ``(w_c64, wA_c64, I3_c128, I4_c128, I2_c128)`` views, or
        raises if the workspace was built with the c128 GEMM dtype.
        """
        if not self._c64_gemm:
            raise RuntimeError(
                "gemm_scratch_for_chunk is only valid for the complex64 GEMM path"
            )
        B = int(B)
        if B < 1:
            raise ValueError(f"chunk size {B} must be positive")
        if B > self.chunk_k:
            raise ValueError(f"chunk size {B} exceeds workspace.chunk_k={self.chunk_k}")
        return (
            self.w_c64[:B],
            self.wA_c64[:B],
            self.I3_c128[:B],
            self.I4_c128[:B],
            self.I2_c128[:B],
        )
