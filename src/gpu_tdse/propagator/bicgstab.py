"""Preconditioned BiCGSTAB for complex linear systems.

* All three inner-loop divisions (``rho / rho_prev``, ``rho / <r0, v>``,
  ``<t, s> / <t, t>``) use device-side safe divides backed by ``cp.where``,
  so a near-zero denominator yields a bounded (junk) value rather than NaN
  propagating through the rest of a K-batch.
* Breakdown events are accumulated on device in ``cp.int32`` counters and
  read back only at the batched sync point.
* Host syncs are minimised to ``2 + ceil(maxiter / K) + restarts`` per solve.
* On detected ``rho`` breakdown the iteration restarts: recomputes the
  residual, resets the shadow vector ``r0_hat``, and zeroes the search
  direction.

Reference: NVIDIA "Incomplete-LU and Cholesky Preconditioned Iterative
Methods" whitepaper, Algorithm 2.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import cupy as cp

try:
    from cupy_backends.cuda.libs import cublas as _cublas
except Exception:  # pragma: no cover - exercised only on unusual CuPy builds.
    _cublas = None

from gpu_tdse.propagator._bicgstab_kernels import (
    fused_beta_rawkernel as _fused_beta_rawkernel,
    omega_rawkernel as _omega_rawkernel,
    safe_div_rawkernel as _safe_div_rawkernel,
    threshold_init_rawkernel as _threshold_init_rawkernel,
)
from gpu_tdse.propagator._reduction_kernels import (
    STAGE1_MAX_BLOCKS,
    dot_into_c64,
    dot_into_c128,
    fused_dot_sqnorm_into,
    fused_dot_sqnorm_into_c64,
    sqnorm_into_c64,
    sqnorm_into_c128,
)


# ----------------------------------------------------------------------------
# Constants and configuration
# ----------------------------------------------------------------------------

# Floor below which a complex denominator is considered "zero" and the safe
# divide kicks in. Chosen well above complex128 underflow but well below any
# physically meaningful BiCGSTAB scalar.
_ZERO_FLOOR: float = 1e-30

# Tiny positive used inside cp.maximum to avoid divide-by-zero in cp.where
# branches that are never selected at runtime (compiled but not used).
_TINY: float = 1e-300
_CUBLAS_DEVICE_POINTER_MODE_ACTIVE = False
# cuBLAS device-pointer-mode reductions: an unproven perf experiment, kept
# OFF. A code constant (not an env var) — flip to True only with
# telemetry-backed evidence.
_CUBLAS_REDUCTIONS_OPT_IN = False


# ----------------------------------------------------------------------------
# BiCGSTAB return record
# ----------------------------------------------------------------------------

@dataclass
class BiCGSTABInfo:
    """Per-step BiCGSTAB diagnostic record."""

    iters: int
    converged: bool
    final_residual: float
    initial_residual: float
    restarts: int
    omega_breakdowns: int
    nan_detected: bool
    rho_breakdown_events: int = 0


@dataclass
class BiCGSTABWorkspace:
    """Persistent device buffers for one BiCGSTAB problem shape."""

    shape: tuple[int, ...]
    dtype: cp.dtype
    r: cp.ndarray
    r0_hat: cp.ndarray
    p: cp.ndarray
    v: cp.ndarray
    x: cp.ndarray
    y: cp.ndarray
    s: cp.ndarray
    z: cp.ndarray
    # `t` doubles as the preamble/restart `A*x` buffer. Lifetime is
    # non-overlapping: the preamble at the top of `bicgstab_solve_into`
    # writes `t = A*x0` and immediately consumes it as `r = b - t`; from
    # then on `t` is overwritten each iter by the `matvec_into(z, t)` call.
    # On restart the same pattern re-applies.
    t: cp.ndarray
    rho: cp.ndarray
    rho_prev: cp.ndarray
    alpha: cp.ndarray
    omega: cp.ndarray
    beta: cp.ndarray
    beta_q1: cp.ndarray
    beta_q2: cp.ndarray
    r0v: cp.ndarray
    ts: cp.ndarray
    tt: cp.ndarray
    b_sqnorm: cp.ndarray
    r_sqnorm: cp.ndarray
    rho_abs_sq: cp.ndarray
    status: cp.ndarray
    rho_bd: cp.ndarray
    omega_bd: cp.ndarray
    aux_bd: cp.ndarray
    fast_reductions_enabled: bool = False
    reduction_partials: cp.ndarray = field(default=None)  # type: ignore[assignment]
    cn: object | None = None
    # b_buf: persistent slot for the propagator's CN rhs (b vector).
    # Replaces the per-step `cp.empty_like(...)` allocation done by the
    # legacy `system.rhs()` call. Cannot alias `t` because the preamble
    # writes `t = A*x0` and immediately reads `b` (i.e. `r = b - t`);
    # aliasing `b` with `t` would clobber `b` before the subtract.
    b_buf: cp.ndarray = field(default=None)  # type: ignore[assignment]
    # Persistent device-scalar `1.0` of the workspace dtype, used to reset
    # rho_prev / alpha / omega at solve start and on restart. Replaces the
    # transient `cp.asarray(1.0, dtype=dtype)` allocations that fired 5-6
    # times per BiCGSTAB solve.
    one_dtype: cp.ndarray = field(default=None)  # type: ignore[assignment]
    # Dtype of the BiCGSTAB scalar buffers. Equals ``dtype`` (vector dtype) in
    # the c128 and c64-full paths; complex128 in the c64-mixed-reduce path
    # (vectors c64, scalars c128) so the fused single-launch scalar RawKernels
    # fire. Recorded so ``check`` can validate it survives a reuse.
    scalar_dtype: cp.dtype = field(default=None)  # type: ignore[assignment]

    # Device-resident convergence and rho-breakdown thresholds.
    threshold_sq: cp.ndarray = field(default=None)  # type: ignore[assignment]
    bd_thresh_sq: cp.ndarray = field(default=None)  # type: ignore[assignment]

    @classmethod
    def for_like(
        cls, b: cp.ndarray, *, c128_scalars: bool = False
    ) -> "BiCGSTABWorkspace":
        """Build a workspace whose vectors match ``b.dtype``.

        With ``c128_scalars`` the BiCGSTAB *scalar* buffers
        (``rho``/``rho_prev``/``alpha``/``omega``/``beta``/``beta_q1``/
        ``beta_q2``/``r0v``/``ts``/``one_dtype``) are forced to complex128
        while the *vectors* stay ``b.dtype`` (complex64 in the
        ``c64-mixed-reduce`` path). This makes the fused single-launch scalar
        RawKernels (``_fused_beta_calc`` / ``_safe_div_with_breakdown_count``
        / ``_omega_zero_on_breakdown``) fire instead of the ~10-launch
        ``cp.where`` fallback, and is consistent with the mixed-reduce
        reductions (which already accumulate ``ts`` in c128 / ``tt`` in
        float64). When ``b.dtype`` is already complex128, ``c128_scalars`` is
        a no-op (scalars == vectors == c128, byte-identical to the default
        path).
        """
        dtype = b.dtype
        shape = tuple(b.shape)
        # Scalar dtype: c128 when requested (and vectors are c64), else == vectors.
        scalar_dtype = cp.complex128 if c128_scalars else dtype

        def vec() -> cp.ndarray:
            return cp.empty(shape, dtype=dtype)

        def scalar() -> cp.ndarray:
            return cp.empty((), dtype=scalar_dtype)

        return cls(
            shape=shape,
            dtype=dtype,
            r=vec(),
            r0_hat=vec(),
            p=vec(),
            v=vec(),
            x=vec(),
            y=vec(),
            s=vec(),
            z=vec(),
            t=vec(),
            rho=scalar(),
            rho_prev=scalar(),
            alpha=scalar(),
            omega=scalar(),
            beta=scalar(),
            beta_q1=scalar(),
            beta_q2=scalar(),
            r0v=scalar(),
            ts=scalar(),
            tt=cp.empty((), dtype=cp.float64),
            b_sqnorm=cp.empty((), dtype=cp.float64),
            r_sqnorm=cp.empty((), dtype=cp.float64),
            rho_abs_sq=cp.empty((), dtype=cp.float64),
            status=cp.empty((4,), dtype=cp.float64),
            rho_bd=cp.empty((), dtype=cp.int32),
            omega_bd=cp.empty((), dtype=cp.int32),
            aux_bd=cp.empty((), dtype=cp.int32),
            fast_reductions_enabled=(
                dtype == cp.complex128 and b.flags.c_contiguous
            ),
            reduction_partials=cp.empty(
                (STAGE1_MAX_BLOCKS, 3), dtype=cp.float64
            ),
            b_buf=vec(),
            one_dtype=cp.asarray(1.0, dtype=scalar_dtype),
            scalar_dtype=scalar_dtype,
        )

    def check(self, b: cp.ndarray) -> None:
        if tuple(b.shape) != self.shape or b.dtype != self.dtype:
            raise ValueError(
                "workspace shape/dtype mismatch: "
                f"expected {self.shape}/{self.dtype}, got {b.shape}/{b.dtype}"
            )
        self.fast_reductions_enabled = (
            b.dtype == cp.complex128 and b.flags.c_contiguous
        )


# ----------------------------------------------------------------------------
# Device-side primitives
# ----------------------------------------------------------------------------

def _with_cublas_device_pointer_mode(fn):
    if _cublas is None:
        return False
    if _CUBLAS_DEVICE_POINTER_MODE_ACTIVE:
        handle = cp.cuda.device.get_cublas_handle()
        try:
            fn(handle)
        except Exception:
            return False
        return True
    if not _CUBLAS_REDUCTIONS_OPT_IN:
        return False
    handle = cp.cuda.device.get_cublas_handle()
    previous = _cublas.getPointerMode(handle)
    try:
        _cublas.setPointerMode(handle, _cublas.CUBLAS_POINTER_MODE_DEVICE)
        fn(handle)
    except Exception:
        return False
    finally:
        _cublas.setPointerMode(handle, previous)
    return True


@contextmanager
def _cublas_device_pointer_mode(enabled: bool):
    global _CUBLAS_DEVICE_POINTER_MODE_ACTIVE
    if not enabled or _cublas is None:
        yield
        return
    handle = cp.cuda.device.get_cublas_handle()
    previous = _cublas.getPointerMode(handle)
    old_active = _CUBLAS_DEVICE_POINTER_MODE_ACTIVE
    try:
        _cublas.setPointerMode(handle, _cublas.CUBLAS_POINTER_MODE_DEVICE)
        _CUBLAS_DEVICE_POINTER_MODE_ACTIVE = True
        yield
    finally:
        _CUBLAS_DEVICE_POINTER_MODE_ACTIVE = old_active
        _cublas.setPointerMode(handle, previous)


def _dot_into(
    a: cp.ndarray,
    b: cp.ndarray,
    out: cp.ndarray,
    *,
    _pre_validated: bool = False,
    force_c128: bool = False,
    partials: cp.ndarray | None = None,
) -> cp.ndarray:
    """Write ``<a, b>`` into device scalar ``out``.

    With ``force_c128`` the inner product is accumulated in double precision.
    For complex64 operands this runs a fused float32-read / double-accumulate
    reduction kernel (no complex128 upcast copy of ``a``/``b`` is created),
    provided a float64 ``partials`` scratch buffer is supplied; otherwise it
    falls back to upcast + ``cp.vdot``. This is the ``c64-mixed-reduce`` path:
    c64 vectors, but the reduction accumulated in double to bound the c64
    dot-product round-off.
    """

    if force_c128:
        if (
            a.dtype == cp.complex64
            and b.dtype == cp.complex64
            and a.shape == b.shape
            and partials is not None
        ):
            # Fused float32-read / double-accumulate dot. Avoids the
            # cupy_copy__complex64_complex128 upcast temporaries.
            dot_into_c64(a, b, partials, out)
            return out
        a128 = a if a.dtype == cp.complex128 else a.astype(cp.complex128, copy=False)
        b128 = b if b.dtype == cp.complex128 else b.astype(cp.complex128, copy=False)
        out[...] = cp.vdot(a128.ravel(), b128.ravel()).astype(out.dtype)
        return out

    if out.dtype == cp.complex128:
        dot_dtype = cp.complex128
        cublas_dot = getattr(_cublas, "zdotc", None)
    elif out.dtype == cp.complex64:
        dot_dtype = cp.complex64
        cublas_dot = getattr(_cublas, "cdotc", None)
    else:
        raise TypeError(f"out must be complex64 or complex128, got {out.dtype}")

    if _pre_validated:
        a_flat = a
        b_flat = b
    else:
        a_flat = cp.ascontiguousarray(a.astype(dot_dtype, copy=False).ravel())
        b_flat = cp.ascontiguousarray(b.astype(dot_dtype, copy=False).ravel())

    def call(handle):
        if cublas_dot is None:
            raise RuntimeError("cuBLAS dot is unavailable")
        cublas_dot(
            handle,
            a_flat.size,
            a_flat.data.ptr,
            1,
            b_flat.data.ptr,
            1,
            out.data.ptr,
        )

    if not _with_cublas_device_pointer_mode(call):
        if (
            dot_dtype == cp.complex128
            and partials is not None
            and a_flat.dtype == cp.complex128
            and b_flat.dtype == cp.complex128
            and a_flat.shape == b_flat.shape
            and a_flat.flags.c_contiguous
            and b_flat.flags.c_contiguous
        ):
            # Allocation-free two-stage reduction into the caller's scalar —
            # the cp.vdot fallback allocates pool temporaries, which is
            # illegal inside CUDA-graph capture (and was the unenforced
            # invariant flagged in the post-merge review).
            dot_into_c128(a_flat, b_flat, partials, out)
        else:
            out[...] = cp.vdot(a_flat, b_flat)
    return out


_square_norm_kernel = cp.ElementwiseKernel(
    in_params="float64 nrm",
    out_params="float64 out",
    operation="out = nrm * nrm",
    name="gpu_tdse_bicgstab_square_norm",
)


def _sqnorm_into(
    a: cp.ndarray,
    out: cp.ndarray,
    *,
    _pre_validated: bool = False,
    partials: cp.ndarray | None = None,
) -> cp.ndarray:
    """Write ``‖a‖²`` into device scalar ``out``.

    With a float64 ``partials`` scratch (the workspace's reduction slab), uses
    the allocation-free two-stage RawKernel pair — required inside CUDA-graph
    capture, where the ``cp.vdot`` fallback's pool temporaries are illegal.
    complex64 operands stay complex64 (no upcast copy); the reduction
    accumulates in double either way, so ``out`` is full float64.
    """

    if _pre_validated:
        a_flat = a
    elif (
        a.dtype == cp.complex64
        and partials is not None
        and a.flags.c_contiguous
    ):
        # c64-mixed-reduce: no complex128 upcast copy — the two-stage kernel
        # promotes float32 components to double in-register.
        a_flat = a.ravel()
    else:
        a_flat = cp.ascontiguousarray(a.astype(cp.complex128, copy=False).ravel())
    if out.dtype != cp.float64:
        raise TypeError(f"out must be float64, got {out.dtype}")

    def call(handle):
        _cublas.dznrm2(handle, a_flat.size, a_flat.data.ptr, 1, out.data.ptr)

    if a_flat.dtype == cp.complex128 and _with_cublas_device_pointer_mode(call):
        _square_norm_kernel(out, out)
    elif (
        partials is not None
        and a_flat.dtype == cp.complex128
        and a_flat.flags.c_contiguous
    ):
        sqnorm_into_c128(a_flat, partials, out)
    elif (
        partials is not None
        and a_flat.dtype == cp.complex64
        and a_flat.flags.c_contiguous
    ):
        sqnorm_into_c64(a_flat, partials, out)
    else:
        out[...] = cp.vdot(a_flat, a_flat).real.astype(cp.float64)
    return out


def _dot(a: cp.ndarray, b: cp.ndarray) -> cp.ndarray:
    """Return ``<a, b>`` as a device 0-D complex scalar (single zdotc)."""
    out = cp.empty((), dtype=cp.complex128)
    return _dot_into(a, b, out)


def _sqnorm(a: cp.ndarray) -> cp.ndarray:
    """Return ``‖a‖^2`` as a device 0-D real (cast to ``float64``)."""
    out = cp.empty((), dtype=cp.float64)
    return _sqnorm_into(a, out)


def _can_use_fused_dot_sqnorm(
    t: cp.ndarray,
    s: cp.ndarray,
    workspace: BiCGSTABWorkspace,
) -> bool:
    """Return True when the fused reduction can use raw complex128 storage."""

    partials = workspace.reduction_partials
    return (
        _can_use_raw_dot_sqnorm_inputs(t, s)
        and workspace.ts.shape == ()
        and workspace.ts.dtype == cp.complex128
        and workspace.tt.shape == ()
        and workspace.tt.dtype == cp.float64
        and partials is not None
        and partials.dtype == cp.float64
        and partials.ndim == 2
        and partials.shape[1] == 3
        and partials.shape[0] >= 1
        and partials.flags.c_contiguous
    )


def _can_use_raw_dot_sqnorm_inputs(t: cp.ndarray, s: cp.ndarray) -> bool:
    return (
        t.dtype == cp.complex128
        and s.dtype == cp.complex128
        and t.shape == s.shape
        and t.flags.c_contiguous
        and s.flags.c_contiguous
    )


def _dot_sqnorm_into(
    t: cp.ndarray,
    s: cp.ndarray,
    workspace: BiCGSTABWorkspace,
    *,
    force_c128: bool = False,
) -> None:
    """Write ``<t,s>`` and ``‖t‖²`` using the fused reduction when valid."""

    if not force_c128 and _can_use_fused_dot_sqnorm(t, s, workspace):
        fused_dot_sqnorm_into(
            t,
            s,
            workspace.reduction_partials,
            workspace.ts,
            workspace.tt,
        )
        return

    # c64-mixed-reduce: fused float32-read / double-accumulate of both <t,s>
    # and ‖t‖² in one device pass — no complex128 upcast copies of t/s.
    if (
        force_c128
        and t.dtype == cp.complex64
        and s.dtype == cp.complex64
        and t.shape == s.shape
        and t.flags.c_contiguous
        and s.flags.c_contiguous
        and workspace.reduction_partials is not None
        and workspace.reduction_partials.dtype == cp.float64
        and workspace.reduction_partials.ndim == 2
        and workspace.reduction_partials.shape[1] == 3
        and workspace.reduction_partials.shape[0] >= 1
        and workspace.reduction_partials.flags.c_contiguous
        and workspace.tt.shape == ()
        and workspace.tt.dtype == cp.float64
        and workspace.ts.shape == ()
    ):
        fused_dot_sqnorm_into_c64(
            t,
            s,
            workspace.reduction_partials,
            workspace.ts,
            workspace.tt,
        )
        return

    pre_validated = (
        not force_c128
        and workspace.fast_reductions_enabled
        and _can_use_raw_dot_sqnorm_inputs(t, s)
    )
    # ``_sqnorm_into`` already accumulates in float64 regardless of mode.
    _sqnorm_into(
        t,
        workspace.tt,
        _pre_validated=pre_validated,
        partials=workspace.reduction_partials,
    )
    # Keep the c128 call signature byte-identical to the pre-mixed-precision
    # path (some tests assert the exact kwargs); only surface ``force_c128``
    # when it is actually requested.
    if force_c128:
        _dot_into(
            t,
            s,
            workspace.ts,
            _pre_validated=pre_validated,
            force_c128=True,
        )
    else:
        _dot_into(
            t,
            s,
            workspace.ts,
            _pre_validated=pre_validated,
        )


def _safe_div_complex(
    num: cp.ndarray,
    den: cp.ndarray,
    *,
    dtype,
    floor: float = _ZERO_FLOOR,
) -> cp.ndarray:
    """Return num/den with denominator magnitude clamped against floor."""
    den_abs = cp.abs(den)
    safe_phase = cp.where(
        den_abs > 0,
        den / cp.maximum(den_abs, cp.array(_TINY, dtype=cp.float64)),
        cp.ones((), dtype=dtype),
    )
    safe_den = cp.where(
        den_abs > floor,
        den,
        safe_phase * cp.array(floor, dtype=dtype),
    )
    return num / safe_den


# ----------------------------------------------------------------------------
# Fused safe-divide RawKernels with on-device breakdown counters.
# ----------------------------------------------------------------------------
# The CUDA sources + compiled handles (_safe_div_rawkernel, _omega_rawkernel,
# _fused_beta_rawkernel) live in ``_bicgstab_kernels.py`` (imported above).
# The wrapper functions below marshal scalars and launch them <<<1,1>>>.


def _fused_beta_calc(
    rho: cp.ndarray,
    rho_prev: cp.ndarray,
    alpha: cp.ndarray,
    omega: cp.ndarray,
    beta_q1: cp.ndarray,
    beta_q2: cp.ndarray,
    beta: cp.ndarray,
    rho_bd: cp.ndarray,
    aux_bd: cp.ndarray,
) -> None:
    """Fused replacement for:

        safe_div(rho, rho_prev)  → beta_q1   [rho_bd counter]
        safe_div(alpha, omega)   → beta_q2   [aux_bd counter]
        beta_q1 * beta_q2        → beta

    All complex128 scalars (0-D arrays). Falls back to the legacy
    ElementwiseKernel path when any input is non-complex128 (matches
    `_safe_div_with_breakdown_count`'s fallback contract).
    """
    if (
        rho.dtype != cp.complex128
        or rho_prev.dtype != cp.complex128
        or alpha.dtype != cp.complex128
        or omega.dtype != cp.complex128
        or beta.dtype != cp.complex128
    ):
        # Fallback: legacy 3-launch path (kept for non-complex128 dtype tests)
        _safe_div_with_breakdown_count(rho, rho_prev, beta_q1, rho_bd)
        _safe_div_with_breakdown_count(alpha, omega, beta_q2, aux_bd)
        cp.multiply(beta_q1, beta_q2, out=beta)
        return
    _fused_beta_rawkernel(
        (1,), (1,),
        (rho, rho_prev, alpha, omega, beta_q1, beta_q2, beta, rho_bd, aux_bd),
    )


def _safe_div_with_breakdown_count(
    num: cp.ndarray,
    den: cp.ndarray,
    out: cp.ndarray,
    counter: cp.ndarray,
) -> None:
    """Single-launch ``out = safe_div(num, den)`` with breakdown counter.

    ``num``, ``den``, ``out`` are 0-D complex128 arrays; ``counter`` is a
    0-D int32 array atomically incremented when ``|den| <= 1e-30``.
    """
    if (
        num.dtype != cp.complex128
        or den.dtype != cp.complex128
        or out.dtype != cp.complex128
    ):
        den_abs = cp.abs(den)
        counter[...] += (den_abs <= _ZERO_FLOOR).astype(cp.int32)
        out[...] = _safe_div_complex(num, den, dtype=out.dtype)
        return
    _safe_div_rawkernel((1,), (1,), (num, den, out, counter))


def _omega_zero_on_breakdown(
    ts: cp.ndarray,
    tt: cp.ndarray,
    omega_out: cp.ndarray,
    counter: cp.ndarray,
) -> None:
    """Single-launch ``omega = ts/tt`` with zero-on-breakdown policy.

    ``ts``, ``omega_out`` are 0-D complex128; ``tt`` is a 0-D float64;
    ``counter`` is a 0-D int32 atomically incremented when
    ``tt <= 1e-30``.
    """
    if ts.dtype != cp.complex128 or omega_out.dtype != cp.complex128:
        broken = tt <= _ZERO_FLOOR
        counter[...] += broken.astype(cp.int32)
        omega_out[...] = cp.where(
            broken,
            cp.asarray(0, dtype=omega_out.dtype),
            ts / tt.astype(omega_out.real.dtype),
        )
        return
    _omega_rawkernel((1,), (1,), (ts, tt, omega_out, counter))


# ----------------------------------------------------------------------------
# Fused element-wise recurrences
# ----------------------------------------------------------------------------

# Each kernel folds 2-3 element-wise updates of the original BiCGSTAB
# recurrences into a single launch. The operand order matches the original
# CuPy operator chains exactly so the rounding pattern is preserved to the
# extent the underlying complex-arithmetic implementations agree.

# Two type placeholders: ``V`` is the vector dtype, ``S`` the scalar dtype.
# In the c128 and c64-full paths V==S, so the resolved kernel and result are
# bit-identical to a single-``T`` kernel (verified by
# test_fuse_recurrences_preserve_complex128 + the c128 byte-identity gate). In
# the c64-mixed-reduce path V=complex64, S=complex128: the scalar is cast to V
# *inside* the op (``(V)beta``), so no complex64 vector is silently upcast to a
# complex128 temporary (which would allocate and defeat the launch-count win).
_fuse_p_recurrence = cp.ElementwiseKernel(
    in_params="V r, V p_in, V v, S omega, S beta",
    out_params="V p_out",
    operation="p_out = r + (V)beta * (p_in - (V)omega * v)",
    name="gpu_tdse_bicgstab_fuse_p",
)

_fuse_s_recurrence = cp.ElementwiseKernel(
    in_params="V r, V v, S alpha",
    out_params="V s_out",
    operation="s_out = r - (V)alpha * v",
    name="gpu_tdse_bicgstab_fuse_s",
)

_fuse_x_update = cp.ElementwiseKernel(
    in_params="V x_in, V y, V z, S alpha, S omega",
    out_params="V x_out",
    operation="x_out = x_in + (V)alpha * y + (V)omega * z",
    name="gpu_tdse_bicgstab_fuse_x",
)

_fuse_r_update = cp.ElementwiseKernel(
    in_params="V s, V t, S omega",
    out_params="V r_out",
    operation="r_out = s - (V)omega * t",
    name="gpu_tdse_bicgstab_fuse_r",
)

# Dual-write variants: the p/s recurrences also
# store their result into the preconditioner's in-place gtsv2 buffer, so the
# TriDiagonalPreconditioner.apply_into full-vector copy (out[...] = v) is
# skipped. Bit-identical: the same expression is stored twice, and the gtsv2
# solve sees the same input values it would have seen after the copy.
_fuse_p_recurrence_dual = cp.ElementwiseKernel(
    in_params="V r, V p_in, V v, S omega, S beta",
    out_params="V p_out, V y_out",
    operation="p_out = r + (V)beta * (p_in - (V)omega * v); y_out = p_out",
    name="gpu_tdse_bicgstab_fuse_p_dual",
)

_fuse_s_recurrence_dual = cp.ElementwiseKernel(
    in_params="V r, V v, S alpha",
    out_params="V s_out, V z_out",
    operation="s_out = r - (V)alpha * v; z_out = s_out",
    name="gpu_tdse_bicgstab_fuse_s_dual",
)


# ----------------------------------------------------------------------------
# Shared inner-iteration body (eager and conditional modes)
# ----------------------------------------------------------------------------

def _iteration_body(
    workspace: BiCGSTABWorkspace,
    matvec_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray],
    precond_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray],
    *,
    pre_validated: bool,
    force_c128: bool,
    precond_inplace: Callable[[cp.ndarray], cp.ndarray] | None = None,
) -> None:
    """One BiCGSTAB iteration, shared by eager and conditional execution."""
    ws = workspace
    _dot_into(
        ws.r0_hat,
        ws.r,
        ws.rho,
        _pre_validated=pre_validated,
        force_c128=force_c128,
        partials=ws.reduction_partials,
    )

    # beta = (rho / rho_prev) * (alpha / omega) via ONE fused <<<1,1>>>
    # launch: replaces 3 sequential single-thread launches (2 safe-divs +
    # cp.multiply).
    _fused_beta_calc(
        ws.rho, ws.rho_prev,
        ws.alpha, ws.omega,
        ws.beta_q1, ws.beta_q2, ws.beta,
        ws.rho_bd, ws.aux_bd,
    )
    # Dual-write when the caller supplies an in-place preconditioner (the
    # step-graph paths): the p/s recurrences store into both the state buffer
    # and the gtsv2 buffer, dropping the two apply_into copies per iteration.
    # The eager path passes precond_inplace=None and takes the copy path.
    dualwrite = precond_inplace is not None
    if dualwrite:
        _fuse_p_recurrence_dual(
            ws.r, ws.p, ws.v, ws.omega, ws.beta, ws.p, ws.y
        )
        precond_inplace(ws.y)
    else:
        _fuse_p_recurrence(ws.r, ws.p, ws.v, ws.omega, ws.beta, ws.p)
        precond_into(ws.p, ws.y)
    matvec_into(ws.y, ws.v)
    _dot_into(
        ws.r0_hat,
        ws.v,
        ws.r0v,
        _pre_validated=pre_validated,
        force_c128=force_c128,
        partials=ws.reduction_partials,
    )
    _safe_div_with_breakdown_count(ws.rho, ws.r0v, ws.alpha, ws.aux_bd)

    if dualwrite:
        _fuse_s_recurrence_dual(ws.r, ws.v, ws.alpha, ws.s, ws.z)
        precond_inplace(ws.z)
    else:
        _fuse_s_recurrence(ws.r, ws.v, ws.alpha, ws.s)
        precond_into(ws.s, ws.z)
    matvec_into(ws.z, ws.t)

    _dot_sqnorm_into(ws.t, ws.s, ws, force_c128=force_c128)
    _omega_zero_on_breakdown(ws.ts, ws.tt, ws.omega, ws.omega_bd)

    _fuse_x_update(ws.x, ws.y, ws.z, ws.alpha, ws.omega, ws.x)
    _fuse_r_update(ws.s, ws.t, ws.omega, ws.r)
    ws.rho_prev[...] = ws.rho


# ----------------------------------------------------------------------------
# Device-resident convergence thresholds
# ----------------------------------------------------------------------------

def _ensure_conditional_state(workspace: BiCGSTABWorkspace) -> None:
    if workspace.threshold_sq is None:
        workspace.threshold_sq = cp.empty((), dtype=cp.float64)
    if workspace.bd_thresh_sq is None:
        workspace.bd_thresh_sq = cp.empty((), dtype=cp.float64)


# ----------------------------------------------------------------------------
# Conditional dynamic-stop solve (CUDA WHILE-node graph unit)
# ----------------------------------------------------------------------------
#
# The runner captures a preamble and a WHILE body. The RDC setter kernel
# (cuda/cond_graph.cu:set_cond_track) supplies the stop predicate and status;
# these helpers share the eager solver's arithmetic through _iteration_body.


def bicgstab_conditional_preamble(
    matvec_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray],
    precond_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray],
    b: cp.ndarray,
    workspace: BiCGSTABWorkspace,
    *,
    tol: float,
    r_prefilled: bool = False,
) -> None:
    """Initialize the device thresholds, residual and recurrence state.

    workspace.x holds the initial guess. Both c128 and c64 vectors use
    complex128 scalars and float64 thresholds for the conditional setter.
    """
    ws = workspace
    if ws.scalar_dtype != cp.complex128 or ws.dtype not in (
        cp.complex128,
        cp.complex64,
    ):
        raise TypeError(
            "bicgstab_conditional_preamble requires complex128 or "
            "c64-mixed-reduce (complex64 vectors + complex128 scalars) "
            f"workspaces, got vectors {ws.dtype} / scalars {ws.scalar_dtype}"
        )
    _ensure_conditional_state(ws)
    ws.check(b)
    pre_validated = ws.fast_reductions_enabled
    tol_sq = float(tol) ** 2

    _sqnorm_into(b, ws.b_sqnorm, _pre_validated=pre_validated,
                 partials=ws.reduction_partials)
    _threshold_init_rawkernel(
        (1,), (1,),
        (ws.b_sqnorm, ws.threshold_sq,
         ws.rho_bd, ws.omega_bd, ws.aux_bd, cp.float64(tol_sq)),
    )

    if not r_prefilled:
        matvec_into(ws.x, ws.t)
        cp.subtract(b, ws.t, out=ws.r)
    ws.r0_hat[...] = ws.r
    _sqnorm_into(ws.r, ws.r_sqnorm, _pre_validated=pre_validated,
                 partials=ws.reduction_partials)

    ws.rho_prev[...] = ws.one_dtype
    ws.alpha[...] = ws.one_dtype
    ws.omega[...] = ws.one_dtype
    ws.v.fill(0)
    ws.p.fill(0)


def bicgstab_conditional_body_once(
    matvec_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray],
    precond_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray],
    workspace: BiCGSTABWorkspace,
    precond_inplace: Callable[[cp.ndarray], cp.ndarray] | None = None,
) -> None:
    """One BiCGSTAB iteration + residual norm — the WHILE-node loop body.

    Uses the same scalar kernels as the eager iteration; the WHILE node
    stops at convergence.
    ``workspace.r_sqnorm`` is left holding ``‖r‖²`` for the setter kernel.
    """
    ws = workspace
    pre_validated = ws.fast_reductions_enabled
    _iteration_body(
        ws,
        matvec_into,
        precond_into,
        pre_validated=pre_validated,
        force_c128=ws.dtype == cp.complex64,
        precond_inplace=precond_inplace,
    )
    _sqnorm_into(ws.r, ws.r_sqnorm, _pre_validated=pre_validated,
                 partials=ws.reduction_partials)


# ----------------------------------------------------------------------------
# Main solver
# ----------------------------------------------------------------------------

def bicgstab_solve(
    matvec: Callable[[cp.ndarray], cp.ndarray],
    precond: Callable[[cp.ndarray], cp.ndarray],
    b: cp.ndarray,
    x0: cp.ndarray,
    *,
    tol: float = 1e-10,
    maxiter: int = 200,
    eps_breakdown: float = 1e-30,
    sync_batch_K: int = 1,
    workspace: BiCGSTABWorkspace | None = None,
    matvec_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] | None = None,
    precond_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] | None = None,
    precond_inplace: Callable[[cp.ndarray], cp.ndarray] | None = None,
    cublas_device_pointer_mode: bool = False,
    force_c128_reductions: bool = False,
) -> tuple[cp.ndarray, BiCGSTABInfo]:
    """Solve ``matvec(x) == b`` via preconditioned BiCGSTAB.

    Parameters
    ----------
    matvec
        Callable producing ``A v`` (matrix-free).
    precond
        Callable producing ``M^{-1} v`` (approximate inverse).
    b, x0
        Right-hand-side and initial guess; same shape, same complex dtype.
    tol
        Relative residual stopping criterion: ``‖r‖ <= tol * ‖b‖``.
    maxiter
        Hard iteration cap.
    eps_breakdown
        Multiplier on ``‖r_0‖^2`` used as the rho-breakdown threshold.
    sync_batch_K
        Number of iterations to run between host syncs. ``K=1`` recovers a
        per-iter convergence check. Larger ``K`` reduces host syncs at the
        cost of up to ``K-1`` extra iters past convergence and bounded-junk
        arithmetic for up to ``K-1`` iters past a breakdown (before the
        restart).
    """
    owns_workspace = workspace is None
    if workspace is None:
        workspace = BiCGSTABWorkspace.for_like(b)
    x, info = bicgstab_solve_into(
        matvec,
        precond,
        b,
        x0,
        workspace,
        tol=tol,
        maxiter=maxiter,
        eps_breakdown=eps_breakdown,
        sync_batch_K=sync_batch_K,
        matvec_into=matvec_into,
        precond_into=precond_into,
        precond_inplace=precond_inplace,
        cublas_device_pointer_mode=cublas_device_pointer_mode,
        force_c128_reductions=force_c128_reductions,
    )
    return (x.copy() if owns_workspace else x), info


def bicgstab_solve_into(
    matvec: Callable[[cp.ndarray], cp.ndarray],
    precond: Callable[[cp.ndarray], cp.ndarray],
    b: cp.ndarray,
    x0: cp.ndarray,
    workspace: BiCGSTABWorkspace,
    *,
    tol: float = 1e-10,
    maxiter: int = 200,
    eps_breakdown: float = 1e-30,
    sync_batch_K: int = 1,
    matvec_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] | None = None,
    precond_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] | None = None,
    precond_inplace: Callable[[cp.ndarray], cp.ndarray] | None = None,
    cublas_device_pointer_mode: bool = False,
    force_c128_reductions: bool = False,
) -> tuple[cp.ndarray, BiCGSTABInfo]:
    """Workspace-backed BiCGSTAB solve.

    The returned solution aliases ``workspace.x`` and is valid until the next
    solve using the same workspace.

    ``precond_inplace`` is accepted for signature compatibility with the
    step-graph entry points; the eager path ignores it and always takes the
    ``apply_into`` copy route.
    """

    workspace.check(b)
    dtype = b.dtype

    def do_matvec_into(src: cp.ndarray, dst: cp.ndarray) -> cp.ndarray:
        if matvec_into is not None:
            return matvec_into(src, dst)
        dst[...] = matvec(src)
        return dst

    def do_precond_into(src: cp.ndarray, dst: cp.ndarray) -> cp.ndarray:
        if precond_into is not None:
            return precond_into(src, dst)
        dst[...] = precond(src)
        return dst

    with _cublas_device_pointer_mode(cublas_device_pointer_mode):
        return _bicgstab_solve_into_impl(
            matvec,
            precond,
            b,
            x0,
            workspace,
            tol=tol,
            maxiter=maxiter,
            eps_breakdown=eps_breakdown,
            sync_batch_K=sync_batch_K,
            matvec_into=do_matvec_into,
            precond_into=do_precond_into,
            precond_inplace=precond_inplace,
            dtype=dtype,
            force_c128_reductions=force_c128_reductions,
        )


def _bicgstab_solve_into_impl(
    matvec: Callable[[cp.ndarray], cp.ndarray],
    precond: Callable[[cp.ndarray], cp.ndarray],
    b: cp.ndarray,
    x0: cp.ndarray,
    workspace: BiCGSTABWorkspace,
    *,
    tol: float,
    maxiter: int,
    eps_breakdown: float,
    sync_batch_K: int,
    matvec_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray],
    precond_into: Callable[[cp.ndarray, cp.ndarray], cp.ndarray],
    precond_inplace: Callable[[cp.ndarray], cp.ndarray] | None = None,
    dtype=None,
    force_c128_reductions: bool = False,
) -> tuple[cp.ndarray, BiCGSTABInfo]:
    # -- preamble: two host syncs only ------------------------------------
    # ``force_c128_reductions`` (c64-mixed-reduce) routes the complex inner
    # products through a c128 accumulation; ``_sqnorm_into`` already runs in
    # float64 so the norm reductions are c128 in every mode.
    pre_validated_reductions = (
        workspace.fast_reductions_enabled and not force_c128_reductions
    )
    b_sqnorm_dev = _sqnorm_into(
        b,
        workspace.b_sqnorm,
        _pre_validated=pre_validated_reductions,
        partials=workspace.reduction_partials,
    )
    b_sqnorm = float(b_sqnorm_dev)                # sync #1
    if b_sqnorm == 0.0:
        workspace.x[...] = x0
        return workspace.x, BiCGSTABInfo(
            iters=0, converged=True,
            final_residual=0.0, initial_residual=0.0,
            restarts=0, omega_breakdowns=0, nan_detected=False,
            rho_breakdown_events=0,
        )
    threshold_sq = (float(tol) ** 2) * b_sqnorm

    # Use `workspace.t` as scratch for the preamble A*x0 — lifetime is
    # non-overlapping with the per-iter `t = A*z` writes (see field doc).
    matvec_into(x0, workspace.t)
    cp.subtract(b, workspace.t, out=workspace.r)
    workspace.r0_hat[...] = workspace.r
    initial_r_sqnorm = float(
        _sqnorm_into(
            workspace.r0_hat,
            workspace.r_sqnorm,
            _pre_validated=pre_validated_reductions,
            partials=workspace.reduction_partials,
        )
    )  # sync #2
    initial_residual = (initial_r_sqnorm / b_sqnorm) ** 0.5
    breakdown_thresh_sq = float(eps_breakdown) * initial_r_sqnorm

    if initial_r_sqnorm <= threshold_sq:
        workspace.x[...] = x0
        return workspace.x, BiCGSTABInfo(
            iters=0, converged=True,
            final_residual=initial_residual,
            initial_residual=initial_residual,
            restarts=0, omega_breakdowns=0, nan_detected=False,
            rho_breakdown_events=0,
        )

    # -- state (device-resident) ------------------------------------------
    workspace.rho_prev[...] = workspace.one_dtype
    workspace.alpha[...] = workspace.one_dtype
    workspace.omega[...] = workspace.one_dtype
    workspace.v.fill(0)
    workspace.p.fill(0)
    workspace.x[...] = x0

    workspace.rho_bd.fill(0)
    workspace.omega_bd.fill(0)
    # Auxiliary breakdown counter for the two non-rho_prev safe-divide
    # sites (alpha/omega and rho/r0v). Reset each batch; not surfaced in
    # BiCGSTABInfo so existing JSON consumers stay bit-identical.
    workspace.aux_bd.fill(0)

    restarts = 0
    rho_breakdown_events_total = 0
    omega_breakdowns_total = 0

    iter_count = 0
    last_r_sq = initial_r_sqnorm
    converged = False
    nan_detected = False

    K = max(1, int(sync_batch_K))

    def _run_one_iteration() -> None:
        """Issue the kernel sequence of ONE BiCGSTAB inner iteration.

        Every operand is a persistent ``workspace`` buffer (fixed address) and
        every op writes into a fixed destination. The op sequence lives in
        the module-level :func:`_iteration_body` (shared verbatim with the
        conditional whole-step graph mode).
        """
        _iteration_body(
            workspace,
            matvec_into,
            precond_into,
            pre_validated=pre_validated_reductions,
            force_c128=force_c128_reductions,
            precond_inplace=None,
        )

    while iter_count < maxiter:
        # Run up to K iterations between host syncs.
        k_this_batch = min(K, maxiter - iter_count)

        for _ in range(k_this_batch):
            _run_one_iteration()
        iter_count += k_this_batch

        # -- batched host sync: stack 4 scalars into ONE .get() -----------
        r_sq_dev = _sqnorm_into(
            workspace.r,
            workspace.r_sqnorm,
            _pre_validated=pre_validated_reductions,
            partials=workspace.reduction_partials,
        )
        workspace.rho_abs_sq[...] = (cp.abs(workspace.rho_prev) ** 2).astype(cp.float64)
        workspace.status[0] = r_sq_dev
        workspace.status[1] = workspace.rho_abs_sq
        workspace.status[2] = workspace.rho_bd.astype(cp.float64)
        workspace.status[3] = workspace.omega_bd.astype(cp.float64)
        status_h = workspace.status.get()
        r_sq_h, rho_abs_sq_h, n_rho_bd, n_omega_bd = status_h.tolist()

        # NaN check
        if r_sq_h != r_sq_h:
            nan_detected = True
            last_r_sq = float("nan")
            break

        last_r_sq = r_sq_h
        rho_breakdown_events_total += int(n_rho_bd)
        omega_breakdowns_total += int(n_omega_bd)
        workspace.rho_bd.fill(0)
        workspace.omega_bd.fill(0)
        workspace.aux_bd.fill(0)

        if r_sq_h <= threshold_sq:
            converged = True
            break

        # Restart on rho-orthogonality breakdown.
        if rho_abs_sq_h < breakdown_thresh_sq or n_rho_bd > 0:
            # If threshold fired but device counter didn't, still count the event.
            if n_rho_bd == 0:
                rho_breakdown_events_total += 1
            # Same alias as preamble — restart's A*x scratch is `t`, which
            # is overwritten on the next iteration's matvec_into(z, t).
            matvec_into(workspace.x, workspace.t)
            cp.subtract(b, workspace.t, out=workspace.r)
            workspace.r0_hat[...] = workspace.r
            restart_r_sqnorm = float(
                _sqnorm_into(
                    workspace.r0_hat,
                    workspace.r_sqnorm,
                    _pre_validated=pre_validated_reductions,
                    partials=workspace.reduction_partials,
                )
            )   # sync (restart only)
            breakdown_thresh_sq = float(eps_breakdown) * restart_r_sqnorm
            workspace.rho_prev[...] = workspace.one_dtype
            workspace.alpha[...] = workspace.one_dtype
            workspace.omega[...] = workspace.one_dtype
            workspace.v.fill(0)
            workspace.p.fill(0)
            restarts += 1

    final_residual = (
        (last_r_sq / b_sqnorm) ** 0.5
        if last_r_sq == last_r_sq
        else float("nan")
    )
    return workspace.x, BiCGSTABInfo(
        iters=iter_count,
        converged=converged,
        final_residual=final_residual,
        initial_residual=initial_residual,
        restarts=restarts,
        omega_breakdowns=omega_breakdowns_total,
        nan_detected=nan_detected,
        rho_breakdown_events=rho_breakdown_events_total,
    )
