"""Fused phase + window RawKernel for the ELLIPTICAL scheme-1 t-SURFF path.

Elliptical twin of :mod:`gpu_tdse.postpass._phase_kernel` (which serves the
linear path). Replaces three sequential CuPy passes over the largest
transient of the whole post-pass

    sd    = u_d alpha_x(t) + v_d alpha_y(t)                      (nd, nt)
    phase = 0.5 k_b^2 t + k_b sd                                 (nd, B, nt)
    w     = exp(1j * phase)                                      (nd, B, nt)
    w    *= win_dt(t)

with a single device pass that writes only ``w``, bound by the
double-precision ``sincos`` rather than bandwidth.

Both precisions build the phase in **float64** — the Volkov phase reaches
O(10^3-10^4) rad on production grids, so single-precision phase arithmetic is
not an option. The c64 variant differs from the c128 one only in the final
store, which rounds exactly like the ``astype(complex64)`` it replaces.

Bit-exactness against the elementwise path needs two things:
  * ``0.5 * k**2`` is passed IN rather than recomputed as ``0.5*k*k`` --
    CuPy's ``**`` routes through ``pow`` and lands up to 1 ULP away, which is
    a visible wobble once multiplied by an O(1e3) time coordinate;
  * the four phase multiplies/adds use ``__dmul_rn`` / ``__dadd_rn`` so the
    compiler cannot contract them into FMAs (an FMA there shifts the phase by
    up to one ULP of several thousand radians, ~2e-13 rad). Compiling the
    whole module with ``--fmad=false`` gives the same rounding at the same
    speed; the intrinsics are used instead because they scope the constraint
    to the four operations that need it.

CUDA sources in this repo must stay pure ASCII.
"""

from __future__ import annotations

import numpy as np

try:
    import cupy as cp  # type: ignore

    HAS_CUPY = True
except ImportError:  # pragma: no cover - CPU-only machines
    HAS_CUPY = False


# Shared body: the only difference between the two variants is the complex
# type of ``w_out`` and the cast applied at the store.
_ELL_PHASE_WINDOW_SRC = r"""
#include <cuComplex.h>

// w[d, b, t] = exp(i * (0.5 k_b^2 t + k_b * s_d(t))) * win_dt(t)
// with s_d(t) = u_d ax(t) + v_d ay(t).
// Output layout is the flat (nd * B, nt) row-major buffer consumed by the
// time-integral GEMMs; row = d * B + b.
extern "C" __global__
void tsurff_ell_phase_window(
    const double* __restrict__ k_chunk,     // (B,)
    const double* __restrict__ half_k2,     // (B,)  == 0.5 * k**2
    const double* __restrict__ t,           // (nt,)
    const double* __restrict__ ax,          // (nt,)
    const double* __restrict__ ay,          // (nt,)
    const double* __restrict__ win_dt,      // (nt,)
    const double* __restrict__ u_dir,       // (nd,)
    const double* __restrict__ v_dir,       // (nd,)
    cuDoubleComplex* __restrict__ w_out,    // (nd * B, nt)
    const int nd,
    const int B,
    const int nt)
{
    const long long nrows = (long long)nd * (long long)B;
    for (long long row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int d_idx = (int)(row / (long long)B);
        const int k_idx = (int)(row - (long long)d_idx * (long long)B);
        const double k = k_chunk[k_idx];
        // Supplied, not recomputed: CuPy's ``k ** 2`` goes through ``pow`` and
        // is up to 1 ULP away from ``k * k``, which would show up as a
        // half-ULP wobble on an O(1e3) rad phase.
        const double k2_2 = half_k2[k_idx];
        const double ud = u_dir[d_idx];
        const double vd = v_dir[d_idx];
        const long long base = row * (long long)nt;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x;
                 i < nt;
                 i += blockDim.x * gridDim.x) {
            // __dmul_rn/__dadd_rn are plain IEEE round-to-nearest ops that
            // the compiler may not contract into FMAs, so the phase rounds
            // exactly like the CuPy multiply-then-add. Measured free (a
            // whole-module --fmad=false build times the same); the intrinsics
            // just keep the constraint on the four ops that need it.
            double s = __dadd_rn(__dmul_rn(ud, ax[i]), __dmul_rn(vd, ay[i]));
            const double phase = __dadd_rn(__dmul_rn(k2_2, t[i]),
                                           __dmul_rn(k, s));
            double sn, cs;
            sincos(phase, &sn, &cs);
            const double wd = win_dt[i];
            w_out[base + i] = make_cuDoubleComplex(cs * wd, sn * wd);
        }
    }
}
"""


# complex64 twin. Literal transcription of the kernel above with the output
# type changed to ``cuFloatComplex`` and a float cast at the store; every
# intermediate stays double, exactly like the complex128-then-astype path it
# replaces.
_ELL_PHASE_WINDOW_SRC_C64 = r"""
#include <cuComplex.h>

extern "C" __global__
void tsurff_ell_phase_window_c64(
    const double* __restrict__ k_chunk,     // (B,)
    const double* __restrict__ half_k2,     // (B,)  == 0.5 * k**2
    const double* __restrict__ t,           // (nt,)
    const double* __restrict__ ax,          // (nt,)
    const double* __restrict__ ay,          // (nt,)
    const double* __restrict__ win_dt,      // (nt,)
    const double* __restrict__ u_dir,       // (nd,)
    const double* __restrict__ v_dir,       // (nd,)
    cuFloatComplex* __restrict__ w_out,     // (nd * B, nt)
    const int nd,
    const int B,
    const int nt)
{
    const long long nrows = (long long)nd * (long long)B;
    for (long long row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int d_idx = (int)(row / (long long)B);
        const int k_idx = (int)(row - (long long)d_idx * (long long)B);
        const double k = k_chunk[k_idx];
        // Supplied, not recomputed: CuPy's ``k ** 2`` goes through ``pow`` and
        // is up to 1 ULP away from ``k * k``, which would show up as a
        // half-ULP wobble on an O(1e3) rad phase.
        const double k2_2 = half_k2[k_idx];
        const double ud = u_dir[d_idx];
        const double vd = v_dir[d_idx];
        const long long base = row * (long long)nt;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x;
                 i < nt;
                 i += blockDim.x * gridDim.x) {
            // __dmul_rn/__dadd_rn are plain IEEE round-to-nearest ops that
            // the compiler may not contract into FMAs, so the phase rounds
            // exactly like the CuPy multiply-then-add. Measured free (a
            // whole-module --fmad=false build times the same); the intrinsics
            // just keep the constraint on the four ops that need it.
            double s = __dadd_rn(__dmul_rn(ud, ax[i]), __dmul_rn(vd, ay[i]));
            const double phase = __dadd_rn(__dmul_rn(k2_2, t[i]),
                                           __dmul_rn(k, s));
            double sn, cs;
            sincos(phase, &sn, &cs);
            const double wd = win_dt[i];
            w_out[base + i] = make_cuFloatComplex(
                (float)(cs * wd), (float)(sn * wd));
        }
    }
}
"""


_ELL_PHASE_KERNEL_CACHE: dict = {}

_NVRTC_OPTIONS = ("-std=c++14",)

_MAX_GRID_Y = 65535


def _get_ell_phase_kernel(name: str):
    if not HAS_CUPY:
        raise RuntimeError("cupy not available")
    if name not in _ELL_PHASE_KERNEL_CACHE:
        src = (
            _ELL_PHASE_WINDOW_SRC_C64
            if name.endswith("_c64")
            else _ELL_PHASE_WINDOW_SRC
        )
        mod = cp.RawModule(
            code=src, options=_NVRTC_OPTIONS, name_expressions=(name,)
        )
        _ELL_PHASE_KERNEL_CACHE[name] = mod.get_function(name)
    return _ELL_PHASE_KERNEL_CACHE[name]


def ell_phase_kernel_available() -> bool:
    """True when both variants compile on the active device.

    Compilation is attempted once and cached; a failure (no cupy, no NVRTC,
    unusable device) is reported as ``False`` so callers can keep the
    elementwise CuPy path as a fallback.
    """
    if not HAS_CUPY:
        return False
    try:
        _get_ell_phase_kernel("tsurff_ell_phase_window")
        _get_ell_phase_kernel("tsurff_ell_phase_window_c64")
    except Exception:
        return False
    return True


def ell_phase_window_apply(
    w_out,
    k_chunk,
    half_k2,
    t,
    ax,
    ay,
    win_dt,
    u_dir,
    v_dir,
):
    """Fill ``w_out`` with the elliptical Volkov weight in one device pass.

    Shapes:
        w_out:   ``(nd * B, nt)`` complex128 or complex64, C-contiguous
        k_chunk: ``(B,)`` float64
        half_k2: ``(B,)`` float64, ``0.5 * k_chunk ** 2`` built with the same
            CuPy expression the fallback path uses (``**`` routes through
            ``pow``, so recomputing it as ``0.5*k*k`` in-kernel would shift the
            phase by a fraction of an ULP)
        u_dir, v_dir: ``(nd,)`` float64
        t, ax, ay, win_dt: ``(nt,)`` float64

    All arrays must be C-contiguous; callers pass ``ascontiguousarray``-guarded
    slices.
    """
    nrows, nt = w_out.shape
    B = int(k_chunk.shape[0])
    nd = int(u_dir.shape[0])
    if nrows != nd * B:
        raise ValueError(
            f"w_out rows {nrows} != nd*B = {nd}*{B}"
        )
    if half_k2.shape != (B,):
        raise ValueError(f"half_k2 shape {half_k2.shape} != k_chunk shape ({B},)")
    if v_dir.shape != (nd,):
        raise ValueError("u_dir/v_dir must share shape (nd,)")
    if not (t.shape == ax.shape == ay.shape == win_dt.shape == (nt,)):
        raise ValueError("t/ax/ay/win_dt must all have shape (nt,)")
    if w_out.dtype == cp.complex128:
        name = "tsurff_ell_phase_window"
    elif w_out.dtype == cp.complex64:
        name = "tsurff_ell_phase_window_c64"
    else:
        raise TypeError(f"w_out dtype must be complex128/complex64, got {w_out.dtype}")
    for arr in (k_chunk, half_k2, t, ax, ay, win_dt, u_dir, v_dir):
        if arr.dtype != cp.float64:
            raise TypeError("all real inputs must be float64")

    threads_per_block = 256
    blocks_x = (nt + threads_per_block - 1) // threads_per_block
    # Cap grid.x for the grid-stride pattern (same rationale as the linear
    # kernel: aim for a few resident blocks per SM rather than one block per
    # 256 time samples on 100k-sample buffers).
    if blocks_x > 256:
        blocks_x = 256
    grid = (int(blocks_x), int(min(nrows, _MAX_GRID_Y)), 1)
    block = (int(threads_per_block), 1, 1)

    kernel = _get_ell_phase_kernel(name)
    kernel(
        grid,
        block,
        (
            k_chunk,
            half_k2,
            t,
            ax,
            ay,
            win_dt,
            u_dir,
            v_dir,
            w_out,
            np.int32(nd),
            np.int32(B),
            np.int32(nt),
        ),
    )
