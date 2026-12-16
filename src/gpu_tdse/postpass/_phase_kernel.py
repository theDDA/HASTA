"""Fused phase + window + dipole RawKernel for scheme-1.

Replaces three sequential elementwise kernels:
    phase = 0.5 k^2 t + (k cos theta) alpha(t)
    w     = exp(1j * phase) * win_dt
    wA    = w * A

with one device pass that writes only w and wA (the phase intermediate
never materializes in DRAM).

Per element: ~32 B writes (double2 each for w, wA) plus ~80 B reads from
1-D broadcast arrays (warp-broadcast pattern, mostly L1). Compute intensity
~0.6 FLOPs/byte (well below the FP64 ridge) — the kernel is memory-bound,
matching the bandwidth-saving premise.
"""

from __future__ import annotations
import numpy as np

try:
    import cupy as cp  # type: ignore

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

_SCHEME1_PHASE_WINDOW_SRC = r"""
#include <cuComplex.h>

extern "C" __global__
void scheme1_phase_window(
    const double* __restrict__ k_chunk,
    const double* __restrict__ t,
    const double* __restrict__ alpha,
    const double* __restrict__ win_dt,
    const double* __restrict__ A_arr,
    const double cos_th,
    cuDoubleComplex* __restrict__ w_out,
    cuDoubleComplex* __restrict__ wA_out,
    const int nk,
    const int N_t)
{
    const int k_idx = blockIdx.y;
    if (k_idx >= nk) return;
    const double k     = k_chunk[k_idx];
    const double k2_2  = 0.5 * k * k;
    const double kcos  = k * cos_th;
    for (int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
             t_idx < N_t;
             t_idx += blockDim.x * gridDim.x) {
        const double phase = k2_2 * t[t_idx] + kcos * alpha[t_idx];
        double s, c;
        sincos(phase, &s, &c);
        const double wd = win_dt[t_idx];
        const double a  = A_arr[t_idx];
        const double re = c * wd;
        const double im = s * wd;
        const long long off = ((long long)k_idx) * (long long)N_t + (long long)t_idx;
        w_out[off]  = make_cuDoubleComplex(re, im);
        wA_out[off] = make_cuDoubleComplex(re * a, im * a);
    }
}
"""


_SCHEME1_PHASE_WINDOW_BATCHED_SRC = r"""
#include <cuComplex.h>

// Batched over a block of theta values: w/wA have layout (TB, nk, N_t).
// phase(theta, k, t) = 0.5 k^2 t + (k * cos_th[theta]) alpha(t).
extern "C" __global__
void scheme1_phase_window_batched(
    const double* __restrict__ k_chunk,     // (nk,)
    const double* __restrict__ t,           // (N_t,)
    const double* __restrict__ alpha,       // (N_t,)
    const double* __restrict__ win_dt,      // (N_t,)
    const double* __restrict__ A_arr,       // (N_t,)
    const double* __restrict__ cos_th,      // (TB,)
    cuDoubleComplex* __restrict__ w_out,    // (TB, nk, N_t)
    cuDoubleComplex* __restrict__ wA_out,   // (TB, nk, N_t)
    const int nk,
    const int N_t,
    const int TB)
{
    const int k_idx  = blockIdx.y;
    const int th_idx = blockIdx.z;
    if (k_idx >= nk || th_idx >= TB) return;
    const double k     = k_chunk[k_idx];
    const double k2_2  = 0.5 * k * k;
    const double kcos  = k * cos_th[th_idx];
    const long long base =
        (((long long)th_idx) * (long long)nk + (long long)k_idx) * (long long)N_t;
    for (int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
             t_idx < N_t;
             t_idx += blockDim.x * gridDim.x) {
        const double phase = k2_2 * t[t_idx] + kcos * alpha[t_idx];
        double s, c;
        sincos(phase, &s, &c);
        const double wd = win_dt[t_idx];
        const double a  = A_arr[t_idx];
        const double re = c * wd;
        const double im = s * wd;
        const long long off = base + (long long)t_idx;
        w_out[off]  = make_cuDoubleComplex(re, im);
        wA_out[off] = make_cuDoubleComplex(re * a, im * a);
    }
}
"""


_SCHEME1_PHASE_WINDOW_BATCHED_SRC_C64 = r"""
#include <cuComplex.h>

// complex64 twin of scheme1_phase_window_batched (G5.1 direct c64 output).
// Every intermediate stays double; only the store casts to float, which
// rounds exactly like the complex128-then-astype(complex64) path it replaces.
extern "C" __global__
void scheme1_phase_window_batched_c64(
    const double* __restrict__ k_chunk,     // (nk,)
    const double* __restrict__ t,           // (N_t,)
    const double* __restrict__ alpha,       // (N_t,)
    const double* __restrict__ win_dt,      // (N_t,)
    const double* __restrict__ A_arr,       // (N_t,)
    const double* __restrict__ cos_th,      // (TB,)
    cuFloatComplex* __restrict__ w_out,     // (TB, nk, N_t)
    cuFloatComplex* __restrict__ wA_out,    // (TB, nk, N_t)
    const int nk,
    const int N_t,
    const int TB)
{
    const int k_idx  = blockIdx.y;
    const int th_idx = blockIdx.z;
    if (k_idx >= nk || th_idx >= TB) return;
    const double k     = k_chunk[k_idx];
    const double k2_2  = 0.5 * k * k;
    const double kcos  = k * cos_th[th_idx];
    const long long base =
        (((long long)th_idx) * (long long)nk + (long long)k_idx) * (long long)N_t;
    for (int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
             t_idx < N_t;
             t_idx += blockDim.x * gridDim.x) {
        const double phase = k2_2 * t[t_idx] + kcos * alpha[t_idx];
        double s, c;
        sincos(phase, &s, &c);
        const double wd = win_dt[t_idx];
        const double a  = A_arr[t_idx];
        const double re = c * wd;
        const double im = s * wd;
        const long long off = base + (long long)t_idx;
        w_out[off]  = make_cuFloatComplex((float)re, (float)im);
        wA_out[off] = make_cuFloatComplex((float)(re * a), (float)(im * a));
    }
}
"""


_PHASE_KERNEL_CACHE = {}


def _get_phase_kernel():
    if not HAS_CUPY:
        raise RuntimeError("cupy not available")
    if "scheme1_phase_window" not in _PHASE_KERNEL_CACHE:
        mod = cp.RawModule(
            code=_SCHEME1_PHASE_WINDOW_SRC,
            options=("-std=c++14",),
            name_expressions=("scheme1_phase_window",),
        )
        _PHASE_KERNEL_CACHE["scheme1_phase_window"] = mod.get_function(
            "scheme1_phase_window"
        )
    return _PHASE_KERNEL_CACHE["scheme1_phase_window"]


def _get_phase_kernel_batched(name: str = "scheme1_phase_window_batched"):
    if not HAS_CUPY:
        raise RuntimeError("cupy not available")
    if name not in _PHASE_KERNEL_CACHE:
        src = (
            _SCHEME1_PHASE_WINDOW_BATCHED_SRC_C64
            if name.endswith("_c64")
            else _SCHEME1_PHASE_WINDOW_BATCHED_SRC
        )
        mod = cp.RawModule(
            code=src,
            options=("-std=c++14",),
            name_expressions=(name,),
        )
        _PHASE_KERNEL_CACHE[name] = mod.get_function(name)
    return _PHASE_KERNEL_CACHE[name]


def scheme1_phase_window_apply(
    w_out,
    wA_out,
    k_chunk,
    t,
    alpha,
    win_dt,
    A_arr,
    cos_th: float,
):
    """Compute w = exp(i phase) * win_dt and wA = w * A in one device pass.

    Shapes:
        w_out, wA_out: (nk, N_t) complex128
        k_chunk:       (nk,) float64
        t, alpha, win_dt, A_arr: (N_t,) float64

    All arrays must be C-contiguous device buffers; the caller is
    responsible for ensuring this.
    """
    nk, N_t = w_out.shape
    assert wA_out.shape == (nk, N_t)
    assert k_chunk.shape == (nk,)
    assert t.shape == alpha.shape == win_dt.shape == A_arr.shape == (N_t,)
    assert w_out.dtype == cp.complex128 and wA_out.dtype == cp.complex128
    assert all(arr.dtype == cp.float64 for arr in (k_chunk, t, alpha, win_dt, A_arr))

    threads_per_block = 256
    blocks_x = (N_t + threads_per_block - 1) // threads_per_block
    # Cap grid.x for grid-stride pattern; aim for a few resident blocks per SM.
    max_blocks_x = 256
    if blocks_x > max_blocks_x:
        blocks_x = max_blocks_x
    grid = (int(blocks_x), int(nk), 1)
    block = (int(threads_per_block), 1, 1)

    kernel = _get_phase_kernel()
    kernel(
        grid,
        block,
        (
            k_chunk,
            t,
            alpha,
            win_dt,
            A_arr,
            np.float64(cos_th),
            w_out,
            wA_out,
            np.int32(nk),
            np.int32(N_t),
        ),
    )


def scheme1_phase_window_batched_apply(
    w_out,
    wA_out,
    k_chunk,
    t,
    alpha,
    win_dt,
    A_arr,
    cos_th_arr,
):
    """Batched-over-theta twin of :func:`scheme1_phase_window_apply`.

    Builds ``w`` and ``wA`` for a block of ``TB`` theta values in one device
    pass, so a single stacked GEMM can replace ``TB`` per-theta GEMMs.

    Shapes:
        w_out, wA_out: (TB, nk, N_t) complex128 or complex64 (both the same;
            the c64 variant computes the phase in double and only rounds at
            the store — G5.1 direct c64 output)
        k_chunk:       (nk,) float64
        cos_th_arr:    (TB,) float64
        t, alpha, win_dt, A_arr: (N_t,) float64

    All arrays must be C-contiguous device buffers.
    """
    TB, nk, N_t = w_out.shape
    assert wA_out.shape == (TB, nk, N_t)
    assert k_chunk.shape == (nk,)
    assert cos_th_arr.shape == (TB,)
    assert t.shape == alpha.shape == win_dt.shape == A_arr.shape == (N_t,)
    assert w_out.dtype in (cp.complex128, cp.complex64)
    assert wA_out.dtype == w_out.dtype
    assert all(
        arr.dtype == cp.float64
        for arr in (k_chunk, t, alpha, win_dt, A_arr, cos_th_arr)
    )

    threads_per_block = 256
    blocks_x = (N_t + threads_per_block - 1) // threads_per_block
    max_blocks_x = 256
    if blocks_x > max_blocks_x:
        blocks_x = max_blocks_x
    grid = (int(blocks_x), int(nk), int(TB))
    block = (int(threads_per_block), 1, 1)

    kernel = _get_phase_kernel_batched(
        "scheme1_phase_window_batched_c64"
        if w_out.dtype == cp.complex64
        else "scheme1_phase_window_batched"
    )
    kernel(
        grid,
        block,
        (
            k_chunk,
            t,
            alpha,
            win_dt,
            A_arr,
            cos_th_arr,
            w_out,
            wA_out,
            np.int32(nk),
            np.int32(N_t),
            np.int32(TB),
        ),
    )
