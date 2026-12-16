"""Shared Numerov row-dot CUDA kernel used by SurfaceRecorder and i-SURFV.

Both call sites compute a per-l reduction ``sum_i row[i] * psi[l, i]`` where
``row`` is the precomputed Numerov D1 stencil at the surface index.
Block-per-l, warp-reduction over Nr.
"""

from __future__ import annotations

import cupy as cp


_NUMEROV_ROW_DOT_SRC = r"""
#include <cuComplex.h>

extern "C" __global__
void numerov_row_dot(
    const double* __restrict__ row,
    const cuDoubleComplex* __restrict__ psi,
    cuDoubleComplex* __restrict__ out,
    int Nr)
{
    extern __shared__ double shared[];
    double* s_re = shared;
    double* s_im = shared + blockDim.x;
    int l = blockIdx.x;
    int tid = threadIdx.x;

    double acc_re = 0.0;
    double acc_im = 0.0;
    const cuDoubleComplex* psi_l = psi + ((long long)l) * Nr;
    for (int i = tid; i < Nr; i += blockDim.x) {
        double w = row[i];
        cuDoubleComplex v = psi_l[i];
        acc_re += w * cuCreal(v);
        acc_im += w * cuCimag(v);
    }
    s_re[tid] = acc_re;
    s_im[tid] = acc_im;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_re[tid] += s_re[tid + stride];
            s_im[tid] += s_im[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[l] = make_cuDoubleComplex(s_re[0], s_im[0]);
    }
}
"""


_kernel = None


def get_numerov_row_dot() -> cp.RawKernel:
    """Return the memoized ``numerov_row_dot`` RawKernel (compiled on first call)."""
    global _kernel
    if _kernel is None:
        _kernel = cp.RawKernel(_NUMEROV_ROW_DOT_SRC, "numerov_row_dot")
    return _kernel


def apply_numerov_row_dot(row: cp.ndarray, psi: cp.ndarray) -> cp.ndarray:
    """Compute ``out[l] = sum_i row[i] * psi[l, i]`` on the GPU.

    Uses the fused RawKernel when ``row`` is float64 and ``psi`` is complex128
    and both are C-contiguous; falls back to a generic ``cp.sum`` otherwise.
    """
    if (
        row.dtype == cp.float64
        and psi.dtype == cp.complex128
        and row.flags.c_contiguous
        and psi.flags.c_contiguous
    ):
        nb, Nr = psi.shape
        out = cp.empty((nb,), dtype=cp.complex128)
        threads = 256
        kernel = get_numerov_row_dot()
        kernel(
            (nb,),
            (threads,),
            (row, psi, out, cp.int32(Nr)),
            shared_mem=threads * 2 * 8,
        )
        return out
    return cp.sum(row * psi, axis=1)
