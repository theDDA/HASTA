"""Tridiagonal Thomas-LU kernels batched over angular channels.

Arrays use the wavefunction-aligned layout ``(lmax+1, Nr)`` with radius as the
fastest-varying axis.
"""

from __future__ import annotations

import cupy as cp

_TRI_FACTOR_SRC = r"""
#include <cuComplex.h>

extern "C" __global__
void tri_lu_factor(cuDoubleComplex* __restrict__ dl,
                   cuDoubleComplex* __restrict__ d,
                   cuDoubleComplex* __restrict__ du,
                   int N, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    long long off = (long long)b * (long long)N;
    for (int i = 1; i < N; i++) {
        cuDoubleComplex m = cuCdiv(dl[off + i], d[off + i - 1]);
        dl[off + i] = m;
        d[off + i] = cuCsub(d[off + i], cuCmul(m, du[off + i - 1]));
    }
}
"""

_TRI_APPLY_SRC = r"""
#include <cuComplex.h>

extern "C" __global__
void tri_lu_apply(const cuDoubleComplex* __restrict__ dl,
                  const cuDoubleComplex* __restrict__ d,
                  const cuDoubleComplex* __restrict__ du,
                  const cuDoubleComplex* __restrict__ bvec,
                  cuDoubleComplex* __restrict__ x,
                  int N, int nb)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nb) return;
    long long off = (long long)t * (long long)N;

    x[off] = bvec[off];
    for (int i = 1; i < N; i++) {
        x[off + i] = cuCsub(bvec[off + i], cuCmul(dl[off + i], x[off + i - 1]));
    }

    x[off + N - 1] = cuCdiv(x[off + N - 1], d[off + N - 1]);
    for (int i = N - 2; i >= 0; i--) {
        cuDoubleComplex tmp = cuCsub(x[off + i], cuCmul(du[off + i], x[off + i + 1]));
        x[off + i] = cuCdiv(tmp, d[off + i]);
    }
}
"""

_TRI_SPMV_SRC = r"""
#include <cuComplex.h>

extern "C" __global__
void tri_spmv(const cuDoubleComplex* __restrict__ dl,
              const cuDoubleComplex* __restrict__ d,
              const cuDoubleComplex* __restrict__ du,
              const cuDoubleComplex* __restrict__ x,
              cuDoubleComplex* __restrict__ y,
              int N, int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int l = blockIdx.y + blockIdx.z * gridDim.y;
    if (i >= N || l >= nb) return;
    long long off = (long long)l * (long long)N + i;

    cuDoubleComplex acc = cuCmul(d[off], x[off]);
    if (i > 0) {
        acc = cuCadd(acc, cuCmul(dl[off], x[off - 1]));
    }
    if (i + 1 < N) {
        acc = cuCadd(acc, cuCmul(du[off], x[off + 1]));
    }
    y[off] = acc;
}
"""

_TRI_SPMV_CONST_BANDS_SRC = r"""
#include <cuComplex.h>

static __device__ __forceinline__
cuDoubleComplex scale_real(double a, cuDoubleComplex z)
{
    return make_cuDoubleComplex(a * cuCreal(z), a * cuCimag(z));
}

extern "C" __global__
void tri_spmv_const_bands(double lower_const,
                          double diag_const,
                          double upper_const,
                          double corner_diag_lo,
                          double corner_diag_hi,
                          const cuDoubleComplex* __restrict__ x,
                          cuDoubleComplex* __restrict__ y,
                          int N, int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int l = blockIdx.y + blockIdx.z * gridDim.y;
    if (i >= N || l >= nb) return;
    long long off = (long long)l * (long long)N + i;

    double diag = diag_const;
    if (i == N - 1) {
        diag = corner_diag_hi;
    } else if (i == 0) {
        diag = corner_diag_lo;
    }

    cuDoubleComplex acc = scale_real(diag, x[off]);
    if (i > 0) {
        acc = cuCadd(acc, scale_real(lower_const, x[off - 1]));
    }
    if (i + 1 < N) {
        acc = cuCadd(acc, scale_real(upper_const, x[off + 1]));
    }
    y[off] = acc;
}
"""

_factor_kernel = None
_apply_kernel = None
_spmv_kernel = None
_spmv_const_bands_kernel = None


def _ensure_kernels() -> None:
    global _factor_kernel, _apply_kernel, _spmv_kernel, _spmv_const_bands_kernel
    if _factor_kernel is None:
        _factor_kernel = cp.RawKernel(_TRI_FACTOR_SRC, "tri_lu_factor")
    if _apply_kernel is None:
        _apply_kernel = cp.RawKernel(_TRI_APPLY_SRC, "tri_lu_apply")
    if _spmv_kernel is None:
        _spmv_kernel = cp.RawKernel(_TRI_SPMV_SRC, "tri_spmv")
    if _spmv_const_bands_kernel is None:
        _spmv_const_bands_kernel = cp.RawKernel(
            _TRI_SPMV_CONST_BANDS_SRC, "tri_spmv_const_bands"
        )


def _launch_grid(nb: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    threads = 64 if nb <= 64 else 128
    blocks = max(1, (int(nb) + threads - 1) // threads)
    return (blocks,), (threads,)


GRID_Y_MAX = 65535  # CUDA gridDim.y/z limit; gridDim.x is 2**31-1


def channel_grid(blocks_i: int, nb: int) -> tuple[int, ...]:
    """Launch grid for a ``(radial tile, channel)`` kernel.

    The channel index is ``blockIdx.y + blockIdx.z * gridDim.y`` in every
    kernel that consumes this, so ``nb`` above the 65535 ``gridDim.y`` limit
    (elliptical ``NLM = (lmax+1)^2`` passes it at lmax >= 255) spills into
    ``blockIdx.z`` instead of being silently truncated. Kernels must keep
    their ``c >= nb`` guard: the last z-slab is padded.

    At ``nb <= 65535`` -- every shape shipped so far -- this returns the
    historical 2-tuple unchanged, so block scheduling order (radial tile
    fastest) and therefore performance are untouched.
    """
    blocks_i, nb = int(blocks_i), int(nb)
    if nb <= GRID_Y_MAX:
        return (blocks_i, nb)
    gz = -(-nb // GRID_Y_MAX)
    return (blocks_i, -(-nb // gz), gz)


def _spmv_launch_grid(Nr: int, nb: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    threads = 256
    blocks_i = max(1, (int(Nr) + threads - 1) // threads)
    return channel_grid(blocks_i, nb), (threads,)


def _check_shape(name: str, arr: cp.ndarray, shape: tuple[int, int]) -> None:
    if arr.shape != shape:
        raise ValueError(f"{name} shape mismatch: expected {shape}, got {arr.shape}")


def tri_lu_factor_inplace(dl: cp.ndarray, d: cp.ndarray, du: cp.ndarray) -> None:
    """In-place no-pivot Thomas factorisation."""

    _ensure_kernels()
    nb, Nr = d.shape
    _check_shape("dl", dl, (nb, Nr))
    _check_shape("du", du, (nb, Nr))
    grid, block = _launch_grid(nb)
    _factor_kernel(grid, block, (dl, d, du, cp.int32(Nr), cp.int32(nb)))


def tri_lu_apply(
    dl: cp.ndarray,
    d: cp.ndarray,
    du: cp.ndarray,
    b: cp.ndarray,
    x: cp.ndarray,
) -> None:
    """Solve a factored tridiagonal system for wavefunction-layout ``b``."""

    _ensure_kernels()
    nb, Nr = d.shape
    for name, arr in (("dl", dl), ("du", du), ("b", b), ("x", x)):
        _check_shape(name, arr, (nb, Nr))
    grid, block = _launch_grid(nb)
    _apply_kernel(grid, block, (dl, d, du, b, x, cp.int32(Nr), cp.int32(nb)))


def tri_spmv(
    dl: cp.ndarray, d: cp.ndarray, du: cp.ndarray, x: cp.ndarray
) -> cp.ndarray:
    """Return ``T @ x`` for wavefunction-layout tridiagonal bands."""

    x = x.astype(cp.complex128, copy=False)
    y = cp.empty_like(x, dtype=cp.complex128)
    tri_spmv_into(dl, d, du, x, y)
    return y


def tri_spmv_into(
    dl: cp.ndarray,
    d: cp.ndarray,
    du: cp.ndarray,
    x: cp.ndarray,
    out: cp.ndarray,
) -> cp.ndarray:
    """Write ``T @ x`` into ``out`` for wavefunction-layout bands."""

    _ensure_kernels()
    dl = dl.astype(cp.complex128, copy=False)
    d = d.astype(cp.complex128, copy=False)
    du = du.astype(cp.complex128, copy=False)
    x = x.astype(cp.complex128, copy=False)
    nb, Nr = d.shape
    for name, arr in (("dl", dl), ("du", du), ("x", x), ("out", out)):
        _check_shape(name, arr, (nb, Nr))
    if out.dtype != cp.complex128:
        raise TypeError(f"out must be complex128, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if out.data.ptr == x.data.ptr:
        raise ValueError("out must not alias x")
    grid, block = _spmv_launch_grid(Nr, nb)
    _spmv_kernel(grid, block, (dl, d, du, x, out, cp.int32(Nr), cp.int32(nb)))
    return out


def tri_spmv_const_bands_into(
    lower_const: float,
    diag_const: float,
    upper_const: float,
    corner_diag_lo: float,
    corner_diag_hi: float,
    x: cp.ndarray,
    out: cp.ndarray,
) -> cp.ndarray:
    """Write constant-band tridiagonal ``T @ x`` into ``out``.

    The off-diagonal bands are constant over the radial axis, with endpoint
    diagonal corrections at ``i=0`` and ``i=N-1``.
    """

    _ensure_kernels()
    x = x.astype(cp.complex128, copy=False)
    nb, Nr = x.shape
    _check_shape("out", out, (nb, Nr))
    if out.dtype != cp.complex128:
        raise TypeError(f"out must be complex128, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if out.data.ptr == x.data.ptr:
        raise ValueError("out must not alias x")
    grid, block = _spmv_launch_grid(Nr, nb)
    _spmv_const_bands_kernel(
        grid,
        block,
        (
            cp.float64(lower_const),
            cp.float64(diag_const),
            cp.float64(upper_const),
            cp.float64(corner_diag_lo),
            cp.float64(corner_diag_hi),
            x,
            out,
            cp.int32(Nr),
            cp.int32(nb),
        ),
    )
    return out

