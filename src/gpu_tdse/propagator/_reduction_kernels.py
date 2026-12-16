"""Fused <t,s> + ‖t‖² reduction kernel pair.

Two-pass deterministic design: single-pass atomicAdd was rejected for
BiCGSTAB bit-reproducibility. Determinism is PER DEVICE: the stage-1 block
count is derived from the SM count, so the partial-sum ordering — and
therefore the last bits — is reproducible on one GPU, not across GPUs.

Stage 1: per-block partials (ts_re, ts_im, tt) over a grid-stride loop.
Stage 2: 1-block finalize — tree-reduces partials, emits two device scalars.

This saves one full read of vector t per BiCGSTAB iteration vs the legacy
_sqnorm_into + _dot_into pair (which each read t independently).

Semantics
---------
<t, s>  = sum_i conj(t_i) * s_i   (conjugate on t; matches zdotc / cp.vdot)
||t||^2 = sum_i |t_i|^2            (real; matches dznrm2^2 / cp.vdot(t,t).real)
"""

from __future__ import annotations

import cupy as cp

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STAGE1_BLOCK: int = 256
STAGE1_MAX_BLOCKS: int = 1024  # bounds stage-2 finalize input size

# Registry of every reduction kernel: name -> CUDA source constant.
# Populated at the bottom of the module once all sources are defined.
_KERNEL_CACHE: dict[str, cp.RawKernel] = {}


def _get_kernel(name: str) -> cp.RawKernel:
    kernel = _KERNEL_CACHE.get(name)
    if kernel is None:
        kernel = cp.RawKernel(_KERNEL_SOURCES[name], name)
        _KERNEL_CACHE[name] = kernel
    return kernel

# ---------------------------------------------------------------------------
# CUDA source: stage 1 — per-block partials
# ---------------------------------------------------------------------------
#
# Layout of complex128: each element i is stored as two consecutive doubles
# at positions [2*i] (real part) and [2*i+1] (imag part) in the raw buffer.
# The kernel receives float64 pointers to the raw storage and indexes by 2*i.

_STAGE1_SRC = r"""
// Stage 1: fused <t,s> + ||t||^2 per-block partial sums.
//
// t_raw[2*i]   = Re(t_i),  t_raw[2*i+1] = Im(t_i)
// s_raw[2*i]   = Re(s_i),  s_raw[2*i+1] = Im(s_i)
//
// Each block accumulates:
//   ts_re = sum_i  Re(conj(t_i)*s_i) = sum_i (tr*sr + ti*si)
//   ts_im = sum_i  Im(conj(t_i)*s_i) = sum_i (tr*si - ti*sr)
//   tt    = sum_i |t_i|^2            = sum_i (tr*tr + ti*ti)
// into shared memory via a tree reduction, then writes one triple to partials.

extern "C" __global__ __launch_bounds__(256, 4)
void fused_dot_sqnorm_partials(
    const double* __restrict__ t_raw,   // interleaved complex128 as float64
    const double* __restrict__ s_raw,   // interleaved complex128 as float64
    double* __restrict__ partials,      // (num_blocks, 3) float64 output
    int N                               // number of complex elements
)
{
    __shared__ double sh_ts_re[256];
    __shared__ double sh_ts_im[256];
    __shared__ double sh_tt[256];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int start  = blockIdx.x * blockDim.x + tid;

    double acc_ts_re = 0.0;
    double acc_ts_im = 0.0;
    double acc_tt    = 0.0;

    // Grid-stride loop over complex elements.
    for (int i = start; i < N; i += stride) {
        double tr = t_raw[2 * i];
        double ti = t_raw[2 * i + 1];
        double sr = s_raw[2 * i];
        double si = s_raw[2 * i + 1];
        // conj(t_i) * s_i = (tr - i*ti)*(sr + i*si)
        //                 = (tr*sr + ti*si) + i*(tr*si - ti*sr)
        acc_ts_re += tr * sr + ti * si;
        acc_ts_im += tr * si - ti * sr;
        acc_tt    += tr * tr + ti * ti;
    }

    sh_ts_re[tid] = acc_ts_re;
    sh_ts_im[tid] = acc_ts_im;
    sh_tt[tid]    = acc_tt;
    __syncthreads();

    // Tree reduction within the block (power-of-2 unrolling; blockDim.x=256).
    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh_ts_re[tid] += sh_ts_re[tid + half];
            sh_ts_im[tid] += sh_ts_im[tid + half];
            sh_tt[tid]    += sh_tt[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int base = blockIdx.x * 3;
        partials[base + 0] = sh_ts_re[0];
        partials[base + 1] = sh_ts_im[0];
        partials[base + 2] = sh_tt[0];
    }
}
"""

# ---------------------------------------------------------------------------
# CUDA source: stage 2 — 1-block finalize
# ---------------------------------------------------------------------------

_STAGE2_SRC = r"""
// Stage 2: reduce num_blocks triples from stage-1 into two scalars.
// Launched as <<<1, 256>>>.
// Writes:
//   out_ts[0] = ts_re, out_ts[1] = ts_im   (packed complex128 = 2 doubles)
//   out_tt[0] = tt                          (float64)

extern "C" __global__
void fused_dot_sqnorm_finalize(
    const double* __restrict__ partials,  // (num_blocks, 3)
    double* __restrict__ out_ts,          // 2 doubles (re, im of complex128 0-D)
    double* __restrict__ out_tt,          // 1 double  (float64 0-D)
    int num_blocks
)
{
    __shared__ double sh_ts_re[256];
    __shared__ double sh_ts_im[256];
    __shared__ double sh_tt[256];

    int tid = threadIdx.x;

    double acc_ts_re = 0.0;
    double acc_ts_im = 0.0;
    double acc_tt    = 0.0;

    // Each thread sweeps its slice of the num_blocks partial rows.
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        acc_ts_re += partials[b * 3 + 0];
        acc_ts_im += partials[b * 3 + 1];
        acc_tt    += partials[b * 3 + 2];
    }

    sh_ts_re[tid] = acc_ts_re;
    sh_ts_im[tid] = acc_ts_im;
    sh_tt[tid]    = acc_tt;
    __syncthreads();

    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh_ts_re[tid] += sh_ts_re[tid + half];
            sh_ts_im[tid] += sh_ts_im[tid + half];
            sh_tt[tid]    += sh_tt[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_ts[0] = sh_ts_re[0];
        out_ts[1] = sh_ts_im[0];
        out_tt[0] = sh_tt[0];
    }
}
"""

# ---------------------------------------------------------------------------
# Lazy kernel compilation
# ---------------------------------------------------------------------------

# Cache MP count per device id; queried 62M+ times per prod run otherwise.
_DEVICE_NUM_SMS: dict[int, int] = {}


def _num_sms() -> int:
    """Return the active device's SM count, cached after first call."""
    dev = cp.cuda.Device()
    dev_id = int(dev.id)
    cached = _DEVICE_NUM_SMS.get(dev_id)
    if cached is None:
        cached = int(dev.attributes["MultiProcessorCount"])
        _DEVICE_NUM_SMS[dev_id] = cached
    return cached


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fused_dot_sqnorm_into(
    t: cp.ndarray,
    s: cp.ndarray,
    partials: cp.ndarray,
    out_ts: cp.ndarray,
    out_tt: cp.ndarray,
) -> None:
    """Fused <t,s> (conjugate on t) and ‖t‖² into device scalars.

    Parameters
    ----------
    t:
        complex128 array, any shape (raveled internally).
    s:
        complex128 array, same shape as t.
    partials:
        float64 buffer of shape (STAGE1_MAX_BLOCKS, 3). Pre-allocated by
        BiCGSTABWorkspace; stage-1 writes its per-block sums here.
    out_ts:
        0-D complex128 device scalar; receives <t, s> = sum_i conj(t_i)*s_i.
    out_tt:
        0-D float64 device scalar; receives ‖t‖² = sum_i |t_i|².

    Returns
    -------
    None (out_ts and out_tt are mutated in place).
    """
    if t.shape != s.shape:
        raise ValueError(
            f"t and s must have the same shape, got {t.shape} and {s.shape}"
        )
    if t.dtype != cp.complex128 or s.dtype != cp.complex128:
        raise TypeError(f"t and s must be complex128, got {t.dtype} and {s.dtype}")
    if partials.dtype != cp.float64:
        raise TypeError(f"partials must be float64, got {partials.dtype}")
    if partials.ndim != 2 or partials.shape[1] != 3 or partials.shape[0] < 1:
        raise ValueError(
            f"partials must have shape (nblocks, 3), got {partials.shape}"
        )
    if not partials.flags.c_contiguous:
        raise ValueError("partials must be C-contiguous")
    if out_ts.shape != () or out_ts.dtype != cp.complex128:
        raise TypeError(
            "out_ts must be a 0-D complex128 scalar, "
            f"got {out_ts.shape}/{out_ts.dtype}"
        )
    if out_tt.shape != () or out_tt.dtype != cp.float64:
        raise TypeError(
            "out_tt must be a 0-D float64 scalar, "
            f"got {out_tt.shape}/{out_tt.dtype}"
        )

    # Ravel and ensure contiguous storage before viewing as raw float64.
    t_c = cp.ascontiguousarray(t.ravel())
    s_c = cp.ascontiguousarray(s.ravel())
    N = t_c.size

    # Compute stage-1 grid size. MP count is cached per device.
    num_sms = _num_sms()
    num_blocks = min(num_sms * 8, (N + STAGE1_BLOCK - 1) // STAGE1_BLOCK)
    num_blocks = max(1, min(num_blocks, partials.shape[0]))

    # View complex128 arrays as raw float64 for the kernel.
    t_raw = t_c.view(cp.float64)   # shape (2*N,)
    s_raw = s_c.view(cp.float64)   # shape (2*N,)

    # Stage 1: per-block partials — grid-stride over N complex elements.
    _get_kernel("fused_dot_sqnorm_partials")(
        (num_blocks,),
        (STAGE1_BLOCK,),
        (t_raw, s_raw, partials.ravel(), cp.int32(N)),
    )

    # Stage 2: finalize.
    # out_ts is a 0-D complex128 scalar; reshape to (1,) before viewing as
    # float64 — CuPy does not allow dtype-changing view on 0-D arrays.
    out_ts_f = out_ts.reshape(1).view(cp.float64)  # shape (2,): [re, im]
    out_tt_f = out_tt.reshape(1)                   # shape (1,): [tt]

    _get_kernel("fused_dot_sqnorm_finalize")(
        (1,),
        (STAGE1_BLOCK,),
        (partials.ravel(), out_ts_f, out_tt_f, cp.int32(num_blocks)),
    )


# ---------------------------------------------------------------------------
# complex64 -> double-accumulation reductions
# ---------------------------------------------------------------------------
#
# These mirror the complex128 stage-1/stage-2 pair above, but read complex64
# operands as interleaved float32 and accumulate in double registers. This is
# the c64-mixed-reduce path: the dot/sqnorm round-off is bounded at double
# precision WITHOUT materializing complex128 upcast copies of the operands
# (which is what ``a.astype(complex128)`` + ``cp.vdot`` did — the
# ``cupy_copy__complex64_complex128`` overhead seen in nsys). Each float32
# operand is promoted to double inside the kernel registers, so the products
# and sums carry full double precision; only the inputs stay at single width
# in DRAM, halving the bytes read vs the upcast-then-reduce path.

_STAGE1_C64_SRC = r"""
// Stage 1 (complex64 inputs): fused <t,s> + ||t||^2 per-block partial sums.
//
// t_raw[2*i]   = Re(t_i) (float32),  t_raw[2*i+1] = Im(t_i) (float32)
// s_raw[2*i]   = Re(s_i) (float32),  s_raw[2*i+1] = Im(s_i) (float32)
//
// Reads float32, promotes to double in-register, accumulates in double:
//   ts_re = sum_i (tr*sr + ti*si)
//   ts_im = sum_i (tr*si - ti*sr)
//   tt    = sum_i (tr*tr + ti*ti)

extern "C" __global__ __launch_bounds__(256, 4)
void fused_dot_sqnorm_partials_c64(
    const float* __restrict__ t_raw,    // interleaved complex64 as float32
    const float* __restrict__ s_raw,    // interleaved complex64 as float32
    double* __restrict__ partials,      // (num_blocks, 3) float64 output
    int N                               // number of complex elements
)
{
    __shared__ double sh_ts_re[256];
    __shared__ double sh_ts_im[256];
    __shared__ double sh_tt[256];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int start  = blockIdx.x * blockDim.x + tid;

    double acc_ts_re = 0.0;
    double acc_ts_im = 0.0;
    double acc_tt    = 0.0;

    for (int i = start; i < N; i += stride) {
        double tr = (double) t_raw[2 * i];
        double ti = (double) t_raw[2 * i + 1];
        double sr = (double) s_raw[2 * i];
        double si = (double) s_raw[2 * i + 1];
        acc_ts_re += tr * sr + ti * si;
        acc_ts_im += tr * si - ti * sr;
        acc_tt    += tr * tr + ti * ti;
    }

    sh_ts_re[tid] = acc_ts_re;
    sh_ts_im[tid] = acc_ts_im;
    sh_tt[tid]    = acc_tt;
    __syncthreads();

    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh_ts_re[tid] += sh_ts_re[tid + half];
            sh_ts_im[tid] += sh_ts_im[tid + half];
            sh_tt[tid]    += sh_tt[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int base = blockIdx.x * 3;
        partials[base + 0] = sh_ts_re[0];
        partials[base + 1] = sh_ts_im[0];
        partials[base + 2] = sh_tt[0];
    }
}
"""

# The stage-2 finalize is dtype-agnostic (reduces float64 partials into two
# float64 scalars), so the complex64 path reuses ``fused_dot_sqnorm_finalize``.


def fused_dot_sqnorm_into_c64(
    t: cp.ndarray,
    s: cp.ndarray,
    partials: cp.ndarray,
    out_ts: cp.ndarray,
    out_tt: cp.ndarray,
) -> None:
    """Fused <t,s> (conjugate on t) and ‖t‖² for complex64 operands.

    Identical semantics to :func:`fused_dot_sqnorm_into` but the operands are
    complex64. The kernel promotes each float32 component to double and
    accumulates in double, so no complex128 upcast copy of ``t``/``s`` is
    materialized. Outputs land in the same complex128/float64 scalars used by
    the c128 path.

    Parameters
    ----------
    t, s:
        complex64 arrays, same shape (raveled internally).
    partials:
        float64 buffer of shape (STAGE1_MAX_BLOCKS, 3).
    out_ts:
        0-D complex128 device scalar; receives <t, s> = sum_i conj(t_i)*s_i.
    out_tt:
        0-D float64 device scalar; receives ‖t‖² = sum_i |t_i|².
    """
    if t.shape != s.shape:
        raise ValueError(
            f"t and s must have the same shape, got {t.shape} and {s.shape}"
        )
    if t.dtype != cp.complex64 or s.dtype != cp.complex64:
        raise TypeError(f"t and s must be complex64, got {t.dtype} and {s.dtype}")
    if partials.dtype != cp.float64:
        raise TypeError(f"partials must be float64, got {partials.dtype}")
    if partials.ndim != 2 or partials.shape[1] != 3 or partials.shape[0] < 1:
        raise ValueError(
            f"partials must have shape (nblocks, 3), got {partials.shape}"
        )
    if not partials.flags.c_contiguous:
        raise ValueError("partials must be C-contiguous")
    if out_ts.shape != () or out_ts.dtype not in (cp.complex64, cp.complex128):
        raise TypeError(
            "out_ts must be a 0-D complex64/complex128 scalar, "
            f"got {out_ts.shape}/{out_ts.dtype}"
        )
    if out_tt.shape != () or out_tt.dtype != cp.float64:
        raise TypeError(
            "out_tt must be a 0-D float64 scalar, "
            f"got {out_tt.shape}/{out_tt.dtype}"
        )

    t_c = cp.ascontiguousarray(t.ravel())
    s_c = cp.ascontiguousarray(s.ravel())
    N = t_c.size

    num_sms = _num_sms()
    num_blocks = min(num_sms * 8, (N + STAGE1_BLOCK - 1) // STAGE1_BLOCK)
    num_blocks = max(1, min(num_blocks, partials.shape[0]))

    t_raw = t_c.view(cp.float32)   # shape (2*N,)
    s_raw = s_c.view(cp.float32)   # shape (2*N,)

    _get_kernel("fused_dot_sqnorm_partials_c64")(
        (num_blocks,),
        (STAGE1_BLOCK,),
        (t_raw, s_raw, partials.ravel(), cp.int32(N)),
    )

    out_tt_f = out_tt.reshape(1)                   # shape (1,): [tt]
    if out_ts.dtype == cp.complex128:
        out_ts_f = out_ts.reshape(1).view(cp.float64)  # (2,): [re, im]
        _get_kernel("fused_dot_sqnorm_finalize")(
            (1,),
            (STAGE1_BLOCK,),
            (partials.ravel(), out_ts_f, out_tt_f, cp.int32(num_blocks)),
        )
    else:
        # complex64 out_ts: finalize into a c128 scratch, then cast down.
        ts_tmp = cp.empty((), dtype=cp.complex128)
        ts_tmp_f = ts_tmp.reshape(1).view(cp.float64)
        _get_kernel("fused_dot_sqnorm_finalize")(
            (1,),
            (STAGE1_BLOCK,),
            (partials.ravel(), ts_tmp_f, out_tt_f, cp.int32(num_blocks)),
        )
        out_ts[...] = ts_tmp.astype(out_ts.dtype)


_STAGE1_DOT_C64_SRC = r"""
// Stage 1 (complex64 inputs): <a, b> = sum_i conj(a_i)*b_i per-block partials.
// Reads float32, accumulates the complex dot in double registers.
//   ab_re = sum_i (ar*br + ai*bi)
//   ab_im = sum_i (ar*bi - ai*br)

extern "C" __global__ __launch_bounds__(256, 4)
void dot_partials_c64(
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    double* __restrict__ partials,      // (num_blocks, 2) float64 output
    int N
)
{
    __shared__ double sh_re[256];
    __shared__ double sh_im[256];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int start  = blockIdx.x * blockDim.x + tid;

    double acc_re = 0.0;
    double acc_im = 0.0;

    for (int i = start; i < N; i += stride) {
        double ar = (double) a_raw[2 * i];
        double ai = (double) a_raw[2 * i + 1];
        double br = (double) b_raw[2 * i];
        double bi = (double) b_raw[2 * i + 1];
        acc_re += ar * br + ai * bi;
        acc_im += ar * bi - ai * br;
    }

    sh_re[tid] = acc_re;
    sh_im[tid] = acc_im;
    __syncthreads();

    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh_re[tid] += sh_re[tid + half];
            sh_im[tid] += sh_im[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int base = blockIdx.x * 2;
        partials[base + 0] = sh_re[0];
        partials[base + 1] = sh_im[0];
    }
}
"""

_STAGE2_DOT_SRC = r"""
// Stage 2: reduce num_blocks (re, im) pairs into one complex128 scalar.
extern "C" __global__
void dot_finalize(
    const double* __restrict__ partials,  // (num_blocks, 2)
    double* __restrict__ out_ab,          // 2 doubles (re, im of complex128 0-D)
    int num_blocks
)
{
    __shared__ double sh_re[256];
    __shared__ double sh_im[256];

    int tid = threadIdx.x;
    double acc_re = 0.0;
    double acc_im = 0.0;

    for (int b = tid; b < num_blocks; b += blockDim.x) {
        acc_re += partials[b * 2 + 0];
        acc_im += partials[b * 2 + 1];
    }

    sh_re[tid] = acc_re;
    sh_im[tid] = acc_im;
    __syncthreads();

    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh_re[tid] += sh_re[tid + half];
            sh_im[tid] += sh_im[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_ab[0] = sh_re[0];
        out_ab[1] = sh_im[0];
    }
}
"""

def dot_into_c64(
    a: cp.ndarray,
    b: cp.ndarray,
    partials: cp.ndarray,
    out_ab: cp.ndarray,
) -> None:
    """Complex inner product <a, b> = sum_i conj(a_i)*b_i for complex64 operands.

    Promotes float32 components to double in-register and accumulates the dot
    in double, then casts down to ``out_ab``'s dtype. No complex128 upcast copy
    of ``a``/``b`` is materialized. ``out_ab`` may be complex128 (full
    double-accumulated result) or complex64 (result cast down on store).

    Parameters
    ----------
    a, b:
        complex64 arrays, same shape (raveled internally).
    partials:
        float64 buffer of shape (>=1, >=2). Reuses a workspace's reduction
        partials slab (which is (STAGE1_MAX_BLOCKS, 3)); only the first two
        columns are used.
    out_ab:
        0-D complex64 or complex128 device scalar; receives <a, b>.
    """
    if a.shape != b.shape:
        raise ValueError(
            f"a and b must have the same shape, got {a.shape} and {b.shape}"
        )
    if a.dtype != cp.complex64 or b.dtype != cp.complex64:
        raise TypeError(f"a and b must be complex64, got {a.dtype} and {b.dtype}")
    if partials.dtype != cp.float64:
        raise TypeError(f"partials must be float64, got {partials.dtype}")
    if partials.ndim != 2 or partials.shape[1] < 2 or partials.shape[0] < 1:
        raise ValueError(
            f"partials must have shape (nblocks, >=2), got {partials.shape}"
        )
    if not partials.flags.c_contiguous:
        raise ValueError("partials must be C-contiguous")
    if out_ab.shape != () or out_ab.dtype not in (cp.complex64, cp.complex128):
        raise TypeError(
            "out_ab must be a 0-D complex64/complex128 scalar, "
            f"got {out_ab.shape}/{out_ab.dtype}"
        )

    a_c = cp.ascontiguousarray(a.ravel())
    b_c = cp.ascontiguousarray(b.ravel())
    N = a_c.size

    num_sms = _num_sms()
    num_blocks = min(num_sms * 8, (N + STAGE1_BLOCK - 1) // STAGE1_BLOCK)
    num_blocks = max(1, min(num_blocks, partials.shape[0]))

    a_raw = a_c.view(cp.float32)
    b_raw = b_c.view(cp.float32)

    # The (nblocks, 3) partials slab is row-major; the dot kernel writes a
    # (nblocks, 2) layout. Use a dedicated contiguous view of the first
    # 2*num_blocks doubles to keep stride-2 addressing inside the kernel.
    part_flat = partials.ravel()[: num_blocks * 2]

    _get_kernel("dot_partials_c64")(
        (num_blocks,),
        (STAGE1_BLOCK,),
        (a_raw, b_raw, part_flat, cp.int32(N)),
    )

    if out_ab.dtype == cp.complex128:
        out_f = out_ab.reshape(1).view(cp.float64)  # (2,): [re, im]
        _get_kernel("dot_finalize")(
            (1,),
            (STAGE1_BLOCK,),
            (part_flat, out_f, cp.int32(num_blocks)),
        )
    else:
        # complex64 out: finalize into a scratch c128 scalar, then cast down.
        tmp = cp.empty((), dtype=cp.complex128)
        tmp_f = tmp.reshape(1).view(cp.float64)
        _get_kernel("dot_finalize")(
            (1,),
            (STAGE1_BLOCK,),
            (part_flat, tmp_f, cp.int32(num_blocks)),
        )
        out_ab[...] = tmp.astype(out_ab.dtype)


# ---------------------------------------------------------------------------
# complex128 standalone dot / sqnorm (allocation-free capture path)
# ---------------------------------------------------------------------------
#
# The BiCGSTAB rho/r0v dots and the residual/b sqnorms used to fall back to
# ``cp.vdot`` (cuBLAS device-pointer reductions are opt-in-disabled), which
# allocates pool temporaries on every call — inside the captured step-graph
# region. These two-stage RawKernel pairs mirror the c64 machinery above and
# write into preallocated device scalars: nothing allocates inside capture.
# Both eager and graph solvers route through the same helpers, so eager-vs-
# graph bit parity is preserved; results differ from cp.vdot only in
# reduction order (~1e-16 relative).

_STAGE1_DOT_C128_SRC = r"""
// Stage 1 (complex128 inputs): <a, b> = sum_i conj(a_i)*b_i per-block partials.
//   ab_re = sum_i (ar*br + ai*bi)
//   ab_im = sum_i (ar*bi - ai*br)

extern "C" __global__ __launch_bounds__(256, 4)
void dot_partials_c128(
    const double* __restrict__ a_raw,   // interleaved complex128 as float64
    const double* __restrict__ b_raw,
    double* __restrict__ partials,      // (num_blocks, 2) float64 output
    int N
)
{
    __shared__ double sh_re[256];
    __shared__ double sh_im[256];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int start  = blockIdx.x * blockDim.x + tid;

    double acc_re = 0.0;
    double acc_im = 0.0;

    for (int i = start; i < N; i += stride) {
        double ar = a_raw[2 * i];
        double ai = a_raw[2 * i + 1];
        double br = b_raw[2 * i];
        double bi = b_raw[2 * i + 1];
        acc_re += ar * br + ai * bi;
        acc_im += ar * bi - ai * br;
    }

    sh_re[tid] = acc_re;
    sh_im[tid] = acc_im;
    __syncthreads();

    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh_re[tid] += sh_re[tid + half];
            sh_im[tid] += sh_im[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int base = blockIdx.x * 2;
        partials[base + 0] = sh_re[0];
        partials[base + 1] = sh_im[0];
    }
}
"""

_STAGE1_SQNORM_C128_SRC = r"""
// Stage 1 (complex128 input): ||a||^2 = sum_i |a_i|^2 per-block partials.

extern "C" __global__ __launch_bounds__(256, 4)
void sqnorm_partials_c128(
    const double* __restrict__ a_raw,   // interleaved complex128 as float64
    double* __restrict__ partials,      // (num_blocks,) float64 output
    int N
)
{
    __shared__ double sh[256];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int start  = blockIdx.x * blockDim.x + tid;

    double acc = 0.0;
    for (int i = start; i < N; i += stride) {
        double ar = a_raw[2 * i];
        double ai = a_raw[2 * i + 1];
        acc += ar * ar + ai * ai;
    }

    sh[tid] = acc;
    __syncthreads();

    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh[tid] += sh[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partials[blockIdx.x] = sh[0];
    }
}
"""

_STAGE2_SQNORM_SRC = r"""
// Stage 2: reduce num_blocks doubles into one float64 scalar.
extern "C" __global__
void sqnorm_finalize(
    const double* __restrict__ partials,
    double* __restrict__ out,           // 1 double (float64 0-D)
    int num_blocks
)
{
    __shared__ double sh[256];

    int tid = threadIdx.x;
    double acc = 0.0;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        acc += partials[b];
    }
    sh[tid] = acc;
    __syncthreads();

    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh[tid] += sh[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[0] = sh[0];
    }
}
"""

def dot_into_c128(
    a: cp.ndarray,
    b: cp.ndarray,
    partials: cp.ndarray,
    out_ab: cp.ndarray,
) -> None:
    """Complex inner product <a, b> = sum_i conj(a_i)*b_i, complex128 operands.

    Allocation-free (writes stage-1 partials into the caller's slab and the
    result into the caller's 0-D complex128 scalar) — safe inside CUDA-graph
    capture. Deterministic two-stage reduction (same design rationale as
    ``fused_dot_sqnorm_into``).

    Parameters
    ----------
    a, b:
        complex128 arrays, same shape, C-contiguous (raveled internally).
    partials:
        float64 buffer of shape (>=1, >=2); reuses the workspace's
        (STAGE1_MAX_BLOCKS, 3) reduction slab.
    out_ab:
        0-D complex128 device scalar; receives <a, b>.
    """
    if a.shape != b.shape:
        raise ValueError(
            f"a and b must have the same shape, got {a.shape} and {b.shape}"
        )
    if a.dtype != cp.complex128 or b.dtype != cp.complex128:
        raise TypeError(f"a and b must be complex128, got {a.dtype} and {b.dtype}")
    if partials.dtype != cp.float64:
        raise TypeError(f"partials must be float64, got {partials.dtype}")
    if partials.ndim != 2 or partials.shape[1] < 2 or partials.shape[0] < 1:
        raise ValueError(
            f"partials must have shape (nblocks, >=2), got {partials.shape}"
        )
    if not partials.flags.c_contiguous:
        raise ValueError("partials must be C-contiguous")
    if out_ab.shape != () or out_ab.dtype != cp.complex128:
        raise TypeError(
            "out_ab must be a 0-D complex128 scalar, "
            f"got {out_ab.shape}/{out_ab.dtype}"
        )

    a_c = cp.ascontiguousarray(a.ravel())
    b_c = cp.ascontiguousarray(b.ravel())
    N = a_c.size

    num_sms = _num_sms()
    num_blocks = min(num_sms * 8, (N + STAGE1_BLOCK - 1) // STAGE1_BLOCK)
    num_blocks = max(1, min(num_blocks, partials.shape[0]))

    a_raw = a_c.view(cp.float64)
    b_raw = b_c.view(cp.float64)
    part_flat = partials.ravel()[: num_blocks * 2]

    _get_kernel("dot_partials_c128")(
        (num_blocks,),
        (STAGE1_BLOCK,),
        (a_raw, b_raw, part_flat, cp.int32(N)),
    )

    out_f = out_ab.reshape(1).view(cp.float64)  # (2,): [re, im]
    _get_kernel("dot_finalize")(
        (1,),
        (STAGE1_BLOCK,),
        (part_flat, out_f, cp.int32(num_blocks)),
    )


def sqnorm_into_c128(
    a: cp.ndarray,
    partials: cp.ndarray,
    out: cp.ndarray,
) -> None:
    """``||a||^2`` into a 0-D float64 device scalar, complex128 operand.

    Allocation-free two-stage reduction (see :func:`dot_into_c128`).
    """
    if a.dtype != cp.complex128:
        raise TypeError(f"a must be complex128, got {a.dtype}")
    if partials.dtype != cp.float64:
        raise TypeError(f"partials must be float64, got {partials.dtype}")
    if partials.ndim != 2 or partials.shape[0] < 1:
        raise ValueError(
            f"partials must have shape (nblocks, >=1), got {partials.shape}"
        )
    if not partials.flags.c_contiguous:
        raise ValueError("partials must be C-contiguous")
    if out.shape != () or out.dtype != cp.float64:
        raise TypeError(
            f"out must be a 0-D float64 scalar, got {out.shape}/{out.dtype}"
        )

    a_c = cp.ascontiguousarray(a.ravel())
    N = a_c.size

    num_sms = _num_sms()
    num_blocks = min(num_sms * 8, (N + STAGE1_BLOCK - 1) // STAGE1_BLOCK)
    num_blocks = max(1, min(num_blocks, partials.shape[0]))

    a_raw = a_c.view(cp.float64)
    part_flat = partials.ravel()[:num_blocks]

    _get_kernel("sqnorm_partials_c128")(
        (num_blocks,),
        (STAGE1_BLOCK,),
        (a_raw, part_flat, cp.int32(N)),
    )

    out_f = out.reshape(1)
    _get_kernel("sqnorm_finalize")(
        (1,),
        (STAGE1_BLOCK,),
        (part_flat, out_f, cp.int32(num_blocks)),
    )


_STAGE1_SQNORM_C64_SRC = r"""
// Stage 1 (complex64 input): ||a||^2 = sum_i |a_i|^2 per-block partials.
// Reads float32, promotes to double in-register, accumulates in double.

extern "C" __global__ __launch_bounds__(256, 4)
void sqnorm_partials_c64(
    const float* __restrict__ a_raw,    // interleaved complex64 as float32
    double* __restrict__ partials,      // (num_blocks,) float64 output
    int N
)
{
    __shared__ double sh[256];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int start  = blockIdx.x * blockDim.x + tid;

    double acc = 0.0;
    for (int i = start; i < N; i += stride) {
        double ar = (double) a_raw[2 * i];
        double ai = (double) a_raw[2 * i + 1];
        acc += ar * ar + ai * ai;
    }

    sh[tid] = acc;
    __syncthreads();

    for (int half = blockDim.x >> 1; half > 0; half >>= 1) {
        if (tid < half) {
            sh[tid] += sh[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partials[blockIdx.x] = sh[0];
    }
}
"""


def sqnorm_into_c64(
    a: cp.ndarray,
    partials: cp.ndarray,
    out: cp.ndarray,
) -> None:
    """``||a||^2`` into a 0-D float64 device scalar, complex64 operand.

    Double-accumulated (float32 components promoted in-register), so the
    residual/threshold scalars stay full float64 under c64-mixed-reduce.
    Allocation-free two-stage reduction (see :func:`dot_into_c128`) — safe
    inside CUDA-graph capture.
    """
    if a.dtype != cp.complex64:
        raise TypeError(f"a must be complex64, got {a.dtype}")
    if partials.dtype != cp.float64:
        raise TypeError(f"partials must be float64, got {partials.dtype}")
    if partials.ndim != 2 or partials.shape[0] < 1:
        raise ValueError(
            f"partials must have shape (nblocks, >=1), got {partials.shape}"
        )
    if not partials.flags.c_contiguous:
        raise ValueError("partials must be C-contiguous")
    if out.shape != () or out.dtype != cp.float64:
        raise TypeError(
            f"out must be a 0-D float64 scalar, got {out.shape}/{out.dtype}"
        )

    a_c = cp.ascontiguousarray(a.ravel())
    N = a_c.size

    num_sms = _num_sms()
    num_blocks = min(num_sms * 8, (N + STAGE1_BLOCK - 1) // STAGE1_BLOCK)
    num_blocks = max(1, min(num_blocks, partials.shape[0]))

    a_raw = a_c.view(cp.float32)
    part_flat = partials.ravel()[:num_blocks]

    _get_kernel("sqnorm_partials_c64")(
        (num_blocks,),
        (STAGE1_BLOCK,),
        (a_raw, part_flat, cp.int32(N)),
    )

    out_f = out.reshape(1)
    _get_kernel("sqnorm_finalize")(
        (1,),
        (STAGE1_BLOCK,),
        (part_flat, out_f, cp.int32(num_blocks)),
    )


# ---------------------------------------------------------------------------
# Kernel registry (see _get_kernel at the top of the module)
# ---------------------------------------------------------------------------

_KERNEL_SOURCES: dict[str, str] = {
    "fused_dot_sqnorm_partials": _STAGE1_SRC,
    "fused_dot_sqnorm_finalize": _STAGE2_SRC,
    "fused_dot_sqnorm_partials_c64": _STAGE1_C64_SRC,
    "dot_partials_c64": _STAGE1_DOT_C64_SRC,
    "dot_finalize": _STAGE2_DOT_SRC,
    "dot_partials_c128": _STAGE1_DOT_C128_SRC,
    "sqnorm_partials_c128": _STAGE1_SQNORM_C128_SRC,
    "sqnorm_finalize": _STAGE2_SQNORM_SRC,
    "sqnorm_partials_c64": _STAGE1_SQNORM_C64_SRC,
}
