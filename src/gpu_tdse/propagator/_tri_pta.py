"""Parallel-Thomas batched solver following PfSolve, Eqs. 12–18 and §2.3.1.

Local Thomas solves eliminate chunk interiors; hierarchical warp-shuffle PCR
solves the reduced interface system before reconstruction. Matrix factors are
reused. Register and streaming variants differ only in scratch placement.
"""

from __future__ import annotations

import math

import numpy as np
import cupy as cp

from gpu_tdse.propagator._tri_kernels import channel_grid

P_MAX = 1024
WARP = 32
# Largest rows-per-thread the register-resident variant is tried at.
R_REG_MAX = 48
# Auto block sizing: the optimum sits at ~10-32 rows per thread with 4-16
# warps per system on every production shape; 32 warps (v1's shape) is the
# worst point and 1 warp only wins nothing. So aim at R_TARGET rows per
# thread and cap the block at W_MAX warps (register cap 128 at 512 threads
# keeps R <= ~18 spill-free; larger Nr spills a little or streams).
R_TARGET = 16
W_MAX = 16
_REG_FILE = 65536  # 32-bit registers per SM (every arch since Kepler)

_SRC = r"""
#include <cuComplex.h>

#define R @R@
#define STREAM @STREAM@
typedef @T@ T;

__device__ __forceinline__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
/* y - a*b */
__device__ __forceinline__ double2 cmsub(double2 y, double2 a, double2 b) {
    return make_double2(y.x - (a.x * b.x - a.y * b.y),
                        y.y - (a.x * b.y + a.y * b.x));
}
__device__ __forceinline__ double2 cadd(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
}
__device__ __forceinline__ double2 crecip(double2 a) {
    double s = 1.0 / (a.x * a.x + a.y * a.y);
    return make_double2(a.x * s, -a.y * s);
}
__device__ __forceinline__ double2 ld(const T* __restrict__ p, long long i) {
    T v = p[i];
    return make_double2((double)v.x, (double)v.y);
}
__device__ __forceinline__ void st(T* __restrict__ p, long long i, double2 v) {
    T o;
    o.x = (@RT@)v.x;
    o.y = (@RT@)v.y;
    p[i] = o;
}

extern "C" __global__ void __launch_bounds__(@MAXT@, 1)
@NAME@(
    const T* __restrict__ d_in,
    T* __restrict__ x_out,
    T* __restrict__ scratch,          /* STREAM only: [c][j][p] */
    const T* __restrict__ al,         /* [m][j][p] sub-diagonal, 0 at j=0 */
    const T* __restrict__ ib,         /* [m][j][p] 1/b'_j */
    const T* __restrict__ cq,         /* [m][j][p] c'_j, 0 at j=R-1 */
    const T* __restrict__ vs,         /* [m][j][p] left spike  */
    const T* __restrict__ ws,         /* [m][j][p] right spike */
    const T* __restrict__ rA,         /* [m][p] reduced sub-diagonal */
    const T* __restrict__ rB,         /* [m][p] reduced diagonal */
    const T* __restrict__ rC,         /* [m][p] reduced super-diagonal */
    const T* __restrict__ ka,         /* [m][p] a_{pR}: weight of y_{p-1}[R-1] in D */
    const T* __restrict__ kc,         /* [m][p] c_{pR}: weight of y_p[1] in D */
    const int* __restrict__ l_of_c,   /* [nb] channel -> matrix, or unused */
    int has_map,
    long long N, int nb, int P, int P_pad)
{
    extern __shared__ double2 sm[];
    const double2 zero = make_double2(0.0, 0.0);

    /* channel index spills into blockIdx.z past 65535 (channel_grid) */
    const long long c = (long long)blockIdx.y + (long long)blockIdx.z * gridDim.y;
    if (c >= nb) return;                      /* block-uniform */
    const int p = threadIdx.x;
    const int m = has_map ? l_of_c[c] : (int)c;
    const long long cb = (long long)m * R * P_pad + p;   /* + j*P_pad */
    const long long rb = c * N + (long long)p * R;        /* chunk row base */
    /* rows of this chunk that exist (0 for the padded threads p >= P) */
    int nrow = 0;
    if (p < P) {
        long long left = N - (long long)p * R;
        nrow = (left < R) ? (int)left : R;
    }

    /* y[0] = raw interface RHS d_{pR}; y[1..R-1] = interior local solve */
    double2 y1, yl;          /* interior first / last after the local solve */
#if !STREAM
    double2 y[R];
    #pragma unroll
    for (int j = 0; j < R; ++j)
        y[j] = (j < nrow) ? ld(d_in, rb + j) : zero;
    {
        double2 prev = zero;
        #pragma unroll
        for (int j = 1; j < R; ++j) {
            double2 a = ld(al, cb + (long long)j * P_pad);
            double2 b = ld(ib, cb + (long long)j * P_pad);
            y[j] = cmul(cmsub(y[j], a, prev), b);
            prev = y[j];
        }
        double2 nxt = zero;
        #pragma unroll
        for (int j = R - 1; j >= 1; --j) {
            double2 q = ld(cq, cb + (long long)j * P_pad);
            y[j] = cmsub(y[j], q, nxt);
            nxt = y[j];
        }
    }
    y1 = (R > 1) ? y[R > 1 ? 1 : 0] : zero;
    yl = (R > 1) ? y[R - 1] : zero;
    const double2 d0 = y[0];
#else
    const long long sb = (c * R) * (long long)P_pad + p;  /* scratch [c][j][p] */
    const double2 d0 = (0 < nrow) ? ld(d_in, rb) : zero;
    {
        double2 prev = zero;
        #pragma unroll @UNR@
        for (int j = 1; j < R; ++j) {
            double2 dj = (j < nrow) ? ld(d_in, rb + j) : zero;
            double2 a = ld(al, cb + (long long)j * P_pad);
            double2 b = ld(ib, cb + (long long)j * P_pad);
            double2 t = cmul(cmsub(dj, a, prev), b);
            st(scratch, sb + (long long)j * P_pad, t);
            prev = t;
        }
        double2 nxt = zero;
        yl = zero;
        y1 = zero;
        #pragma unroll @UNR@
        for (int j = R - 1; j >= 1; --j) {
            double2 q = ld(cq, cb + (long long)j * P_pad);
            double2 t = ld(scratch, sb + (long long)j * P_pad);
            t = cmsub(t, q, nxt);
            st(scratch, sb + (long long)j * P_pad, t);
            nxt = t;
            if (j == R - 1) yl = t;
            y1 = t;
        }
    }
#endif

    /* --- reduced tridiagonal system in the interface unknowns f_p -------- */
    const int lane = p & 31;
    const int wid = p >> 5;
    const int W = P_pad >> 5;
    /* smem: [0..P_pad) yl exchange; then 11 W-sized level-2 arrays */
    double2* xl = sm;
    double2* q = sm + P_pad;      /* q[k*W + w], k = 0..10 */
    xl[p] = yl;
    __syncthreads();
    const double2 yprev = (p > 0) ? xl[p - 1] : zero;     /* y_{p-1}[R-1] */
    const long long mb = (long long)m * P_pad + p;
    /* slice row: a f_{p-1} + b f_p + c f_{p+1} = d.  Lane 0 is the warp's
       interface row (kept aside); lanes 1..31 form the warp's interior with
       the couplings to lane 0 and to the next warp carried as RHS spikes. */
    double2 A0 = ld(rA, mb), B0 = ld(rB, mb), C0 = ld(rC, mb);
    double2 D0 = cmsub(cmsub(d0, ld(ka, mb), yprev), ld(kc, mb), y1);
    double2 a = A0, b = B0, cc = C0;
    double2 d1 = D0, d2 = zero, d3 = zero;
    if (lane == 0) { a = zero; b = make_double2(1.0, 0.0); cc = zero; d1 = zero; }
    if (lane == 1) { d2 = a; a = zero; }        /* left spike source A_{32w+1} */
    if (lane == 31) { d3 = cc; cc = zero; }      /* right spike source C_{32w+31} */
    double2 bi = crecip(b);
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        /* neighbour values at lane-s / lane+s (zero coupling past the ends) */
        double2 am, cm, im, m1, m2, m3, ap, cp, ip, p1, p2, p3;
        am.x = __shfl_up_sync(0xffffffffu, a.x, s);  am.y = __shfl_up_sync(0xffffffffu, a.y, s);
        cm.x = __shfl_up_sync(0xffffffffu, cc.x, s); cm.y = __shfl_up_sync(0xffffffffu, cc.y, s);
        im.x = __shfl_up_sync(0xffffffffu, bi.x, s); im.y = __shfl_up_sync(0xffffffffu, bi.y, s);
        m1.x = __shfl_up_sync(0xffffffffu, d1.x, s); m1.y = __shfl_up_sync(0xffffffffu, d1.y, s);
        m2.x = __shfl_up_sync(0xffffffffu, d2.x, s); m2.y = __shfl_up_sync(0xffffffffu, d2.y, s);
        m3.x = __shfl_up_sync(0xffffffffu, d3.x, s); m3.y = __shfl_up_sync(0xffffffffu, d3.y, s);
        ap.x = __shfl_down_sync(0xffffffffu, a.x, s);  ap.y = __shfl_down_sync(0xffffffffu, a.y, s);
        cp.x = __shfl_down_sync(0xffffffffu, cc.x, s); cp.y = __shfl_down_sync(0xffffffffu, cc.y, s);
        ip.x = __shfl_down_sync(0xffffffffu, bi.x, s); ip.y = __shfl_down_sync(0xffffffffu, bi.y, s);
        p1.x = __shfl_down_sync(0xffffffffu, d1.x, s); p1.y = __shfl_down_sync(0xffffffffu, d1.y, s);
        p2.x = __shfl_down_sync(0xffffffffu, d2.x, s); p2.y = __shfl_down_sync(0xffffffffu, d2.y, s);
        p3.x = __shfl_down_sync(0xffffffffu, d3.x, s); p3.y = __shfl_down_sync(0xffffffffu, d3.y, s);
        double2 an = zero, cn = zero, bn = b, n1 = d1, n2 = d2, n3 = d3;
        if (lane >= s) {
            double2 alpha = cmul(a, im); alpha.x = -alpha.x; alpha.y = -alpha.y;
            an = cmul(alpha, am);
            bn = cadd(bn, cmul(alpha, cm));
            n1 = cadd(n1, cmul(alpha, m1));
            n2 = cadd(n2, cmul(alpha, m2));
            n3 = cadd(n3, cmul(alpha, m3));
        }
        if (lane + s < 32) {
            double2 gamma = cmul(cc, ip); gamma.x = -gamma.x; gamma.y = -gamma.y;
            cn = cmul(gamma, cp);
            bn = cadd(bn, cmul(gamma, ap));
            n1 = cadd(n1, cmul(gamma, p1));
            n2 = cadd(n2, cmul(gamma, p2));
            n3 = cadd(n3, cmul(gamma, p3));
        }
        a = an; cc = cn; b = bn; d1 = n1; d2 = n2; d3 = n3;
        bi = crecip(b);
    }
    /* interior of the slice in terms of the warp interface g_w, g_{w+1}:
       f_j = yy_j - g_w vv_j - g_{w+1} ww_j   (lanes 1..31) */
    const double2 yy = cmul(d1, bi), vv = cmul(d2, bi), ww = cmul(d3, bi);
    /* level 2: exchange per-warp rows through smem (W <= 32 warps) */
    if (lane == 0) { q[0 * W + wid] = A0; q[1 * W + wid] = B0; q[2 * W + wid] = C0; q[3 * W + wid] = D0; }
    if (lane == 1) { q[4 * W + wid] = yy; q[5 * W + wid] = vv; q[6 * W + wid] = ww; }
    if (lane == 31) { q[7 * W + wid] = yy; q[8 * W + wid] = vv; q[9 * W + wid] = ww; }
    __syncthreads();
    if (wid == 0) {
        /* lane w < W: warp-interface row  A' g_{w-1} + B' g_w + C' g_{w+1} = D' */
        double2 ga = zero, gb = make_double2(1.0, 0.0), gc = zero, gd = zero;
        if (lane < W) {
            const double2 tA = q[0 * W + lane], tB = q[1 * W + lane];
            const double2 tC = q[2 * W + lane], tD = q[3 * W + lane];
            const double2 y1w = q[4 * W + lane], v1w = q[5 * W + lane], w1w = q[6 * W + lane];
            double2 ylw = zero, vlw = zero, wlw = zero;
            if (lane > 0) { ylw = q[7 * W + lane - 1]; vlw = q[8 * W + lane - 1]; wlw = q[9 * W + lane - 1]; }
            ga = cmul(tA, vlw); ga.x = -ga.x; ga.y = -ga.y;
            gb = cmsub(cmsub(tB, tA, wlw), tC, v1w);
            gc = cmul(tC, w1w); gc.x = -gc.x; gc.y = -gc.y;
            gd = cmsub(cmsub(tD, tA, ylw), tC, y1w);
        }
        double2 gi = crecip(gb);
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            double2 am, cm, im, m1, ap, cp, ip, p1;
            am.x = __shfl_up_sync(0xffffffffu, ga.x, s);  am.y = __shfl_up_sync(0xffffffffu, ga.y, s);
            cm.x = __shfl_up_sync(0xffffffffu, gc.x, s);  cm.y = __shfl_up_sync(0xffffffffu, gc.y, s);
            im.x = __shfl_up_sync(0xffffffffu, gi.x, s);  im.y = __shfl_up_sync(0xffffffffu, gi.y, s);
            m1.x = __shfl_up_sync(0xffffffffu, gd.x, s);  m1.y = __shfl_up_sync(0xffffffffu, gd.y, s);
            ap.x = __shfl_down_sync(0xffffffffu, ga.x, s); ap.y = __shfl_down_sync(0xffffffffu, ga.y, s);
            cp.x = __shfl_down_sync(0xffffffffu, gc.x, s); cp.y = __shfl_down_sync(0xffffffffu, gc.y, s);
            ip.x = __shfl_down_sync(0xffffffffu, gi.x, s); ip.y = __shfl_down_sync(0xffffffffu, gi.y, s);
            p1.x = __shfl_down_sync(0xffffffffu, gd.x, s); p1.y = __shfl_down_sync(0xffffffffu, gd.y, s);
            double2 an = zero, cn = zero, bn = gb, n1 = gd;
            if (lane >= s) {
                double2 alpha = cmul(ga, im); alpha.x = -alpha.x; alpha.y = -alpha.y;
                an = cmul(alpha, am); bn = cadd(bn, cmul(alpha, cm)); n1 = cadd(n1, cmul(alpha, m1));
            }
            if (lane + s < 32) {
                double2 gamma = cmul(gc, ip); gamma.x = -gamma.x; gamma.y = -gamma.y;
                cn = cmul(gamma, cp); bn = cadd(bn, cmul(gamma, ap)); n1 = cadd(n1, cmul(gamma, p1));
            }
            ga = an; gc = cn; gb = bn; gd = n1;
            gi = crecip(gb);
        }
        if (lane < W) q[10 * W + lane] = cmul(gd, gi);      /* g_w */
    }
    __syncthreads();
    const double2 g = q[10 * W + wid];
    const double2 gn = (wid + 1 < W) ? q[10 * W + wid + 1] : zero;
    /* own interface value f_p, and f_{p+1} from the next lane / next warp */
    const double2 f = (lane == 0) ? g : cmsub(cmsub(yy, g, vv), gn, ww);
    double2 fn;
    fn.x = __shfl_down_sync(0xffffffffu, f.x, 1);
    fn.y = __shfl_down_sync(0xffffffffu, f.y, 1);
    if (lane == 31) fn = gn;

    /* --- reconstruction --------------------------------------------------- */
    if (0 < nrow) st(x_out, rb, f);
#if !STREAM
    #pragma unroll
    for (int j = 1; j < R; ++j) {
        if (j < nrow) {
            double2 vv = ld(vs, cb + (long long)j * P_pad);
            double2 ww = ld(ws, cb + (long long)j * P_pad);
            st(x_out, rb + j, cmsub(cmsub(y[j], f, vv), fn, ww));
        }
    }
#else
    #pragma unroll @UNR@
    for (int j = 1; j < R; ++j) {
        if (j < nrow) {
            double2 yj = ld(scratch, sb + (long long)j * P_pad);
            double2 vv = ld(vs, cb + (long long)j * P_pad);
            double2 ww = ld(ws, cb + (long long)j * P_pad);
            st(x_out, rb + j, cmsub(cmsub(yj, f, vv), fn, ww));
        }
    }
#endif
}
"""

_TYPES = {
    "c128": ("cuDoubleComplex", "double", cp.complex128),
    "c64": ("cuFloatComplex", "float", cp.complex64),
}
_kernels: dict[tuple, cp.RawKernel] = {}


BLOCK_BUCKETS = (256, 384, 512, 768, 1024)


def _bucket(P_pad: int) -> int:
    """Smallest block-size budget covering ``P_pad`` (the ``__launch_bounds__``
    nvcc is compiled against, so the register cap matches the real block)."""
    for b in BLOCK_BUCKETS:
        if P_pad <= b:
            return b
    raise ValueError(f"P_pad={P_pad} > {P_MAX}")


def stream_unroll() -> int:
    """``GPU_TDSE_PTA_UNROLL``: unroll factor of the streamed variant's three
    row loops.  ``1`` is fully serial; larger lets the compiler issue several
    rows' factor / scratch loads before the recurrence consumes them.  Default
    ``8`` measured fastest on every streamed shape: the kernel is bound by
    loads in flight, not bytes."""
    import os

    return max(1, int(os.environ.get("GPU_TDSE_PTA_UNROLL", "8")))


def _name(key: str, R: int, stream: bool, maxt: int, unr: int = 1) -> str:
    u = f"_u{int(unr)}" if stream and int(unr) != 1 else ""
    return f"pta_solve_{key}_R{int(R)}_{'stream' if stream else 'reg'}_t{int(maxt)}{u}"


def kernel_source(key: str, R: int, stream: bool, maxt: int = P_MAX, unr: int = 1) -> str:
    T, RT, _ = _TYPES[key]
    return (
        _SRC.replace("@NAME@", _name(key, R, stream, maxt, unr))
        .replace("@R@", str(int(R)))
        .replace("@STREAM@", "1" if stream else "0")
        .replace("@MAXT@", str(int(maxt)))
        .replace("@UNR@", str(int(unr)))
        .replace("@T@", T)
        .replace("@RT@", RT)
    )


def _kernel(key: str, R: int, stream: bool, maxt: int, unr: int | None = None) -> cp.RawKernel:
    unr = stream_unroll() if unr is None else int(unr)
    if not stream:
        unr = 1
    k = (key, int(R), int(stream), int(maxt), int(unr))
    kern = _kernels.get(k)
    if kern is None:
        kern = cp.RawKernel(kernel_source(key, R, stream, maxt, unr),
                            _name(key, R, stream, maxt, unr))
        kern.compile()
        _kernels[k] = kern
    return kern


def smem_bytes(P_pad: int) -> int:
    """``P_pad`` exchange slots + 11 level-2 arrays of ``P_pad/32`` entries."""
    return (int(P_pad) + 11 * (int(P_pad) // WARP)) * 16


def _ceil32(P: int) -> int:
    return ((int(P) + WARP - 1) // WARP) * WARP


def _block_fits(kern: cp.RawKernel, P_pad: int) -> bool:
    """One block of ``P_pad`` threads fits an SM (registers + shared memory)."""
    smem = smem_bytes(P_pad)
    if smem > 48 * 1024:
        kern.max_dynamic_shared_size_bytes = smem
    try:
        from cupy.cuda import driver

        n = driver.occupancyMaxActiveBlocksPerMultiprocessor(
            kern.kernel.ptr, int(P_pad), smem
        )
        return int(n) >= 1
    except Exception:  # pragma: no cover - driver API missing
        return int(kern.num_regs) * int(P_pad) <= _REG_FILE


class PTAUnsupported(ValueError):
    """No (R, P) plan fits this ``Nr`` on this device."""


def plan(N: int, key: str, mode: str = "auto", warps: int | None = None,
         nb: int | None = None) -> tuple[int, int, int, bool]:
    """Pick ``(R, P, P_pad, stream)`` for a system of length ``N``.

    ``warps`` fixes the block at ``32*warps`` threads (the row count per
    thread follows); ``None`` aims at ``R_TARGET`` rows per thread with at
    most ``W_MAX`` warps (``nb`` is accepted for API stability; the sweep
    showed the optimum does not depend on it).  ``mode``: ``auto`` (register variant
    while it fits, else streamed), ``reg`` or ``stream`` (forced; ``reg``
    raises when nothing fits).  Every candidate is compiled against its
    block-size bucket and accepted only if the CUDA occupancy API says one
    block fits an SM.
    """
    N = int(N)
    if N < 1:
        raise ValueError("N must be >= 1")
    if mode not in ("auto", "reg", "stream"):
        raise ValueError(f"mode must be auto/reg/stream, got {mode!r}")
    if warps is None:
        warps = max(1, min(W_MAX, -(-N // (WARP * R_TARGET))))
    warps = int(warps)
    if not 1 <= warps <= P_MAX // WARP:
        raise ValueError(f"warps must be 1..{P_MAX // WARP}, got {warps}")
    # rows per thread implied by the block size (never below 1)
    R0 = max(1, -(-N // (WARP * warps)))

    def shape(R):
        P = -(-N // R)
        return R, P, _ceil32(P)

    if mode != "stream":
        R = R0
        while R <= R_REG_MAX:
            R, P, P_pad = shape(R)
            if _block_fits(_kernel(key, R, False, _bucket(P_pad)), P_pad):
                return R, P, P_pad, False
            R += 1
        if mode == "reg":
            raise PTAUnsupported(f"no register-resident PTA plan fits N={N} ({key})")
    R = R0
    while True:
        R, P, P_pad = shape(R)
        if _block_fits(_kernel(key, R, True, _bucket(P_pad)), P_pad):
            return R, P, P_pad, True
        if P_pad <= WARP:  # pragma: no cover
            raise PTAUnsupported(f"no streamed PTA plan fits N={N} ({key})")
        R += max(1, R // 4)


def factor_bands(lower, diag, upper, R: int, P_pad: int) -> dict[str, np.ndarray]:
    """Matrix-only PTA factors for ``(NM, N)`` bands (numpy, complex128).

    Returns ``al, ib, cq, v, w`` as ``(NM, R, P_pad)`` (row ``j = 0``, the
    interface row, unused / zero) and ``A, B, C, ka, kc`` as ``(NM, P_pad)``;
    see the module docstring for what each is.  Rows ``>= N`` and chunks
    ``>= ceil(N/R)`` are identity rows / decoupled chunks.
    """
    lo = np.asarray(lower, dtype=np.complex128)
    di = np.asarray(diag, dtype=np.complex128)
    up = np.asarray(upper, dtype=np.complex128)
    NM, N = di.shape
    R, P_pad = int(R), int(P_pad)
    L = R * P_pad
    if L < N:
        raise ValueError(f"R*P_pad={L} < N={N}")
    a = np.zeros((NM, L), dtype=np.complex128)
    b = np.ones((NM, L), dtype=np.complex128)
    cc = np.zeros((NM, L), dtype=np.complex128)
    a[:, :N] = lo
    b[:, :N] = di
    cc[:, :N] = up
    a[:, 0] = 0.0          # gtsv2 ignores dl[0] / du[N-1]; so do we
    cc[:, N - 1] = 0.0
    a = a.reshape(NM, P_pad, R)
    b = b.reshape(NM, P_pad, R)
    cc = cc.reshape(NM, P_pad, R)

    al = np.zeros_like(a)
    ib = np.zeros_like(b)
    cq = np.zeros_like(b)
    v = np.zeros_like(b)
    w = np.zeros_like(b)
    a0, b0, c0 = a[:, :, 0], b[:, :, 0], cc[:, :, 0]
    if R > 1:
        # interior local Thomas on rows j = 1 .. R-1 of every chunk; the
        # a_{pR+1} (left) and c_{pR+R-1} (right) couplings are the spikes
        al[:, :, 2:] = a[:, :, 2:]
        bp = b[:, :, 1]
        ib[:, :, 1] = 1.0 / bp
        cq[:, :, 1] = cc[:, :, 1] * ib[:, :, 1]
        for j in range(2, R):
            bp = b[:, :, j] - a[:, :, j] * cq[:, :, j - 1]
            ib[:, :, j] = 1.0 / bp
            cq[:, :, j] = cc[:, :, j] * ib[:, :, j]
        cq[:, :, R - 1] = 0.0
        vpr = np.zeros_like(b)
        vpr[:, :, 1] = a[:, :, 1] * ib[:, :, 1]
        for j in range(2, R):
            vpr[:, :, j] = -a[:, :, j] * vpr[:, :, j - 1] * ib[:, :, j]
        v[:, :, R - 1] = vpr[:, :, R - 1]
        for j in range(R - 2, 0, -1):
            v[:, :, j] = vpr[:, :, j] - cq[:, :, j] * v[:, :, j + 1]
        w[:, :, R - 1] = cc[:, :, R - 1] * ib[:, :, R - 1]
        for j in range(R - 2, 0, -1):
            w[:, :, j] = -cq[:, :, j] * w[:, :, j + 1]
        vprev = np.zeros((NM, P_pad), dtype=np.complex128)   # v_{p-1}[R-1]
        wprev = np.zeros((NM, P_pad), dtype=np.complex128)   # w_{p-1}[R-1]
        vprev[:, 1:] = v[:, :-1, R - 1]
        wprev[:, 1:] = w[:, :-1, R - 1]
        A = -a0 * vprev
        B = b0 - a0 * wprev - c0 * v[:, :, 1]
        C = -c0 * w[:, :, 1]
        ka = a0.copy()
        kc = c0.copy()
    else:
        # every row is an interface row: the reduced system IS the system
        A, B, C = a0.copy(), b0.copy(), c0.copy()
        ka = np.zeros((NM, P_pad), dtype=np.complex128)
        kc = np.zeros((NM, P_pad), dtype=np.complex128)
    ka[:, 0] = 0.0

    def t(x):  # (NM, P_pad, R) -> (NM, R, P_pad), p fastest
        return np.ascontiguousarray(x.transpose(0, 2, 1))

    return dict(al=t(al), ib=t(ib), cq=t(cq), v=t(v), w=t(w),
                A=A, B=B, C=C, ka=ka, kc=kc)


class PTATridiagonalSolver:
    """Batched solve of ``nb`` tridiagonal systems of length ``Nr``.

    ``lower``/``diag``/``upper`` are ``(NM, Nr)`` bands in the repo
    convention (``lower[:, 0] == upper[:, -1] == 0``), one row per DISTINCT
    matrix.  With ``l_of_channel`` (``(nb,)`` int, device) channel ``c`` uses
    matrix ``l_of_channel[c]`` -- the elliptical per-l sharing; without it
    ``nb == NM`` and channel ``c`` uses matrix ``c``.  ``dtype`` is the
    storage dtype of the state and the factors (complex64 / complex128);
    factors are always computed in complex128.
    """

    def __init__(self, lower, diag, upper, *, l_of_channel=None, nb=None,
                 dtype=None, mode: str = "auto", warps: int | None = None):
        di = cp.asnumpy(diag) if isinstance(diag, cp.ndarray) else np.asarray(diag)
        lo = cp.asnumpy(lower) if isinstance(lower, cp.ndarray) else np.asarray(lower)
        up = cp.asnumpy(upper) if isinstance(upper, cp.ndarray) else np.asarray(upper)
        if di.ndim != 2 or lo.shape != di.shape or up.shape != di.shape:
            raise ValueError("bands must be (NM, Nr) and identically shaped")
        self._NM, self._Nr = (int(s) for s in di.shape)
        if dtype is None:
            dtype = di.dtype if di.dtype in (np.complex64, np.complex128) else np.complex128
        self._dtype = cp.dtype(dtype)
        if self._dtype not in (cp.dtype(cp.complex64), cp.dtype(cp.complex128)):
            raise TypeError(f"unsupported dtype {dtype}")
        self._key = "c64" if self._dtype == cp.dtype(cp.complex64) else "c128"
        if l_of_channel is None:
            if nb is not None and int(nb) != self._NM:
                raise ValueError("nb must equal NM without l_of_channel")
            self._nb = self._NM
            self._map = None
        else:
            lm = cp.ascontiguousarray(cp.asarray(l_of_channel, dtype=cp.int32))
            if lm.ndim != 1:
                raise ValueError("l_of_channel must be 1-D")
            self._nb = int(lm.size) if nb is None else int(nb)
            if self._nb != int(lm.size):
                raise ValueError("nb must equal len(l_of_channel)")
            self._map = lm
        self._bands = (lo, di, up)

        self.R, self.P, self.P_pad, self.stream = plan(
            self._Nr, self._key, mode, warps=warps, nb=self._nb)
        self._kern = _kernel(self._key, self.R, self.stream, _bucket(self.P_pad))
        self.smem = smem_bytes(self.P_pad)
        if self.smem > 48 * 1024:
            self._kern.max_dynamic_shared_size_bytes = self.smem
        f = factor_bands(lo, di, up, self.R, self.P_pad)
        cast = lambda x: cp.ascontiguousarray(cp.asarray(x, dtype=self._dtype))  # noqa: E731
        self._al, self._ib, self._cq = cast(f["al"]), cast(f["ib"]), cast(f["cq"])
        self._v, self._w = cast(f["v"]), cast(f["w"])
        self._A, self._B, self._C = cast(f["A"]), cast(f["B"]), cast(f["C"])
        self._ka, self._kc = cast(f["ka"]), cast(f["kc"])
        if self.stream:
            self._scratch = cp.empty(
                (self._nb, self.R, self.P_pad), dtype=self._dtype)
        else:
            self._scratch = cp.empty((1,), dtype=self._dtype)
        self._map_arg = self._map if self._map is not None else cp.empty((1,), dtype=cp.int32)
        self._grid = channel_grid(1, self._nb)
        self._nb_i = cp.int32(self._nb)
        self._P_i = cp.int32(self.P)
        self._Pp_i = cp.int32(self.P_pad)
        self._N_i = cp.int64(self._Nr)
        self._map_i = cp.int32(0 if self._map is None else 1)

    # -- introspection -------------------------------------------------------
    @property
    def dtype(self) -> cp.dtype:
        return self._dtype

    @property
    def Nr(self) -> int:
        return self._Nr

    @property
    def nb(self) -> int:
        return self._nb

    @property
    def num_regs(self) -> int:
        return int(self._kern.num_regs)

    @property
    def factor_bytes(self) -> int:
        return int(sum(x.nbytes for x in (
            self._al, self._ib, self._cq, self._v, self._w,
            self._A, self._B, self._C, self._ka, self._kc)) + self._scratch.nbytes)

    @property
    def bands_unfactored(self) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """The per-MATRIX ``(NM, Nr)`` bands (not per channel), storage dtype."""
        return tuple(cp.asarray(x, dtype=self._dtype) for x in self._bands)

    # -- solves ----------------------------------------------------------------
    def _launch(self, src: cp.ndarray, dst: cp.ndarray) -> cp.ndarray:
        if src.shape != (self._nb, self._Nr) or dst.shape != src.shape:
            raise ValueError(
                f"expected ({self._nb}, {self._Nr}), got {src.shape} / {dst.shape}")
        if src.dtype != self._dtype or dst.dtype != self._dtype:
            raise TypeError(f"src/dst must be {self._dtype}")
        if not (src.flags.c_contiguous and dst.flags.c_contiguous):
            raise ValueError("src/dst must be C-contiguous")
        self._kern(
            self._grid, (self.P_pad,),
            (src, dst, self._scratch,
             self._al, self._ib, self._cq, self._v, self._w,
             self._A, self._B, self._C, self._ka, self._kc,
             self._map_arg, self._map_i,
             self._N_i, self._nb_i, self._P_i, self._Pp_i),
            shared_mem=self.smem,
        )
        return dst

    def solve_inplace(self, v: cp.ndarray) -> cp.ndarray:
        return self._launch(v, v)

    def apply_into(self, v: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        if out.data.ptr == v.data.ptr:
            raise ValueError("out must not alias v")
        if v.dtype == self._dtype and v.flags.c_contiguous:
            return self._launch(v, out)
        out[...] = v          # dtype-converting copy, no allocation
        return self._launch(out, out)

    def apply(self, v: cp.ndarray) -> cp.ndarray:
        out = cp.empty((self._nb, self._Nr), dtype=self._dtype)
        self.apply_into(v, out)
        return out if v.dtype == self._dtype else out.astype(v.dtype)


def cn_bands_per_matrix(radial_operator, pref, *, absorbing: bool = True):
    """Per-MATRIX ``(lmax+1, Nr)`` complex128 CN bands ``M2 + pref*A``.

    Same values as ``precond_tridiag.build_numerov_cn_bands`` before its
    per-channel expansion, plus the channel map (``None`` on the linear
    operator, whose channels ARE the l values).
    """
    h0 = radial_operator.h0_absorbing_bands() if absorbing else radial_operator.h0_phys
    pref = complex(pref)
    lower = h0.mass.lower.astype(cp.complex128) + pref * h0.lower
    diag = h0.mass.diag.astype(cp.complex128) + pref * h0.diag
    upper = h0.mass.upper.astype(cp.complex128) + pref * h0.upper
    l_of_c = getattr(radial_operator, "l_of_channel", None)
    nb = int(getattr(radial_operator, "nlm_total", diag.shape[0]))
    if l_of_c is not None and diag.shape[0] == nb:
        l_of_c = None   # already per channel
    return lower, diag, upper, l_of_c, nb


def time_solver_us(launch, src: cp.ndarray, dst: cp.ndarray, reps: int = 5, warm: int = 2) -> float:
    """Median wall time of ``launch(src, dst)`` in microseconds (CUDA events)."""
    for _ in range(warm):
        launch(src, dst)
    ts = []
    for _ in range(reps):
        s = cp.cuda.Event(); e = cp.cuda.Event()
        s.record()
        launch(src, dst)
        e.record(); e.synchronize()
        ts.append(cp.cuda.get_elapsed_time(s, e) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


# Construction-time block candidates; duplicates are removed by the planner.
V2_WARPS: tuple = ("auto", 4, 8, 16)
_TUNE_CACHE: dict[tuple, tuple[str, dict]] = {}


def _tune_disk_path():
    """``GPU_TDSE_PTA_TUNE_CACHE``: path of the on-disk tuning table (default
    ``~/.cache/gpu_tdse/pta_tune.json``; ``0`` / empty disables it).  The
    table is keyed by device name, shape, dtype and a hash of this module's
    source, so a second process on the same machine builds only the winning
    kernel instead of compiling and timing every candidate."""
    import os
    from pathlib import Path

    raw = os.environ.get("GPU_TDSE_PTA_TUNE_CACHE")
    if raw is not None and raw.strip() in ("", "0", "off", "none"):
        return None
    return Path(raw) if raw else Path.home() / ".cache" / "gpu_tdse" / "pta_tune.json"


def _src_hash() -> str:
    import hashlib

    try:
        return hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]
    except OSError:  # pragma: no cover
        return "nofile"


def _disk_get(key: str):
    path = _tune_disk_path()
    if path is None or not path.exists():
        return None
    try:
        import json

        return json.load(open(path)).get(key)
    except (OSError, ValueError):
        return None


def _disk_put(key: str, best: str, table: dict) -> None:
    path = _tune_disk_path()
    if path is None:
        return
    try:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        if path.exists():
            try:
                data = json.load(open(path))
            except (OSError, ValueError):
                data = {}
        data[key] = {"best": best, "table": {k: (None if v != v else v) for k, v in table.items()}}
        tmp = path.with_suffix(".tmp")
        json.dump(data, open(tmp, "w"), indent=1)
        tmp.replace(path)
    except OSError:  # pragma: no cover - cache is best effort
        pass


def _tune_warps() -> tuple:
    import os

    raw = os.environ.get("GPU_TDSE_PTA_V2_WARPS")
    return V2_WARPS if raw is None else tuple(
        ("auto" if t.strip() == "auto" else int(t)) for t in raw.split(",") if t.strip())


class PTACNPreconditioner:
    """Precomputed-factor CN block solver, tuned across feasible block sizes.

    An explicit mode or warp count selects that configuration without tuning.
    The selected block and timing table are recorded in ``variant``/``tuning``.
    """

    def __init__(self, radial_operator, pref, *, absorbing: bool = True,
                 dtype=cp.complex128, mode: str = "auto", warps: int | None = None,
                 tune_reps: int = 5, quiet: bool = False):
        self._dtype = cp.dtype(dtype)
        self._key = "c64" if self._dtype == cp.dtype(cp.complex64) else "c128"
        lo, di, up, l_of_c, nb = cn_bands_per_matrix(radial_operator, pref, absorbing=absorbing)
        self._nb, self._Nr = int(nb), int(di.shape[1])
        self.tuning: list[tuple[str, float]] = []
        self.tuned_from_cache = False
        def v2():
            return PTATridiagonalSolver(lo, di, up, l_of_channel=l_of_c, nb=nb,
                                        dtype=self._dtype, mode=mode, warps=warps)

        if warps is not None or mode != "auto":
            self._impl, self.variant = v2(), "v2"
        else:
            block_warps = _tune_warps()
            ck = (self._Nr, self._nb, int(di.shape[0]), self._key, block_warps,
                  int(cp.cuda.Device().id))
            cached = _TUNE_CACHE.get(ck)
            dev_name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
            dev_name = dev_name.decode() if isinstance(dev_name, bytes) else str(dev_name)
            dk = "|".join(str(x) for x in (dev_name, self._Nr, self._nb, int(di.shape[0]),
                                            self._key, block_warps, _src_hash()))
            if cached is None:
                hit = _disk_get(dk)
                if hit and isinstance(hit, dict) and "best" in hit:
                    cached = (hit["best"], {k: (float("nan") if v is None else v)
                                            for k, v in (hit.get("table") or {}).items()})
                    _TUNE_CACHE[ck] = cached

            def build(label: str):
                """Construct one candidate by label (only the winner on a
                cache hit -- no other kernel is compiled or planned)."""
                if label == "v2":
                    return v2()
                if label.startswith("v2:w"):
                    return PTATridiagonalSolver(lo, di, up, l_of_channel=l_of_c, nb=nb,
                                                dtype=self._dtype, mode=mode,
                                                warps=int(label[4:]))
                raise PTAUnsupported(f"unknown tuned label {label!r}")

            if cached is not None:
                best_label, _ = cached
                self._impl = build(best_label)
                self.variant = best_label
                self.tuning = list(cached[1].items())
                self.tuned_from_cache = True
            else:
                cands: list[tuple[str, object]] = []
                seen: set = set()
                for wq in block_warps:
                    w = warps if wq == "auto" else int(wq)
                    try:
                        shape_key = plan(self._Nr, self._key, mode, warps=w, nb=nb)
                    except PTAUnsupported:
                        continue
                    if shape_key in seen:
                        continue
                    seen.add(shape_key)
                    label = "v2" if wq == "auto" else f"v2:w{w}"
                    cands.append((label, (lambda lb=label: build(lb))))
                src = cp.ones((self._nb, self._Nr), dtype=self._dtype)
                dst = cp.empty_like(src)
                best = None
                table: dict[str, float] = {}
                for label, mk in cands:
                    try:
                        impl = mk()
                    except (PTAUnsupported, cp.cuda.compiler.CompileException, MemoryError) as e:
                        table[label] = float("nan")
                        continue
                    us = time_solver_us(impl._launch, src, dst, reps=tune_reps)
                    table[label] = us
                    if best is None or us < best[1]:
                        if best is not None:
                            del best
                        best = (label, us, impl)
                    else:
                        del impl
                    cp.get_default_memory_pool().free_all_blocks()
                del src, dst
                if best is None:
                    raise PTAUnsupported("no PTA variant fits this shape")
                self._impl, self.variant = best[2], best[0]
                self.tuning = list(table.items())
                self.tuned_from_cache = False
                _TUNE_CACHE[ck] = (self.variant, table)
                _disk_put(dk, self.variant, table)
                if not quiet:
                    import sys

                    row = ", ".join(f"{k} {v:.1f}" for k, v in table.items())
                    print(f"[pta] tune {self._key} Nr={self._Nr} nb={self._nb}: {row} us"
                          f" -> {self.variant}", file=sys.stderr, flush=True)
        self._bands = (lo, di, up)

    # -- introspection (bench / tests) ---------------------------------------
    @property
    def impl(self):
        return self._impl

    @property
    def dtype(self) -> cp.dtype:
        return self._dtype

    @property
    def Nr(self) -> int:
        return self._Nr

    @property
    def nb(self) -> int:
        return self._nb

    @property
    def R(self) -> int:
        return self._impl.R

    @property
    def P_pad(self) -> int:
        return self._impl.P_pad

    @property
    def stream(self) -> bool:
        return bool(getattr(self._impl, "stream", False))

    @property
    def num_regs(self) -> int:
        return self._impl.num_regs

    @property
    def factor_bytes(self) -> int:
        return self._impl.factor_bytes

    @property
    def bands_unfactored(self) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        return tuple(cp.asarray(x, dtype=self._dtype) for x in self._bands)

    # -- solves ----------------------------------------------------------------
    def _launch(self, src, dst):
        return self._impl._launch(src, dst)

    def solve_inplace(self, v):
        return self._impl.solve_inplace(v)

    def apply_into(self, v, out):
        return self._impl.apply_into(v, out)

    def apply(self, v):
        return self._impl.apply(v)


class MixedPrecisionSolverPair:
    """``MixedPrecisionCNPreconditioner`` contract over any two solver objects
    (c128 ``exact`` for ``exact_solve_inplace``, c64 ``inexact`` for the
    apply path); see that class for the contract."""

    def __init__(self, exact, inexact):
        if cp.dtype(exact.dtype) != cp.dtype(cp.complex128):
            raise TypeError("exact solver must be complex128")
        if cp.dtype(inexact.dtype) != cp.dtype(cp.complex64):
            raise TypeError("inexact solver must be complex64")
        self._exact, self._inexact = exact, inexact
        self._dtype = cp.dtype(cp.complex128)
        # state shape (systems x rows). The PTA solver carries it (its bands
        # are per-l on the elliptical operator, fewer rows than the NLM
        # systems); the cuSPARSE NumerovCNPreconditioner the auto backend may
        # pick instead keeps one band row per system.
        if hasattr(exact, "nb"):
            self._nb, self._Nr = int(exact.nb), int(exact.Nr)
        else:
            d = exact.bands_unfactored[1]
            self._nb, self._Nr = int(d.shape[0]), int(d.shape[1])
        self._scratch = cp.empty((self._nb, self._Nr), dtype=cp.complex64)
        warm = cp.zeros((self._nb, self._Nr), dtype=cp.complex128)
        self._scratch[...] = warm
        warm[...] = self._scratch
        del warm

    @property
    def dtype(self) -> cp.dtype:
        return self._dtype

    @property
    def bands_unfactored(self):
        return self._exact.bands_unfactored

    @property
    def exact(self):
        return self._exact

    @property
    def inexact(self):
        return self._inexact

    def _check(self, name, v):
        if v.shape != (self._nb, self._Nr):
            raise ValueError(f"{name} shape mismatch")
        if v.dtype != self._dtype:
            raise TypeError(f"{name} must be {self._dtype}, got {v.dtype}")
        if not v.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")

    def apply(self, v):
        out = cp.empty((self._nb, self._Nr), dtype=self._dtype)
        return self.apply_into(v, out)

    def apply_into(self, v, out):
        self._check("v", v)
        self._check("out", out)
        if out.data.ptr == v.data.ptr:
            raise ValueError("out must not alias v")
        self._scratch[...] = v
        self._inexact.solve_inplace(self._scratch)
        out[...] = self._scratch
        return out

    def solve_inplace(self, v):
        self._check("v", v)
        self._scratch[...] = v
        self._inexact.solve_inplace(self._scratch)
        v[...] = self._scratch
        return v

    def exact_solve_inplace(self, v):
        return self._exact.solve_inplace(v)


class MixedPrecisionPTAPreconditioner(MixedPrecisionSolverPair):
    """``MixedPrecisionCNPreconditioner`` with PTA solves (c64 inexact apply,
    c128 ``exact_solve_inplace``)."""

    def __init__(self, radial_operator, pref, *, absorbing: bool = True,
                 mode: str = "auto", warps: int | None = None):
        super().__init__(
            PTACNPreconditioner(radial_operator, pref, absorbing=absorbing,
                                dtype=cp.complex128, mode=mode, warps=warps),
            PTACNPreconditioner(radial_operator, pref, absorbing=absorbing,
                                dtype=cp.complex64, mode=mode, warps=warps))
