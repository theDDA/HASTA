"""GPU (``cp.RawKernel``) spherical Bessel ladder j_l(z), first kind; cupy
has no built-in ``spherical_jn``.

Miller's downward recurrence anchored on the exact j_0/j_1 values (stable
where naive upward recurrence overflows for l>z). Matches
``scipy.special.spherical_jn`` to ~1e-11 abs.
"""

from __future__ import annotations

import cupy as cp

# One thread per k. Produces jfull[i, 0..L] = j_0(z_i)..j_L(z_i).
_BESSEL_SRC = r"""
extern "C" __global__
void spherical_jn_ladder(
        const double* __restrict__ z,   // (N_k,)
        double* __restrict__ jfull,     // (N_k, L+1) row-major output
        const int N_k,
        const int L,                    // highest order (inclusive) -> L+1 columns
        const int margin)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_k) return;
    const long long W = (long long)L + 1;
    double* row = jfull + (long long)i * W;
    double zi = z[i];

    if (zi < 1e-12) {                    // j_0(0)=1, j_{l>0}(0)=0
        for (int l = 0; l <= L; ++l) row[l] = (l == 0) ? 1.0 : 0.0;
        return;
    }
    double invz = 1.0 / zi;

    int lstart = L;
    int zc = (int)ceil(zi);
    if (zc > lstart) lstart = zc;
    // Clear the Airy turning-point band; scale head-room with sqrt(z).
    int extra = margin;
    int sq = (int)(12.0 * sqrt(zi));
    if (sq > extra) extra = sq;
    lstart += extra;

    // Miller downward recurrence. Seed tiny to delay overflow.
    double fp1 = 0.0;          // f_{l+1}
    double fl  = 1.0e-300;     // f_{l}
    for (int l = lstart; l >= 1; --l) {
        if (l <= L) row[l] = fl;                 // store f_l
        double fm1 = (2.0 * l + 1.0) * invz * fl - fp1;  // f_{l-1}
        fp1 = fl;
        fl = fm1;
        if (fabs(fl) > 1.0e250) {                // overflow guard: rescale carries + stored
            const double s = 1.0e-250;
            fl *= s;
            fp1 *= s;
            for (int ll = (l <= L ? l : L + 1); ll <= L; ++ll) row[ll] *= s;
        }
    }
    // After the loop: fl = f_0, fp1 = f_1 (all entries share one cumulative scale).
    row[0] = fl;

    // Normalise from the larger-magnitude exact anchor (j_0, j_1 never ~0 together).
    double sinz, cosz;
    sincos(zi, &sinz, &cosz);
    double j0t = sinz * invz;
    double j1t = sinz * invz * invz - cosz * invz;
    double f0 = fl;    // = row[0]
    double f1 = fp1;   // = f_1
    double scale = (fabs(f0) >= fabs(f1)) ? (j0t / f0) : (j1t / f1);
    for (int l = 0; l <= L; ++l) row[l] *= scale;
}
"""

_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = cp.RawKernel(_BESSEL_SRC, "spherical_jn_ladder")
    return _KERNEL


def spherical_bessel_ladder_gpu(
    k_cp: cp.ndarray, R_l: float, L: int, *, margin: int = 64
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """GPU twin of ``_postpass_common.spherical_bessel_ladder``.

    Returns (j_l, j_{l+1}, dj_l/d(kr)) each (N_k, L) cupy float64, with
    dj_l/d(kr) = (l/(kR)) j_l - j_{l+1} (0 where kR ~ 0), matching the CPU path.
    """
    k_cp = cp.ascontiguousarray(k_cp, dtype=cp.float64)
    N_k = int(k_cp.size)
    z = k_cp * float(R_l)
    jfull = cp.empty((N_k, L + 1), dtype=cp.float64)
    block = 128
    grid = (N_k + block - 1) // block
    _kernel()(
        (grid,),
        (block,),
        (z, jfull, cp.int32(N_k), cp.int32(L), cp.int32(int(margin))),
    )
    jl = cp.ascontiguousarray(jfull[:, :L])
    jlp1 = cp.ascontiguousarray(jfull[:, 1 : L + 1])
    ell = cp.arange(L, dtype=cp.float64)
    z_col = z[:, None]
    deriv = cp.where(z_col > 1e-30, (ell[None, :] / z_col) * jl - jlp1, 0.0)
    return jl, jlp1, deriv
