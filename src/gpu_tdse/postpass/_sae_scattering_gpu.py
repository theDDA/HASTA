"""GPU distorted-wave SAE scattering: the outward-Numerov phase-shift march
that feeds i-SURFC's distorted-wave target on the device.

The CPU twin in ``sae_scattering.sae_phase_shifts`` runs the per-``(l, k)``
outward Numerov march of ``u'' = [l(l+1)/r^2 + 2 V(r) - k^2] u``
(Frobenius-seeded, per-column rescaled) in a Python loop over ``l``. Here
**one CUDA thread per (l, k)** marches the recurrence in-register, so all
``n_l * N_k`` columns run concurrently, then captures ``u`` at the 5-point
``r_c`` stencil to get ``delta_l``.

The fused kernel also supports an optional volume-overlap accumulation
(``b = sum_n u(r_n) phi(r_n)`` via an in-kernel cubic-spline evaluation of
``phi``) through the ``phi_coeffs`` argument to :func:`_march`; no current
caller passes it. Rescaling divides the stencil and overlap accumulators
together so every captured quantity stays on one common scale, matching the
CPU path bit-for-bit.

Imports cupy, so a CPU-only host never loads it; ``sae_scattering`` dispatches
here when a GPU is present and falls back to its numpy loop otherwise.
"""
from __future__ import annotations

import numpy as np
import cupy as cp

# Thread per (l, k). Marches u[n+1] = (2 w_curr - w_prev + h2 f[n] u[n]) /
# (1 - h2/12 f[n+1]), w = (1 - h2/12 f) u, f[n] = l(l+1)/r_n^2 + 2 V[n] - k^2,
# r_n = (n+1) dr. V[n] (Tong-Lin -B(r)/r) is precomputed and shared across
# (l,k). phi is a cubic spline over a uniform coarse grid, so the overlap
# needs no fine-grid phi array.
_FUSED = cp.RawKernel(
    r"""
extern "C" __global__
void sae_march_fused(
        const int N, const int nl, const int Nk, const double dr,
        const int* __restrict__ lvals, const double* __restrict__ kvals,
        const double* __restrict__ Vr,
        const double* __restrict__ u0, const double* __restrict__ u1,
        const int jc, const int do_ov,
        const double* __restrict__ phre, const double* __restrict__ phim,
        const double r0c, const double drc, const int mint,
        double* __restrict__ sten, double* __restrict__ bre_o,
        double* __restrict__ bim_o) {
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long tot = (long)nl * (long)Nk;
    if (t >= tot) return;
    int li = (int)(t / Nk);
    int ki = (int)(t - (long)li * Nk);
    double ll = (double)lvals[li] * (double)(lvals[li] + 1);
    double kv = kvals[ki];
    double k2 = kv * kv;
    double h2 = dr * dr;
    double c = h2 / 12.0;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
    double bre = 0.0, bim = 0.0;
    long pbase = (long)li * 4 * mint;   // phre/phim coeff base for this channel

    // Evaluate + capture the contribution of u at grid index idx (value uval).
#define PROC(IDX, UVAL) do {                                                   \
        int _i = (IDX); double _u = (UVAL);                                    \
        if (do_ov) {                                                           \
            double rr = (double)(_i + 1) * dr;                                 \
            int seg = (int)((rr - r0c) / drc);                                 \
            if (seg < 0) seg = 0;                                              \
            if (seg > mint - 1) seg = mint - 1;                                \
            double dx = rr - (r0c + (double)seg * drc);                        \
            double ar = phre[pbase + 0 * mint + seg];                          \
            double br = phre[pbase + 1 * mint + seg];                          \
            double cr = phre[pbase + 2 * mint + seg];                          \
            double dr_ = phre[pbase + 3 * mint + seg];                         \
            double ai = phim[pbase + 0 * mint + seg];                          \
            double bi = phim[pbase + 1 * mint + seg];                          \
            double ci = phim[pbase + 2 * mint + seg];                          \
            double di = phim[pbase + 3 * mint + seg];                          \
            bre += _u * (((ar * dx + br) * dx + cr) * dx + dr_);               \
            bim += _u * (((ai * dx + bi) * dx + ci) * dx + di);               \
        }                                                                      \
        if (_i >= jc - 2 && _i <= jc + 2) {                                    \
            int off = _i - (jc - 2);                                           \
            if (off == 0) s0 = _u; else if (off == 1) s1 = _u;                 \
            else if (off == 2) s2 = _u; else if (off == 3) s3 = _u;            \
            else s4 = _u;                                                      \
        }                                                                      \
    } while (0)

    double ucurr = u1[t];                       // u[1]
    double r0 = dr, r1 = 2.0 * dr;
    double f0 = ll / (r0 * r0) + 2.0 * Vr[0] - k2;
    double f1 = ll / (r1 * r1) + 2.0 * Vr[1] - k2;
    double wprev = (1.0 - c * f0) * u0[t];      // w[0]
    double wcurr = (1.0 - c * f1) * ucurr;      // w[1]
    double fn = f1;

    PROC(0, u0[t]);
    PROC(1, ucurr);

    for (int n = 1; n < N - 1; ++n) {
        double un = ucurr;                      // u[n]
        double wnext = 2.0 * wcurr - wprev + h2 * fn * un;
        double rn1 = (double)(n + 2) * dr;      // r_{n+1}
        double fn1 = ll / (rn1 * rn1) + 2.0 * Vr[n + 1] - k2;
        double unext = wnext / (1.0 - c * fn1); // u[n+1]
        PROC(n + 1, unext);
        if (unext > 1.0e150 || unext < -1.0e150) {
            const double inv = 1.0e-150;
            s0 *= inv; s1 *= inv; s2 *= inv; s3 *= inv; s4 *= inv;
            bre *= inv; bim *= inv;
            wnext *= inv; wcurr *= inv; unext *= inv;
        }
        wprev = wcurr; wcurr = wnext; fn = fn1;
        ucurr = unext;
    }

    sten[(0L * nl + li) * Nk + ki] = s0;
    sten[(1L * nl + li) * Nk + ki] = s1;
    sten[(2L * nl + li) * Nk + ki] = s2;
    sten[(3L * nl + li) * Nk + ki] = s3;
    sten[(4L * nl + li) * Nk + ki] = s4;
    if (do_ov) { bre_o[t] = bre; bim_o[t] = bim; }
}
""",
    "sae_march_fused",
)


def _V_gpu(N, dr, coeffs):
    r = (cp.arange(N, dtype=cp.float64) + 1.0) * dr
    B = (coeffs.Zc
         + coeffs.a1 * cp.exp(-coeffs.a2 * r)
         + coeffs.a3 * r * cp.exp(-coeffs.a4 * r)
         + coeffs.a5 * cp.exp(-coeffs.a6 * r))
    return -B / r


def _seeds(l_vals, k, coeffs, dr, K):
    """Frobenius seeds ``u[0], u[1]`` for every ``(l, k)`` -> two ``(nl, Nk)``."""
    from gpu_tdse.postpass.sae_scattering import (
        _series_seed_values,
        tong_lin_B_taylor,
    )

    B = tong_lin_B_taylor(coeffs, K)
    r0, r1 = dr, 2.0 * dr
    u0 = np.empty((len(l_vals), len(k)), dtype=np.float64)
    u1 = np.empty_like(u0)
    for i, l in enumerate(l_vals):
        a, b = _series_seed_values(r0, r1, int(l), k, B, K)
        u0[i], u1[i] = a, b
    return u0, u1


def _march(l_vals, k, coeffs, N, dr, jc, K, phi_coeffs=None):
    """Launch the fused march. ``phi_coeffs`` (or None) = ``(nl, 2, 4, mint)`` real
    /imag cubic-spline coeffs + ``(r0c, drc)``. Returns ``(sten, b)`` with ``sten``
    ``(5, nl, Nk)`` and ``b`` ``(nl, Nk)`` complex (or None)."""
    l_vals = np.asarray(l_vals, dtype=np.int32)
    k = np.asarray(k, dtype=np.float64).ravel()
    nl, Nk = l_vals.size, k.size
    u0, u1 = _seeds(l_vals, k, coeffs, dr, K)

    V = _V_gpu(N, dr, coeffs)
    lv = cp.asarray(l_vals)
    kv = cp.asarray(k)
    u0d = cp.asarray(u0.ravel())
    u1d = cp.asarray(u1.ravel())
    sten = cp.empty((5, nl, Nk), dtype=cp.float64)

    do_ov = phi_coeffs is not None
    if do_ov:
        (cre, cim, r0c, drc) = phi_coeffs             # cre/cim: (nl, 4, mint)
        mint = cre.shape[2]
        phre = cp.asarray(np.ascontiguousarray(cre).ravel())
        phim = cp.asarray(np.ascontiguousarray(cim).ravel())
        bre = cp.empty((nl, Nk), dtype=cp.float64)
        bim = cp.empty((nl, Nk), dtype=cp.float64)
    else:
        mint, r0c, drc = 1, 0.0, 1.0
        phre = phim = cp.zeros(1, dtype=cp.float64)
        bre = bim = cp.zeros(1, dtype=cp.float64)

    tot = nl * Nk
    threads = 128
    blocks = (tot + threads - 1) // threads
    _FUSED((blocks,), (threads,),
           (np.int32(N), np.int32(nl), np.int32(Nk), np.float64(dr),
            lv, kv, V, u0d, u1d, np.int32(jc), np.int32(1 if do_ov else 0),
            phre, phim, np.float64(r0c), np.float64(drc), np.int32(mint),
            sten, bre, bim))
    sten_h = cp.asnumpy(sten)
    b = (cp.asnumpy(bre) + 1j * cp.asnumpy(bim)) if do_ov else None
    return sten_h, b


def _delta_from_stencil(sten, dr, F, dF, G, dG, l_vals):
    """(5, nl, Nk) stencil -> ``delta`` (nl, Nk), principal branch, matching
    ``sae_scattering`` exactly. ``F..`` are ``(Nk, lmax+1)``."""
    up = (-sten[4] + 8.0 * sten[3] - 8.0 * sten[1] + sten[0]) / (12.0 * dr)
    u_jc = sten[2]
    L = up / u_jc                                     # (nl, Nk)
    delta = np.empty((len(l_vals), F.shape[0]), dtype=np.float64)  # (nl, Nk)
    for i, l in enumerate(l_vals):
        num = L[i] * F[:, l] - dF[:, l]
        den = dG[:, l] - L[i] * G[:, l]
        d = np.arctan2(num, den)
        delta[i] = (d + np.pi / 2) % np.pi - np.pi / 2
    return delta, u_jc


def sae_phase_shifts_gpu(k, lmax, coeffs, F, dF, G, dG, *,
                         dr=0.005, r_c=60.0, l_core=None, delta_tol=1.0e-4, K=8):
    """GPU twin of ``sae_scattering.sae_phase_shifts`` (same signature/return)."""
    k = np.asarray(k, dtype=np.float64).ravel()
    Nk = k.size
    jc = int(round(r_c / dr)) - 1
    hard_cap = lmax if l_core is None else min(int(l_core), lmax)
    l_vals = np.arange(hard_cap + 1, dtype=np.int32)
    sten, _ = _march(l_vals, k, coeffs, jc + 3, dr, jc, K)
    d_by_l, _ = _delta_from_stencil(sten, dr, F, dF, G, dG, l_vals)  # (nl, Nk)

    delta = np.zeros((Nk, lmax + 1), dtype=np.float64)
    l_core_out = hard_cap
    quiet = 0
    for l in range(hard_cap + 1):
        delta[:, l] = d_by_l[l]
        if l_core is None:
            quiet = quiet + 1 if np.abs(delta[:, l]).max() < delta_tol else 0
            if quiet >= 2:
                l_core_out = l
                delta[:, l + 1:] = 0.0
                return delta, l_core_out
    return delta, l_core_out

