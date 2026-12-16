"""Fully GPU-resident regular-Coulomb generator (cupy RawKernels).

Ports the reduced (``omega = 0``) Gautschi algorithm of
:mod:`gpu_tdse.postpass._coulomb_wave` to the device with **no host numerics on
the path**: the ``lambda`` recurrence, the Gamow / l-ladder normalisation, the
Coulomb phase ``sigma_l = arg Gamma(l + 1 + i eta)`` and the ``F_l`` ladder are
all RawKernels.  Only array shapes and a single ``nu_max`` scalar cross the bus.

Layout
------
``F`` is produced as ``(Nk, lmax + 1, Nr)`` -- **l-major, r-contiguous**.  This
is the load-bearing decision of the module.  The natural-looking
``(Nk, Nr, lmax + 1)`` layout would have each thread write ``lmax + 1``
strided doubles, breaking warp store coalescing.  With ``r`` contiguous the
stores coalesce instead, and the downstream contraction reads ``F[k, l, :]``
as a contiguous row.

Parallelism
-----------
One thread per ``(k, r)`` point, launched over the **whole momentum grid** at
once rather than per k-chunk: the recurrences are a long serial FP64 dependency
chain, so the kernel is latency-bound and needs many waves to hide it.  ``nu``
is carried **per k**
(``nu_k``), not as one chunk-wide maximum, so small-``k`` threads stop early
instead of padding out to the largest ``rho_max`` in the batch.

Accuracy
--------
Validated against the host generator and against ``mpmath.coulombf``.  The
``sigma_l`` kernel uses the exact
recurrence ``sigma_l = sigma_{l-1} + atan2(eta, l)`` seeded by a Stirling
evaluation of ``arg Gamma(1 + i eta)``, which is why it needs no lgamma device
intrinsic (CUDA has no complex lgamma).
"""

from __future__ import annotations

import cupy as cp
import numpy as np

from gpu_tdse.postpass._coulomb_wave import _ETA_MAX_ABS, _RHO_FLOOR

__all__ = [
    "coulomb_aux_gpu",
    "coulomb_phase_gpu",
    "coulomb_surface_factors_gpu",
    "nu_per_k",
    "regular_coulomb_ladder_gpu",
]


# --------------------------------------------------------------------------
# Device helpers: arg Gamma(1 + i eta) by Stirling with an upward shift.
#
#   Gamma(z + 1) = z Gamma(z)  =>  arg Gamma(z) = arg Gamma(z + N)
#                                   - sum_{j=0}^{N-1} arg(z + j),
# and for z = 1 + i eta the shifted argument is w = (1 + N) + i eta, so each
# subtracted term is exactly atan2(eta, 1 + j).  N = 16 puts |w| >= 17, where
# the Stirling series truncated at w^-9 is below double rounding.
# --------------------------------------------------------------------------
_PREAMBLE = r"""
#define COUL_SHIFT 16

__device__ __forceinline__ double arg_gamma_1_plus_ieta(double eta)
{
    // Shift: subtract arg(1 + j + i eta) for j = 0 .. COUL_SHIFT-1.
    double acc = 0.0;
    for (int j = 0; j < COUL_SHIFT; ++j) {
        acc -= atan2(eta, 1.0 + (double)j);
    }
    // Stirling for w = (1 + COUL_SHIFT) + i eta; we need only Im ln Gamma(w).
    const double wr = 1.0 + (double)COUL_SHIFT;
    const double wi = eta;
    const double r2 = wr * wr + wi * wi;
    const double lnr = 0.5 * log(r2);          // Re ln w
    const double th  = atan2(wi, wr);          // Im ln w
    // Im[(w - 1/2) ln w] = (wr - 1/2) th + wi lnr
    double im = (wr - 0.5) * th + wi * lnr;
    im -= wi;                                  // Im[-w]
    // Bernoulli tail: sum_n B_2n / (2n(2n-1) w^(2n-1)); take Im of each term.
    // 1/w via conjugate; then odd powers by repeated multiplication.
    const double inv = 1.0 / r2;
    const double ir = wr * inv, ii = -wi * inv;            // 1/w
    // z1 = 1/w, z2 = 1/w^2 (real/imag), build odd powers z1, z3, z5, z7, z9.
    const double s_r = ir * ir - ii * ii, s_i = 2.0 * ir * ii;   // 1/w^2
    double pr = ir, pi = ii;                                     // 1/w^1
    const double c[5] = { 1.0 / 12.0, -1.0 / 360.0, 1.0 / 1260.0,
                          -1.0 / 1680.0, 1.0 / 1188.0 };
    for (int n = 0; n < 5; ++n) {
        im += c[n] * pi;
        double nr = pr * s_r - pi * s_i;
        double ni = pr * s_i + pi * s_r;
        pr = nr; pi = ni;
    }
    return acc + im;   // 0.5*ln(2 pi) is real; contributes nothing to the arg
}

// C_0(eta) = sqrt( 2 pi eta / (exp(2 pi eta) - 1) ). Three branches:
// Maclaurin for |2 pi eta| < 1, the overflow-free attractive form for
// 2 pi eta <= -1, exp/sinh for the repulsive side.
__device__ __forceinline__ double gamow_norm(double eta)
{
    const double t1 = 6.283185307179586476925286766559 * eta;
    if (fabs(t1) < 1.0) {
        double s = 1.0, term = 1.0;
        for (int k = 1; k < 64; ++k) {
            term = term * t1 / ((double)k + 1.0);
            s += term;
            if (fabs(term) <= 1e-17 * fabs(s)) break;
        }
        return sqrt(1.0 / s);
    }
    if (t1 < 0.0) {
        // Attractive side. C_0^2 = -t1 / (1 - exp(t1)): exp(t1) <= e^-1 here,
        // so there is neither cancellation nor overflow. The exp/sinh form
        // below overflows exp(-t1/2) at t1 < -1419.6 (eta < -226) and collapses
        // to exactly 0, which zeroes every F_l below k = Z/226.
        return sqrt(-t1 / (1.0 - exp(t1)));
    }
    return exp(-t1 / 4.0) / sqrt((exp(t1 / 2.0) - exp(-t1 / 2.0)) / t1);
}
"""


# --------------------------------------------------------------------------
# Kernel 1: per-k auxiliaries -- lambda chain, l-ladder normalisation, sigma_l.
# One thread per k.  Nk is small (hundreds), the work is a serial recurrence,
# so this is a launch-latency-scale kernel by construction.
# --------------------------------------------------------------------------
_AUX_SRC = _PREAMBLE + r"""
extern "C" __global__
void coulomb_aux(
        const double* __restrict__ eta,     // (Nk,)
        const int*    __restrict__ nu_k,    // (Nk,)
        double* __restrict__ lam,           // (Nk, nu_max + 2)
        double* __restrict__ normlk,        // (Nk, lmax + 1)
        double* __restrict__ sigma,         // (Nk, lmax + 1)
        const int Nk, const int lmax, const int nu_max)
{
    int ik = blockIdx.x * blockDim.x + threadIdx.x;
    if (ik >= Nk) return;

    const int W = lmax + 1;
    const double et = eta[ik];
    const double eta2 = et * et;
    const int nu = nu_k[ik];

    // lambda(0) = 1, lambda(1) = -eta,
    // lambda(L+1) = (L^2 + eta^2) / (L (L+1)) lambda(L-1).
    double* lk = lam + (long long)ik * (nu_max + 2);
    lk[0] = 1.0;
    lk[1] = -et;
    for (int L = 1; L <= nu; ++L) {
        lk[L + 1] = ((double)L * (double)L + eta2)
                  / ((double)L * ((double)L + 1.0)) * lk[L - 1];
    }

    // Gamow factor then the l-ladder.
    double* nk = normlk + (long long)ik * W;
    double sL = gamow_norm(et);
    nk[0] = sL;
    for (int L = 1; L <= lmax; ++L) {
        const double dL = (double)L;
        sL = (1.0 - 1.0 / (2.0 * dL)) / (1.0 + 1.0 / (2.0 * dL))
             * sqrt(1.0 + (et / dL) * (et / dL)) * sL;
        nk[L] = sL;
    }

    // sigma_l = arg Gamma(l + 1 + i eta); exact upward recurrence.
    double* sg = sigma + (long long)ik * W;
    double s0 = arg_gamma_1_plus_ieta(et);
    sg[0] = s0;
    for (int L = 1; L <= lmax; ++L) {
        s0 += atan2(et, (double)L);
        sg[L] = s0;
    }
}
"""


# --------------------------------------------------------------------------
# Kernel 2: the F_l ladder.  One thread per (k, r); output (Nk, lmax+1, Nr).
# --------------------------------------------------------------------------
_F_SRC = r"""
// L-only coefficients of the backward ratio recurrence.  Expanding
//   denom = (2L-1) [ eta/(L(L+1)) + 1/rho - (1 + (eta/(L+1))^2) r / (2L+3) ]
// as
//   denom = c1 eta + c2 / rho - (c3 + c4 eta^2) r
// leaves exactly ONE division per iteration (the reciprocal that defines the
// continued fraction) instead of four, and every c_i is thread-independent, so
// the four tables are broadcast reads that stay resident in L1.
extern "C" __global__
void coulomb_coeffs(double* __restrict__ c1, double* __restrict__ c2,
                    double* __restrict__ c3, double* __restrict__ c4,
                    const int nu_max)
{
    int L = blockIdx.x * blockDim.x + threadIdx.x;
    if (L > nu_max) return;
    if (L == 0) { c1[0] = c2[0] = c3[0] = c4[0] = 0.0; return; }
    const double dL = (double)L;
    const double a = 2.0 * dL - 1.0;
    const double lp1 = dL + 1.0;
    const double d3 = 2.0 * dL + 3.0;
    c1[L] = a / (dL * lp1);
    c2[L] = a;
    c3[L] = a / d3;
    c4[L] = a / (lp1 * lp1 * d3);
}

extern "C" __global__
void coulomb_F(
        const double* __restrict__ eta,     // (Nk,)
        const double* __restrict__ kk,      // (Nk,)
        const double* __restrict__ rr,      // (Nr,)
        const double* __restrict__ lam,     // (Nk, nu_max + 2)
        const double* __restrict__ normlk,  // (Nk, lmax + 1)
        const int*    __restrict__ nu_k,    // (Nk,)
        const double* __restrict__ c1,      // (nu_max + 1,)
        const double* __restrict__ c2,
        const double* __restrict__ c3,
        const double* __restrict__ c4,
        double* __restrict__ Fout,          // (Nk, lmax + 1, Nr)
        const int Nk, const int Nr, const int lmax, const int nu_max)
{
    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    int ik = blockIdx.y * blockDim.y + threadIdx.y;
    if (ik >= Nk || ir >= Nr) return;

    const int W = lmax + 1;
    // l-major, r-contiguous: neighbouring threads (ir, ir+1) are 8 B apart.
    const long long base = ((long long)ik * W) * Nr + ir;

    const double rho = kk[ik] * rr[ir];
    if (rho < 1.0e-16) {
        for (int L = 0; L < W; ++L) Fout[base + (long long)L * Nr] = 0.0;
        return;
    }

    const double et = eta[ik];
    const double et2 = et * et;
    const double* __restrict__ lamk = lam + (long long)ik * (nu_max + 2);
    const double* __restrict__ nrm  = normlk + (long long)ik * W;
    const int nu = nu_k[ik];
    const double ro1 = 1.0 / rho;

    // Backward ratio recurrence r_L = F_L / F_{L-1}; s accumulates the
    // lambda-weighted tail that normalises F_0.
    double Rr[%(MAXL)d];
    double r = 0.0, s = 0.0;
    for (int L = nu; L >= 1; --L) {
        const double denom = fma(c1[L], et, c2[L] * ro1)
                           - fma(c4[L], et2, c3[L]) * r;
        r = 1.0 / denom;
        s = r * (lamk[L] + s);
        if (L <= lmax) Rr[L - 1] = r;
    }

    double acc = rho / (1.0 + s);          // F_0 before normalisation
    Fout[base] = acc * nrm[0];
    for (int L = 1; L <= lmax; ++L) {
        acc *= Rr[L - 1];
        Fout[base + (long long)L * Nr] = acc * nrm[L];
    }
}
"""

_AUX_KERNEL: dict[int, cp.RawKernel] = {}
_F_KERNELS: dict[int, cp.RawKernel] = {}


def _aux_kernel() -> cp.RawKernel:
    k = _AUX_KERNEL.get(0)
    if k is None:
        k = cp.RawKernel(_AUX_SRC, "coulomb_aux")
        _AUX_KERNEL[0] = k
    return k


def _f_kernel(lmax: int) -> cp.RawKernel:
    """Compile/cache the ladder kernel with the ratio array sized to lmax."""
    k = _F_KERNELS.get(lmax)
    if k is None:
        k = cp.RawKernel(_F_SRC % {"MAXL": max(1, lmax)}, "coulomb_F")
        _F_KERNELS[lmax] = k
    return k


_COEFF_KERNEL: dict[int, cp.RawKernel] = {}
_COEFF_CACHE: dict[int, tuple] = {}


def _recurrence_coeffs(nu_max: int):
    """L-only recurrence coefficients ``(c1, c2, c3, c4)``, cached per nu_max.

    Tiny (four ``nu_max``-length vectors) and read broadcast by every thread,
    so they stay in L1; the cache means a k-chunk loop builds them once.
    """
    hit = _COEFF_CACHE.get(nu_max)
    if hit is not None:
        return hit
    kern = _COEFF_KERNEL.get(0)
    if kern is None:
        kern = cp.RawKernel(_F_SRC % {"MAXL": 1}, "coulomb_coeffs")
        _COEFF_KERNEL[0] = kern
    n = int(nu_max) + 1
    c1 = cp.empty(n, dtype=cp.float64)
    c2 = cp.empty(n, dtype=cp.float64)
    c3 = cp.empty(n, dtype=cp.float64)
    c4 = cp.empty(n, dtype=cp.float64)
    block = 128
    kern(((n + block - 1) // block,), (block,),
         (c1, c2, c3, c4, cp.int32(int(nu_max))))
    if len(_COEFF_CACHE) > 8:       # bound the cache; these are per-geometry
        _COEFF_CACHE.clear()
    _COEFF_CACHE[nu_max] = (c1, c2, c3, c4)
    return c1, c2, c3, c4


# --------------------------------------------------------------------------
# Host-free nu selection
# --------------------------------------------------------------------------
def nu_per_k(k_d, r_max: float, lmax: int, Z: float, *, safety: float = 1.0):
    """Per-``k`` Gautschi recurrence length, computed on device.

    Mirrors :func:`gpu_tdse.postpass._coulomb_wave._nu_start` but evaluated for
    each ``k`` separately (``rho_max = k r_max``, ``|eta| = Z / k``) instead of
    once for a whole chunk, so a small-``k`` thread is not padded out to the
    largest ``rho_max`` in the batch.

    Args:
        k_d: Momentum grid on device, shape ``(Nk,)``.
        r_max: Largest radius the ladder will be evaluated at.
        lmax: Maximum angular momentum (inclusive).
        Z: Asymptotic charge (``eta = -Z/k``).
        safety: Multiplies the rho/eta-driven term; > 1 buys margin.

    Returns:
        int32 cupy array ``(Nk,)``.
    """
    rho_max = k_d * float(r_max)
    eta_abs = float(Z) / cp.maximum(k_d, 1e-300)
    floor = float(2 * int(lmax) + 30)
    est = safety * (2.5 * rho_max + 3.0 * eta_abs + 50.0)
    return cp.maximum(est, floor).astype(cp.int32)


def coulomb_aux_gpu(eta_d, nu_k_d, lmax: int, nu_max: int):
    """Device lambda chain, l-ladder normalisation and ``sigma_l``.

    Returns:
        ``(lam, normlk, sigma)`` with shapes ``(Nk, nu_max + 2)``,
        ``(Nk, lmax + 1)`` and ``(Nk, lmax + 1)``.
    """
    Nk = int(eta_d.size)
    W = int(lmax) + 1
    lam = cp.empty((Nk, int(nu_max) + 2), dtype=cp.float64)
    normlk = cp.empty((Nk, W), dtype=cp.float64)
    sigma = cp.empty((Nk, W), dtype=cp.float64)
    block = 64
    grid = (Nk + block - 1) // block
    _aux_kernel()(
        (grid,), (block,),
        (eta_d, nu_k_d, lam, normlk, sigma,
         cp.int32(Nk), cp.int32(int(lmax)), cp.int32(int(nu_max))),
    )
    return lam, normlk, sigma


def coulomb_phase_gpu(eta, lmax: int):
    """``sigma_l = arg Gamma(l + 1 + i eta)`` on device, shape ``(Nk, lmax+1)``.

    GPU twin of :func:`gpu_tdse.postpass._coulomb_wave.coulomb_phase` (which
    calls ``scipy.special.loggamma`` on the host).
    """
    eta_d = cp.ascontiguousarray(cp.asarray(eta, dtype=cp.float64).ravel())
    nu_k = cp.ones(eta_d.size, dtype=cp.int32)
    _, _, sigma = coulomb_aux_gpu(eta_d, nu_k, int(lmax), 1)
    return sigma


def regular_coulomb_ladder_gpu(
    k_arr,
    r,
    lmax: int,
    *,
    Z: float = 1.0,
    nu=None,
    nu_safety: float = 1.0,
    out=None,
    return_aux: bool = False,
):
    """``F_l(eta, k r)`` for ``l = 0..lmax`` on a full ``(k, r)`` grid.

    Args:
        k_arr: Momentum grid ``(Nk,)``, host or device.  Strictly positive.
        r: Radial nodes ``(Nr,)``, host or device.
        lmax: Maximum angular momentum (inclusive).
        Z: Asymptotic charge; ``eta = -Z/k`` and the reduction requires
            ``eta < 1``.
        nu: Optional fixed recurrence length (scalar), overriding the per-``k``
            heuristic.  Mainly for tests that pin the host and GPU to the same
            ``nu``.
        nu_safety: Multiplier on the heuristic (see :func:`nu_per_k`).
        out: Optional pre-allocated ``(Nk, lmax+1, Nr)`` float64 device buffer.
        return_aux: Also return ``sigma_l`` (free -- the aux kernel computes it
            alongside the normalisation).

    Returns:
        ``F`` of shape ``(Nk, lmax + 1, Nr)`` float64, **l-major and
        r-contiguous** (note this differs from the host generator's
        ``(..., lmax+1)`` trailing-l layout).  Points with ``k r < 1e-16`` are
        zero for every ``l``.  With ``return_aux`` a ``(F, sigma)`` tuple.
    """
    k_d = cp.ascontiguousarray(cp.asarray(k_arr, dtype=cp.float64).ravel())
    r_d = cp.ascontiguousarray(cp.asarray(r, dtype=cp.float64).ravel())
    Nk, Nr = int(k_d.size), int(r_d.size)
    if Nk == 0 or Nr == 0:
        F = cp.zeros((Nk, int(lmax) + 1, Nr), dtype=cp.float64)
        return (F, cp.zeros((Nk, int(lmax) + 1))) if return_aux else F

    if bool((k_d <= 0.0).any()):
        raise ValueError("k_arr must be strictly positive (eta = -Z/k).")
    eta_d = -float(Z) / k_d
    if bool((eta_d >= 1.0).any()):
        raise ValueError("GPU generator supports eta < 1 (omega = 0) only.")
    eta_abs_max = float(cp.abs(eta_d).max())
    if eta_abs_max > _ETA_MAX_ABS:
        raise ValueError(
            f"|eta| = {eta_abs_max:.1f} exceeds {_ETA_MAX_ABS}; the lambda "
            "recurrence would overflow float64. Restrict k_min."
        )

    r_max = float(r_d.max())
    if nu is None:
        nu_k = nu_per_k(k_d, r_max, int(lmax), float(Z), safety=nu_safety)
    else:
        nu_k = cp.full(Nk, int(nu), dtype=cp.int32)
    nu_max = int(nu_k.max())   # the one scalar that must reach the host

    lam, normlk, sigma = coulomb_aux_gpu(eta_d, nu_k, int(lmax), nu_max)

    W = int(lmax) + 1
    if out is None:
        F = cp.empty((Nk, W, Nr), dtype=cp.float64)
    else:
        if out.shape != (Nk, W, Nr) or out.dtype != cp.float64:
            raise ValueError(
                f"out must be float64 {(Nk, W, Nr)}, got {out.dtype} {out.shape}"
            )
        F = out

    c1, c2, c3, c4 = _recurrence_coeffs(nu_max)

    # r along x so the warp runs along the contiguous axis of the output.
    block = (128, 2, 1)
    grid = ((Nr + block[0] - 1) // block[0], (Nk + block[1] - 1) // block[1], 1)
    _f_kernel(int(lmax))(
        grid, block,
        (eta_d, k_d, r_d, lam, normlk, nu_k, c1, c2, c3, c4, F,
         cp.int32(Nk), cp.int32(Nr), cp.int32(int(lmax)), cp.int32(nu_max)),
    )
    if _RHO_FLOOR != 1.0e-16:  # defensive: the kernel hard-codes the floor
        raise AssertionError("_RHO_FLOOR drifted from the kernel's 1e-16")
    return (F, sigma) if return_aux else F


def coulomb_surface_factors_gpu(k_arr, R0: float, Z: float, lmax: int):
    """``F_l(eta, k R0)``, ``dF_l/dr`` at ``R0`` and ``sigma_l``, all on device.

    The i-SURFC surface bracket needs the ladder at a *single* radius, so this
    is the ``Nr = 1`` specialisation.  The derivative uses the upward relation
    (A&S 14.2.2)::

        F'_l = [ (l+1)/rho + eta/(l+1) ] F_l
               - [ sqrt((l+1)^2 + eta^2)/(l+1) ] F_{l+1}

    evaluated in its stable direction (``F_{l+1}`` is the minimal solution),
    which is why the ladder is generated to ``lmax + 1``.

    ``k <= 0`` rows are zeroed: ``eta = -Z/k`` and the Rutherford normalisation
    both diverge at threshold, so there is no finite value to return there.

    Returns:
        ``(F, dF_dr, sigma)``, each ``(Nk, lmax + 1)`` float64 on device.
        ``dF_dr`` is with respect to ``r`` (i.e. ``k dF/drho``).
    """
    k_d = cp.ascontiguousarray(cp.asarray(k_arr, dtype=cp.float64).ravel())
    if bool((k_d < 0.0).any()):
        raise ValueError("i-SURFC requires a non-negative momentum grid")
    live = k_d > 0.0
    k_safe = cp.where(live, k_d, 1.0)

    L = int(lmax) + 1
    r_d = cp.asarray([float(R0)], dtype=cp.float64)
    F_full, sigma_full = regular_coulomb_ladder_gpu(
        k_safe, r_d, int(lmax) + 1, Z=Z, return_aux=True
    )
    F_full = F_full[:, :, 0]              # (Nk, lmax + 2)
    F = F_full[:, :L]
    F_next = F_full[:, 1:L + 1]
    sigma = sigma_full[:, :L]

    eta = (-float(Z) / k_safe)[:, None]
    rho = (k_safe * float(R0))[:, None]
    ellp1 = cp.arange(1.0, L + 1.0, dtype=cp.float64)[None, :]
    a = ellp1 / rho + eta / ellp1
    b = cp.sqrt(ellp1 * ellp1 + eta * eta) / ellp1
    dF_dr = k_safe[:, None] * (a * F - b * F_next)

    mask = live[:, None]
    return (cp.where(mask, F, 0.0),
            cp.where(mask, dF_dr, 0.0),
            cp.where(mask, sigma, 0.0))


def _unused_numpy_guard() -> None:  # pragma: no cover - import-shape assertion
    """``numpy`` is imported only for dtype/shape plumbing, never for numerics."""
    assert np is not None
