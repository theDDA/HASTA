"""Fully GPU-resident *irregular* Coulomb generator ``G_l`` (cupy RawKernels).

The partner of :mod:`gpu_tdse.postpass._coulomb_wave_gpu` (which produces the
*regular* ``F_l``).  Together they give the distorted-wave / exact-SAE-continuum
target ``u_l = cos(delta_l) F_l + sin(delta_l) G_l`` needed to carry the
short-range (quantum-defect) scattering phase for non-hydrogenic atoms in
i-SURFC.  This module is the ``G_l`` half; the ``delta_l`` matching is a
later phase.

Algorithm (ported from COUL90, Barnett, *Comput. Phys. Commun.* 27 (1982) 147 --
Steed's method)
--------------------------------------------------------------------------------
COUL90 gets ``F`` from CF1 + downward recurrence and ``G`` from the CF2 continued
fraction ``p + i q = (G' + i F')/(G + i F)`` plus a Wronskian-pinned
normalisation.  Here the regular ``F_l`` (and ``F'_l`` via A&S 14.2.2) already
comes from the validated FP64-roofline Gautschi generator, so **CF1 and COUL90's
OMEGA normalisation are skipped entirely**.  Only the ``G``-specific pieces are
ported.  Per ``(k, r)`` thread, seeding at ``l = 0`` (see below):

    (p, q) = CF2(eta, rho)
    F'_0   = (1/rho + eta) F_0 - sqrt(1 + eta^2) F_1        [A&S 14.2.2 at l=0]
    G_0    = (F'_0 - p F_0) / q             [ = (f_0 - p)/q * F_0, no F_0 divide ]
    G'_0   = p G_0 - q F_0
    upward ladder l = 1..lmax  (stable for G, the dominant solution):
        S_l = l/rho + eta/l,   R_l = sqrt(1 + (eta/l)^2)
        G_l  = (S_l G_{l-1} - G'_{l-1}) / R_l
        G'_l = R_l G_{l-1} - S_l G_l

Derivatives above are w.r.t. ``rho = k r``; the output ``Gp`` is w.r.t. ``r``
(i.e. ``k dG/drho``), matching ``coulomb_surface_factors_gpu``'s ``dF_dr``.

Why seed at l = 0, and why no JWKB / small-rho series
----------------------------------------------------
COUL90 handles a below-turning-point (``XLTURN``) branch with a JWKB seed, and a
small-rho origin series, because it supports repulsive Coulomb and seeds at an
arbitrary minimum lambda.  For the **attractive** Coulomb this repo runs
(``eta = -Z/k < 0``) at ``l = 0`` there is *no* turning point
(``rho_tp = eta + sqrt(eta^2 + l(l+1)) = 0``), so CF2 converges for all
``rho > 0``.  Measured against ``mpmath.coulombg`` on a validation grid down
to ``rho = 0.004`` (the ``k_min r_min`` floor), the
l=0 CF2 seed + upward ladder is accurate to ~1e-12 with no JWKB and no series.
The only cost is CF2 iteration count, which grows toward small ``rho`` (~3 at
``rho >= 40``, ~1e4 at ``rho = 0.004``) but is warp-coherent (a warp spans one
``k`` and adjacent ``r``, so neighbouring threads have nearly equal counts).
JWKB/series would only be needed to extend to repulsive ``eta > 0``, which the
regular generator does not support -- explicitly out of scope.

Layout
------
``G`` / ``Gp`` are ``(Nk, lmax + 1, Nr)`` -- l-major, r-contiguous, the same
load-bearing layout as the regular generator (coalesced stores, contiguous
downstream ``[k, l, :]`` rows).
"""

from __future__ import annotations

import warnings

import cupy as cp
import numpy as np

from gpu_tdse.postpass._coulomb_wave import _ETA_MAX_ABS, _RHO_FLOOR
from gpu_tdse.postpass._coulomb_wave_gpu import regular_coulomb_ladder_gpu

__all__ = [
    "coulomb_surface_factors_full_gpu",
    "irregular_coulomb_ladder_gpu",
]

# COUL90 target accuracy and iteration ceiling for the Steed CF2 loop.
_CF2_ACCUR = 1.0e-14
_CF2_LIMIT = 200000


# --------------------------------------------------------------------------
# The G ladder kernel: one thread per (k, r).  CF2 seed at l=0 then upward.
# --------------------------------------------------------------------------
_G_SRC = r"""
extern "C" __global__
void coulomb_G(
        const double* __restrict__ eta,     // (Nk,)
        const double* __restrict__ kk,      // (Nk,)
        const double* __restrict__ rr,      // (Nr,)
        const double* __restrict__ Ffull,   // (Nk, lmax + 2, Nr)  regular F
        double* __restrict__ Gout,          // (Nk, lmax + 1, Nr)
        double* __restrict__ Gpout,         // (Nk, lmax + 1, Nr)  d/dr
        int*    __restrict__ status,        // (Nk, Nr)  CF2 iters, -1 fail, -2 floor
        const int Nk, const int Nr, const int lmax,
        const double accur, const int limit)
{
    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    int ik = blockIdx.y * blockDim.y + threadIdx.y;
    if (ik >= Nk || ir >= Nr) return;

    const int WG = lmax + 1;         // G columns
    const int WF = lmax + 2;         // F columns (generated to lmax + 1)
    const long long baseG = ((long long)ik * WG) * Nr + ir;
    const long long baseF = ((long long)ik * WF) * Nr + ir;
    const int sidx = ik * Nr + ir;

    const double rho = kk[ik] * rr[ir];
    if (rho < 1.0e-16) {             // G is singular at the origin; mark + zero
        for (int L = 0; L < WG; ++L) {
            Gout [baseG + (long long)L * Nr] = 0.0;
            Gpout[baseG + (long long)L * Nr] = 0.0;
        }
        status[sidx] = -2;
        return;
    }

    const double et = eta[ik];
    const double k  = kk[ik];
    const double xinv = 1.0 / rho;

    // ---- CF2 = p + i q  (Steed, coul90.for) at lambda = 0 -----------------
    // E2MM1 = l(l+1) + eta^2 = eta^2 at l = 0.
    const double e2mm1 = et * et;
    double pk = 0.0;
    const double wi = et + et;
    double P = 0.0;
    double Q = 1.0 - et * xinv;
    double ar = -e2mm1, ai = et;
    const double br = 2.0 * (rho - et);
    double bi = 2.0;
    double dr = br / (br * br + bi * bi);
    double di = -bi / (br * br + bi * bi);
    double dp = -xinv * (ar * di + ai * dr);
    double dq =  xinv * (ar * dr - ai * di);
    int it = -1;
    for (int n = 1; n <= limit; ++n) {
        P += dp;  Q += dq;
        pk += 2.0;  ar += pk;  ai += wi;  bi += 2.0;
        const double d   = ar * dr - ai * di + br;
        const double din = ai * dr + ar * di + bi;
        const double c0  = 1.0 / (d * d + din * din);
        dr =  c0 * d;
        di = -c0 * din;
        const double a = br * dr - bi * di - 1.0;
        const double b = bi * dr + br * di;
        const double c = dp * a - dq * b;
        dq = dp * b + dq * a;
        dp = c;
        if (fabs(dp) + fabs(dq) < (fabs(P) + fabs(Q)) * accur) { it = n; break; }
    }
    status[sidx] = it;               // -1 if the CF2 never met the tolerance

    // ---- seed G_0, G'_0 from F_0, F_1 (A&S 14.2.2) and (p, q) -------------
    const double F0 = Ffull[baseF];
    const double F1 = Ffull[baseF + Nr];
    const double Fp0 = (xinv + et) * F0 - sqrt(1.0 + et * et) * F1;   // d/drho
    double G  = (Fp0 - P * F0) / Q;                                   // G_0
    double Gp = P * G - Q * F0;                                       // G'_0 (drho)
    Gout [baseG] = G;
    Gpout[baseG] = k * Gp;                                            // d/dr

    // ---- upward ladder l = 1..lmax (stable for G) ------------------------
    for (int L = 1; L <= lmax; ++L) {
        const double dL = (double)L;
        const double el = et / dL;
        const double S = dL * xinv + el;
        const double R = sqrt(1.0 + el * el);
        const double GL  = (S * G - Gp) / R;
        const double GpL = R * G - S * GL;
        Gout [baseG + (long long)L * Nr] = GL;
        Gpout[baseG + (long long)L * Nr] = k * GpL;
        G  = GL;
        Gp = GpL;
    }
}
"""

_G_KERNEL: dict[int, cp.RawKernel] = {}


def _g_kernel() -> cp.RawKernel:
    k = _G_KERNEL.get(0)
    if k is None:
        k = cp.RawKernel(_G_SRC, "coulomb_G")
        _G_KERNEL[0] = k
    return k


def irregular_coulomb_ladder_gpu(
    k_arr,
    r,
    lmax: int,
    *,
    Z: float = 1.0,
    nu_safety: float = 1.0,
    cf2_accur: float = _CF2_ACCUR,
    cf2_limit: int = _CF2_LIMIT,
    F_full=None,
    return_status: bool = False,
):
    """``G_l(eta, k r)`` and ``dG_l/dr`` for ``l = 0..lmax`` on a ``(k, r)`` grid.

    Args:
        k_arr: Momentum grid ``(Nk,)``, host or device.  Strictly positive.
        r: Radial nodes ``(Nr,)``, host or device.
        lmax: Maximum angular momentum (inclusive).
        Z: Asymptotic charge; ``eta = -Z/k`` and the reduction requires
            ``eta < 1`` (attractive Coulomb), the same regime as the regular
            generator.
        nu_safety: Passed through to the regular generator's ``nu_per_k``.
        cf2_accur: Steed CF2 convergence tolerance (COUL90 default 1e-14).
        cf2_limit: CF2 iteration ceiling.
        F_full: Optional precomputed regular ladder ``(Nk, lmax + 2, Nr)`` to
            ``lmax + 1`` (float64, l-major r-contiguous, as
            :func:`regular_coulomb_ladder_gpu` returns).  Reused verbatim; if
            ``None`` it is generated here.
        return_status: Also return the per-``(k, r)`` CF2 status ``(Nk, Nr)``
            int32: iteration count, ``-1`` if CF2 did not converge, ``-2`` if the
            point is below the ``rho`` floor.

    Returns:
        ``(G, Gp)`` (or ``(G, Gp, status)``), ``G`` and ``Gp`` each
        ``(Nk, lmax + 1, Nr)`` float64, l-major r-contiguous.  ``Gp`` is
        ``dG/dr`` (i.e. ``k dG/drho``).
    """
    k_d = cp.ascontiguousarray(cp.asarray(k_arr, dtype=cp.float64).ravel())
    r_d = cp.ascontiguousarray(cp.asarray(r, dtype=cp.float64).ravel())
    Nk, Nr = int(k_d.size), int(r_d.size)
    WG = int(lmax) + 1
    if Nk == 0 or Nr == 0:
        G = cp.zeros((Nk, WG, Nr), dtype=cp.float64)
        Gp = cp.zeros((Nk, WG, Nr), dtype=cp.float64)
        st = cp.zeros((Nk, Nr), dtype=cp.int32)
        return (G, Gp, st) if return_status else (G, Gp)

    if bool((k_d <= 0.0).any()):
        raise ValueError("k_arr must be strictly positive (eta = -Z/k).")
    eta_d = -float(Z) / k_d
    if bool((eta_d >= 1.0).any()):
        raise ValueError("irregular generator supports eta < 1 (attractive) only.")
    eta_abs_max = float(cp.abs(eta_d).max())
    if eta_abs_max > _ETA_MAX_ABS:
        raise ValueError(
            f"|eta| = {eta_abs_max:.1f} exceeds {_ETA_MAX_ABS}; the regular "
            "ladder would overflow float64. Restrict k_min."
        )

    if F_full is None:
        F_full = regular_coulomb_ladder_gpu(
            k_d, r_d, int(lmax) + 1, Z=float(Z), nu_safety=nu_safety
        )
    else:
        if F_full.shape != (Nk, WG + 1, Nr):
            raise ValueError(
                f"F_full must be {(Nk, WG + 1, Nr)} (ladder to lmax+1), "
                f"got {F_full.shape}"
            )
        F_full = cp.ascontiguousarray(cp.asarray(F_full, dtype=cp.float64))

    G = cp.empty((Nk, WG, Nr), dtype=cp.float64)
    Gp = cp.empty((Nk, WG, Nr), dtype=cp.float64)
    status = cp.empty((Nk, Nr), dtype=cp.int32)

    if _RHO_FLOOR != 1.0e-16:        # the kernel hard-codes the floor
        raise AssertionError("_RHO_FLOOR drifted from the kernel's 1e-16")

    block = (128, 2, 1)              # r along x: warp runs the contiguous axis
    grid = ((Nr + block[0] - 1) // block[0], (Nk + block[1] - 1) // block[1], 1)
    _g_kernel()(
        grid, block,
        (eta_d, k_d, r_d, F_full, G, Gp, status,
         cp.int32(Nk), cp.int32(Nr), cp.int32(int(lmax)),
         cp.float64(float(cf2_accur)), cp.int32(int(cf2_limit))),
    )
    return (G, Gp, status) if return_status else (G, Gp)


def coulomb_surface_factors_full_gpu(k_arr, R0: float, Z: float, lmax: int):
    """``F_l, dF_l/dr, G_l, dG_l/dr, sigma_l`` at the single radius ``R0``.

    The ``Nr = 1`` specialisation the i-SURFC surface bracket and the ``delta_l``
    matching consume.  Extends
    :func:`gpu_tdse.postpass._coulomb_wave_gpu.coulomb_surface_factors_gpu` with
    the irregular ``G_l`` and its ``r``-derivative.  ``k <= 0`` rows are zeroed
    (``eta = -Z/k`` diverges at threshold), consistent with the regular wrapper.

    Returns:
        ``(F, dF_dr, G, dG_dr, sigma)``, each ``(Nk, lmax + 1)`` float64 on
        device.  ``dF_dr`` / ``dG_dr`` are w.r.t. ``r``.
    """
    from gpu_tdse.postpass._coulomb_wave_gpu import coulomb_surface_factors_gpu

    F, dF_dr, sigma = coulomb_surface_factors_gpu(k_arr, R0, Z, int(lmax))

    k_d = cp.ascontiguousarray(cp.asarray(k_arr, dtype=cp.float64).ravel())
    live = k_d > 0.0
    k_safe = cp.where(live, k_d, 1.0)
    r_d = cp.asarray([float(R0)], dtype=cp.float64)
    G3, Gp3, status = irregular_coulomb_ladder_gpu(
        k_safe, r_d, int(lmax), Z=float(Z), return_status=True
    )
    # A CF2 that ran out of iterations still writes a G_l, just not one you
    # can trust.
    n_bad = int((status[live] < 0).sum())
    if n_bad:
        warnings.warn(
            f"Coulomb CF2 did not converge at {n_bad} of {int(live.sum())} "
            f"k points at R0={float(R0)}; G_l / dG_l there are unconverged "
            f"(status -1 = iteration limit, -2 = below the rho floor).",
            stacklevel=2,
        )
    G = G3[:, :, 0]
    dG_dr = Gp3[:, :, 0]
    mask = live[:, None]
    return F, dF_dr, cp.where(mask, G, 0.0), cp.where(mask, dG_dr, 0.0), sigma


def _unused_numpy_guard() -> None:  # pragma: no cover - import-shape assertion
    """``numpy`` is imported only for dtype/shape plumbing, never for numerics."""
    assert np is not None
