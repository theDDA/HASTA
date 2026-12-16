"""SAE continuum scattering states and short-range phase shifts ``delta_l``.

For a Tong-Lin SAE atom the true field-free continuum is not pure Coulomb:
near the origin ``V(r) -> -Z_eff/r`` with ``Z_eff = Zc + a1 + a5``, and the
short-range deviation from ``-Zc/r`` imprints a phase shift ``delta_l`` on
the scattering state. Beyond the core radius the regular reduced radial
solution is exactly

    u_{k,l}(r) -> cos(delta_l) F_l(eta, k r) + sin(delta_l) G_l(eta, k r),
    eta = -Zc/k,

so ``delta_l`` is the one thing this module computes; it feeds the
distorted-wave target ``u_l`` in i-SURFC (hydrogen: ``delta_l == 0``, the
target reduces to the pure-``F_l`` one).

Method: outward Numerov integration of the reduced radial equation
``u'' = [l(l+1)/r^2 + 2 V(r) - k^2] u``, seeded with a Frobenius series
(the naive ``u ~ r^{l+1}`` seed is O(r^2)-wrong at the first grid point
because of the deep ``-Z_eff/r`` core), matched to the known Coulomb
functions ``F, G`` at a core radius ``r_c`` beyond which ``V`` is pure
``-Zc/r``: ``tan(delta_l) = (L F_l - F'_l) / (G'_l - L G_l)``, ``L = u'/u``.
Validated to ~1e-6 against ``scipy.integrate.solve_ivp``, and to
``delta_l == 0`` for pure Coulomb.

One-time per-run precompute of a small ``(Nk, lmax+1)`` table, not a
per-timestep hot path, so it is deliberately host NumPy (vectorised over
``k``); only low ``l`` need integrating (``delta_l -> 0`` once the
centrifugal barrier keeps the wave out of the core). Pure NumPy, no cupy
import -- CPU-testable.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from math import factorial

import numpy as np


def _gpu_available() -> bool:
    """True if cupy is importable and a CUDA device is present.

    The distorted-wave phase-shift march runs on the GPU (see
    ``_sae_scattering_gpu``) when this holds, and on the numpy loop below (the
    CPU fallback / test oracle) when it does not. Any import/runtime hiccup ->
    CPU, so a broken cupy never sinks the post-pass.
    """
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 - no cupy, no driver, no device: use CPU
        return False

__all__ = [
    "DistortedWaveSpec",
    "TongLinCoeffs",
    "default_core_radius",
    "sae_log_derivatives",
    "sae_phase_shifts",
    "tong_lin_B_taylor",
    "tong_lin_coeffs_from_json",
]


@dataclass(frozen=True)
class TongLinCoeffs:
    """The seven Tong-Lin parameters, ``V(r) = -[Zc + a1 e^{-a2 r} +
    a3 r e^{-a4 r} + a5 e^{-a6 r}] / r``. ``Z_eff = Zc + a1 + a5`` is the r->0
    effective charge that dominates the core."""

    Zc: float
    a1: float
    a2: float
    a3: float
    a4: float
    a5: float
    a6: float

    @property
    def Z_eff(self) -> float:
        return self.Zc + self.a1 + self.a5

    def V(self, r):
        r = np.asarray(r, dtype=np.float64)
        b = (self.Zc + self.a1 * np.exp(-self.a2 * r)
             + self.a3 * r * np.exp(-self.a4 * r)
             + self.a5 * np.exp(-self.a6 * r))
        return -b / r


def tong_lin_coeffs_from_json(path: str) -> TongLinCoeffs:
    """Load Tong-Lin coefficients from a potential/calibration JSON.

    Accepts the two shapes the repo actually emits, so ``--potential-json`` can
    point at either (CPU-safe -- no cupy ``potential`` import):

    * ``atoms_data`` pre-baked JSON: flat ``{"Z_c": .., "a": [a1..a6]}``.
    * ``gpu-tdse-calibrate-potential`` output: nested
      ``{"potential_spec": {"effective_coefficients": {"Zc", "a1".."a6"}}}``
      -- the ``effective_coefficients`` are the calibrated set that was actually
      propagated (``raw_coefficients`` is the pre-fit set; do not use it).
    """
    d = json.load(open(path))
    # atoms_data pre-baked: flat Z_c + a[6].
    if "Z_c" in d and "a" in d:
        return TongLinCoeffs(float(d["Z_c"]), *(float(x) for x in d["a"]))
    # calibrate-potential output (or a bare potential_spec / run_config potential
    # block): dig out the {Zc, a1..a6} coefficient map.
    spec = d.get("potential_spec", d)
    coeffs = (
        spec.get("effective_coefficients")
        or spec.get("potential_coefficients")
        or spec.get("coefficients")
    )
    if coeffs is not None and "Zc" in coeffs:
        return TongLinCoeffs(
            float(coeffs["Zc"]),
            *(float(coeffs[f"a{i}"]) for i in range(1, 7)),
        )
    raise KeyError(
        f"{path}: no Tong-Lin coefficients found -- expected a flat "
        "'Z_c'+'a' (atoms_data JSON) or a "
        "'potential_spec.effective_coefficients' block "
        "(gpu-tdse-calibrate-potential output)."
    )


def default_core_radius(coeffs: TongLinCoeffs, *, tol: float = 1.0e-8,
                        buffer: float = 5.0, r_scan_max: float = 200.0) -> float:
    """Radius beyond which ``V`` is pure ``-Zc/r`` to ``tol`` (plus a buffer).

    The core deviation ``B(r) - Zc = a1 e^{-a2 r} + a3 r e^{-a4 r} + a5 e^{-a6 r}``
    decays exponentially; this returns the largest ``r`` where it exceeds ``tol``
    in absolute value, plus ``buffer``. The matching radius ``r_c`` must be at
    least this (and the surface ``R0`` at least ``r_c``).
    """
    r = np.linspace(0.05, r_scan_max, 8000)
    core = (coeffs.a1 * np.exp(-coeffs.a2 * r)
            + coeffs.a3 * r * np.exp(-coeffs.a4 * r)
            + coeffs.a5 * np.exp(-coeffs.a6 * r))
    above = np.abs(core) > tol
    r_last = float(r[above][-1]) if above.any() else 0.0
    return r_last + buffer


@dataclass(frozen=True)
class DistortedWaveSpec:
    """Configuration for the distorted-wave (short-range-corrected) target.

    Bundles the Tong-Lin potential and the matching parameters used to turn
    the pure-Coulomb i-SURFC target into ``cos(delta_l) F_l + sin(delta_l) G_l``.
    ``r_c`` must sit in the pure-Coulomb region (>= :func:`default_core_radius`)
    and below the surface radius ``R0``.
    """

    coeffs: TongLinCoeffs
    r_c: float
    dr: float = 0.005
    l_core: int | None = None

    @classmethod
    def from_json(cls, path: str, *, r_c: float | None = None,
                  dr: float = 0.005, l_core: int | None = None) -> "DistortedWaveSpec":
        coeffs = tong_lin_coeffs_from_json(path)
        if r_c is None:
            r_c = default_core_radius(coeffs)
        return cls(coeffs=coeffs, r_c=float(r_c), dr=float(dr), l_core=l_core)


def tong_lin_B_taylor(coeffs: TongLinCoeffs, J: int) -> np.ndarray:
    """Taylor coefficients ``B_0..B_J`` of ``B(r) = -r V(r)``.

    ``B(r) = Zc + a1 e^{-a2 r} + a3 r e^{-a4 r} + a5 e^{-a6 r} = sum_j B_j r^j``;
    ``B_0 = Z_eff``. Used to seed the small-r Frobenius series.
    """
    Zc, a1, a2, a3, a4, a5, a6 = (
        coeffs.Zc, coeffs.a1, coeffs.a2, coeffs.a3, coeffs.a4, coeffs.a5, coeffs.a6,
    )
    B = np.zeros(J + 1, dtype=np.float64)
    for j in range(J + 1):
        B[j] = a1 * (-a2) ** j / factorial(j) + a5 * (-a6) ** j / factorial(j)
        if j >= 1:
            B[j] += a3 * (-a4) ** (j - 1) / factorial(j - 1)
    B[0] += Zc
    return B


def _series_seed_values(r0, r1, l, k_arr, B, K):
    """Frobenius seed ``u(r0), u(r1)`` (each ``(Nk,)``) for the reduced equation.

    ``u = r^{l+1} sum_{n=0}^{K} c_n r^n``, with (per ``k``, since ``p_0`` carries
    ``k^2``):

        c_0 = 1,
        c_n = [ -2 B_0 c_{n-1} + sum_{m=0}^{n-2} p_m c_{n-2-m} ] / [ n (n+2l+1) ],
        p_m = -2 B_{m+1} - k^2 [m == 0].
    """
    # r0**(l+1) underflows float64 for large l (subnormal by l~134 at
    # dr=0.005, then exactly 0), which poisons u and delta_l with NaNs.
    # Refuse via the ceiling instead.
    r_min = min(float(r0), float(r1))
    if 0.0 < r_min < 1.0:
        l_ceiling = int(-300.0 / math.log10(r_min)) - 1
        if l > l_ceiling:
            raise ValueError(
                f"SAE Frobenius seed r**(l+1) underflows float64 at l={l}, "
                f"r0={r_min:g} (highest usable l is {l_ceiling}). Use a "
                f"coarser radial step or pin l_core <= {l_ceiling}."
            )
    k2 = np.asarray(k_arr, dtype=np.float64) ** 2
    Nk = k2.size
    B0 = B[0]
    # p_m, m = 0..K-1, shape (K, Nk); only m=0 is k-dependent.
    p = np.empty((K, Nk), dtype=np.float64)
    for m in range(K):
        p[m] = -2.0 * B[m + 1]
        if m == 0:
            p[m] = p[m] - k2
    c = np.empty((K + 1, Nk), dtype=np.float64)
    c[0] = 1.0
    for n in range(1, K + 1):
        s = -2.0 * B0 * c[n - 1]
        for m in range(0, n - 1):
            s = s + p[m] * c[n - 2 - m]
        c[n] = s / (n * (n + 2 * l + 1))
    # sum_n c_n r^n at r0, r1
    pw0 = np.array([r0 ** n for n in range(K + 1)])[:, None]     # (K+1,1)
    pw1 = np.array([r1 ** n for n in range(K + 1)])[:, None]
    u0 = r0 ** (l + 1) * (c * pw0).sum(axis=0)
    u1 = r1 ** (l + 1) * (c * pw1).sum(axis=0)
    return u0, u1


def sae_log_derivatives(
    k_arr,
    l_values,
    coeffs: TongLinCoeffs,
    *,
    dr: float = 0.005,
    r_c: float = 60.0,
    K: int = 8,
    rescale_thresh: float = 1.0e150,
):
    """Log-derivative ``L = u'/u`` of the SAE scattering state at ``r_c``.

    Outward Numerov of the reduced radial equation, Frobenius-seeded, per-column
    rescaled, one integration per ``(l, k)``. ``L`` is scale-invariant so the
    rescaling is transparent.

    Args:
        k_arr: momentum grid ``(Nk,)``, strictly positive.
        l_values: iterable of angular momenta to integrate.
        coeffs: Tong-Lin potential coefficients.
        dr: radial step (fine; the s-wave needs ~0.005 for ~1e-6).
        r_c: matching radius; must be beyond the core (``V ~ -Zc/r`` there) and a
            grid multiple. Also the largest radius integrated.
        K: number of Frobenius seed terms.

    Returns:
        ``L`` of shape ``(len(l_values), Nk)`` -- ``u'(r_c)/u(r_c)`` (d/dr).
    """
    k = np.ascontiguousarray(np.asarray(k_arr, dtype=np.float64).ravel())
    if np.any(k <= 0.0):
        raise ValueError("k_arr must be strictly positive")
    Nk = k.size
    l_values = list(l_values)
    B = tong_lin_B_taylor(coeffs, K)

    N = int(round(r_c / dr)) + 3          # a few points past r_c for the stencil
    r = (np.arange(N, dtype=np.float64) + 1.0) * dr
    jc = int(round(r_c / dr)) - 1         # index of r_c on r[j]=(j+1)dr
    if not (2 <= jc <= N - 3):
        raise ValueError("r_c index leaves no room for the 5-point stencil")
    Vr = coeffs.V(r)                       # (N,)
    h2 = dr * dr

    L = np.empty((len(l_values), Nk), dtype=np.float64)
    for li, l in enumerate(l_values):
        f = (l * (l + 1)) / r[:, None] ** 2 + 2.0 * Vr[:, None] - (k * k)[None, :]
        u = np.empty((N, Nk), dtype=np.float64)
        u[0], u[1] = _series_seed_values(r[0], r[1], l, k, B, K)
        wprev = (1.0 - h2 / 12.0 * f[0]) * u[0]
        wcurr = (1.0 - h2 / 12.0 * f[1]) * u[1]
        for n in range(1, N - 1):
            wnext = 2.0 * wcurr - wprev + h2 * f[n] * u[n]
            u[n + 1] = wnext / (1.0 - h2 / 12.0 * f[n + 1])
            big = np.abs(u[n + 1]) > rescale_thresh
            if big.any():                  # per-column rescale of the full history
                fac = np.where(big, rescale_thresh, 1.0)
                u[: n + 2] /= fac[None, :]
                wnext = wnext / fac
                wcurr = wcurr / fac
            wprev, wcurr = wcurr, wnext
        up = (-u[jc + 2] + 8.0 * u[jc + 1] - 8.0 * u[jc - 1] + u[jc - 2]) / (12.0 * dr)
        L[li] = up / u[jc]
    return L


def sae_phase_shifts(
    k_arr,
    lmax: int,
    coeffs: TongLinCoeffs,
    F,
    dF_dr,
    G,
    dG_dr,
    *,
    dr: float = 0.005,
    r_c: float = 60.0,
    l_core: int | None = None,
    delta_tol: float = 1.0e-4,
    K: int = 8,
):
    """Short-range phase shifts ``delta_l(k)`` for ``l = 0..lmax``.

    Integrates the SAE scattering state for ``l = 0..l_core`` and matches to the
    Coulomb functions at ``r_c``; ``l > l_core`` are set to ``0`` (the barrier
    keeps those waves out of the core, ``delta_l -> 0``).

    Args:
        k_arr: momentum grid ``(Nk,)``.
        lmax: maximum angular momentum (inclusive).
        coeffs: Tong-Lin coefficients.
        F, dF_dr, G, dG_dr: Coulomb surface factors at ``r_c``, each
            ``(Nk, lmax+1)``, derivatives w.r.t. ``r`` -- e.g. from
            ``coulomb_surface_factors_full_gpu(k, r_c, Zc, lmax)`` or an
            mpmath reference in tests.
        l_core: highest ``l`` to integrate; ``None`` auto-detects (stops once
            ``max_k |delta_l| < delta_tol`` for two consecutive ``l``).
        delta_tol: negligible-``delta`` threshold for auto ``l_core``.

    Returns:
        ``delta`` of shape ``(Nk, lmax+1)`` (radians), and the integrated
        ``l_core`` (int).
    """
    k = np.asarray(k_arr, dtype=np.float64).ravel()
    Nk = k.size
    F = np.asarray(F, dtype=np.float64)
    dF_dr = np.asarray(dF_dr, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    dG_dr = np.asarray(dG_dr, dtype=np.float64)
    for name, arr in (("F", F), ("dF_dr", dF_dr), ("G", G), ("dG_dr", dG_dr)):
        if arr.shape != (Nk, lmax + 1):
            raise ValueError(f"{name} must be {(Nk, lmax + 1)}, got {arr.shape}")

    if _gpu_available():
        # All l march concurrently (one thread per (l, k)); see
        # _sae_scattering_gpu. Same principal-branch delta and quiet-counter
        # l_core as the loop below.
        from gpu_tdse.postpass._sae_scattering_gpu import sae_phase_shifts_gpu

        return sae_phase_shifts_gpu(
            k, lmax, coeffs, F, dF_dr, G, dG_dr,
            dr=dr, r_c=r_c, l_core=l_core, delta_tol=delta_tol, K=K,
        )

    delta = np.zeros((Nk, lmax + 1), dtype=np.float64)
    hard_cap = lmax if l_core is None else min(int(l_core), lmax)
    quiet = 0
    for l in range(hard_cap + 1):
        L = sae_log_derivatives(k, [l], coeffs, dr=dr, r_c=r_c, K=K)[0]   # (Nk,)
        # tan(delta_l) = (L F - F') / (G' - L G), defined mod pi; canonicalise
        # to the principal branch (-pi/2, pi/2]. Channel amplitudes a_l are
        # invariant under delta_l -> delta_l + pi, so this leaves them
        # unchanged while keeping u_l -> F_l for hydrogen.
        num = L * F[:, l] - dF_dr[:, l]
        den = dG_dr[:, l] - L * G[:, l]
        d = np.arctan2(num, den)
        delta[:, l] = (d + np.pi / 2) % np.pi - np.pi / 2
        if l_core is None:
            quiet = quiet + 1 if np.abs(delta[:, l]).max() < delta_tol else 0
            if quiet >= 2:
                return delta, l
    return delta, hard_cap
