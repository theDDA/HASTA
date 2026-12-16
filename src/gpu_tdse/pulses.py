"""Analytic A(t), E(t) and alpha(t) builders for linear and elliptical pulses.

Envelopes (``envelope`` / ``laser2_envelope``):

  * **sin2** (default): sin^2 envelope on A,
      A(t) = (E0/omega) * sin^2(pi t / tau) * sin(omega t + phi)   for 0<t<tau

  * **sin2-E**: sin^2 envelope on E,
      E(t) = E0 * sin^2(pi t / tau) * cos(omega t + phi)   for 0<t<tau,
    with A = -int E and A(0) = 0 (N >= 2).

  * **flat-top-sin2**: sin^2 ramps of ``ramp_cycles`` cycles on A around a
    flat top; ``n_cycles`` is the total length.

  * **cossqr**, **gaussian**: centered formulas, optionally chirped.

Every envelope occupies ``[S, S+tau]`` at the builder level; centered formulas
are shifted by +tau/2 internally.

A second pulse (``laser2``) has its own wavelength, intensity, cycle count,
CEP and envelope. ``delay_TL`` is the start-to-start delay in primary laser
periods T_L; positive delay means the primary starts after the second pulse.

All functions accept either NumPy or CuPy arrays for ``t`` and dispatch via
``cp.get_array_module``, so the same builder runs on host or device.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Optional

import cupy as cp
import numpy as np

# ---------------------------------------------------------------------------
# Atomic-unit conversions. Defined in gpu_tdse.units (cupy-free) and
# re-used here so config
# parsing/validation never has to import this module.
# ---------------------------------------------------------------------------
from gpu_tdse.units import (  # noqa: E402
    Ea,
    Ia,
    Ta,
    Wa,
    intensity_wcm2_from_field_mvcm,
    oma,
    phys_to_au,
)


@dataclass
class LinearPulse:
    """Specification of one linearly polarized pulse.

    The pulse can be specified in two equivalent ways:

    1. Physical units (default): ``wavelength_nm`` and ``intensity_Wcm2``.
       The corresponding atomic-unit values are derived via :func:`phys_to_au`.
    2. Atomic-unit override: pass ``omega_au`` and/or ``E0_au`` to bypass the
       physical-to-AU conversion. This is needed for apples-to-apples
       comparison with codes (e.g. Qprop) whose params are quoted in a.u.
       directly, where round-tripping through nm / W·cm⁻² would inject
       conversion drift at the ~1e-4 level.

    When ``omega_au`` is given, ``wavelength_nm`` is ignored for the AU value
    but kept for bookkeeping. Same for ``E0_au`` vs ``intensity_Wcm2``.
    """

    wavelength_nm: float
    intensity_Wcm2: float
    n_cycles: float
    phi: float = 0.0  # carrier-envelope phase (rad)
    omega_au: Optional[float] = None
    E0_au: Optional[float] = None
    # Linear-chirp parameter xi (dimensionless): instantaneous frequency
    # omega + 2 xi t / tau^2, xi > 0 = up-chirp. Only consumed by the
    # 'gaussian' and 'cossqr' envelopes.
    chirp_xi: float = 0.0
    # Gaussian E-field envelope width parameter tauG (a.u.) for the
    # 'gaussian' envelope: envelope = exp(-t^2/tauG^2). This is the ACTUAL
    # (chirp-broadened) width; apply tau(xi) = tau0*sqrt(1+xi^2) upstream.
    gauss_tau_au: Optional[float] = None
    # Cycles in each sin^2 ramp of the 'flat-top-sin2' envelope.
    ramp_cycles: float = 2.0

    @classmethod
    def from_au(
        cls, omega_au: float, E0_au: float, n_cycles: float, phi: float = 0.0
    ) -> "LinearPulse":
        """Build a LinearPulse from atomic-unit (omega, E0).

        Back-fills ``wavelength_nm`` and ``intensity_Wcm2`` so the
        bookkeeping fields stay consistent with the AU values.
        """
        wavelength_nm = oma / omega_au
        intensity_Wcm2 = (E0_au**2) * Ia
        return cls(
            wavelength_nm=wavelength_nm,
            intensity_Wcm2=intensity_Wcm2,
            n_cycles=n_cycles,
            phi=phi,
            omega_au=omega_au,
            E0_au=E0_au,
        )

    def au(self):
        if self.omega_au is not None or self.E0_au is not None:
            omega = (
                self.omega_au if self.omega_au is not None else oma / self.wavelength_nm
            )
            E0 = (
                self.E0_au
                if self.E0_au is not None
                else math.sqrt(self.intensity_Wcm2 / Ia)
            )
            period = 2.0 * math.pi / omega
        else:
            omega, E0, period = phys_to_au(self.wavelength_nm, self.intensity_Wcm2)
        return omega, E0, period, self.n_cycles * period


# ---------------------------------------------------------------------------
# Envelope-specific A(t) functions. All take the centered time array (t=0 is
# the centre of the pulse, i.e. peak of |A|), with the exception of sin^2
# which keeps the MATLAB convention of starting at t=0.
# ---------------------------------------------------------------------------
def _xp(t):
    """Return the array module (numpy or cupy) for ``t``."""
    return cp.get_array_module(t)


def _sin2E_coeffs(E0: float, omega: float, n_cycles: float):
    """Return ``(calE, omegas, calA)`` for the sin2-E field.

    ``E0 sin^2(pi t/tau) cos(omega t + phi) = sum_i calE_i cos(omega_i t + phi)``
    with ``calE = E0 * [+1/2, -1/4, -1/4]``,
    ``omegas = omega * [1, 1+1/N, 1-1/N]`` and
    ``calA = calE / omegas`` (vector-potential amplitudes).
    """
    calE = np.array([E0 / 2.0, -E0 / 4.0, -E0 / 4.0])
    omegas = np.array([1.0, 1.0 + 1.0 / n_cycles, 1.0 - 1.0 / n_cycles]) * omega
    calA = calE / omegas
    return calE, omegas, calA


def _sin2E_sum(
    t_eval, coeffs, omegas, phi: float, *, xp, op, subtract: bool = False
):
    """Accumulate ``sum_i coeffs[i] * op(omegas[i], t_eval, phi)``.

    ``op`` is one of the per-component oscillator builders (typically
    ``lambda w, tt, p: xp.sin(w * tt + p)`` or
    ``lambda w, tt, p: xp.cos(w * tt + p)``). ``coeffs`` and ``omegas``
    are NumPy length-3 arrays; ``t_eval`` is the (possibly shifted/clipped)
    time array in ``xp``.

    If ``subtract=True``, each per-component term is *subtracted* from the
    accumulator (``out -= coeffs[i] * op(...)``) instead of added, which keeps
    ``+0.0`` where every term vanishes.
    """
    out = xp.zeros_like(t_eval)
    for i in range(3):
        term = float(coeffs[i]) * op(float(omegas[i]), t_eval, phi)
        if subtract:
            out = out - term
        else:
            out = out + term
    return out


def sin2E_A(t, E0: float, omega: float, n_cycles: float, phi: float):
    """sin2-E vector potential ``A = -int_0^t E``, active on ``[0, tau]``.

        A = -sum_i (calE_i / omega_i) sin(omega_i t + phi) + sin(phi) sum_i calA_i

    with ``calE``, ``omega_i`` from :func:`_sin2E_coeffs`.
    """
    if n_cycles < 2.0:
        raise ValueError("sin2E_A requires n_cycles >= 2")
    xp = _xp(t)
    tau = n_cycles * 2.0 * math.pi / omega
    _calE, omegas, calA = _sin2E_coeffs(E0, omega, n_cycles)
    A = _sin2E_sum(
        t,
        calA,
        omegas,
        phi,
        xp=xp,
        op=lambda w, tt, p: xp.sin(w * tt + p),
        subtract=True,
    )
    # A = -int E with A(0)=0: the sum alone is -sin(phi)*sum(calA) at t=0.
    # For integer N every omega_i*tau is a multiple of 2*pi, so A(tau)=0 too.
    A = A + float(math.sin(phi) * calA.sum())
    return xp.where((t < 0.0) | (t > tau), xp.zeros_like(A), A)


def sin2E_alpha(t, E0: float, omega: float, n_cycles: float, phi: float):
    """Analytic ``alpha(t) = +integral_0^t A(t') dt'`` for sin2-E A.

    The pulse is active on ``[0, tau]``.  For ``t < 0`` alpha is clamped to
    zero; for ``t > tau`` it is clamped to the analytic end-of-pulse value.
    """
    if n_cycles < 2.0:
        raise ValueError("sin2E_alpha requires n_cycles >= 2")
    xp = _xp(t)
    tau = n_cycles * 2.0 * math.pi / omega
    _calE, omegas, calA = _sin2E_coeffs(E0, omega, n_cycles)

    t_active = xp.clip(t, 0.0, tau)
    # Per-component coefficient is calA[i]/omegas[i] = calE[i]/omegas[i]**2.
    alpha_coeffs = calA / omegas
    alpha = _sin2E_sum(
        t_active,
        alpha_coeffs,
        omegas,
        phi,
        xp=xp,
        op=lambda w, tt, p: xp.cos(w * tt + p) - math.cos(p),
    )
    # sin2E_A carries the constant C = sin(phi)*sum(calA), so alpha gains
    # C * t_active.
    C = float(math.sin(phi) * calA.sum())
    return alpha + C * t_active


def cossqr_A(
    t, E0: float, omega: float, n_cycles: float, phi: float, chirp_xi: float = 0.0
):
    """CosSqr-envelope A(t) centered at t=0. Active for ``|2t| < tau``.

    With ``chirp_xi != 0`` the carrier gains the linear-chirp quadratic
    phase:

        A(t) = (E0/omega) cos^2(pi t/tau) cos(omega t + xi t^2/tau^2 + phi)

    where ``tau = n_cycles * T`` is the ACTUAL (already chirp-broadened)
    zero-to-zero duration — apply tau(xi) = tau0*sqrt(1+xi^2) upstream when
    converting from a transform-limited tau0. Instantaneous frequency is
    omega + 2 xi t / tau^2 (xi > 0 = up-chirp).
    """
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau = n_cycles * period
    inside = xp.abs(2.0 * t) < tau
    carrier = omega * t + chirp_xi * (t * t) / (tau * tau) + phi
    body = (E0 / omega) * xp.cos(math.pi * t / tau) ** 2 * xp.cos(carrier)
    return xp.where(inside, body, xp.zeros_like(body))


def gaussian_A(
    t,
    E0: float,
    omega: float,
    n_cycles: float,
    phi: float,
    *,
    gauss_tau_au: float,
    chirp_xi: float = 0.0,
):
    """Gaussian-envelope A(t) centered at t=0, hard-zeroed for ``|2t| >= tau_win``.

    The envelope is placed on A (not E) so that A vanishes with the
    envelope and ``integral E dt = 0`` exactly:

        A(t)   = -(E0/omega) (1+xi^2)^{-1/4} exp(-t^2/tauG^2) sin(Phi(t))
        Phi(t) = omega t + xi t^2 / tauG^2 + phi

    giving E = -dA/dt ~= +E0 (1+xi^2)^{-1/4} exp(-t^2/tauG^2) cos(Phi(t))
    with instantaneous frequency omega + 2 xi t / tauG^2 (xi > 0 =
    up-chirp). ``phi = 0`` means a cosine-like E carrier (field max at the
    envelope peak). NOTE: this differs by pi/2 from the 'cossqr' carrier
    convention (A ∝ cos → E ∝ sin).

    ``gauss_tau_au`` is the ACTUAL (chirp-broadened) width parameter of the
    E-FIELD envelope exp(-t^2/tauG^2) in a.u.; the intensity FWHM is
    tauG*sqrt(2 ln 2). Apply tau(xi) = tau0*sqrt(1+xi^2) upstream when
    converting from a transform-limited tau0. The (1+xi^2)^{-1/4} amplitude
    factor conserves pulse energy under chirping and is applied here.

    ``n_cycles`` sets only the hard truncation window tau_win = n_cycles*T
    (centered, like 'cossqr'); choose Ndur so the envelope at the window
    edge is negligible (:func:`parse_pulse_args` warns above 1e-4).
    """
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau_win = n_cycles * period
    tg2 = gauss_tau_au * gauss_tau_au
    inside = xp.abs(2.0 * t) < tau_win
    amp = (1.0 + chirp_xi * chirp_xi) ** (-0.25)
    envelope = amp * xp.exp(-(t * t) / tg2)
    carrier = omega * t + chirp_xi * (t * t) / tg2 + phi
    body = -(E0 / omega) * envelope * xp.sin(carrier)
    return xp.where(inside, body, xp.zeros_like(body))


def sin2_A(t, E0: float, omega: float, n_cycles: float, phi: float = 0.0):
    """sin^2-envelope A(t), pulse on [0, tau]."""
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau = n_cycles * period
    inside = (t >= 0) & (t <= tau)
    body = (E0 / omega) * xp.sin(math.pi * t / tau) ** 2 * xp.sin(omega * t + phi)
    return xp.where(inside, body, xp.zeros_like(body))


def sin2E_E(t, E0: float, omega: float, n_cycles: float, phi: float):
    """Analytic E(t) matching :func:`sin2E_A`."""
    if n_cycles < 2.0:
        raise ValueError("sin2E_E requires n_cycles >= 2")
    xp = _xp(t)
    tau = n_cycles * 2.0 * math.pi / omega
    calE, omegas, _calA = _sin2E_coeffs(E0, omega, n_cycles)
    E = _sin2E_sum(
        t, calE, omegas, phi, xp=xp, op=lambda w, tt, p: xp.cos(w * tt + p)
    )
    return xp.where((t < 0.0) | (t > tau), xp.zeros_like(E), E)


def cossqr_E(
    t, E0: float, omega: float, n_cycles: float, phi: float, chirp_xi: float = 0.0
):
    """Analytic E_z(t) = -dA/dt for :func:`cossqr_A` (incl. optional chirp).

    Differentiating ``A(t) = (E₀/ω) cos²(π t/τ) cos(Φ(t))`` with
    ``Φ(t) = ω t + ξ t²/τ² + φ`` and ``Φ'(t) = ω + 2ξ t/τ²``:

        dA/dt = -(E₀ π / (ω τ)) sin(2π t/τ) cos(Φ)
              -  (E₀/ω) cos²(π t/τ) sin(Φ) Φ'(t)

    so

        E(t) = (E₀ π / (ω τ)) sin(2π t/τ) cos(Φ)
             + (E₀/ω) cos²(π t/τ) sin(Φ) Φ'(t).

    For ξ=0, Φ' = ω and the second
    term becomes E₀ cos² sin(ωt+φ); using π/τ = ω/(2N) the first prefactor
    is ``E₀/(2N)``. Outside the pulse window ``|2t| < τ`` the field is
    hard-zeroed (A is hard-zeroed in ``cossqr_A`` and dA/dt vanishes at the
    boundary since cos²(π/2) = 0 and sin(π) = 0).
    """
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau = n_cycles * period
    inside = xp.abs(2.0 * t) < tau
    carrier = omega * t + chirp_xi * (t * t) / (tau * tau) + phi
    dcarrier = omega + 2.0 * chirp_xi * t / (tau * tau)
    prefactor = E0 / (2.0 * n_cycles)
    body = prefactor * xp.sin(2.0 * math.pi * t / tau) * xp.cos(carrier) + (
        E0 / omega
    ) * xp.cos(math.pi * t / tau) ** 2 * xp.sin(carrier) * dcarrier
    return xp.where(inside, body, xp.zeros_like(body))


def gaussian_E(
    t,
    E0: float,
    omega: float,
    n_cycles: float,
    phi: float,
    *,
    gauss_tau_au: float,
    chirp_xi: float = 0.0,
):
    """Analytic E_z(t) = -dA/dt for :func:`gaussian_A`.

    With ``A(t) = -(E₀/ω) g(t) sin(Φ(t))``, ``g(t) = (1+ξ²)^{-1/4}
    exp(-t²/τG²)``, ``Φ(t) = ω t + ξ t²/τG² + φ``:

        E(t) = -dA/dt = (E₀/ω) [ g'(t) sin(Φ) + g(t) Φ'(t) cos(Φ) ],
        g'(t) = -(2t/τG²) g(t),   Φ'(t) = ω + 2ξ t/τG².

    At the envelope peak (t=0): E(0) = E₀ (1+ξ²)^{-1/4} cos(φ) exactly.
    Hard-zeroed outside the ``n_cycles`` window like :func:`gaussian_A`.
    """
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau_win = n_cycles * period
    tg2 = gauss_tau_au * gauss_tau_au
    inside = xp.abs(2.0 * t) < tau_win
    amp = (1.0 + chirp_xi * chirp_xi) ** (-0.25)
    g = amp * xp.exp(-(t * t) / tg2)
    gprime = -(2.0 * t / tg2) * g
    carrier = omega * t + chirp_xi * (t * t) / tg2 + phi
    dcarrier = omega + 2.0 * chirp_xi * t / tg2
    body = (E0 / omega) * (gprime * xp.sin(carrier) + g * dcarrier * xp.cos(carrier))
    return xp.where(inside, body, xp.zeros_like(body))


def sin2_E(t, E0: float, omega: float, n_cycles: float, phi: float = 0.0):
    """Analytic E_z(t) = -dA/dt for :func:`sin2_A`.

    Differentiating ``A(t) = (E₀/ω) sin²(π t/τ) sin(ω t + φ)`` on
    ``0 ≤ t ≤ τ``:

        dA/dt = (E₀ π / (ω τ)) sin(2π t/τ) sin(ω t + φ)
              +  E₀ sin²(π t/τ) cos(ω t + φ),

    so

        E(t) = -E₀ sin²(π t/τ) cos(ω t + φ)
             - (E₀ π / (ω τ)) sin(2π t/τ) sin(ω t + φ).

    Using π/τ = ω/(2N), the second prefactor is ``E₀/(2N)``. Outside
    ``[0, τ]`` the field is hard-zeroed (A=0 and dA/dt=0 by construction).
    """
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau = n_cycles * period
    inside = (t >= 0) & (t <= tau)
    prefactor = E0 / (2.0 * n_cycles)
    body = -E0 * xp.sin(math.pi * t / tau) ** 2 * xp.cos(
        omega * t + phi
    ) - prefactor * xp.sin(2.0 * math.pi * t / tau) * xp.sin(omega * t + phi)
    return xp.where(inside, body, xp.zeros_like(body))


def sin2_alpha(t, E0: float, omega: float, n_cycles: float, phi: float = 0.0):
    """Analytic ``alpha(t) = +integral_0^t A(t') dt'`` for :func:`sin2_A`.

    With ``A(t) = (E0/omega) sin^2(pi t/tau) sin(omega t + phi)`` on ``[0, tau]``,
    write ``sin^2(pi t/tau) = (1 - cos(Omega t))/2`` with ``Omega = 2 pi/tau``, and
    ``cos(Omega t) sin(omega t + phi) = [sin((omega+Omega) t + phi)
    + sin((omega-Omega) t + phi)]/2``.  Each term integrates in closed form::

        alpha(t) = -(A0/2) cos(w0 t + phi)/w0
                 + (A0/4) [cos(wp t + phi)/wp + cos(wm t + phi)/wm] + C

    with ``A0 = E0/omega``, ``w0 = omega``, ``w± = omega ± Omega`` and ``C`` fixing
    ``alpha(0) = 0``.  ``Omega = omega/n_cycles``, so ``wm = 0`` exactly at
    ``n_cycles = 1``; that term is then the constant ``sin(phi)`` and integrates
    to ``-(A0/4) sin(phi) t`` instead, which is handled explicitly.

    Clamped like :func:`sin2E_alpha`: zero for ``t < 0``, held at
    the analytic end-of-pulse value for ``t > tau`` (``A`` vanishes there).
    """
    xp = _xp(t)
    tau = n_cycles * 2.0 * math.pi / omega
    Omega = 2.0 * math.pi / tau
    A0 = E0 / omega
    t_active = xp.clip(t, 0.0, tau)

    def _term(w, coeff):
        # integral of coeff*sin(w t + phi) dt, anchored to zero at t = 0.
        if abs(w) < 1e-12 * omega:
            return coeff * math.sin(phi) * t_active
        return coeff * (math.cos(phi) - xp.cos(w * t_active + phi)) / w

    return (
        _term(omega, 0.5 * A0)
        - _term(omega + Omega, 0.25 * A0)
        - _term(omega - Omega, 0.25 * A0)
    )


def flat_top_sin2_E(
    t,
    E0: float,
    omega: float,
    n_cycles: float,
    phi: float = 0.0,
    ramp_cycles: float = 2.0,
):
    """Analytic E_z(t) = -dA/dt for :func:`flat_top_sin2_A`.

    Piecewise derivative across the three Qprop HHG-example regions.
    With ``coef = 1/(4 ramp_cycles)`` and ``shift = (n_c - 2 ramp_cycles) T``:

    * Ramp-on (0 ≤ t ≤ ramp_cycles·T):
        E(t) = -E₀·coef·sin(2 coef ω t)·sin(ω t + φ)
             -  E₀·sin²(coef ω t)·cos(ω t + φ)
    * Flat-top (ramp_cycles·T < t < (n_c − ramp_cycles)·T):
        E(t) = -E₀·cos(ω t + φ)
    * Ramp-off ((n_c − ramp_cycles)·T ≤ t < n_c·T):
        E(t) = -E₀·coef·sin(2 coef ω (t − shift))·sin(ω t + φ)
             -  E₀·sin²(coef ω (t − shift))·cos(ω t + φ)
    * Otherwise: 0.

    Each piece is the analytic derivative of the corresponding branch in
    :func:`flat_top_sin2_A`; at the patch boundaries the envelope and its
    derivative match (sin² ramps reach 1 and dramp/dt = 0 at the join),
    so E is C¹ across the joins to machine precision.
    """
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau = n_cycles * period
    coef = 1.0 / (4.0 * ramp_cycles)
    shift = (n_cycles - 2.0 * ramp_cycles) * period

    ramp_on_end = ramp_cycles * period
    ramp_off_start = (n_cycles - ramp_cycles) * period

    on_ramp_on = (t >= 0) & (t <= ramp_on_end)
    on_flat = (t > ramp_on_end) & (t < ramp_off_start)
    on_ramp_off = (t >= ramp_off_start) & (t < tau)

    ramp_on_E = -E0 * coef * xp.sin(2.0 * coef * omega * t) * xp.sin(
        omega * t + phi
    ) - E0 * xp.sin(coef * omega * t) ** 2 * xp.cos(omega * t + phi)
    flat_E = -E0 * xp.cos(omega * t + phi)
    ramp_off_arg = coef * (omega * t - omega * shift)
    ramp_off_E = -E0 * coef * xp.sin(2.0 * ramp_off_arg) * xp.sin(
        omega * t + phi
    ) - E0 * xp.sin(ramp_off_arg) ** 2 * xp.cos(omega * t + phi)

    out = xp.zeros_like(t, dtype=float)
    out = xp.where(on_ramp_on, ramp_on_E, out)
    out = xp.where(on_flat, flat_E, out)
    out = xp.where(on_ramp_off, ramp_off_E, out)
    return out


def flat_top_sin2_A(
    t,
    E0: float,
    omega: float,
    n_cycles: float,
    phi: float = 0.0,
    ramp_cycles: float = 2.0,
):
    """Flat-top envelope with sin² ramps of ``ramp_cycles`` cycles.

    For ``ramp_cycles = 2`` this is the ``vecpot::operator()`` in
    ``qprop_v3.2/src/hhg/potentials.hh``:

        A(t) = E₀/ω · sin²(ω t / (4·ramp_cycles)) · sin(ω t + φ)
                 for 0 ≤ t ≤ ramp_cycles · T
             = E₀/ω · sin(ω t + φ)
                 for ramp_cycles·T < t < (n_cycles − ramp_cycles)·T
             = E₀/ω · sin²(ω(t − (n_cycles − 2·ramp_cycles)·T) / (4·ramp_cycles))
                     · sin(ω t + φ)
                 for (n_cycles − ramp_cycles)·T ≤ t < n_cycles·T
             = 0 otherwise

    ``n_cycles`` is the total pulse length in optical cycles, so
    ``n_cycles − 2·ramp_cycles`` is the flat-top duration.

    Args:
        t: Time array (a.u.).
        E0, omega, phi: Atomic-unit pulse params (same as ``sin2_A``).
        n_cycles: Total pulse cycles.
        ramp_cycles: Number of cycles in each sin² ramp (default 2).
    """
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau = n_cycles * period
    # Ramp argument coefficient: sin²(ω t / (4 ramp_cycles))
    # is equivalent to Qprop's ``sin²(0.125 ω t)`` for ramp_cycles = 2.
    coef = 1.0 / (4.0 * ramp_cycles)

    ramp_on_end = ramp_cycles * period
    ramp_off_start = (n_cycles - ramp_cycles) * period
    # Shift for the ramp-off so envelope returns to zero at t = n_cycles*T.
    # Qprop uses ``omega*time - (n_c - 4) * 2π = ω(t - (n_c−4)T)``.
    shift = (n_cycles - 2.0 * ramp_cycles) * period

    on_ramp_on = (t >= 0) & (t <= ramp_on_end)
    on_flat = (t > ramp_on_end) & (t < ramp_off_start)
    on_ramp_off = (t >= ramp_off_start) & (t < tau)

    env = xp.zeros_like(t, dtype=float)
    env = xp.where(on_ramp_on, xp.sin(coef * omega * t) ** 2, env)
    env = xp.where(on_flat, xp.ones_like(t, dtype=float), env)
    env = xp.where(on_ramp_off, xp.sin(coef * (omega * t - omega * shift)) ** 2, env)

    body = (E0 / omega) * env * xp.sin(omega * t + phi)
    return body


def flat_top_sin2_alpha(
    t,
    E0: float,
    omega: float,
    n_cycles: float,
    phi: float = 0.0,
    ramp_cycles: float = 2.0,
):
    """Integrate flat_top_sin2_A from zero; hold alpha constant after the pulse."""
    xp = _xp(t)
    period = 2.0 * math.pi / omega
    tau = n_cycles * period
    c2 = 1.0 / (2.0 * ramp_cycles)
    t1 = ramp_cycles * period
    t2 = (n_cycles - ramp_cycles) * period
    ws = omega * (n_cycles - 2.0 * ramp_cycles) * period

    def prim(k, p, tt):
        if k == 0.0:
            return tt * math.sin(p)
        return -xp.cos(k * omega * tt + p) / (k * omega)

    def ramp(tt, p_shift):
        return (0.5 * prim(1.0, phi, tt)
                - 0.25 * prim(1.0 + c2, phi - c2 * p_shift, tt)
                - 0.25 * prim(1.0 - c2, phi + c2 * p_shift, tt))

    a = xp.clip(t, 0.0, t1)
    b = xp.clip(t, t1, t2)
    d = xp.clip(t, t2, tau)
    alpha = (ramp(a, 0.0) - ramp(xp.zeros_like(a), 0.0)
             + prim(1.0, phi, b) - prim(1.0, phi, xp.full_like(b, t1))
             + ramp(d, ws) - ramp(xp.full_like(d, t2), ws))
    return (E0 / omega) * alpha


# ---------------------------------------------------------------------------
# Composite linear pulse: laser + optional second pulse with delay.
# ---------------------------------------------------------------------------
#: Envelopes whose raw ``*_A``/``*_E`` builders are centered at t=0. At the
#: CLI level (build_linear_A/E) these are shifted by +tau/2 so that EVERY
#: primary pulse occupies [S, S+tau] with S = laser_start_TL*T_L — the window
#: convention cli/propagate.py assumes (t0 = 0). Without this shift a centered
#: envelope propagated on [0, tau] would be silently half-truncated.
_CENTERED_ENVELOPES = {"cossqr", "gaussian"}


def _cli_anchor_shift(envelope: str, tau_L: float) -> float:
    """Return the centered->start-anchored time shift for the CLI builders."""
    return tau_L / 2.0 if envelope in _CENTERED_ENVELOPES else 0.0


def _laser_start_shift(laser_start_TL: float, T_L: float) -> float:
    """Laser-start time shift ``S = laser_start_TL * T_L`` (a.u.).

    Uniform across envelopes: all are start-anchored at the CLI level (the
    centered-formula ones get their +tau/2 anchor inside the builders), so the
    shift never depended on which envelope it was.
    """
    return laser_start_TL * T_L


# Per-envelope leaf functions, one row per envelope: (A, E, alpha). Single place
# an envelope is registered -- build_linear_A/E/alpha all dispatch through it, so
# adding one is a row plus its leaves rather than edits to three copy-pasted
# if/elif chains and three copies of the "unknown envelope" text. `None` in the
# alpha column means no closed form; the caller falls back to trapezoid
# integration of the sampled A(t), ~1e-6 relative at production sampling.
_ENVELOPE_LEAVES = {
    "sin2": (sin2_A, sin2_E, sin2_alpha),
    "flat-top-sin2": (flat_top_sin2_A, flat_top_sin2_E, flat_top_sin2_alpha),
    "sin2-E": (
        sin2E_A,
        sin2E_E,
        sin2E_alpha,
    ),
    "cossqr": (cossqr_A, cossqr_E, None),
    "gaussian": (gaussian_A, gaussian_E, None),
}
_KINDS = {"A": 0, "E": 1, "alpha": 2}


def _envelope_leaf(envelope: str, kind: str):
    """The ``kind`` in {'A','E','alpha'} leaf function for ``envelope``."""
    try:
        row = _ENVELOPE_LEAVES[envelope]
    except KeyError:
        raise ValueError(
            f"unknown envelope {envelope!r} "
            f"(choose {', '.join(repr(k) for k in _ENVELOPE_LEAVES)})"
        ) from None
    fn = row[_KINDS[kind]]
    if fn is None:
        have = sorted(k for k, r in _ENVELOPE_LEAVES.items() if r[_KINDS[kind]])
        raise NotImplementedError(
            f"no closed-form {kind} for envelope {envelope!r} "
            f"(have: {', '.join(have)})"
        )
    return fn


def _leaf_kwargs(envelope: str, laser: LinearPulse) -> dict:
    """Extra per-envelope arguments beyond the common (t, E0, omega, N, phi)."""
    if envelope == "flat-top-sin2":
        r = float(laser.ramp_cycles)
        if not 0.0 < r <= laser.n_cycles / 2.0:
            raise ValueError(
                f"flat-top-sin2 needs 0 < ramp_cycles <= n_cycles/2 "
                f"(got ramp_cycles={r}, n_cycles={laser.n_cycles})"
            )
        return {"ramp_cycles": r}
    if envelope == "cossqr":
        return {"chirp_xi": getattr(laser, "chirp_xi", 0.0)}
    if envelope == "gaussian":
        if getattr(laser, "gauss_tau_au", None) is None:
            raise ValueError("envelope 'gaussian' requires LinearPulse.gauss_tau_au")
        return {
            "gauss_tau_au": laser.gauss_tau_au,
            "chirp_xi": getattr(laser, "chirp_xi", 0.0),
        }
    return {}


def _build_linear(
    t,
    laser: LinearPulse,
    kind: str,
    *,
    envelope: str,
    laser2: Optional[LinearPulse],
    laser2_envelope: str,
    delay_TL: float,
    laser_start_TL: float,
):
    """Shared body of :func:`build_linear_A` and :func:`build_linear_E`.

    Envelope selection, anchor shift and the second pulse are identical for A
    and E; only the leaf differs.
    """
    leaf = _envelope_leaf(envelope, kind)
    omega_L, E0_L, T_L, tau_L = laser.au()

    t_laser = t
    shift = _cli_anchor_shift(envelope, tau_L)
    if laser_start_TL != 0.0:
        shift = shift + _laser_start_shift(laser_start_TL, T_L)
    if shift != 0.0:
        t_laser = t - shift

    out = leaf(
        t_laser, E0_L, omega_L, laser.n_cycles, laser.phi,
        **_leaf_kwargs(envelope, laser),
    )

    if laser2 is not None:
        omega_2, E0_2, _T_2, tau_2 = laser2.au()
        # Every envelope is start-anchored at this level: the primary starts at
        # S = laser_start_TL*T_L and the second pulse delay_TL*T_L before it.
        laser_start = 0.0
        if laser_start_TL != 0.0:
            laser_start = laser_start + _laser_start_shift(laser_start_TL, T_L)
        laser2_shift = (
            laser_start - delay_TL * T_L + _cli_anchor_shift(laser2_envelope, tau_2)
        )
        out = out + _envelope_leaf(laser2_envelope, kind)(
            t - laser2_shift, E0_2, omega_2, laser2.n_cycles, laser2.phi,
            **_leaf_kwargs(laser2_envelope, laser2),
        )

    return out


def build_linear_A(
    t,
    laser: LinearPulse,
    *,
    envelope: str = "sin2",
    laser2: Optional[LinearPulse] = None,
    laser2_envelope: str = "sin2",
    delay_TL: float = 0.0,
    laser_start_TL: float = 0.0,
):
    """Build A(t) for a linearly polarized pulse with an optional second pulse.

    ``envelope`` selects the laser shape (keys of ``_ENVELOPE_LEAVES``).
    ``laser2`` is an optional second :class:`LinearPulse`, parallel to the
    first. ``laser2_envelope`` selects its shape independently (default sin2).
    ``delay_TL`` is the primary pulse start time relative to the second pulse
    start time, in units of laser period T_L (positive = primary starts later),
    so ``delay_TL=0`` means both pulse envelopes start at the same time.

    ``laser_start_TL`` shifts the laser start to ``S = laser_start_TL*T_L``
    (pulse on ``[S, S+tau_L]``). The delay is measured from the *shifted*
    start, so ``laser_start_TL=delay_TL`` puts the second pulse start at
    exactly t=0.

    Window convention: EVERY envelope occupies ``[S, S+tau]`` at this
    (CLI) level. The centered-formula envelopes ('cossqr', 'gaussian')
    are shifted internally by +tau_L/2 -- matching the ``t0 = 0`` propagation
    window in cli/propagate.py, which would otherwise silently truncate half of
    a centered pulse.
    """
    return _build_linear(
        t, laser, "A", envelope=envelope, laser2=laser2, laser2_envelope=laser2_envelope,
        delay_TL=delay_TL, laser_start_TL=laser_start_TL,
    )


def build_linear_E(
    t,
    laser: LinearPulse,
    *,
    envelope: str = "sin2",
    laser2: Optional[LinearPulse] = None,
    laser2_envelope: str = "sin2",
    delay_TL: float = 0.0,
    laser_start_TL: float = 0.0,
):
    """Build ``E(t) = -dA/dt`` for a linearly polarized pulse.

    Same arguments, window convention and second-pulse handling as
    :func:`build_linear_A`; only the per-envelope leaf differs. The leaves carry
    the FULL derivative including the envelope term, not a slowly-varying-
    envelope approximation.
    """
    return _build_linear(
        t, laser, "E", envelope=envelope, laser2=laser2, laser2_envelope=laser2_envelope,
        delay_TL=delay_TL, laser_start_TL=laser_start_TL,
    )







# Envelopes with a closed-form alpha(t) = int_0^t A dt'. build_linear_A dispatches
# per envelope; this mirrors it, so adding an envelope is one entry plus its
# `<envelope>_alpha` function -- not surgery on build_linear_alpha. Envelopes
# absent here fall back to trapezoid integration of the sampled A(t), which is
# accurate to ~1e-6 relative at production sampling but costs the exactness the
# t-SURFF Volkov phase would otherwise get for free.
_ALPHA_BY_ENVELOPE = {
    name: row[_KINDS["alpha"]]
    for name, row in _ENVELOPE_LEAVES.items()
    if row[_KINDS["alpha"]] is not None
}


def envelope_has_analytic_alpha(envelope: str) -> bool:
    """True when :func:`build_linear_alpha` supports ``envelope``."""
    return envelope in _ALPHA_BY_ENVELOPE

def build_linear_alpha(
    t,
    laser: LinearPulse,
    *,
    envelope: str = "sin2",
    laser2: Optional[LinearPulse] = None,
    laser2_envelope: str = "sin2",
    delay_TL: float = 0.0,
    laser_start_TL: float = 0.0,
):
    """Build analytic ``alpha(t) = +integral_0^t A(t') dt'`` when supported.

    When a second pulse is present, its alpha contribution is offset so the
    composite ``alpha(0)=0`` while still satisfying ``d alpha / dt = A``.

    ``laser_start_TL`` shifts the laser start exactly as in
    :func:`build_linear_A`; the composite remains anchored at ``alpha(0)=0``
    (the laser alpha is clamped to zero before the shifted start, and the
    second-pulse offset term is still evaluated at absolute t=0).

    Unsupported pulses raise ``NotImplementedError`` so callers can make an
    explicit fallback choice instead of silently changing the Volkov phase
    convention.
    """
    omega_L, E0_L, T_L, tau_L = laser.au()
    alpha_fn = _envelope_leaf(envelope, "alpha")

    t_laser = t
    if laser_start_TL != 0.0:
        t_laser = t - _laser_start_shift(laser_start_TL, T_L)

    alpha = alpha_fn(
        t_laser, E0_L, omega_L, laser.n_cycles, laser.phi,
        **_leaf_kwargs(envelope, laser),
    )

    if laser2 is not None:
        xp = _xp(t)
        laser2_alpha_fn = _envelope_leaf(laser2_envelope, "alpha")
        omega_2, E0_2, _T_2, _tau_2 = laser2.au()
        laser_start = 0.0          # every envelope is start-anchored here
        if laser_start_TL != 0.0:
            laser_start = laser_start + _laser_start_shift(laser_start_TL, T_L)
        laser2_start = laser_start - delay_TL * T_L
        t_2 = t - laser2_start
        t_2_at_zero = xp.zeros_like(t) - laser2_start
        kw2 = _leaf_kwargs(laser2_envelope, laser2)
        alpha_2 = laser2_alpha_fn(
            t_2, E0_2, omega_2, laser2.n_cycles, laser2.phi, **kw2
        )
        alpha_2_zero = laser2_alpha_fn(
            t_2_at_zero, E0_2, omega_2, laser2.n_cycles, laser2.phi, **kw2
        )
        alpha = alpha + alpha_2 - alpha_2_zero

    return alpha


# ---------------------------------------------------------------------------
# Elliptical polarisation: EllipticalPulse + build_elliptical_A/E/alpha
# ---------------------------------------------------------------------------
@dataclass
class EllipticalPulse:
    """Specification of an elliptically polarised pulse (xy-plane only).

    The vector potential is::

        A_x(t) = build_linear_A(t, linear, ...)          [major-axis component, rotated]
        A_y(t) = ε · build_linear_A(t, linear_y, ...)   [minor-axis component, rotated]

    where ``linear_y`` is a copy of ``linear`` with carrier phase shifted by
    ``−helicity · π/2``.  Both components carry :func:`ellip_norm`, so the
    pulse intensity is the total intensity for every ellipticity. The
    (major, minor) frame is then rotated by ``axis_angle`` (radians) in the
    xy-plane.

    A second pulse (if any) is itself an EllipticalPulse with its own
    ellipticity, helicity, axis_angle and the same normalisation.

    Convention: ``helicity = −1, ε = 1`` ⇒ ``Ã = A_x + i·A_y ∝ e^{−iωt}`` (σ⁻,
    CW), driving the ``1s → 2p₋₁`` Rabi transition; ``helicity = +1, ε = 1`` ⇒
    ``Ã ∝ e^{+iωt}`` (σ⁺, CCW).
    """

    linear: LinearPulse
    ellipticity: float = 0.0   # ε ∈ [0, 1]; sign of rotation carried by helicity
    helicity: int = +1          # +1 (σ⁺, CCW) or −1 (σ⁻, CW); 0 accepted from CLI
    axis_angle: float = 0.0    # major-axis orientation in the xy-plane (radians); 0 = +x


def ellip_norm(eps: float) -> float:
    """``1/sqrt(1 + eps^2)`` -- the amplitude split between the two axes.

    Both components carry it, so the CYCLE-AVERAGED TOTAL intensity is
    ``field**2 * Ia`` INDEPENDENT of the ellipticity:

        A_x = (A0 / sqrt(1+eps^2)) f(t) cos(wt + phi)
        A_y = (eps A0 / sqrt(1+eps^2)) f(t) sin(wt + phi)
        =>  A_x_peak^2 + A_y_peak^2 = A0^2

    i.e. ``field`` is the COMPOSITE amplitude E0 = sqrt(I_total / Ia), not the
    major-axis one: changing ``ellipticity`` alone redistributes the field
    between the axes and leaves the total intensity fixed.
    """
    return 1.0 / math.sqrt(1.0 + float(eps) * float(eps))


def _rotate_xy(a, b, angle):
    """Rotate the 2-vector (a, b) by ``angle`` (rad) in the xy-plane. a,b are arrays."""
    c = math.cos(angle)
    s = math.sin(angle)
    return c * a - s * b, s * a + c * b


def _build_elliptical(
    t,
    pulse: "EllipticalPulse",
    axis_fn,
    *,
    envelope: str,
    laser2: Optional["EllipticalPulse"],
    laser2_envelope: str,
    delay_TL: float,
    laser_start_TL: float = 0.0,
):
    """Shared body of build_elliptical_A / _E / _alpha.

    All three are the same construction over a different per-axis linear
    builder: major axis, minor axis phase-shifted by ``-helicity*pi/2`` and
    scaled by ``ellipticity``, both carrying the composite-amplitude factor
    ``ellip_norm`` (see there), rotated by ``axis_angle``; then the second
    pulse as its own elliptical field with its own ``ellip_norm``, isolated by
    subtracting the laser from a laser+laser2 build and rotated by its own
    ``axis_angle``.
    """
    maj = axis_fn(
        t, pulse.linear, envelope=envelope, laser2=None,
        delay_TL=delay_TL, laser_start_TL=laser_start_TL,
    )
    lin_min = dataclasses.replace(
        pulse.linear, phi=pulse.linear.phi - pulse.helicity * (math.pi / 2)
    )
    mino = pulse.ellipticity * axis_fn(
        t, lin_min, envelope=envelope, laser2=None,
        delay_TL=0.0, laser_start_TL=laser_start_TL,
    )
    # `field` is the COMPOSITE amplitude: both axes carry 1/sqrt(1+eps^2), so
    # the total intensity is field^2*Ia for every ellipticity. See ellip_norm.
    # maj_raw is the UNNORMALISED major axis, which is what the subtraction
    # below must remove -- it is the laser that went into the laser+laser2 build.
    nrm = ellip_norm(pulse.ellipticity)
    maj_raw = maj
    maj, mino = nrm * maj, nrm * mino
    out_x, out_y = _rotate_xy(maj, mino, pulse.axis_angle)

    if laser2 is not None:
        laser2_maj = axis_fn(
            t, pulse.linear, envelope=envelope, laser2=laser2.linear,
            laser2_envelope=laser2_envelope,
            delay_TL=delay_TL, laser_start_TL=laser_start_TL,
        ) - maj_raw
        laser2_lin_min = dataclasses.replace(
            laser2.linear, phi=laser2.linear.phi - laser2.helicity * (math.pi / 2)
        )
        laser2_min = laser2.ellipticity * (
            axis_fn(
                t, pulse.linear, envelope=envelope, laser2=laser2_lin_min,
                laser2_envelope=laser2_envelope,
                delay_TL=delay_TL, laser_start_TL=laser_start_TL,
            ) - maj_raw
        )
        nrm2 = ellip_norm(laser2.ellipticity)
        x2, y2 = _rotate_xy(nrm2 * laser2_maj, nrm2 * laser2_min, laser2.axis_angle)
        out_x, out_y = out_x + x2, out_y + y2

    return out_x, out_y


def build_elliptical_A(
    t,
    pulse: "EllipticalPulse",
    *,
    envelope: str = "sin2",
    laser2: Optional["EllipticalPulse"] = None,
    laser2_envelope: str = "sin2",
    delay_TL: float = 0.0,
    laser_start_TL: float = 0.0,
):
    """Build the 2-component vector potential ``(A_x, A_y)`` for an elliptical pulse.

    Returns ``(A_x, A_y)``, arrays shaped like ``t``. The primary field is
    built in its major-axis frame then rotated by ``pulse.axis_angle``; the
    optional second pulse is its own :class:`EllipticalPulse` added to BOTH
    components.

    Args:
        t: Time array (a.u.).
        pulse: :class:`EllipticalPulse` describing the primary field.
        envelope: Laser envelope (same choices as :func:`build_linear_A`).
        laser2: Optional second :class:`EllipticalPulse`. Its ``.linear`` carries
            the pulse params; ``.ellipticity``/``.helicity``/``.axis_angle``
            control its polarisation in the xy-plane.
        laser2_envelope: Second-pulse envelope (default sin2).
        delay_TL: Start-to-start delay in laser periods.
        laser_start_TL: Laser-start shift in laser cycles.
    """
    return _build_elliptical(
        t, pulse, build_linear_A, envelope=envelope, laser2=laser2,
        laser2_envelope=laser2_envelope,
        delay_TL=delay_TL, laser_start_TL=laser_start_TL,
    )

def build_elliptical_E(
    t,
    pulse: "EllipticalPulse",
    *,
    envelope: str = "sin2",
    laser2: Optional["EllipticalPulse"] = None,
    laser2_envelope: str = "sin2",
    delay_TL: float = 0.0,
    laser_start_TL: float = 0.0,
):
    """Build the 2-component electric field ``(E_x, E_y) = (-dA_x/dt, -dA_y/dt)``.

    :func:`build_elliptical_A` with :func:`build_linear_E` as the per-axis
    builder.
    """
    return _build_elliptical(
        t, pulse, build_linear_E, envelope=envelope, laser2=laser2,
        laser2_envelope=laser2_envelope, delay_TL=delay_TL, laser_start_TL=laser_start_TL,
    )


def build_elliptical_alpha(
    t,
    pulse: "EllipticalPulse",
    *,
    envelope: str = "sin2",
    laser2: Optional["EllipticalPulse"] = None,
    laser2_envelope: str = "sin2",
    delay_TL: float = 0.0,
    laser_start_TL: float = 0.0,
):
    """Build the 2-component quiver amplitude ``(alpha_x, alpha_y)``.

    :func:`build_elliptical_A` with :func:`build_linear_alpha` as the per-axis
    builder, so ``alpha = int A dt`` carries the same ``ellip_norm`` factor as
    the A it integrates.

    Supported envelopes are those with a closed-form alpha in
    ``_ENVELOPE_LEAVES``; anything else raises :exc:`NotImplementedError`.
    """
    return _build_elliptical(
        t, pulse, build_linear_alpha, envelope=envelope, laser2=laser2,
        laser2_envelope=laser2_envelope, delay_TL=delay_TL, laser_start_TL=laser_start_TL,
    )


# ---------------------------------------------------------------------------
# Convenience: recommend a time window covering laser + (optional) laser2.
# ---------------------------------------------------------------------------
def recommended_window(
    laser: LinearPulse,
    *,
    envelope: str = "sin2",
    laser2: Optional[LinearPulse] = None,
    delay_TL: float = 0.0,
    laser_start_TL: float = 0.0,
    pad_TL: float = 1.0,
    post_pulse_TL: float = 0.0,
):
    """Return ``(t0, tf)`` covering the full pulse plus padding (in a.u.).

    ``pad_TL`` is symmetric padding in laser cycles around the pulse extent.
    ``post_pulse_TL`` is *additional* field-free time at the end of the window
    (useful for letting the outgoing wavefunction reach the absorber).
    """
    omega_L, E0_L, T_L, tau_L = laser.au()
    # Every envelope is start-anchored at this level: the pulse occupies
    # [0, tau_L] (the centered-formula ones are shifted by +tau/2 inside the
    # builders). _envelope_leaf is what validates the name.
    _envelope_leaf(envelope, "A")
    t_lo_L, t_hi_L = 0.0, tau_L
    if laser_start_TL != 0.0:
        _shift = _laser_start_shift(laser_start_TL, T_L)
        t_lo_L = t_lo_L + _shift
        t_hi_L = t_hi_L + _shift

    if laser2 is None:
        t_lo, t_hi = t_lo_L, t_hi_L
    else:
        tau_2 = laser2.au()[3]
        t_lo_2 = t_lo_L - delay_TL * T_L
        t_hi_2 = t_lo_2 + tau_2
        t_lo = min(t_lo_L, t_lo_2)
        t_hi = max(t_hi_L, t_hi_2)

    return t_lo - pad_TL * T_L, t_hi + pad_TL * T_L + post_pulse_TL * T_L


# ---------------------------------------------------------------------------
# CLI argparse wiring lives in gpu_tdse.cli.pulse_args. The lazy re-export
# below keeps ``from gpu_tdse.pulses import add_pulse_args, parse_pulse_args``
# working via PEP 562 ``__getattr__`` (a top-level import would create a
# pulses <-> cli.pulse_args cycle); this hides the three names from static
# analyzers and ``dir(pulses)``.
# ---------------------------------------------------------------------------

_CLI_EXPORTS = ("add_pulse_args", "parse_pulse_args", "maybe_apply_auto_window")


def __getattr__(name):
    if name in _CLI_EXPORTS:
        from gpu_tdse.cli import pulse_args as _pa

        return getattr(_pa, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
