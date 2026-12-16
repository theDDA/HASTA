"""Shared constants and conventions for the Coulomb-continuum passes.

The production regular-Coulomb generator is
:mod:`gpu_tdse.postpass._coulomb_wave_gpu` (cupy RawKernels). This module
holds its domain limits and scalar recurrence-length estimate.

Conventions
-----------
``F_l(eta, rho)`` is the standard regular Coulomb function, energy-normalised
so that ``int_0^inf F_l(eta, k r) F_l(eta, k' r) dr = (pi/2) delta(k - k')``,
with asymptotic form

    F_l(eta, rho) -> sin( rho - eta ln(2 rho) - l pi/2 + sigma_l ),

``sigma_l = arg Gamma(l + 1 + i eta)``. ``eta = -Z/k`` (attractive Coulomb,
negative for bound-atom continua), ``rho = k r``.

Morales (2016)'s ``F_{kLM} -> 2 sin(...)`` is twice this ``F_l`` (his
``delta((k-k')/2pi)`` normalisation); the factor is absorbed by assembling
with ``2/sqrt(2 pi) == sqrt(2/pi)``.

The GPU generator is a reduced (``omega = 0``) Gautschi recurrence, valid
for ``eta < 1`` (the attractive/low-energy regime this code targets).
"""

from __future__ import annotations

# Below this rho the regular function underflows to zero for every l.
# The GPU kernel hard-codes the same value and asserts against it.
_RHO_FLOOR = 1.0e-16
# lambda(L) grows like ~exp(2|eta|); guard the float64 overflow ceiling.
# eta = -Z/k, so this is a hard floor of k >= Z/280 on the momentum grid.
_ETA_MAX_ABS = 280.0


def _nu_start(rho_max: float, lmax: int, eta_abs_max: float) -> int:
    """Heuristic Gautschi recurrence length.

    The device twin :func:`gpu_tdse.postpass._coulomb_wave_gpu.nu_per_k`
    evaluates this per ``k`` instead of once per batch; this scalar form is
    retained for reporting.
    """
    return int(max(2 * lmax + 30, 2.5 * rho_max + 3.0 * eta_abs_max + 50.0))
