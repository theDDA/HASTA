"""i-SURFC post-pass: infinite-time surface flux onto exact Coulomb states.

Morales, Bredtmann & Patchkovskii, *J. Phys. B* **49** 245001 (2016) define
the iSURF family: the ionisation amplitude is a surface-flux integral,
analytically continued to ``t -> infinity`` through the field-free resolvent.
i-SURFV (:mod:`gpu_tdse.postpass.isurfv`) targets the Volkov/plane-wave state;
this module targets the exact Coulomb scattering state instead, so the free
``j_l(k r)`` becomes the regular Coulomb function ``F_l(eta, k r)``,
``eta = -Z/k``::

    bracket_C(k, l) = F_l(eta, k R0) g'(R0)  -  [d/dr F_l(eta, k r)]_{R0} g(R0)

The resolvent ``g = (E_k - H_l)^{-1} phi`` and its sign convention are reused
verbatim from i-SURFV (:func:`gpu_tdse.postpass.isurfv.solve_resolvent`); at
``Z = 0``, ``F_l(0, rho) = rho j_l(rho)`` makes ``bracket_C`` reduce exactly to
``k`` times the i-SURFV bracket, so ``a_l(Z=0)`` recovers the validated
i-SURFV correction.

Unlike i-SURFV there is **no t-SURFF term**: the Coulomb target requires a box
large enough that no absorption has occurred by ``tau_p`` (so ``a(tau_p) = 0``
and Eq. 17 is the whole amplitude), and the potential must be *untruncated*
(no ``--cutoff-Rco``) since the projection target is an eigenstate of the full
Coulomb tail. Both preconditions are checked by
:func:`check_isurfc_preconditions`.

Amplitude convention (matches
:func:`gpu_tdse.postpass.pmd.pmd_from_amplitudes`, so
``dP/dE = sqrt(2E) sum_l |a_l|^2`` is directly comparable to
``pes_full.npy`` / ``tsurff_dPdE.npy``)::

    a_l(k) = (-i)^l e^{i sigma_l} e^{i E_k tau_p} bracket_C(k, l)
             / (k sqrt(2 pi)),          sigma_l = arg Gamma(l + 1 + i eta).

The Coulomb-phase sign follows Fetic's mode-1 (forward, ``e^{+i sigma_l}``)
convention; see :data:`ISURFC_SIGMA_SIGN`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import numpy as np

from gpu_tdse.postpass._postpass_common import (
    DEFAULT_MAX_ABSORBED_FRAC,
    require_absorption_below_ionised,
    require_snapshot_at_tau_p,
    require_untruncated_potential,
)

log = logging.getLogger(__name__)

__all__ = [
    "ISURFC_SIGMA_SIGN",
    "SURFACE_GAP_WARN_FRAC",
    "check_isurfc_preconditions",
    "check_surface_absorber_geometry",
    "check_tau_p_field_off",
    "coulomb_surface_factors",
    "isurfc_amplitude",
    "isurfc_directional_elliptical",
    "run_isurfc",
    "run_isurfc_elliptical",
]

# Sign of the Coulomb phase shift in the forward amplitude assembly (+1
# matches Fetic's mode-1 convention). See the module docstring.
ISURFC_SIGMA_SIGN = 1.0

# Default ceiling on pre-tau_p absorber norm loss (absolute), used only by
# the norm_energy.npy fallback when no ground-state overlap is available to
# judge the loss against the ionised yield instead.
DEFAULT_ABSORPTION_TOL = 1.0e-3

# Default ceiling on |A(tau_p)| / max|A|. Above this the field is still on at
# the split time and the field-free continuation of Morales Eq. 11 is invalid.
DEFAULT_FIELD_OFF_TOL = 1.0e-6

# Warn when the evaluation radius R_0 falls below this fraction of the
# absorber start R_im: the gap [R_0, R_im] holds un-absorbed population that
# the surface bracket discards. See check_surface_absorber_geometry.
SURFACE_GAP_WARN_FRAC = 0.8


# ─── Preconditions ───────────────────────────────────────────────────────────


def check_isurfc_preconditions(
    run_config: dict | None,
    norm_trace: np.ndarray | None,
    *,
    cli_cutoff_Rco: float | None = None,
    snapshot_norm2: float | None = None,
    ground_overlap2: float | None = None,
    absorption_tol: float = DEFAULT_ABSORPTION_TOL,
    max_loss_frac: float = DEFAULT_MAX_ABSORBED_FRAC,
    allow_absorbed: bool = False,
    tau_p: float | None = None,
) -> dict:
    """Validate that a run is admissible for i-SURFC; raise if it is not.

    Fails closed: an unverifiable run is treated as inadmissible, since a
    truncated potential or an absorbed snapshot still produces a converged
    solve and a plausible-looking spectrum.

    Three conditions (Morales 2016 p.4):

    1. **Untruncated potential.** A ``--cutoff-Rco`` mask makes the propagated
       Hamiltonian differ from the Coulomb Hamiltonian whose eigenstates are
       the projection target. Checked against both the propagation's
       ``run_config.json`` and this post-pass's own ``--cutoff-Rco``.
    2. **No absorption before tau_p.** i-SURFC assumes ``a(tau_p) = 0``; flux
       already eaten by the absorber is missing from the amplitude with no
       t-SURFF term to recover it. Judged from the snapshot's own norm
       against the ionised yield ``1 - |<psi0|phi>|^2`` when available (see
       :func:`~gpu_tdse.postpass._postpass_common.require_absorption_below_ionised`),
       else against ``norm_energy.npy`` with the absolute ``absorption_tol``.
    3. **The snapshot is psi(tau_p).** It is saved at the end of the run, so
       a deck that propagated past the pulse resolves the wrong state (see
       :func:`~gpu_tdse.postpass._postpass_common.require_snapshot_at_tau_p`).

    Args:
        run_config: Parsed ``run_config.json``; ``None`` means the file was
            missing, which fails check 1.
        norm_trace: ``norm_energy.npy``, columns ``[t, norm^2, energy]``.
        cli_cutoff_Rco: The post-pass's own ``--cutoff-Rco`` value.
        snapshot_norm2: ``sum |phi(tau_p)|^2 dr`` of the snapshot being
            projected. Preferred over ``norm_trace``.
        ground_overlap2: ``|<psi0|phi(tau_p)>|^2`` against the run's ground
            state; sets the ionised yield the loss is judged against.
        absorption_tol: Absolute norm-loss tolerance, ``norm_trace`` fallback
            branch only.
        max_loss_frac: Absorbed norm allowed as a fraction of the ionised
            yield (the snapshot branch's gate).
        allow_absorbed: Downgrade check 2 to a warning.
        tau_p: Pulse end this post-pass resolves at; enables check 3.

    Returns:
        Dict of what was checked and measured (goes into the run metadata).
    """
    report: dict = {
        "cutoff_Rco": None,
        "cutoff_verified": False,
        "norm_loss": None,
        "norm_loss_source": None,
    }

    # --- 1. untruncated potential (i-SURFC needs the full -Z/r tail) --------
    report.update(
        require_untruncated_potential(
            run_config, method="i-SURFC", cli_cutoff_Rco=cli_cutoff_Rco
        )
    )

    # --- 1b. the snapshot really is psi(tau_p) -------------------------------
    report.update(
        require_snapshot_at_tau_p(run_config, tau_p, method="i-SURFC")
    )

    # --- 2. no absorption; prefer the snapshot's own norm, judged against
    # the ionised yield rather than an absolute threshold -------------------
    if snapshot_norm2 is not None:
        report["norm_loss_source"] = "snapshot"
        report.update(
            require_absorption_below_ionised(
                snapshot_norm2,
                ground_overlap2,
                method="i-SURFC",
                max_loss_frac=max_loss_frac,
                # No ground state -> no ionised yield to normalise to; fall
                # back to the absolute tolerance so a missing psi_initial.npz
                # can't weaken the check.
                fallback_tol=absorption_tol,
                allow_absorbed=allow_absorbed,
                initial_norm2=run_config.get("initial_norm2", 1.0),
            )
        )
        return report

    if norm_trace is not None and np.asarray(norm_trace).size:
        report["norm_loss_source"] = "norm_energy.npy"
        trace = np.asarray(norm_trace, dtype=np.float64)
        if trace.ndim != 2 or trace.shape[1] < 2:
            raise ValueError(
                f"norm trace must be (N, >=2) [t, norm^2, ...]; got {trace.shape}"
            )
        n0 = float(trace[0, 1])
        n1 = float(trace[-1, 1])
        loss = 1.0 - n1 / n0 if n0 > 0 else float("nan")
        report["norm_loss"] = loss
        if not (loss <= absorption_tol):
            msg = (
                f"i-SURFC: absorber norm loss up to tau_p is {loss:.3e} > "
                f"{absorption_tol:.1e}. i-SURFC assumes no absorption has "
                "occurred at t_x (a(t_x) = 0); the amplitude would be missing "
                "the absorbed flux. Enlarge the box / weaken the absorber, or "
                "pass --allow-absorbed-snapshot to override."
            )
            if allow_absorbed:
                log.warning("%s [overridden]", msg)
            else:
                raise ValueError(msg)
        return report

    # Neither probe available -- fail closed, same reasoning as the cutoff.
    msg = (
        "i-SURFC: could not measure the absorbed fraction (no snapshot norm "
        "and no norm_energy.npy), so a(t_x) = 0 is unverified. This check "
        "fails closed because absorbed flux is missing from the amplitude "
        "with nothing to recover it. Pass --allow-absorbed-snapshot to "
        "override."
    )
    if allow_absorbed:
        log.warning("%s [overridden]", msg)
    else:
        raise ValueError(msg)
    return report


def check_tau_p_field_off(
    t_arr: np.ndarray | None,
    A_components: "list[np.ndarray] | None",
    tau_p: float,
    *,
    field_off_tol: float = DEFAULT_FIELD_OFF_TOL,
    snapshot_dt_tol: float = 1.5,
    allow_residual_field: bool = False,
) -> dict:
    """Verify tau_p is the *field-off snapshot time*; raise if it is not.

    Morales Eq. 11 expands Psi(t) in eigenstates of the time-independent
    field-free Hamiltonian and propagates them as ``exp(-i E (t - t_x))``; if
    the field is still on at ``t_x`` that factorisation is wrong, and both
    the Lorentzian sum and the resolvent silently inherit the error.

    Two failure modes are checked:

    1. **Residual field.** ``|A(tau_p)| / max|A|`` must vanish; this does not
       happen automatically when ``t_final = tau_p`` unless ``dt`` divides
       ``tau_p`` exactly.
    2. **tau_p disagreeing with the snapshot.** ``phi_taup_snapshot.npy`` is
       written at ``t_arr[-1]``, so a deck that pins ``tau_p`` to a different
       value makes the ``exp(i E_k tau_p)`` phase refer to a time the
       wavefunction was never at; ``tau_p`` must equal ``t_arr[-1]``.

    Args:
        t_arr: Propagation time grid (``None`` skips both checks).
        A_components: Vector-potential components sampled on ``t_arr``
            (``[A_x, A_y]`` for elliptical or ``[A_z]`` for linear); ``None`` skips check 1.
        tau_p: The tau_p about to be used.
        field_off_tol: Maximum tolerated ``|A(tau_p)| / max|A|``.
        snapshot_dt_tol: Maximum tolerated ``|tau_p - t_arr[-1]|`` in units of
            the propagation step.
        allow_residual_field: Downgrade both to warnings.

    Returns:
        Dict of what was measured (goes into the run metadata).
    """
    report: dict = {"tau_p": float(tau_p), "A_rel_at_tau_p": None,
                    "snapshot_t": None, "tau_p_minus_snapshot_t": None}
    if t_arr is None:
        return report

    t = np.asarray(t_arr, dtype=np.float64).ravel()
    if t.size < 2:
        return report
    t_end = float(t[-1])
    dt = float(np.median(np.diff(t)))
    report["snapshot_t"] = t_end
    delta = float(tau_p) - t_end
    report["tau_p_minus_snapshot_t"] = delta

    def _fail(msg: str):
        if allow_residual_field:
            log.warning("%s [overridden]", msg)
        else:
            raise ValueError(msg)

    if dt > 0 and abs(delta) > snapshot_dt_tol * dt:
        _fail(
            f"i-SURFC: tau_p = {tau_p:.9f} but phi_taup_snapshot.npy was "
            f"written at t_arr[-1] = {t_end:.9f} (difference {delta:+.6g} a.u. "
            f"= {abs(delta) / dt:.1f} steps). The snapshot IS the state at "
            "t_arr[-1]; pinning a different tau_p only misdates the "
            "exp(i E_k tau_p) phase. Drop the pinned tau_p so it is resolved "
            "from t_arr.npy, or stop the propagation at the intended time."
        )

    if A_components:
        comps = [np.asarray(a, dtype=np.float64).ravel() for a in A_components]
        n = min(t.size, min(a.size for a in comps))
        A_mag = np.sqrt(sum(a[:n] ** 2 for a in comps))
        A_max = float(A_mag.max())
        if A_max > 0.0:
            j = int(np.argmin(np.abs(t[:n] - float(tau_p))))
            rel = float(A_mag[j] / A_max)
            report["A_rel_at_tau_p"] = rel
            report["A_abs_at_tau_p"] = float(A_mag[j])
            if rel > field_off_tol:
                _fail(
                    f"i-SURFC: |A(tau_p)| / max|A| = {rel:.3e} > "
                    f"{field_off_tol:.1e} -- the field is still ON at tau_p, so "
                    "the field-free continuation the resolvent assumes "
                    "(Morales Eq. 11) is invalid. Choose a dt that divides the "
                    "pulse duration exactly (scripts/taup_grid.py), or "
                    "propagate past the pulse."
                )
    return report


def check_surface_absorber_geometry(
    R0: float, R_im: float, *, warn_frac: float = SURFACE_GAP_WARN_FRAC
) -> dict:
    """Check the i-SURFC evaluation radius against the absorber start.

    **``R0 >= R_im`` is fatal.** Green's identity on ``[0, R0]`` turns the
    surface bracket into ``2 int_0^{R0} F_l phi_l dr`` only if the CAP
    vanishes there; once the absorber reaches inside ``R0`` the amplitude is
    simply wrong.

    **``R0`` far below ``R_im`` is a warning.** The bracket sees only ``phi``
    on ``[0, R0]``; population in the un-absorbed gap ``[R0, R_im]`` is
    discarded with no t-SURFF term to recover it. Morales 2016 (p.5, sec.
    3.1) places the dividing surface 10 a.u. inside the absorber for this
    reason. A norm check on the snapshot cannot substitute for this geometry
    check: the continuum tail carrying the photoelectron amplitude can be a
    rounding error in ``||phi||^2`` even when the surface bracket is badly
    wrong.

    Args:
        R0: i-SURFC evaluation radius (``--rl``).
        R_im: Absorber start radius (``--R-im``).
        warn_frac: Warn when ``R0 < warn_frac * R_im``.

    Returns:
        Dict recording what was checked (goes into the run metadata).

    Raises:
        ValueError: If ``R0 >= R_im``.
    """
    report = {"R0": float(R0), "R_im": float(R_im),
              "R0_over_R_im": None, "surface_gap_warned": False}
    if not (R_im and R_im > 0.0):
        return report                      # no absorber configured; nothing to check
    ratio = float(R0) / float(R_im)
    report["R0_over_R_im"] = ratio
    if float(R0) >= float(R_im):
        raise ValueError(
            f"i-SURFC: R_0 = {R0:g} is at or beyond the absorber start "
            f"R_im = {R_im:g}. The surface-flux identity requires the CAP to "
            "vanish on [0, R_0]; with the absorber reaching inside R_0 the "
            "amplitude is silently wrong (orders of magnitude, not percent). "
            "Move --rl inside --R-im."
        )
    if ratio < float(warn_frac):
        log.warning(
            "i-SURFC: R_0 = %g is only %.0f%% of the absorber start R_im = %g, "
            "leaving an un-absorbed gap [%g, %g] whose population is discarded "
            "by the surface bracket with nothing to recover it. At R_0 = 100 "
            "vs R_im = 290 that gap has cost 54%% of the amplitude while "
            "99.98%% of the norm is still inside R_0 -- a norm check will NOT "
            "catch this. Move --rl out towards --R-im (275 vs 290 there), or "
            "convergence-test the spectrum in R_0.",
            R0, 100.0 * ratio, R_im, R0, R_im,
        )
        report["surface_gap_warned"] = True
    return report


# ─── Coulomb surface factors ────────────────────────────────────────


def coulomb_surface_factors(
    k_arr,
    R0: float,
    Z: float,
    lmax: int,
    *,
    xp=np,
) -> tuple:
    """``F_l(eta, k R0)``, ``d/dr F_l`` at ``R0``, and ``sigma_l``.

    Computed on device by
    :func:`gpu_tdse.postpass._coulomb_wave_gpu.coulomb_surface_factors_gpu`
    (i-SURFC needs the Coulomb ladder at a single radius, i.e.
    ``N_k x (lmax + 2)`` values, versus a full-grid ladder).

    Args:
        k_arr: Momentum grid, shape ``(N_k,)``.
        R0: Surface radius (a.u.).
        Z: Asymptotic nuclear charge seen by the outgoing electron.
        lmax: Maximum angular momentum (inclusive).
        xp: Array module for the returned arrays.

    Returns:
        ``(F, dF_dr, sigma)``, each of shape ``(N_k, lmax + 1)``.  ``dF_dr`` is
        the derivative with respect to ``r`` (not ``rho``), i.e. ``k dF/drho``.
    """
    from gpu_tdse.postpass._coulomb_wave_gpu import coulomb_surface_factors_gpu

    F, dF_dr, sigma = coulomb_surface_factors_gpu(
        k_arr, float(R0), float(Z), int(lmax)
    )
    import cupy as cp

    n_dead = int((cp.asarray(k_arr).ravel() <= 0.0).sum())
    if n_dead:
        log.warning(
            "i-SURFC: %d momentum-grid point(s) with k <= 0 zeroed (the "
            "Coulomb amplitude has no finite k -> 0 limit).", n_dead,
        )
    if xp is np:
        return cp.asnumpy(F), cp.asnumpy(dF_dr), cp.asnumpy(sigma)
    return F, dF_dr, sigma


def distorted_wave_surface_factors(
    k_arr,
    R0: float,
    Z: float,
    lmax: int,
    dw_spec,
    *,
    xp=np,
) -> tuple:
    """Distorted-wave surface factors ``(u_l, du_l/dr, sigma_l + delta_l)`` at R0.

    The exact-SAE-continuum replacement for :func:`coulomb_surface_factors`.
    For a non-hydrogenic atom the true continuum carries a short-range phase
    shift ``delta_l``, so beyond the core the reduced radial target is

        u_l(r) = cos(delta_l) F_l(eta, k r) + sin(delta_l) G_l(eta, k r),

    with total continuum phase ``sigma_l + delta_l``. ``delta_l`` is obtained
    by matching the numerical SAE scattering state at ``dw_spec.r_c`` (which
    must be in the pure-Coulomb region and ``<= R0``). For hydrogen
    (``delta_l == 0``) this returns exactly ``(F_l, dF_l/dr, sigma_l)``.

    Returns:
        ``(u, du_dr, phase)``, each ``(N_k, lmax + 1)`` in ``xp``. ``phase`` is
        ``sigma_l + delta_l`` (feeds the same prefactor as ``sigma_l``).
    """
    import cupy as cp

    from gpu_tdse.postpass._coulomb_irregular_gpu import (
        coulomb_surface_factors_full_gpu,
    )
    from gpu_tdse.postpass.sae_scattering import sae_phase_shifts

    if float(R0) < float(dw_spec.r_c):
        raise ValueError(
            f"distorted-wave surface R0={R0} must be >= matching radius "
            f"r_c={dw_spec.r_c} (r_c must sit in the pure-Coulomb region)"
        )

    # F, G (+ derivatives) at the surface R0 and at the matching radius r_c.
    F0, dF0, G0, dG0, sigma = coulomb_surface_factors_full_gpu(
        k_arr, float(R0), float(Z), int(lmax)
    )
    Fc, dFc, Gc, dGc, _ = coulomb_surface_factors_full_gpu(
        k_arr, float(dw_spec.r_c), float(Z), int(lmax)
    )

    k_host = cp.asnumpy(cp.asarray(k_arr).ravel())
    delta, l_core = sae_phase_shifts(
        k_host, int(lmax), dw_spec.coeffs,
        cp.asnumpy(Fc), cp.asnumpy(dFc), cp.asnumpy(Gc), cp.asnumpy(dGc),
        dr=float(dw_spec.dr), r_c=float(dw_spec.r_c), l_core=dw_spec.l_core,
    )
    log.info("distorted-wave i-SURFC: integrated delta_l to l_core=%d "
             "(higher l get delta=0)", l_core)

    F0h, dF0h, G0h, dG0h, sigmah = (
        cp.asnumpy(x) for x in (F0, dF0, G0, dG0, sigma)
    )
    cosd, sind = np.cos(delta), np.sin(delta)
    u = cosd * F0h + sind * G0h
    du = cosd * dF0h + sind * dG0h
    phase = sigmah + delta
    return xp.asarray(u), xp.asarray(du), xp.asarray(phase)


def _safe_k(k, xp):
    """``k`` with non-positive entries replaced by 1 (their rows are zeroed)."""
    return xp.where(k > 0, k, xp.ones_like(k))


def _isurfc_channel_prefactor(sigma, ell_idx, k, tau_p, *, xp=np):
    """``(-i)^l e^{i sigma_l} e^{i E_k tau_p} / (k sqrt(2 pi))`` per (k, channel).

    ``sigma`` is ``(N_k, lmax + 1)``; ``ell_idx`` maps channels to ``l`` (the
    identity for the linear layout, the ``l`` of each ``(l, m)`` for the
    elliptical one).

    No leading minus: this is the paper-form resolvent prefactor with
    ``j_l -> F_l`` and the ``1/k`` that cancels ``bracket_C(Z=0) = k *
    bracket_V``, fixed by requiring the ``Z -> 0`` limit to reproduce
    :func:`~gpu_tdse.postpass.isurfv.isurfv_amplitude_correction` exactly.
    """
    # (-i)^l e^{i s sigma_l} == exp(i (s sigma_l - l pi/2)); one rotation.
    ell = xp.arange(sigma.shape[1], dtype=xp.float64)
    phase = ISURFC_SIGMA_SIGN * sigma - (0.5 * np.pi) * ell[None, :]
    pref_kl = xp.exp(1j * phase) / np.sqrt(2.0 * np.pi)
    E = k**2 / 2.0
    # k <= 0 rows carry F = dF = 0 (see coulomb_surface_factors), so the
    # bracket already vanishes there; the safe k only keeps 1/k finite.
    pref_kl = pref_kl * (xp.exp(1j * E * float(tau_p)) / _safe_k(k, xp))[:, None]
    return pref_kl[:, xp.asarray(ell_idx)]


# ─── Linear (fixed-m) amplitude ──────────────────────────────────────────────


def isurfc_amplitude(
    g_at_R0,
    gp_at_R0,
    k_arr,
    R0: float,
    Z: float,
    tau_p: float,
    *,
    xp=np,
    distorted_wave=None,
):
    """i-SURFC partial-wave amplitude ``a_l(k)`` (Morales Eqs. 17-19, App. B).

    Args:
        g_at_R0: Reduced resolvent value at ``R0``, shape ``(N_k, lmax + 1)``.
        gp_at_R0: Reduced resolvent radial derivative at ``R0``, same shape.
        k_arr: Momentum grid, shape ``(N_k,)``.
        R0: Surface radius.
        Z: Asymptotic charge (``eta = -Z/k``).
        tau_p: Pulse end time (sets the amplitude's time origin, matching
            i-SURFV / t-SURFF).
        xp: Array module (``numpy`` on CPU, ``cupy`` in production).

    Returns:
        Complex ``a_l(k)``, shape ``(N_k, lmax + 1)``, in the
        ``pmd_from_amplitudes`` convention.
    """
    N_k, L = g_at_R0.shape
    lmax = L - 1
    k = xp.asarray(np.asarray(k_arr.get() if hasattr(k_arr, "get") else k_arr))
    if k.shape[0] != N_k:
        raise ValueError(f"k_arr length {k.shape[0]} != resolvent rows {N_k}")

    if distorted_wave is None:
        surf, dsurf, phase = coulomb_surface_factors(k_arr, R0, Z, lmax, xp=xp)
    else:
        surf, dsurf, phase = distorted_wave_surface_factors(
            k_arr, R0, Z, lmax, distorted_wave, xp=xp
        )
    bracket = surf * gp_at_R0 - dsurf * g_at_R0
    pref = _isurfc_channel_prefactor(phase, np.arange(L), k, tau_p, xp=xp)
    return pref * bracket


# ─── Elliptical (multi-m) directional amplitude ──────────────────────────────


def isurfc_directional_elliptical(
    g_at_R0,
    gp_at_R0,
    k_arr,
    R0: float,
    Z: float,
    tau_p: float,
    lmax: int,
    theta_grid,
    phi_grid,
    *,
    xp=np,
    l_min: int = 0,
    distorted_wave=None,
    return_channels: bool = False,
):
    """Directional i-SURFC amplitude ``b(k, theta, phi)`` for multi-m runs.

    Structurally the elliptical i-SURFV correction
    (:func:`~gpu_tdse.postpass.isurfv.isurfv_directional_correction_elliptical`)
    with two simplifications: the Coulomb bracket replaces the Bessel one, and
    there is **no** frozen-drift Volkov phase ``exp(i k s_d(tau_p))`` -- the
    Coulomb target is a field-free stationary state, so the direction sum is
    just ``sum_lm a_lm Y_lm(theta, phi)``.

    Args:
        g_at_R0, gp_at_R0: Reduced resolvent value/derivative at ``R0``,
            shape ``(N_k, NLM)``.
        k_arr: Momentum grid ``(N_k,)``.
        R0: Surface radius.
        Z: Asymptotic charge.
        tau_p: Pulse end time.
        lmax: Maximum angular momentum (``NLM = (lmax + 1)^2``).
        theta_grid, phi_grid: Direction grids (radians).
        xp: Array module.
        l_min: Drop channels with ``l < l_min`` (Maxwell et al. 2021 cut),
            for consistency with an ``l_min``-cut direct amplitude.
        return_channels: Also return the complex ``a_lm(k)`` array in flattened
            ``l*(l+1)+m`` order. Defaults to the existing directional-only API.

    Returns:
        ``b`` of shape ``(N_k, N_theta, N_phi)``, host ``numpy`` complex128.
    """
    from gpu_tdse.basis import y_lm_phi0
    from gpu_tdse.lm_index import nlm_total
    from gpu_tdse.postpass.tsurff.elliptical import EllipticalYTiles

    L = int(lmax) + 1
    NLM = nlm_total(int(lmax))
    if g_at_R0.shape[1] != NLM:
        raise ValueError(
            f"resolvent has {g_at_R0.shape[1]} channels but lmax={lmax} implies "
            f"NLM={NLM}"
        )

    th_np = np.asarray(theta_grid, dtype=np.float64)
    ph_np = np.asarray(phi_grid, dtype=np.float64)
    N_th, N_ph = th_np.size, ph_np.size

    k_host = np.asarray(
        k_arr.get() if hasattr(k_arr, "get") else k_arr, dtype=np.float64
    )
    k = xp.asarray(k_host)
    N_k = int(k.size)

    # Per-channel (l, m) decode (float-sqrt rounding corrected).
    idx = np.arange(NLM, dtype=np.int64)
    l_of = np.sqrt(idx.astype(np.float64)).astype(np.int64)
    l_of = np.where((l_of + 1) * (l_of + 1) <= idx, l_of + 1, l_of)
    l_of = np.where(l_of * l_of > idx, l_of - 1, l_of)
    m_of = idx - l_of * (l_of + 1)

    if distorted_wave is None:
        surf, dsurf, phase = coulomb_surface_factors(k_host, R0, Z, int(lmax), xp=xp)
    else:
        surf, dsurf, phase = distorted_wave_surface_factors(
            k_host, R0, Z, int(lmax), distorted_wave, xp=xp
        )
    l_idx = xp.asarray(l_of)
    bracket = surf[:, l_idx] * gp_at_R0 - dsurf[:, l_idx] * g_at_R0
    a_chan = _isurfc_channel_prefactor(phase, l_idx, k, tau_p, xp=xp) * bracket

    if int(l_min) > 0:
        keep = xp.asarray((l_of >= int(l_min)).astype(np.float64))
        a_chan = a_chan * keep[None, :]

    Ybar_by_absm = {ma: y_lm_phi0(int(lmax), ma, th_np, xp=xp) for ma in range(L)}
    y_tiles = EllipticalYTiles(xp, l_of, m_of, Ybar_by_absm, ph_np)

    D = N_th * N_ph
    b = xp.empty((N_k, D), dtype=xp.complex128)
    dir_chunk = y_tiles.chunk_size(D, N_k)
    for d0 in range(0, D, dir_chunk):
        d1 = min(d0 + dir_chunk, D)
        b[:, d0:d1] = a_chan @ y_tiles.tile(d0, d1).T  # (N_k, d) zgemm

    b = b.reshape(N_k, N_th, N_ph)
    b_host = np.asarray(b.get()) if hasattr(b, "get") else np.asarray(b)
    if return_channels:
        a_host = np.asarray(a_chan.get()) if hasattr(a_chan, "get") else np.asarray(a_chan)
        return b_host, a_host
    return b_host


# ─── Drivers ─────────────────────────────────────────────────────────────────


def _solve_with_oom_retry(solve, chunk: int, label: str):
    """Run ``solve(chunk)``, halving the energy chunk on OOM until it fits."""
    import cupy as cp

    while True:
        try:
            return solve(chunk), chunk
        except cp.cuda.memory.OutOfMemoryError as oom:
            if chunk <= 1:
                raise
            new_chunk = max(1, chunk // 2)
            log.warning(
                "%s resolvent OOM with energy_chunk_size=%d; retrying with %d",
                label,
                chunk,
                new_chunk,
            )
            # The traceback pins the solver's band/rhs locals; clear it
            # before freeing pools, or the prior attempt's working set leaks.
            import traceback as _tb

            _tb.clear_frames(oom.__traceback__)
            del oom
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            chunk = new_chunk


def _load_snapshot_padded(snapshot_path: Path, n_chan_expected: int, Nr: int):
    """Load a reduced snapshot, validating channels and zero-padding in r."""
    phi = np.load(snapshot_path)
    if phi.shape[0] != int(n_chan_expected):
        raise ValueError(
            f"snapshot has {phi.shape[0]} channels but the i-SURFC grid implies "
            f"{n_chan_expected}; use the same lmax for propagation and resolvent"
        )
    if phi.shape[1] > int(Nr):
        raise ValueError(
            f"snapshot Nr={phi.shape[1]} exceeds i-SURFC grid Nr={Nr}; use a "
            "resolvent grid at least as large as the propagation grid"
        )
    if phi.shape[1] < int(Nr):
        padded = np.zeros((phi.shape[0], int(Nr)), dtype=phi.dtype)
        padded[:, : phi.shape[1]] = phi
        phi = padded
    return phi


def run_isurfc(
    snapshot_path: Path,
    ga,
    V_radial,
    k_arr: np.ndarray,
    R0: float,
    j_l: int,
    tau_p: float,
    Z: float,
    out_dir: Path,
    *,
    radial_operator,
    imag_width_factor: float = 1.0,
    R_im: float = 0.0,
    W_im: float = 0.0,
    V_im_max: float = 100.0,
    energy_chunk_size: int | None = 64,
    tridiag_backend: str | None = None,
    precision: str = "c128",
    preconditions: dict | None = None,
    distorted_wave=None,
) -> np.ndarray:
    """Run the linear (fixed-m) i-SURFC post-pass and write outputs.

    Writes ``isurfc_amplitude.npy`` (``(N_k, lmax+1)`` complex),
    ``isurfc_dPdE.npy`` (``(N_k, 2)`` ``[E, dP/dE]``) and ``isurfc_meta.json``.

    Args mirror :func:`gpu_tdse.postpass.isurfv.run_isurfv`, minus the t-SURFF
    amplitude (i-SURFC does not combine with one -- see the module docstring)
    and plus ``Z``, the asymptotic charge defining ``eta = -Z/k``.

    Returns:
        The amplitude array ``a_l(k)``.
    """
    import cupy as cp

    from gpu_tdse.postpass.isurfv import build_resolvent_iap, solve_resolvent

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    phi = cp.asarray(
        _load_snapshot_padded(
            snapshot_path, int(ga.grid.lmax) + 1, int(ga.grid.Nr)
        )
    )
    k_cp = cp.asarray(np.asarray(k_arr, dtype=np.float64))
    E_arr = k_cp**2 / 2.0

    geom_report = check_surface_absorber_geometry(float(R0), float(R_im))

    V_im_resolvent, iap_meta = build_resolvent_iap(
        ga.r, R_im, W_im, V_im_max, imag_width_factor, float(ga.grid.rmax)
    )

    (g, gp), chunk_used = _solve_with_oom_retry(
        lambda c: solve_resolvent(
            ga,
            None,
            V_radial,
            V_im_resolvent,
            phi,
            E_arr,
            j_l,
            None,
            radial_operator=radial_operator,
            energy_chunk_size=c,
            tridiag_backend=tridiag_backend,
            precision=precision,
        ),
        int(energy_chunk_size or 64),
        "i-SURFC",
    )

    a = isurfc_amplitude(
        g, gp, k_cp, R0, Z, tau_p, xp=cp, distorted_wave=distorted_wave
    )
    a_np = cp.asnumpy(a)
    np.save(out_dir / "isurfc_amplitude.npy", a_np)

    E_np = np.asarray(k_arr, dtype=np.float64) ** 2 / 2.0
    dP_dE = np.sqrt(2.0 * E_np) * np.sum(np.abs(a_np) ** 2, axis=1)
    np.save(out_dir / "isurfc_dPdE.npy", np.stack([E_np, dP_dE], axis=1))

    iap_meta.update(geom_report)
    if distorted_wave is not None:
        iap_meta["distorted_wave"] = {
            "r_c": float(distorted_wave.r_c),
            "dr": float(distorted_wave.dr),
            "Z_eff": float(distorted_wave.coeffs.Z_eff),
        }
    _write_meta(
        out_dir, iap_meta, chunk_used, R0, Z, tau_p, preconditions, precision
    )
    return a_np


def run_isurfc_elliptical(
    snapshot_path: Path,
    ga,
    V_radial,
    k_arr: np.ndarray,
    theta_grid,
    phi_grid,
    R0: float,
    j_l: int,
    tau_p: float,
    Z: float,
    out_dir: Path,
    *,
    radial_operator,
    imag_width_factor: float = 1.0,
    R_im: float = 0.0,
    W_im: float = 0.0,
    V_im_max: float = 100.0,
    energy_chunk_size: int | None = 8,
    l_min: int = 0,
    preconditions: dict | None = None,
    distorted_wave=None,
    save_partial_waves: bool = False,
) -> np.ndarray:
    """Run the elliptical (multi-m) i-SURFC post-pass and write outputs.

    Writes ``isurfc_b_direct.npy`` (the directional amplitude
    ``b(k, theta, phi)``), ``pmd_isurfc.npy`` and ``isurfc_meta.json``.
    With ``save_partial_waves=True``, also writes ``isurfc_a_lm.npy`` with
    shape ``(N_k, (lmax+1)^2)`` for exact angular/OAM integrations.

    Returns:
        The directional amplitude ``b``.
    """
    import cupy as cp

    from gpu_tdse.postpass.isurfv import (
        build_resolvent_iap,
        solve_resolvent_elliptical,
    )
    from gpu_tdse.postpass.pmd import pmd_elliptical

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    phi = cp.asarray(
        _load_snapshot_padded(snapshot_path, int(ga.nlm_total), int(ga.grid.Nr))
    )
    k_cp = cp.asarray(np.asarray(k_arr, dtype=np.float64))
    E_arr = k_cp**2 / 2.0

    geom_report = check_surface_absorber_geometry(float(R0), float(R_im))

    V_im_resolvent, iap_meta = build_resolvent_iap(
        ga.r, R_im, W_im, V_im_max, imag_width_factor, float(ga.grid.rmax)
    )

    (g, gp), chunk_used = _solve_with_oom_retry(
        lambda c: solve_resolvent_elliptical(
            ga,
            V_radial,
            V_im_resolvent,
            phi,
            E_arr,
            j_l,
            radial_operator=radial_operator,
            energy_chunk_size=c,
        ),
        int(energy_chunk_size or 8),
        "elliptical i-SURFC",
    )

    result = isurfc_directional_elliptical(
        g,
        gp,
        k_cp,
        R0,
        Z,
        tau_p,
        int(ga.grid.lmax),
        theta_grid,
        phi_grid,
        xp=cp,
        l_min=int(l_min),
        distorted_wave=distorted_wave,
        return_channels=save_partial_waves,
    )
    if save_partial_waves:
        b, a_lm = result
        np.save(out_dir / "isurfc_a_lm.npy", a_lm)
    else:
        b = result
    np.save(out_dir / "isurfc_b_direct.npy", b)

    pmd = np.asarray(pmd_elliptical(b, np.asarray(k_arr)))
    np.save(out_dir / "pmd_isurfc.npy", pmd)

    iap_meta["l_min"] = int(l_min)
    iap_meta.update(geom_report)
    if distorted_wave is not None:
        iap_meta["distorted_wave"] = {
            "r_c": float(distorted_wave.r_c),
            "dr": float(distorted_wave.dr),
            "Z_eff": float(distorted_wave.coeffs.Z_eff),
        }
    _write_meta(out_dir, iap_meta, chunk_used, R0, Z, tau_p, preconditions, "c128")
    return b


def _write_meta(out_dir, iap_meta, chunk_used, R0, Z, tau_p, preconditions, precision):
    meta = {
        "R0": float(R0),
        "nuclear_charge_Z": float(Z),
        "tau_p": float(tau_p),
        "energy_chunk_size_used": int(chunk_used),
        "sigma_sign": float(ISURFC_SIGMA_SIGN),
        "precision": str(precision),
        # Coerce scalar IAP params to float; pass structured values (e.g. the
        # distorted-wave dict) through untouched, already JSON-serialisable.
        "resolvent_iap": {
            k: (float(v) if isinstance(v, (int, float)) else v)
            for k, v in iap_meta.items()
        },
        "preconditions": preconditions or {},
    }
    (Path(out_dir) / "isurfc_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
