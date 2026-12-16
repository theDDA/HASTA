"""PES assembly + post-window Volkov phase from t-SURFF amplitudes."""

from __future__ import annotations
import logging
import numpy as np


log = logging.getLogger(__name__)


def post_window_volkov_phase(
    k_arr,
    theta_grid,
    A_t_post,
    t_post,
    *,
    xp=np,
):
    """Analytic post-window Volkov phase factor.

    Returns ``exp(i * Phi_post(k, theta))`` where

        Phi_post(k, theta) = integral_{t_S}^{t_inf} [
                                 k * cos(theta) * A_z(tau)
                               + 0.5 * (k cos(theta) + A_z(tau))^2
                             ] dtau

    expanded for linear z-polarisation:

        Phi_post(k, theta) = k cos(theta) * Delta_alpha_tail
                           + 0.5 * k^2 * duration
                           + k cos(theta) * Delta_alpha_tail
                           + 0.5 * integral A_z^2 dtau

    where ``Delta_alpha_tail = integral_{t_S}^{t_inf} A_z(tau) dtau``.

    Regression-test utility only, not applied in the production pipeline:
    under the cutoff-potential exterior used here, the t-SURFF amplitude for
    already-crossed flux is invariant under post-window field-driven
    evolution, so this factor is a no-op at complete ``lmax`` (any observed
    PMD change at finite ``lmax`` is a truncation artefact, not physics).

    Args:
        k_arr: Momentum grid, shape ``(N_k,)``.
        theta_grid: Polar angle grid, shape ``(n_theta,)``, in radians on
            ``[0, pi]``.
        A_t_post: Vector potential samples on the post-window interval
            ``[t_S, t_inf]``, shape ``(N_post,)``. Pass an empty array
            (or all zeros) to verify the no-op prediction.
        t_post: Time samples on the post-window interval, shape
            ``(N_post,)``. Used only for trapezoidal quadrature.
        xp: Array module (``numpy`` or ``cupy``).

    Returns:
        phase_factor: complex ndarray, shape ``(N_k, n_theta)``, containing
            ``exp(i * Phi_post(k, theta))``. Multiply onto ``b(k, theta)``
            from ``tsurff_amplitude_scheme1`` to obtain the corrected
            directional amplitude.
    """
    k_xp = xp.asarray(np.asarray(k_arr, dtype=np.float64))
    th_xp = xp.asarray(np.asarray(theta_grid, dtype=np.float64))
    A_post_xp = xp.asarray(np.asarray(A_t_post, dtype=np.float64))
    t_post_xp = xp.asarray(np.asarray(t_post, dtype=np.float64))

    if A_post_xp.size == 0 or t_post_xp.size == 0:
        # Empty post-window interval → no correction (pulse already off).
        return xp.ones((k_xp.size, th_xp.size), dtype=xp.complex128)
    if A_post_xp.shape != t_post_xp.shape:
        raise ValueError(
            f"A_t_post shape {A_post_xp.shape} must match t_post shape "
            f"{t_post_xp.shape}"
        )

    duration = float(t_post_xp[-1] - t_post_xp[0])
    delta_alpha_tail = float(xp.trapezoid(A_post_xp, t_post_xp).item()
                             if hasattr(xp, "trapezoid")
                             else xp.trapz(A_post_xp, t_post_xp).item())
    int_A_sq_tail = float(xp.trapezoid(A_post_xp ** 2, t_post_xp).item()
                          if hasattr(xp, "trapezoid")
                          else xp.trapz(A_post_xp ** 2, t_post_xp).item())

    cos_th = xp.cos(th_xp)[None, :]            # (1, n_theta)
    k_col = k_xp[:, None]                       # (N_k, 1)
    # Phi_post = 2 * k cos(theta) * Delta_alpha_tail
    #          + 0.5 * k^2 * duration
    #          + 0.5 * integral A^2 dtau
    Phi_post = (
        2.0 * k_col * cos_th * delta_alpha_tail
        + 0.5 * (k_col ** 2) * duration
        + 0.5 * int_A_sq_tail
    )
    return xp.exp(1j * Phi_post).astype(xp.complex128, copy=False)



def pes_from_amplitude(
    a_lm,
    k_arr,
) -> tuple:
    """Compute energy spectrum dP/dE from complex amplitudes.

    Args:
        a_lm: Complex amplitudes, shape (N_k, lmax+1). numpy or cupy.
        k_arr: Momentum grid, shape (N_k,). numpy or cupy.

    Returns:
        (E_arr, dP_dE): energy grid and spectrum, both shape (N_k,).
        Array type matches k_arr.
    """
    xp_mod = type(k_arr).__module__.split(".")[0]
    if xp_mod == "cupy":
        import cupy as cp

        _xp = cp
        k = cp.asarray(k_arr)
        a = cp.asarray(a_lm)
    else:
        _xp = np
        k = np.asarray(k_arr)
        a = np.asarray(a_lm)

    E_arr = k**2 / 2.0
    dP_dE = _xp.sqrt(2.0 * E_arr) * _xp.sum(_xp.abs(a) ** 2, axis=1)
    return E_arr, dP_dE
