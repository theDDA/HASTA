"""Helper utilities for HHG post-processing.

These functions operate on plain NumPy arrays and have no GPU dependency.
"""

from __future__ import annotations

import logging
import numpy as np

logger = logging.getLogger(__name__)


def find_t_f(
    t: np.ndarray,
    velocity: np.ndarray,
    T_pulse: float,
    post_pulse_skip: float | None = None,
) -> float:
    """Find the first zero-crossing of velocity after the pulse ends.

    Searches for the first sign change in *velocity* after a post-pulse
    settling window and returns the linearly interpolated zero-crossing time.

    Args:
        t: Time array (a.u.), shape (N,). Must be monotonically increasing.
        velocity: <z_dot>(t) array, shape (N,).
        T_pulse: Total pulse duration (a.u.). Search begins after
            ``T_pulse + post_pulse_skip``.
        post_pulse_skip: How far past ``T_pulse`` to wait before looking for a
            crossing (a.u.).  Defaults to ``0.1 * (t[-1] - T_pulse)`` so the
            search covers the last ~90 % of the post-pulse window regardless of
            the laser period.

    Returns:
        Linearly interpolated time of the first zero-crossing (a.u.), or
        ``t[-1]`` if no crossing is found.

    Warns:
        If no zero-crossing is found within the recorded time window.
    """
    t = np.asarray(t, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)

    post_window = t[-1] - T_pulse
    if post_pulse_skip is None:
        post_pulse_skip = 0.1 * post_window if post_window > 0.0 else 0.0

    t_start = T_pulse + post_pulse_skip

    # Restrict to post-pulse settling region
    mask = t > t_start
    if not np.any(mask):
        logger.warning(
            "No ⟨ż⟩ zero-crossing found within recorded time; using t[-1]. "
            "Add more --hhg-postpulse-cycles."
        )
        return float(t[-1])

    t_sub = t[mask]
    v_sub = velocity[mask]

    # Find the first sign change: v[i+1] * v[i] < 0
    sign_changes = np.where(v_sub[:-1] * v_sub[1:] < 0)[0]

    if len(sign_changes) == 0:
        logger.warning(
            "No ⟨ż⟩ zero-crossing found within recorded time; using t[-1]. "
            "Add more --hhg-postpulse-cycles."
        )
        return float(t[-1])

    i = sign_changes[0]
    t_i = float(t_sub[i])
    t_ip1 = float(t_sub[i + 1])
    v_i = float(v_sub[i])
    v_ip1 = float(v_sub[i + 1])

    # Linear interpolation: t_f = t_i - v_i * (t_{i+1} - t_i) / (v_{i+1} - v_i)
    t_f = t_i - v_i * (t_ip1 - t_i) / (v_ip1 - v_i)
    return float(t_f)
