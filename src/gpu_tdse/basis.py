"""Angular coupling coefficients c_{l,m} for the partial-wave expansion.

Convention follows Bauer-Koval 2006 Eq. 21:
    c_{l,m} = sqrt( ((l+1)^2 - m^2) / ((2l+1)(2l+3)) )

For m=0 this reduces to c_l = (l+1) / sqrt((2l+1)(2l+3)).

Also exposes :func:`y_lm_phi0`, the real (standard, Condon-Shortley-included) spherical-harmonic
basis builder shared by t-SURFF (``postpass/tsurff.py``) and the |m|>0 branch
of ``postpass/pmd.py:spherical_harmonic_basis``.
"""

from __future__ import annotations
import math
from typing import Any
import numpy as np
import cupy as cp


def c_lm(l: int, m: int) -> float:
    """Coupling coefficient between l and l+1 partial waves.

    Args:
        l: Angular momentum quantum number (>= 0).
        m: Magnetic quantum number.

    Returns:
        sqrt(((l+1)^2 - m^2) / ((2l+1)(2l+3))), or 0 if l < |m|.
    """
    if l < abs(m):
        return 0.0
    num = (l + 1) ** 2 - m**2
    den = (2 * l + 1) * (2 * l + 3)
    return math.sqrt(num / den)


def c_lm_vec(lvals: cp.ndarray, m: int) -> cp.ndarray:
    """Vectorised c_{l,m} over an array of l values.

    Args:
        lvals: 1-D integer array of l values.
        m: Magnetic quantum number.

    Returns:
        cp.ndarray of shape (len(lvals),) with c_{l,m} for each l.
    """
    l_np = cp.asnumpy(lvals).astype(float)
    m2 = float(m) ** 2
    num = (l_np + 1) ** 2 - m2
    den = (2 * l_np + 1) * (2 * l_np + 3)
    mask = l_np >= abs(m)
    result = np.where(mask, np.sqrt(np.maximum(num / den, 0.0)), 0.0)
    return cp.asarray(result)


def b_lm(l: int, m: int) -> float:
    """Mosert-Bauer 2016 Eq. 24 angular coupling b_{l,m}.
    b_{l,m} = sqrt((l+m-1)(l+m) / (2(2l-1)(2l+1))).
    Returns 0 for l < |m| or l < 1."""
    if l < abs(m) or l < 1:
        return 0.0
    num = (l + m - 1) * (l + m)
    den = 2 * (2 * l - 1) * (2 * l + 1)
    if num < 0 or den <= 0:
        return 0.0
    return math.sqrt(num / den)


def b_lm_vec(lvals: cp.ndarray, m: int) -> cp.ndarray:
    """Vectorised b_{l,m} over an array of l values.

    Args:
        lvals: 1-D integer array of l values.
        m: Magnetic quantum number.

    Returns:
        cp.ndarray of shape (len(lvals),) with b_{l,m} for each l.
    """
    l_np = cp.asnumpy(lvals).astype(float)
    num = (l_np + m - 1) * (l_np + m)
    den = 2 * (2 * l_np - 1) * (2 * l_np + 1)
    mask = (l_np >= abs(m)) & (l_np >= 1) & (num >= 0) & (den > 0)
    result = np.where(
        mask, np.sqrt(np.maximum(num / np.where(den > 0, den, 1.0), 0.0)), 0.0
    )
    return cp.asarray(result)


def d_lm(l: int, m: int) -> float:
    """Mosert-Bauer 2016 Eq. 25 angular coupling d_{l,m}.
    d_{l,m} = sqrt((l+m+1)(l+m+2)(l+1) / ((2l+2)(2l+3)(2l+1))).
    Returns 0 if numerator < 0 or l < |m|."""
    if l < abs(m):
        return 0.0
    num = (l + m + 1) * (l + m + 2) * (l + 1)
    den = (2 * l + 2) * (2 * l + 3) * (2 * l + 1)
    if num < 0 or den <= 0:
        return 0.0
    return math.sqrt(num / den)


def d_lm_vec(lvals: cp.ndarray, m: int) -> cp.ndarray:
    """Vectorised d_{l,m} over an array of l values.

    Args:
        lvals: 1-D integer array of l values.
        m: Magnetic quantum number.

    Returns:
        cp.ndarray of shape (len(lvals),) with d_{l,m} for each l.
    """
    l_np = cp.asnumpy(lvals).astype(float)
    num = (l_np + m + 1) * (l_np + m + 2) * (l_np + 1)
    den = (2 * l_np + 2) * (2 * l_np + 3) * (2 * l_np + 1)
    mask = (l_np >= abs(m)) & (num >= 0) & (den > 0)
    result = np.where(
        mask, np.sqrt(np.maximum(num / np.where(den > 0, den, 1.0), 0.0)), 0.0
    )
    return cp.asarray(result)


def y_lm_phi0(lmax: int, m: int, theta_arr: Any, *, xp=np):
    """Y_{l,|m|}(theta, phi=0) in the standard convention (Condon-Shortley INCLUDED; matches scipy, GSL 2.7.1 sphPlm, and Qprop).

    The basis matches ``postpass/pmd.py:spherical_harmonic_basis`` for |m|>0
    (same ``sqrt((2l+1)/(4pi) (l-|m|)!/(l+|m|)!)`` spherical-harmonic
    normalisation, Condon-Shortley phase included) so that t-SURFF amplitudes
    produced under this convention round-trip cleanly through the PMD
    reconstruction. Built by an upward l-recurrence rather than a per-l
    ``scipy.special.lpmv`` call (see implementation note below). The
    ``exp(i m phi)`` factor has unit magnitude and is omitted; values are 0
    for ``l < |m|``.

    Args:
        lmax: Maximum l (inclusive). Returned matrix has ``lmax + 1`` columns.
        m: Magnetic quantum number; the absolute value is used internally.
        theta_arr: 1-D array-like of theta values in [0, pi].
        xp: Array module. ``numpy`` (default) returns a host ndarray;
            ``cupy`` returns a device array.

    Returns:
        Array of shape ``(theta_arr.size, lmax + 1)`` with ``Y[:, l]`` set to
        the |m|-th associated Legendre polynomial scaled by
        ``sqrt((2l+1)/(4pi) * (l-|m|)! / (l+|m|)!)``.
    """
    m_abs = abs(int(m))
    if xp is not np:
        # GPU-resident build: a fused RawKernel runs the same l-recurrence on
        # device (one thread per theta), so the basis never round-trips through
        # host numpy/scipy when xp=cupy. Matches the numpy path below to ~1e-11.
        from gpu_tdse._ylm_gpu import y_lm_phi0_gpu

        theta_cp = (
            theta_arr
            if hasattr(theta_arr, "get")
            else xp.asarray(np.asarray(theta_arr, dtype=np.float64))
        )
        return y_lm_phi0_gpu(lmax, m_abs, theta_cp)

    # ── CPU (numpy) path: xp is numpy ──────────────────────────────────
    if hasattr(theta_arr, "get"):  # CuPy ndarray passed with xp=np
        theta_np = cp.asnumpy(theta_arr).astype(np.float64)
    else:
        theta_np = np.asarray(theta_arr, dtype=np.float64)
    x = np.cos(theta_np)
    Y = np.zeros((theta_np.size, lmax + 1), dtype=np.float64)
    if m_abs > lmax:
        return Y

    # Build bar{P}_l^{m_abs}(cos theta) = Y_{l,|m|}(theta, 0) by a single upward
    # l-recurrence (the fully-normalised form is numerically stable), vectorised
    # over theta. This is O(lmax * n_theta) and replaces a per-l
    # ``scipy.special.lpmv`` loop that was O(lmax^2 * n_theta): at the THz
    # production lmax~2500 the build drops from ~38.7 s to ~0.087 s (445x),
    # agreeing with the lpmv path to ~1e-11 (well inside the downstream |.|^2
    # tolerance). The Condon-Shortley (-1)^m phase is carried in the seed, so
    # values still match scipy, GSL 2.7.1 sphPlm, and Qprop.
    somx2 = np.sqrt(np.maximum(1.0 - x * x, 0.0))  # sin(theta) >= 0 on [0, pi]
    # Seed: bar{P}_m^m = (-1)^m sqrt((2m+1)/4pi) sqrt((2m-1)!!/(2m)!!) sin^m.
    dfact_ratio = 1.0  # prod_{k=1..m} (2k-1)/(2k) = (2m-1)!! / (2m)!!
    for k in range(1, m_abs + 1):
        dfact_ratio *= (2.0 * k - 1.0) / (2.0 * k)
    pmm = (
        ((-1.0) ** m_abs)
        * np.sqrt((2.0 * m_abs + 1.0) / (4.0 * np.pi))
        * np.sqrt(dfact_ratio)
        * somx2**m_abs
    )
    Y[:, m_abs] = pmm
    if m_abs + 1 <= lmax:
        # bar{P}_{m+1}^m = sqrt(2m+3) * x * bar{P}_m^m
        Y[:, m_abs + 1] = np.sqrt(2.0 * m_abs + 3.0) * x * pmm
    for l in range(m_abs + 2, lmax + 1):
        a_l = np.sqrt((4.0 * l * l - 1.0) / (l * l - m_abs * m_abs))
        b_l = np.sqrt(((l - 1.0) ** 2 - m_abs * m_abs) / (4.0 * (l - 1.0) ** 2 - 1.0))
        Y[:, l] = a_l * (x * Y[:, l - 1] - b_l * Y[:, l - 2])
    return Y
