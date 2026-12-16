"""Clebsch-Gordan-type angular coefficients for the t-SURFF assembly."""

from __future__ import annotations
import logging
import math
import numpy as np


log = logging.getLogger(__name__)


def _tsurff_b_lm(l: int, m: int) -> float:
    """t-SURFF Mosert-Bauer Eq. 24 coefficient ``b_{l,m}`` (DIFFERENT from prop_blm).

    ``b_{l,m} = sqrt( (l+m-1)(l+m) / (2 (2l-1)(2l+1)) )``. Returns 0 for
    ``l < 1`` or ``(l+m-1)(l+m) < 0``.
    """
    if l < 1:
        return 0.0
    num = (l + m - 1) * (l + m)
    den = 2 * (2 * l - 1) * (2 * l + 1)
    if num < 0 or den <= 0:
        return 0.0
    return math.sqrt(num / den)


def _tsurff_d_lm(l: int, m: int) -> float:
    """t-SURFF Mosert-Bauer Eq. 25 coefficient ``d_{l,m}`` (DIFFERENT from prop_dlm).

    ``d_{l,m} = sqrt( (l+m+1)(l+m+2)(l+1) / ((2l+2)(2l+3)(2l+1)) )``. Returns
    0 for ``(l+m+1)(l+m+2) < 0``.
    """
    num = (l + m + 1) * (l + m + 2) * (l + 1)
    den = (2 * l + 2) * (2 * l + 3) * (2 * l + 1)
    if num < 0 or den <= 0:
        return 0.0
    return math.sqrt(num / den)


def _tsurff_b_lm_vec(l, m):
    """Vectorised :func:`_tsurff_b_lm` over int arrays ``l, m`` (same shape).

    ``b_{l,m} = sqrt((l+m-1)(l+m) / (2(2l-1)(2l+1)))``; 0 where ``l < 1`` or the
    radicand numerator is negative. Matches the scalar form entry-for-entry.
    """
    l = np.asarray(l, dtype=np.int64); m = np.asarray(m, dtype=np.int64)
    num = (l + m - 1) * (l + m)
    den = 2 * (2 * l - 1) * (2 * l + 1)
    out = np.zeros(np.broadcast(l, m).shape, dtype=np.float64)
    ok = (l >= 1) & (num >= 0) & (den > 0)
    out[ok] = np.sqrt(num[ok] / den[ok])
    return out


def _tsurff_d_lm_vec(l, m):
    """Vectorised :func:`_tsurff_d_lm` over int arrays ``l, m`` (same shape).

    ``d_{l,m} = sqrt((l+m+1)(l+m+2)(l+1) / ((2l+2)(2l+3)(2l+1)))``; 0 where the
    radicand numerator is negative. Matches the scalar form entry-for-entry.
    """
    l = np.asarray(l, dtype=np.int64); m = np.asarray(m, dtype=np.int64)
    num = (l + m + 1) * (l + m + 2) * (l + 1)
    den = (2 * l + 2) * (2 * l + 3) * (2 * l + 1)
    out = np.zeros(np.broadcast(l, m).shape, dtype=np.float64)
    ok = (num >= 0) & (den > 0)
    out[ok] = np.sqrt(num[ok] / den[ok])
    return out
