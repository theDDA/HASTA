"""LM index packing for the full (l, m) triangle.

Packing convention: idx = l**2 + (l + m), i.e. the row of the triangular
enumeration starting from (0,0)=0, (1,-1)=1, (1,0)=2, (1,1)=3, ...

Imports: stdlib + numpy only. NO cupy import.
"""

from __future__ import annotations

import math
import numpy as np


def lm_idx(l: int, m: int) -> int:
    """Map angular quantum numbers (l, m) to a flat index.

    Packing: idx = l**2 + (l + m).

    Parameters
    ----------
    l : int
        Angular momentum quantum number, l >= 0.
    m : int
        Magnetic quantum number, -l <= m <= l.

    Returns
    -------
    int
        Flat index in [l**2, l**2 + 2*l] (the m-strip of shell l),
        within the global range [0, (lmax+1)**2).

    Raises
    ------
    ValueError
        If l < 0 or |m| > l.
    """
    if l < 0:
        raise ValueError(f"l must be >= 0, got {l}")
    if abs(m) > l:
        raise ValueError(f"|m|={abs(m)} > l={l}")
    return l * l + (l + m)


def lm_inv(idx: int) -> tuple[int, int]:
    """Inverse of lm_idx: map flat index to (l, m).

    Parameters
    ----------
    idx : int
        Flat index >= 0.

    Returns
    -------
    tuple[int, int]
        (l, m) pair.

    Raises
    ------
    ValueError
        If idx < 0.
    """
    if idx < 0:
        raise ValueError(f"idx must be >= 0, got {idx}")
    l = math.isqrt(idx)
    m = idx - l * (l + 1)
    return (l, m)


def nlm_total(lmax: int) -> int:
    """Total number of (l, m) channels for 0 <= l <= lmax.

    Parameters
    ----------
    lmax : int
        Maximum angular momentum.

    Returns
    -------
    int
        (lmax + 1)**2.

    Raises
    ------
    ValueError
        If lmax < 0.
    """
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}")
    return (lmax + 1) * (lmax + 1)


def lm_table(lmax: int) -> np.ndarray:
    """Build a table mapping flat index -> [l, m].

    Parameters
    ----------
    lmax : int
        Maximum angular momentum.

    Returns
    -------
    np.ndarray
        Shape (NLM, 2), dtype int32. Row idx is [l, m] for that flat index,
        where NLM = (lmax+1)**2.

    Raises
    ------
    ValueError
        If lmax < 0.
    """
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}")
    NLM = nlm_total(lmax)
    table = np.empty((NLM, 2), dtype=np.int32)
    for idx in range(NLM):
        l, m = lm_inv(idx)
        table[idx, 0] = l
        table[idx, 1] = m
    return table
