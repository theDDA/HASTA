"""Radial grid dataclasses for the SAE spherical-coordinate TDSE solver.

All arrays in atomic units. Grid convention: offset grid with r[j] = (j+1)*dr,
so r[0] = dr and r[Nr-1] = rmax. No node at r=0 (u_l(0)=0 analytically).
"""

from __future__ import annotations
from dataclasses import dataclass
import cupy as cp

from gpu_tdse.lm_index import nlm_total, lm_table


@dataclass(frozen=True)
class GridRadial:
    """Bare grid specification (no CuPy). Hashable and picklable."""

    rmax: float
    Nr: int
    lmax: int
    m_set: tuple[int, ...] = (0,)
    l_min: int = 0
    multi_m: bool = False


class GridRadialArrays:
    """Precomputed 1-D radial arrays derived from GridRadial."""

    def __init__(self, grid: GridRadial, real_dtype):
        self.grid = grid
        self.real_dtype = real_dtype
        Nr, lmax = grid.Nr, grid.lmax

        self.dr: float = grid.rmax / Nr
        dr = self.dr

        # Offset grid: r[j] = (j+1)*dr, j=0..Nr-1
        # Use arange to avoid float accumulation that linspace can introduce.
        self.r: cp.ndarray = cp.arange(1, Nr + 1, dtype=real_dtype) * dr
        self.r_inv: cp.ndarray = cp.ones(Nr, dtype=real_dtype) / self.r
        self.r_inv2: cp.ndarray = self.r_inv**2

        l_min = int(getattr(grid, "l_min", 0))
        self.lvals: cp.ndarray = cp.arange(l_min, l_min + lmax + 1, dtype=cp.int32)

        # centrifugal[l, j] = 0.5 * l*(l+1) / r[j]^2
        # Shape is (lmax+1, Nr), indexed by l only. The multi-m path below
        # builds a companion (NLM, Nr) array from lm_table[:, 0].
        lv = self.lvals.astype(real_dtype)
        self.centrifugal: cp.ndarray = (
            0.5 * lv[:, None] * (lv[:, None] + 1) * self.r_inv2[None, :]
        )

        # Multi-m support: full (l, m) triangle indexing.
        # Only populated when grid.multi_m=True; None otherwise.
        self.is_multi_m: bool = bool(getattr(grid, "multi_m", False))
        if self.is_multi_m:
            self.nlm_total: int | None = nlm_total(grid.lmax)
            self.lm_table = lm_table(grid.lmax)  # shape (NLM, 2), int32

            # centrifugal_multi_m[idx, j] = 0.5 * l*(l+1) / r[j]^2 with
            # l = lm_table[idx, 0]. Shape (NLM, Nr). This is the per-(l,m)
            # channel companion to the l-indexed ``centrifugal`` above; the
            # radial centrifugal term is m-independent (depends on l only),
            # so each (l, m) row just reuses the l-th centrifugal profile.
            lvals_lm = self.lm_table[:, 0].astype(real_dtype)  # (NLM,)
            lvals_lm_cp = cp.asarray(lvals_lm)
            self.centrifugal_multi_m: cp.ndarray | None = (
                0.5
                * lvals_lm_cp[:, None]
                * (lvals_lm_cp[:, None] + 1)
                * self.r_inv2[None, :]
            )
        else:
            self.nlm_total = None
            self.lm_table = None
            self.centrifugal_multi_m = None
