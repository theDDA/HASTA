"""Multi-m (NLM, Nr) Qprop/Bauer-Koval compact Numerov radial operators.

Sibling of :mod:`gpu_tdse.numerov` for the elliptical xy-plane path. The
radial Numerov math (mass ``M2``, compact Laplacian ``Delta2``, first-derivative
mass ``M1`` and numerator ``Delta1``) is **m-independent** — it depends on the
radial grid and, for the Coulomb-cusp corner, only on ``l``. The only change vs
the linear builders is the channel axis: bands are shaped ``(NLM, Nr)`` with
``NLM = (lmax+1)**2``, one row per ``(l, m)`` channel (packing ``l**2 + (l+m)``),
expanded from the per-``l`` linear profile via ``lm_table[:, 0]``.

Two corner rules with different row-scope (verified against qprop
``do_muller_ellm``, ``wavefunction.cc:795-1390``):

* **Coulomb Eq. 36 corner** (Bauer-Koval cusp): applied to the ``l=0`` channel
  ONLY, i.e. exactly ``lm_idx(0, 0) == 0``, in the M2 (mass) and H0 builders
  (matches ``do_muller_ellm`` ``if (yindex==0)`` at ``wavefunction.cc:1072,1117``).
* **Hermiticity Eq. 34 endpoint corner**: applied to EVERY channel row, in the
  M1 / Delta1 first-derivative builders (matches the ``cornerpart`` / ``x``
  endpoint modifications applied for every ``(ell, m)`` in the angular sweep).

The corner helpers (:func:`qprop_eq36_corner`, :func:`qprop_eq34_y`) are imported
from :mod:`gpu_tdse.numerov` and never reimplemented here.
"""

from __future__ import annotations

import numpy as np
import cupy as cp

from gpu_tdse.numerov import (
    NumerovBands,
    NumerovH0Bands,
    _column_shifted_v_eff,
    build_qprop_delta1_bands,
    build_qprop_h0_bands,
    build_qprop_m1_bands,
    compute_h0_absorbing_bands,
    first_nonzero_radial_index,
    qprop_eq34_y,
    qprop_eq36_corner,
)
from gpu_tdse.propagator.precond_tridiag import TriDiagonalPreconditioner
from gpu_tdse.propagator._d1_banded import K_C64, K_C128, BandedD1Solver
from gpu_tdse.propagator._tri_kernels import (
    tri_spmv,
    tri_spmv_into,
)


def _l_per_channel(ga) -> np.ndarray:
    """Return the integer ``l`` value of each ``(l, m)`` channel row.

    Uses ``ga.lm_table[:, 0]`` (shape ``(NLM,)``). Raises if the grid is not a
    multi-m grid.
    """
    if not getattr(ga, "is_multi_m", False) or ga.lm_table is None:
        raise ValueError(
            "numerov_elliptical builders require a multi_m GridRadialArrays "
            "(grid.multi_m=True)"
        )
    table = np.asarray(ga.lm_table)
    return table[:, 0].astype(np.int64)


def expand_per_l_to_channels(
    band_perl: cp.ndarray, l_of_channel: cp.ndarray
) -> cp.ndarray:
    """Expand a per-l band ``(lmax+1, Nr)`` to per-channel ``(NLM, Nr)``.

    Fancy-indexes row ``l_of_channel[c]`` for each channel ``c``. The result is
    bit-identical to the legacy ``(NLM, Nr)`` multi-m bands (which were exactly
    the per-l profile broadcast through ``lm_table[:, 0]``). Used only at the
    cuSPARSE / reference / postpass boundaries that need the full layout; the
    fused matvec kernel reads the per-l band directly via ``l_of_channel``, so
    it never materializes this.
    """
    return cp.ascontiguousarray(band_perl[l_of_channel])


def _l0_channel_rows(ga) -> np.ndarray:
    """Return the channel-row indices with ``l == 0`` (Coulomb-corner scope).

    For the triangular packing ``l**2 + (l+m)`` there is exactly one such row,
    ``lm_idx(0, 0) == 0``; this is asserted by callers via the returned array.
    """
    l_per = _l_per_channel(ga)
    return np.nonzero(l_per == 0)[0]


def build_qprop_m2p_bands_multi_m(ga, *, coulomb_Z: float | None) -> NumerovBands:
    """Build positive-normalized Qprop ``M2p = -0.5*M2`` bands, shape (NLM, Nr).

    Coulomb Eq. 36 corner applied to the ``l=0`` channel only.
    """
    Nr = ga.grid.Nr
    nb = int(ga.nlm_total)
    lower = cp.full((nb, Nr), 1.0 / 12.0, dtype=cp.float64)
    diag = cp.full((nb, Nr), 10.0 / 12.0, dtype=cp.float64)
    upper = cp.full((nb, Nr), 1.0 / 12.0, dtype=cp.float64)
    lower[:, 0] = 0.0
    upper[:, -1] = 0.0
    if coulomb_Z is not None:
        l0_rows = _l0_channel_rows(ga)
        if l0_rows.size:
            diag[cp.asarray(l0_rows), 0] = qprop_eq36_corner(
                ga.dr, coulomb_Z
            ).m2p_00
    return NumerovBands(
        cp.ascontiguousarray(lower),
        cp.ascontiguousarray(diag),
        cp.ascontiguousarray(upper),
    )


def build_qprop_h0_bands_multi_m(
    ga,
    V_radial: cp.ndarray,
    *,
    coulomb_Z: float | None,
    V_im: cp.ndarray | None = None,
) -> NumerovH0Bands:
    """Build ``A = -0.5*Delta2 + M2p @ diag(V_eff)`` source-form bands (NLM, Nr).

    ``V_eff`` per channel is ``centrifugal_multi_m + V_radial`` (m-independent in
    the centrifugal term: it only depends on ``l`` via ``lm_table[:, 0]``).
    Coulomb Eq. 36 corner applied to the ``l=0`` channel only.
    """
    mass = build_qprop_m2p_bands_multi_m(ga, coulomb_Z=coulomb_Z)
    Nr = ga.grid.Nr
    nb = int(ga.nlm_total)
    dr2 = ga.dr * ga.dr

    delta_lower = cp.full((nb, Nr), 1.0 / dr2, dtype=cp.float64)
    delta_diag = cp.full((nb, Nr), -2.0 / dr2, dtype=cp.float64)
    delta_upper = cp.full((nb, Nr), 1.0 / dr2, dtype=cp.float64)
    delta_lower[:, 0] = 0.0
    delta_upper[:, -1] = 0.0
    if coulomb_Z is not None:
        l0_rows = _l0_channel_rows(ga)
        if l0_rows.size:
            delta_diag[cp.asarray(l0_rows), 0] = qprop_eq36_corner(
                ga.dr, coulomb_Z
            ).delta2_00

    Veff = ga.centrifugal_multi_m + V_radial[None, :]
    if V_im is not None:
        Veff = Veff.astype(cp.complex128) - 1j * V_im[None, :]

    Veff_lower, Veff_upper = _column_shifted_v_eff(Veff)
    lower = -0.5 * delta_lower + mass.lower * Veff_lower
    diag = -0.5 * delta_diag + mass.diag * Veff
    upper = -0.5 * delta_upper + mass.upper * Veff_upper
    return NumerovH0Bands(
        mass=mass,
        lower=cp.ascontiguousarray(lower.astype(cp.complex128)),
        diag=cp.ascontiguousarray(diag.astype(cp.complex128)),
        upper=cp.ascontiguousarray(upper.astype(cp.complex128)),
    )


def build_qprop_m1_bands_multi_m(ga) -> NumerovBands:
    """Build Bauer-Koval compact first-derivative mass bands, shape (NLM, Nr).

    Hermiticity Eq. 34 endpoint corner applied to EVERY channel row.
    """
    Nr = ga.grid.Nr
    nb = int(ga.nlm_total)
    y = qprop_eq34_y()
    lower = cp.full((nb, Nr), 1.0 / 6.0, dtype=cp.float64)
    diag = cp.full((nb, Nr), 4.0 / 6.0, dtype=cp.float64)
    upper = cp.full((nb, Nr), 1.0 / 6.0, dtype=cp.float64)
    lower[:, 0] = 0.0
    upper[:, -1] = 0.0
    diag[:, 0] = (4.0 + y) / 6.0
    diag[:, -1] = (4.0 + y) / 6.0
    return NumerovBands(
        cp.ascontiguousarray(lower),
        cp.ascontiguousarray(diag),
        cp.ascontiguousarray(upper),
    )


def build_qprop_delta1_bands_multi_m(ga) -> NumerovBands:
    """Build Bauer-Koval compact first-derivative numerator bands, (NLM, Nr).

    Hermiticity Eq. 34 endpoint corner applied to EVERY channel row.
    """
    Nr = ga.grid.Nr
    nb = int(ga.nlm_total)
    h = ga.dr
    y = qprop_eq34_y()
    lower = cp.full((nb, Nr), -0.5 / h, dtype=cp.float64)
    diag = cp.zeros((nb, Nr), dtype=cp.float64)
    upper = cp.full((nb, Nr), 0.5 / h, dtype=cp.float64)
    lower[:, 0] = 0.0
    upper[:, -1] = 0.0
    diag[:, 0] = 0.5 * y / h
    diag[:, -1] = -0.5 * y / h
    return NumerovBands(
        cp.ascontiguousarray(lower),
        cp.ascontiguousarray(diag),
        cp.ascontiguousarray(upper),
    )


class QpropNumerovOperatorMultiM:
    """GPU-resident Qprop compact Numerov radial operator over (NLM, Nr).

    Mirrors :class:`gpu_tdse.numerov.QpropNumerovOperator` for the multi-m
    layout. The operators are radial and m-independent (the only ``m`` entry is
    the channel indexing); they implement the field-free atomic radial part
    ``H0`` and the first-derivative ``D1 = M1^{-1} Delta1`` used by the
    elliptical mixing blocks.
    """

    def __init__(
        self,
        ga,
        V_radial: cp.ndarray,
        *,
        coulomb_Z: float | None,
        V_im: cp.ndarray | None = None,
    ) -> None:
        if not getattr(ga, "is_multi_m", False):
            raise ValueError(
                "QpropNumerovOperatorMultiM requires a multi_m GridRadialArrays"
            )
        self.ga = ga
        self.V_radial = V_radial
        self.V_im = V_im
        self.first_nonzero_V_im = first_nonzero_radial_index(V_im, ga.grid.Nr)
        self.coulomb_Z = coulomb_Z
        self.m_diag_const = 10.0 / 12.0
        self.m_off_const = 1.0 / 12.0

        l0_rows = _l0_channel_rows(ga)
        self.has_coulomb_corner = (
            coulomb_Z is not None and l0_rows.size > 0 and int(l0_rows[0]) == 0
        )
        self.m_corner_value = (
            qprop_eq36_corner(ga.dr, coulomb_Z).m2p_00
            if self.has_coulomb_corner
            else self.m_diag_const
        )

        # Channel->l map (NLM,) int32 on device. The Numerov bands are stored
        # per-l (lmax+1, Nr) — m-independent — and the fused matvec kernels index
        # them by ``l_of_channel[c]`` (already passed for the Coulomb corner).
        if getattr(ga, "centrifugal", None) is None:
            raise ValueError(
                "QpropNumerovOperatorMultiM needs the per-l ga.centrifugal "
                "(lmax+1, Nr); grid did not build it"
            )
        self.l_of_channel = cp.asarray(_l_per_channel(ga), dtype=cp.int32)
        self.nlm_total = int(ga.nlm_total)

        # Per-l bands (lmax+1, Nr) via the linear builders — bit-identical in
        # value to the old (NLM, Nr) multi-m bands (those were just the per-l
        # profile broadcast through lm_table[:, 0]), but 73x smaller at lmax=72.
        self.h0_phys = build_qprop_h0_bands(
            ga, V_radial, coulomb_Z=coulomb_Z, V_im=None
        )
        # cuSPARSE M2-inverse solver — built lazily on first apply_h0_* call
        # (the fused-kernel hot path never calls apply_mass/apply_h0_*, so the
        # zgtsv2StridedBatch workspace, ~1.3 GiB at NLM=5329/lmax=72, is only
        # paid by the reference path, on demand).
        self._mass_solver = None

        self.m1 = build_qprop_m1_bands(ga)
        self.delta1 = build_qprop_delta1_bands(ga)
        self._d1_lower_const = -0.5 / ga.dr
        self._d1_diag_const = 0.0
        self._d1_upper_const = 0.5 / ga.dr
        y = qprop_eq34_y()
        self._d1_corner_diag_lo = 0.5 * y / ga.dr
        self._d1_corner_diag_hi = -0.5 * y / ga.dr
        # D1 = M1^-1 Delta1: the explicit truncated Toeplitz band of M1^-1 in
        # one fused Delta1 + (2K+1)-tap kernel (K=28 c128 / 12 c64), built
        # lazily on the first apply_d1 call (host band solve + truncation
        # check; the step-graph runners' eager warmup covers first use before
        # any capture). The cuSPARSE gtsv2 M1 solve it replaces survives only
        # as the test reference.
        self._d1_banded = None
        # Cached per-channel (NLM, Nr) expansion of the per-l H0 bands, built
        # on demand only for the reference / postpass primitives below
        # (apply_mass / apply_h0_*). The fused matvec kernel never touches
        # it — it reads the per-l bands directly via l_of_channel.
        self._h0_full = None

    def _full_h0(self) -> NumerovH0Bands:
        """Per-channel ``(NLM, Nr)`` expansion of ``h0_phys`` (cached, lazy)."""
        if self._h0_full is None:
            li = self.l_of_channel
            m = self.h0_phys.mass
            self._h0_full = NumerovH0Bands(
                mass=NumerovBands(
                    expand_per_l_to_channels(m.lower, li),
                    expand_per_l_to_channels(m.diag, li),
                    expand_per_l_to_channels(m.upper, li),
                ),
                lower=expand_per_l_to_channels(self.h0_phys.lower, li),
                diag=expand_per_l_to_channels(self.h0_phys.diag, li),
                upper=expand_per_l_to_channels(self.h0_phys.upper, li),
            )
        return self._h0_full

    def _mass_solver_lazy(self):
        """Build (once) and return the cuSPARSE M2-inverse solver on demand."""
        if self._mass_solver is None:
            mass = self._full_h0().mass
            self._mass_solver = TriDiagonalPreconditioner(
                mass.lower, mass.diag, mass.upper
            )
        return self._mass_solver

    def _d1_banded_lazy(self) -> BandedD1Solver:
        """Build (once) and return the banded D1 solver on demand."""
        if self._d1_banded is None:
            self._d1_banded = BandedD1Solver(
                self.m1.lower[0], self.m1.diag[0], self.m1.upper[0],
                (
                    self._d1_lower_const, self._d1_diag_const,
                    self._d1_upper_const, self._d1_corner_diag_lo,
                    self._d1_corner_diag_hi,
                ),
                K=K_C128, K_c64=K_C64, Nr=int(self.ga.grid.Nr),
            )
        return self._d1_banded

    def h0_absorbing_bands(self) -> NumerovH0Bands:
        """Per-l ``(lmax+1, Nr)`` absorbing bands (consumed by the precond)."""
        return compute_h0_absorbing_bands(self.h0_phys, self.V_im)

    def apply_mass(self, u: cp.ndarray) -> cp.ndarray:
        out = cp.empty_like(u, dtype=cp.complex128)
        return self.apply_mass_into(u, out)

    def apply_mass_into(self, u: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        mass = self._full_h0().mass
        return tri_spmv_into(
            mass.lower,
            mass.diag,
            mass.upper,
            u.astype(cp.complex128, copy=False),
            out,
        )

    def apply_h0_physical(self, u: cp.ndarray) -> cp.ndarray:
        h0f = self._full_h0()
        rhs = tri_spmv(
            h0f.lower,
            h0f.diag,
            h0f.upper,
            u.astype(cp.complex128, copy=False),
        )
        return self._mass_solver_lazy().solve_inplace(rhs)

    def apply_h0_absorbing(self, u: cp.ndarray) -> cp.ndarray:
        h0_abs = compute_h0_absorbing_bands(self._full_h0(), self.V_im)
        rhs = tri_spmv(
            h0_abs.lower,
            h0_abs.diag,
            h0_abs.upper,
            u.astype(cp.complex128, copy=False),
        )
        return self._mass_solver_lazy().solve_inplace(rhs)

    def apply_d1(self, u: cp.ndarray) -> cp.ndarray:
        out = cp.empty_like(u, dtype=cp.complex128)
        return self.apply_d1_into(u, out)

    def apply_d1_into(
        self,
        u: cp.ndarray,
        out: cp.ndarray,
    ) -> cp.ndarray:
        """``out = M1^{-1} Delta1 u`` (complex128): one fused banded kernel."""
        if out.data.ptr == u.data.ptr:
            raise ValueError("D1 output must not alias input")
        return self._d1_banded_lazy().solve_c128(
            u.astype(cp.complex128, copy=False), out
        )

    def apply_d1_into_c64(
        self,
        u: cp.ndarray,
        out: cp.ndarray,
    ) -> cp.ndarray:
        """complex64 dipole-derivative ``du = M1^{-1} Delta1 u`` (multi-m):
        complex64 in/out, Delta1 and the (2*12+1)-tap band dot accumulated in
        double, rounded once on store. Mirrors
        :meth:`gpu_tdse.numerov.QpropNumerovOperator.apply_d1_into_c64`.
        """

        if u.dtype != cp.complex64:
            raise TypeError(f"u must be complex64, got {u.dtype}")
        if out.dtype != cp.complex64:
            raise TypeError(f"out must be complex64, got {out.dtype}")
        if out.data.ptr == u.data.ptr:
            raise ValueError("D1 output must not alias input")
        return self._d1_banded_lazy().solve_c64(u, out)

    def d1_row_at(self, j: int) -> cp.ndarray:
        """Row ``j`` of ``M1^{-1} Delta1`` (l- and m-independent), shape (Nr,).

        Mirrors :meth:`gpu_tdse.numerov.QpropNumerovOperator.d1_row_at`; used
        for batched surface-derivative extraction ``sum(row * u[chan])``
        instead of a full per-energy :meth:`apply_d1`.
        """

        from gpu_tdse.numerov import d1_extraction_row

        return d1_extraction_row(self.m1, self.delta1, self.ga.grid.Nr, j)
