"""Qprop/Bauer-Koval compact Numerov radial operators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import cupy as cp

from gpu_tdse.propagator.precond_tridiag import TriDiagonalPreconditioner
from gpu_tdse.propagator._d1_banded import K_C64, K_C128, BandedD1Solver
from gpu_tdse.propagator._tri_kernels import tri_spmv, tri_spmv_into


@dataclass(frozen=True)
class QpropEq36Corner:
    """Qprop/Bauer-Koval Eq. 36 upper-left coefficients."""

    delta2_00: float
    m2_00_scaled: float
    m2p_00: float


@dataclass
class NumerovBands:
    """Tridiagonal bands in wavefunction ``(nb, Nr)`` layout."""

    lower: cp.ndarray
    diag: cp.ndarray
    upper: cp.ndarray


@dataclass
class NumerovH0Bands:
    """Mass and compact H0 source-form bands."""

    mass: NumerovBands
    lower: cp.ndarray
    diag: cp.ndarray
    upper: cp.ndarray


def qprop_eq36_corner(dr: float, Z: float) -> QpropEq36Corner:
    """Return the source-level Qprop Eq. 36 Coulomb corner."""

    h = float(dr)
    z = float(Z)
    delta = -2.0 / (h * h) * (1.0 - z * h / (12.0 - 10.0 * z * h))
    m_scaled = -2.0 * (1.0 + (h * h / 12.0) * delta)
    return QpropEq36Corner(
        delta2_00=delta,
        m2_00_scaled=m_scaled,
        m2p_00=-0.5 * m_scaled,
    )


def build_qprop_m2p_bands(ga, *, coulomb_Z: float | None) -> NumerovBands:
    """Build positive-normalized Qprop ``M2p = -0.5*M2`` bands."""

    Nr = ga.grid.Nr
    nb = ga.grid.lmax + 1
    lower = cp.full((nb, Nr), 1.0 / 12.0, dtype=cp.float64)
    diag = cp.full((nb, Nr), 10.0 / 12.0, dtype=cp.float64)
    upper = cp.full((nb, Nr), 1.0 / 12.0, dtype=cp.float64)
    lower[:, 0] = 0.0
    upper[:, -1] = 0.0
    if coulomb_Z is not None:
        lvals = np.atleast_1d(np.asarray(cp.asnumpy(ga.lvals)))
        l0_rows = np.nonzero(lvals == 0)[0]
        if l0_rows.size:
            diag[l0_rows, 0] = qprop_eq36_corner(ga.dr, coulomb_Z).m2p_00
    return NumerovBands(
        cp.ascontiguousarray(lower),
        cp.ascontiguousarray(diag),
        cp.ascontiguousarray(upper),
    )


def _column_shifted_v_eff(Veff: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """Return lower/upper column potentials for ``M @ diag(V)`` bands."""

    lower = cp.empty_like(Veff)
    upper = cp.empty_like(Veff)
    lower[:, 1:] = Veff[:, :-1]
    lower[:, 0] = 0.0
    upper[:, :-1] = Veff[:, 1:]
    upper[:, -1] = 0.0
    return lower, upper


def build_qprop_h0_bands(
    ga,
    V_radial: cp.ndarray,
    *,
    coulomb_Z: float | None,
    V_im: cp.ndarray | None = None,
) -> NumerovH0Bands:
    """Build ``A = -0.5*Delta2 + M2p @ diag(V_eff)`` source-form bands."""

    mass = build_qprop_m2p_bands(ga, coulomb_Z=coulomb_Z)
    Nr = ga.grid.Nr
    nb = ga.grid.lmax + 1
    dr2 = ga.dr * ga.dr

    delta_lower = cp.full((nb, Nr), 1.0 / dr2, dtype=cp.float64)
    delta_diag = cp.full((nb, Nr), -2.0 / dr2, dtype=cp.float64)
    delta_upper = cp.full((nb, Nr), 1.0 / dr2, dtype=cp.float64)
    delta_lower[:, 0] = 0.0
    delta_upper[:, -1] = 0.0
    if coulomb_Z is not None:
        lvals = np.atleast_1d(np.asarray(cp.asnumpy(ga.lvals)))
        l0_rows = np.nonzero(lvals == 0)[0]
        if l0_rows.size:
            delta_diag[l0_rows, 0] = qprop_eq36_corner(ga.dr, coulomb_Z).delta2_00

    Veff = ga.centrifugal + V_radial[None, :]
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


def compute_h0_absorbing_bands(
    h0_phys: NumerovH0Bands,
    V_im: cp.ndarray | None,
    mass_consts=None,
) -> NumerovH0Bands:
    """Materialize absorbing H0 bands from physical bands and a radial IAP."""

    if V_im is None:
        return h0_phys

    mass = h0_phys.mass if mass_consts is None else mass_consts
    V_im_c = cp.ascontiguousarray(V_im.astype(cp.float64, copy=False))
    V_im_lower = cp.empty_like(V_im_c)
    V_im_upper = cp.empty_like(V_im_c)
    V_im_lower[1:] = V_im_c[:-1]
    V_im_lower[0] = 0.0
    V_im_upper[:-1] = V_im_c[1:]
    V_im_upper[-1] = 0.0

    return NumerovH0Bands(
        mass=h0_phys.mass,
        lower=cp.ascontiguousarray(
            h0_phys.lower - 1j * mass.lower.astype(cp.complex128) * V_im_lower[None, :]
        ),
        diag=cp.ascontiguousarray(
            h0_phys.diag - 1j * mass.diag.astype(cp.complex128) * V_im_c[None, :]
        ),
        upper=cp.ascontiguousarray(
            h0_phys.upper - 1j * mass.upper.astype(cp.complex128) * V_im_upper[None, :]
        ),
    )


def first_nonzero_radial_index(V_im: cp.ndarray | None, Nr: int) -> int:
    """Return the first radial index with nonzero IAP, or ``Nr`` if absent."""

    if V_im is None:
        return int(Nr)
    V_im_np = cp.asnumpy(V_im)
    nz = np.flatnonzero(V_im_np != 0.0)
    return int(nz[0]) if nz.size else int(Nr)


def qprop_eq34_y() -> float:
    return 3.0**0.5 - 2.0


def build_qprop_m1_bands(ga) -> NumerovBands:
    """Build Bauer-Koval compact first-derivative mass bands."""

    Nr = ga.grid.Nr
    nb = ga.grid.lmax + 1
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


def build_qprop_delta1_bands(ga) -> NumerovBands:
    """Build Bauer-Koval compact first-derivative numerator bands."""

    Nr = ga.grid.Nr
    nb = ga.grid.lmax + 1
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


class QpropNumerovOperator:
    """GPU-resident Qprop compact Numerov radial operator."""

    def __init__(
        self,
        ga,
        V_radial: cp.ndarray,
        *,
        coulomb_Z: float | None,
        V_im: cp.ndarray | None = None,
    ) -> None:
        self.ga = ga
        self.V_radial = V_radial
        self.V_im = V_im
        self.first_nonzero_V_im = first_nonzero_radial_index(V_im, ga.grid.Nr)
        self.coulomb_Z = coulomb_Z
        self.m_diag_const = 10.0 / 12.0
        self.m_off_const = 1.0 / 12.0
        lvals = np.atleast_1d(np.asarray(cp.asnumpy(ga.lvals)))
        l0_rows = np.nonzero(lvals == 0)[0]
        self.has_coulomb_corner = (
            coulomb_Z is not None and l0_rows.size > 0 and int(l0_rows[0]) == 0
        )
        self.m_corner_value = (
            qprop_eq36_corner(ga.dr, coulomb_Z).m2p_00
            if self.has_coulomb_corner
            else self.m_diag_const
        )

        self._h0_phys_cache: NumerovH0Bands | None = build_qprop_h0_bands(
            ga, V_radial, coulomb_Z=coulomb_Z, V_im=None
        )
        self._mass_solver = TriDiagonalPreconditioner(
            self._h0_phys_cache.mass.lower,
            self._h0_phys_cache.mass.diag,
            self._h0_phys_cache.mass.upper,
        )

        self.m1 = build_qprop_m1_bands(ga)
        self.delta1 = build_qprop_delta1_bands(ga)
        self._d1_lower_const = -0.5 / ga.dr
        self._d1_diag_const = 0.0
        self._d1_upper_const = 0.5 / ga.dr
        y = qprop_eq34_y()
        self._d1_corner_diag_lo = 0.5 * y / ga.dr
        self._d1_corner_diag_hi = -0.5 * y / ga.dr
        # D1 = M1^-1 Delta1 as the explicit truncated Toeplitz band of M1^-1,
        # applied by one fused Delta1 + (2K+1)-tap kernel (K=28 c128 / 12 c64).
        # The Delta1 SpMV + gtsv2StridedBatch M1 solve it replaces survives
        # only as the test-side parity reference via ``make_d1_solver``.
        # M1 and Delta1 are l-independent AND coulomb_Z-independent (the
        # Eq. 36 cusp corner lands on M2'/Delta2, i.e. h0, not on M1), so the
        # elliptical operator's solver applies unchanged; the builder
        # re-derives the band from these bands and raises if the inverse is
        # not Toeplitz. Built eagerly (not lazily as on the elliptical path):
        # the linear step skips apply_d1 entirely on a field-free step, so the
        # conditional graph's eager warmup is not a reliable first use, and a
        # lazy build inside the capture would both compile a RawKernel and
        # trip the capture allocation tripwire.
        self._d1_banded = BandedD1Solver(
            self.m1.lower[0], self.m1.diag[0], self.m1.upper[0],
            (
                self._d1_lower_const, self._d1_diag_const,
                self._d1_upper_const, self._d1_corner_diag_lo,
                self._d1_corner_diag_hi,
            ),
            K=K_C128, K_c64=K_C64, Nr=int(ga.grid.Nr),
        )

    @property
    def h0_phys(self) -> NumerovH0Bands:
        """The h0 source-form bands; lazily rebuilt after release."""
        if self._h0_phys_cache is None:
            self._h0_phys_cache = build_qprop_h0_bands(
                self.ga, self.V_radial, coulomb_Z=self.coulomb_Z, V_im=None
            )
        return self._h0_phys_cache

    def release_h0_phys(self) -> None:
        """Drop the h0_phys (+mass) band storage.

        The CN graph kernels recompute the h0 bands in-kernel (inline-h0 is the
        sole path), so the materialized bands are dead in the hot path once the
        preconditioner is factored. Any reference-path access (``apply_h0_*``,
        ``h0_absorbing_bands``, the eager band-read matvec)
        transparently rebuilds via the lazy property. Also drops the c64
        band-cast cache (it pins the same storage) and returns the freed
        blocks to the driver so ``cudaMemGetInfo`` reflects the reclaim.
        """
        self._h0_phys_cache = None
        self._cn_c64_geom = None
        cp.get_default_memory_pool().free_all_blocks()

    def h0_absorbing_bands(self) -> NumerovH0Bands:
        return compute_h0_absorbing_bands(self.h0_phys, self.V_im)

    def apply_mass(self, u: cp.ndarray) -> cp.ndarray:
        out = cp.empty_like(u, dtype=cp.complex128)
        return self.apply_mass_into(u, out)

    def apply_mass_into(self, u: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        return tri_spmv_into(
            self.h0_phys.mass.lower,
            self.h0_phys.mass.diag,
            self.h0_phys.mass.upper,
            u.astype(cp.complex128, copy=False),
            out,
        )

    def apply_A_physical(self, u: cp.ndarray) -> cp.ndarray:
        out = cp.empty_like(u, dtype=cp.complex128)
        return self.apply_A_physical_into(u, out)

    def apply_A_physical_into(self, u: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        return tri_spmv_into(
            self.h0_phys.lower,
            self.h0_phys.diag,
            self.h0_phys.upper,
            u.astype(cp.complex128, copy=False),
            out,
        )

    def apply_A_absorbing(self, u: cp.ndarray) -> cp.ndarray:
        out = cp.empty_like(u, dtype=cp.complex128)
        return self.apply_A_absorbing_into(u, out)

    def apply_A_absorbing_into(self, u: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        h0_abs = self.h0_absorbing_bands()
        return tri_spmv_into(
            h0_abs.lower,
            h0_abs.diag,
            h0_abs.upper,
            u.astype(cp.complex128, copy=False),
            out,
        )

    def apply_h0_physical(self, u: cp.ndarray) -> cp.ndarray:
        rhs = tri_spmv(
            self.h0_phys.lower,
            self.h0_phys.diag,
            self.h0_phys.upper,
            u.astype(cp.complex128, copy=False),
        )
        return self._mass_solver.solve_inplace(rhs)

    def apply_h0_absorbing(self, u: cp.ndarray) -> cp.ndarray:
        h0_abs = self.h0_absorbing_bands()
        rhs = tri_spmv(
            h0_abs.lower,
            h0_abs.diag,
            h0_abs.upper,
            u.astype(cp.complex128, copy=False),
        )
        return self._mass_solver.solve_inplace(rhs)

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
        return self._d1_banded.solve_c128(
            u.astype(cp.complex128, copy=False), out
        )

    def apply_d1_into_c64(
        self,
        u: cp.ndarray,
        out: cp.ndarray,
    ) -> cp.ndarray:
        """complex64 dipole-derivative ``du = M1^{-1} Delta1 u``.

        One fused kernel, c64 in/out, Delta1 and the (2*12+1)-tap band dot
        accumulated in double and rounded once on store. No ``<double2>``
        cuSPARSE work fires.
        """

        if u.dtype != cp.complex64:
            raise TypeError(f"u must be complex64, got {u.dtype}")
        if out.dtype != cp.complex64:
            raise TypeError(f"out must be complex64, got {out.dtype}")
        if out.data.ptr == u.data.ptr:
            raise ValueError("D1 output must not alias input")
        return self._d1_banded.solve_c64(u, out)

    def d1_row_at(self, j: int) -> cp.ndarray:
        """Return row ``j`` of ``M1^{-1} Delta1`` for compact D1 extraction.

        ``M1`` and ``Delta1`` are independent of ``l``, so the extraction row
        is the same for every angular channel. The result has shape ``(Nr,)``
        and can be applied as ``sum(row * u[l])`` to recover
        ``apply_d1(u)[l, j]``.
        """

        return d1_extraction_row(self.m1, self.delta1, self.ga.grid.Nr, j)


def d1_extraction_row(m1, delta1, Nr: int, j: int) -> cp.ndarray:
    """Row ``j`` of ``M1^{-1} Delta1`` from per-l band stores (row 0 used;
    ``M1``/``Delta1`` are l-independent). Shared by the linear
    :class:`QpropNumerovOperator` and the multi-m elliptical operator.
    """

    if not (0 <= int(j) < Nr):
        raise IndexError(f"radial index j={j} out of bounds for Nr={Nr}")

    # Work on one l-independent tridiagonal row on the host. Building a full
    # (lmax+1, Nr) eye + batched transpose solver caused a large temporary
    # allocation spike on large Argon grids.
    m_lower = cp.asnumpy(m1.lower[0]).astype(np.float64, copy=False)
    m_diag = cp.asnumpy(m1.diag[0]).astype(np.float64, copy=False)
    m_upper = cp.asnumpy(m1.upper[0]).astype(np.float64, copy=False)

    # row_j(M^{-1}D) = solve(M.T, e_j)^T D
    lower_t = np.zeros(Nr, dtype=np.float64)
    diag_t = m_diag.copy()
    upper_t = np.zeros(Nr, dtype=np.float64)
    lower_t[1:] = m_upper[:-1]
    upper_t[:-1] = m_lower[1:]

    rhs = np.zeros(Nr, dtype=np.float64)
    rhs[int(j)] = 1.0

    # Thomas solve for the single transposed tridiagonal system.
    cprime = np.zeros(Nr, dtype=np.float64)
    dprime = np.zeros(Nr, dtype=np.float64)
    denom = diag_t[0]
    cprime[0] = upper_t[0] / denom if Nr > 1 else 0.0
    dprime[0] = rhs[0] / denom
    for i in range(1, Nr):
        denom = diag_t[i] - lower_t[i] * cprime[i - 1]
        cprime[i] = upper_t[i] / denom if i + 1 < Nr else 0.0
        dprime[i] = (rhs[i] - lower_t[i] * dprime[i - 1]) / denom

    weights = np.empty(Nr, dtype=np.float64)
    weights[-1] = dprime[-1]
    for i in range(Nr - 2, -1, -1):
        weights[i] = dprime[i] - cprime[i] * weights[i + 1]

    d_lower = cp.asnumpy(delta1.lower[0]).astype(np.float64, copy=False)
    d_diag = cp.asnumpy(delta1.diag[0]).astype(np.float64, copy=False)
    d_upper = cp.asnumpy(delta1.upper[0]).astype(np.float64, copy=False)

    row = d_diag * weights
    row[1:] += d_upper[:-1] * weights[:-1]
    row[:-1] += d_lower[1:] * weights[1:]
    return cp.ascontiguousarray(cp.asarray(row, dtype=cp.float64))
