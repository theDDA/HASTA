"""Radial Hamiltonian for the SAE velocity-gauge TDSE solver.

Operates on the reduced wavefunction u_lm(r) = r * R_lm(r),
shape (lmax+1, Nr). All quantities in atomic units.

Two field-free operators are exposed:
  apply_H0_physical  — Hermitian, no IAP. Used for ITP and energy expectation.
  apply_H0_absorbing — Non-Hermitian, includes -i*V_im. Used for real-time propagation.

The full time-dependent apply() calls apply_H0_absorbing plus the velocity-gauge
dipole coupling H_mix (Bauer-Koval 2006 Eq. 21).

Radial discretisation is provided exclusively by a ``QpropNumerovOperator``
instance supplied as ``radial_operator``.
"""

from __future__ import annotations
from typing import Optional
import cupy as cp

from gpu_tdse.grid import GridRadialArrays
from gpu_tdse.basis import c_lm_vec


class RadialHamiltonian:
    """Single-active-electron Hamiltonian in velocity gauge, reduced wavefunction form.

    Args:
        ga: GridRadialArrays instance.
        V_radial: SAE potential shape (Nr,).
        V_im: Imaginary absorbing potential shape (Nr,), or None for ITP runs.
        mass: Particle mass in atomic units (default 1.0).
        m: Magnetic quantum number (default 0 for linear polarisation).
        radial_operator: Required ``QpropNumerovOperator`` providing
            ``apply_h0_physical`` / ``apply_h0_absorbing`` / ``apply_d1`` /
            ``apply_mass`` / ``apply_A_physical`` etc.
    """

    def __init__(
        self,
        ga: GridRadialArrays,
        V_radial: cp.ndarray,
        *,
        V_im: Optional[cp.ndarray] = None,
        mass: float = 1.0,
        m: int = 0,
        radial_operator,
    ) -> None:
        if radial_operator is None:
            raise ValueError(
                "RadialHamiltonian requires a QpropNumerovOperator radial_operator"
            )
        if getattr(radial_operator, "V_im", None) is not V_im:
            raise ValueError(
                "Numerov radial_operator.V_im must match RadialHamiltonian.V_im"
            )

        self.ga = ga
        self.V_radial = V_radial
        self.V_im = V_im
        self.mass = mass
        self.m_quantum = m
        self.radial_operator = radial_operator

        # Angular coupling coefficients c_{l,m} and c_{l-1,m}, precomputed
        lv = ga.lvals  # shape (lmax+1,)
        # c_lp1[l] = c_{l, m}  (couples l → l+1)
        self._c_lp1 = c_lm_vec(lv, m)  # shape (lmax+1,)
        # c_lm1[l] = c_{l-1, m}  (couples l → l-1); l=0 gives 0
        lv_shifted = cp.clip(lv - 1, 0, None)
        self._c_lm1 = c_lm_vec(lv_shifted, m)  # shape (lmax+1,)
        self._c_lm1 = cp.where(lv > 0, self._c_lm1, 0.0)
        self._lv_cplx64 = lv.astype(cp.complex64)
        self._lvp1_cplx64 = self._lv_cplx64 + cp.asarray(1, dtype=cp.complex64)
        self._lv_cplx128 = lv.astype(cp.complex128)
        self._lvp1_cplx128 = self._lv_cplx128 + cp.asarray(1, dtype=cp.complex128)

    def _complex_l_arrays(self, dtype) -> tuple[cp.ndarray, cp.ndarray]:
        if dtype == cp.complex64:
            return self._lv_cplx64, self._lvp1_cplx64
        return self._lv_cplx128, self._lvp1_cplx128

    def _apply_dipole_coupling(self, u: cp.ndarray, A_t: float) -> cp.ndarray:
        ga = self.ga
        lv, lvp1 = self._complex_l_arrays(u.dtype)

        # d/dr u with the compact Numerov D1 (shape (lmax+1, Nr))
        du = self.radial_operator.apply_d1(u)

        # Contribution from l-1 channel: reads u_{l-1} and du_{l-1}
        u_lm1 = cp.pad(u, ((1, 0), (0, 0)))[:-1]  # u_{l-1}; l=0 gets 0
        du_lm1 = cp.pad(du, ((1, 0), (0, 0)))[:-1]  # du_{l-1}
        coupling_lm1 = self._c_lm1[:, None] * (
            du_lm1 - lv[:, None] * ga.r_inv[None, :] * u_lm1
        )

        # Contribution from l+1 channel: reads u_{l+1} and du_{l+1}
        u_lp1 = cp.pad(u, ((0, 1), (0, 0)))[1:]  # u_{l+1}; l=lmax gets 0
        du_lp1 = cp.pad(du, ((0, 1), (0, 0)))[1:]
        coupling_lp1 = self._c_lp1[:, None] * (
            du_lp1 + lvp1[:, None] * ga.r_inv[None, :] * u_lp1
        )

        return -1j * A_t * (coupling_lm1 + coupling_lp1)

    def apply_H0_physical(self, u: cp.ndarray) -> cp.ndarray:
        """Field-free Hermitian Hamiltonian (no IAP).

        H0_phys u_l = -1/(2m) d^2/dr^2 u_l + [V(r) + l(l+1)/(2m r^2)] u_l

        Args:
            u: Wavefunction array, shape (lmax+1, Nr), complex.

        Returns:
            H0_phys @ u, same shape.
        """
        return self.radial_operator.apply_h0_physical(u)

    def apply_H0_absorbing(self, u: cp.ndarray) -> cp.ndarray:
        """Field-free Hamiltonian with IAP: H0_abs = H0_phys - i*V_im.

        Args:
            u: Wavefunction array, shape (lmax+1, Nr), complex.

        Returns:
            H0_abs @ u, same shape.
        """
        return self.radial_operator.apply_h0_absorbing(u)

    def apply(self, u: cp.ndarray, t: float, A_t: float = 0.0) -> cp.ndarray:
        """Full time-dependent Hamiltonian for real-time propagation.

        H(t) = H0_absorbing + H_dip(A_t)

        The dipole coupling for the reduced wavefunction in velocity gauge
        (linear z-pol, m=0, Bauer-Koval 2006 Eq. 21):

          H_dip u_l = -i A(t) * [
            c_{l-1,m} * (d/dr - l/r) u_{l-1}
          + c_{l,m}   * (d/dr + (l+1)/r) u_{l+1}
          ]

        Args:
            u: Wavefunction array, shape (lmax+1, Nr), complex.
            t: Current time (used for future time-dependent V; ignored for now).
            A_t: Vector potential scalar at the midpoint (from driver).

        Returns:
            H(t) @ u, same shape.
        """
        out = self.apply_H0_absorbing(u)
        if A_t == 0.0:
            return out
        return out + self._apply_dipole_coupling(u, A_t)

    def apply_H_dip_only(self, u: cp.ndarray, A_t: float) -> cp.ndarray:
        """Dipole coupling only (no H0). Useful for operator split tests."""
        if A_t == 0.0:
            return cp.zeros_like(u)
        return self._apply_dipole_coupling(u, A_t)
