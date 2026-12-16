"""HHG dipole-acceleration observable.

Computes <z̈>(t) = -E_z(t) - <∂V/∂z>(t) per Ehrenfest's theorem. In
spherical coordinates with m=0 linear polarisation:

    <∂V/∂z>(t) = 2 Re Σ_l c_l(m) ∫ dr (dV/dr)(r) u_l*(r) u_{l+1}(r)

and, when record_dipole=True, <z>(t) with dV/dr replaced by r. Here
c_l(m) = c_lm(l, m) (Bauer-Koval coupling coefficient) and dV/dr is the
analytic potential derivative supplied by the caller — never computed by
finite differences. The grid is offset so r=dr at the leftmost point,
keeping dV/dr finite everywhere.

Reference: Bandrauk 2009 Eq. 2.18 (Coulomb specialisation);
           Bauer 2017 Ch. 2 §3 (general acceleration form).
"""

from __future__ import annotations
from pathlib import Path
from typing import Callable, Optional
import numpy as np
import cupy as cp

from gpu_tdse.observables.base import Observable
from gpu_tdse.wavefunction import Wavefunction
from gpu_tdse.grid import GridRadialArrays
from gpu_tdse.basis import c_lm_vec


class HHGAcceleration(Observable):
    """Dipole acceleration observable for HHG spectroscopy.

    Args:
        ga: GridRadialArrays instance.
        dV_dr: Analytic dV/dr, shape (Nr,). Must be supplied by the caller —
               use coulomb_dVdr(), tong_lin_dVdr(), or cutoff_dVdr() from
               potential.py. Not computed internally.
        lmax: Number of angular momentum channels (= ga.grid.lmax).
        m: Magnetic quantum number (default 0 for linear polarisation).
        A_t_func: Accepted but unused; retained for call-site back-compat.
        E_z_func: Callable returning E_z(t) directly. When ``None`` the
                  field term is treated as zero (field-free post-pulse).
        omega0_au: Driving angular frequency in a.u. (stored as metadata).
        Ip_au: Ionisation potential in a.u. (stored as metadata).
        Up_au: Ponderomotive energy in a.u. (stored as metadata).
    """

    def __init__(
        self,
        ga: GridRadialArrays,
        dV_dr: cp.ndarray,
        lmax: int,
        m: int = 0,
        A_t_func: Optional[Callable[[float], float]] = None,
        E_z_func: Optional[Callable[[float], float]] = None,
        omega0_au: Optional[float] = None,
        Ip_au: Optional[float] = None,
        Up_au: Optional[float] = None,
        record_dipole: bool = True,
    ) -> None:
        """Analytic ``E_z_func`` is the sole supported field input.

        ``A_t_func`` is accepted and silently ignored so existing call sites
        that still pass it (e.g. ``cli/propagate.py``) keep working without
        a signature change.
        """
        del A_t_func  # accepted but unused
        self.ga = ga
        self._dV_dr = dV_dr
        self.lmax = lmax
        self.m = m
        self._E_z_func = E_z_func
        self._omega0_au = omega0_au
        self._Ip_au = Ip_au
        self._Up_au = Up_au
        self._record_dipole = record_dipole

        # Coupling coefficients c_l(m) for l = 0..lmax-1
        # c_arr[l] couples channel l to l+1
        lv = cp.arange(lmax, dtype=cp.int32)
        self._c_arr = c_lm_vec(lv, m)  # shape (lmax,)
        self._t_records: list[float] = []
        self._accel_records: list[cp.ndarray] = []
        self._dipole_device_records: list[cp.ndarray] = []

    def _Ez(self, t: float) -> float:
        """Electric field E_z(t) via the analytic ``E_z_func`` callable.

        Returns ``0.0`` when no field callable is registered (field-free
        propagation, e.g. ground-state or post-pulse drift).
        """
        if self._E_z_func is not None:
            return float(self._E_z_func(t))
        return 0.0

    def record(self, psi: Wavefunction, t: float, step_idx: int) -> None:
        """Record one dipole-acceleration (and optionally dipole) sample.

        Args:
            psi: Current wavefunction.
            t: Current time.
            step_idx: Step index (unused; every step is recorded).
        """
        u = psi.array  # shape (lmax+1, Nr)
        # Cross-channel product Re[ conj(u_l) * u_{l+1} ] for l=0..lmax-1
        cross_re = cp.real(cp.conj(u[:-1]) * u[1:])  # shape (lmax, Nr)

        # Σ_l c_l * Re ∫ dV/dr * conj(u_l) * u_{l+1} * dr
        integrand_accel = cross_re * self._dV_dr[None, :]
        overlap_l = cp.sum(integrand_accel, axis=1) * self.ga.dr  # shape (lmax,)
        grad_V_z = 2.0 * cp.sum(self._c_arr * overlap_l)
        Ez = self._Ez(t)
        accel = -Ez - grad_V_z
        self._t_records.append(t)
        self._accel_records.append(accel)

        if self._record_dipole:
            # <z>(t) = 2 Re Σ_l c_l ∫ dr r u_l*(r) u_{l+1}(r)
            integrand_dip = cross_re * self.ga.r[None, :]
            overlap_dip_l = cp.sum(integrand_dip, axis=1) * self.ga.dr  # shape (lmax,)
            dipole = 2.0 * cp.sum(self._c_arr * overlap_dip_l)
            self._dipole_device_records.append(dipole)

    def finalise(self, out_dir: Path) -> None:
        """Write hhg_record.npz with time, acceleration, dipole, and laser metadata.

        The spectrum is not computed here; it is produced by the downstream
        HHG post-processor. Any field that is unknown is stored as np.nan.

        Keys written:
            t_au        — recorded time array (a.u.)
            accel       — <z̈>(t) (a.u.)
            dipole      — <z>(t) (a.u.), or empty array if record_dipole=False
            velocity_fd — central-FD derivative of dipole (a.u.), or empty array
            dt_au       — uniform timestep (a.u.)
            omega0_au   — driving angular frequency, or np.nan if unknown
            Ip_au       — ionisation potential, or np.nan if unknown
            Up_au       — ponderomotive energy, or np.nan if unknown
            cutoff_omega_au — Ip_au + 3.17*Up_au, or np.nan if either unknown

        Args:
            out_dir: Output directory.
        """
        if not self._t_records:
            return
        t_au = np.asarray(self._t_records, dtype=np.float64)
        accel = cp.asnumpy(cp.stack(self._accel_records)).astype(np.float64, copy=False)
        dt_au = float(t_au[1] - t_au[0]) if len(t_au) > 1 else np.nan

        omega0_au = float(self._omega0_au) if self._omega0_au is not None else np.nan
        Ip_au = float(self._Ip_au) if self._Ip_au is not None else np.nan
        Up_au = float(self._Up_au) if self._Up_au is not None else np.nan
        if np.isfinite(Ip_au) and np.isfinite(Up_au):
            cutoff_omega_au = Ip_au + 3.17 * Up_au
        else:
            cutoff_omega_au = np.nan

        if self._record_dipole and self._dipole_device_records:
            dipole = cp.asnumpy(cp.stack(self._dipole_device_records)).astype(
                np.float64, copy=False
            )
            velocity_fd = np.gradient(dipole, t_au)
        else:
            dipole = np.array([], dtype=np.float64)
            velocity_fd = np.array([], dtype=np.float64)

        np.savez(
            out_dir / "hhg_record.npz",
            t_au=t_au,
            accel=accel,
            dipole=dipole,
            velocity_fd=velocity_fd,
            dt_au=np.array(dt_au),
            omega0_au=np.array(omega0_au),
            Ip_au=np.array(Ip_au),
            Up_au=np.array(Up_au),
            cutoff_omega_au=np.array(cutoff_omega_au),
        )

    @property
    def records(self) -> np.ndarray:
        """Returns (N, 2) array with columns [t, accel]."""
        if not self._t_records:
            return np.empty((0, 2), dtype=np.float64)
        t_au = np.asarray(self._t_records, dtype=np.float64)
        accel = cp.asnumpy(cp.stack(self._accel_records)).astype(np.float64, copy=False)
        return np.column_stack((t_au, accel))

    @property
    def _dipole_records(self) -> list[tuple[float, float]]:
        """Compatibility view for tests/diagnostics; syncs only when accessed."""
        if not self._dipole_device_records:
            return []
        dipole = cp.asnumpy(cp.stack(self._dipole_device_records)).astype(
            np.float64, copy=False
        )
        return list(zip(self._t_records, dipole))
