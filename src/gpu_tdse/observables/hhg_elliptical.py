"""Vector HHG dipole-acceleration observable for 3-component fields.

Records the two in-plane acceleration components (and, for out-of-plane
fields, the z-component) for elliptical/circular polarisation via
Ehrenfest's theorem (Bauer 2017 Ch. 2; Bandrauk 2009):

    <x..>(t) + i <y..>(t) = -(E_x(t) + i E_y(t)) - < (dV/dr) sin(theta) e^{i phi} >
    <z..>(t)              = -E_z(t)              - < (dV/dr) cos(theta) >

since (x + i y)/r = sin(theta) e^{i phi} and z/r = cos(theta) for a central
potential V(r). The in-plane operator couples l -> l +- 1 via the
position-dipole (Gaunt) coefficients:

    <l+1, m+1| sin(theta) e^{i phi} |l, m> = -sqrt((l+m+1)(l+m+2)/((2l+1)(2l+3)))
    <l-1, m+1| sin(theta) e^{i phi} |l, m> = +sqrt((l-m)(l-m-1)/((2l-1)(2l+1)))

(the l-1 term vanishes when |m+1| > l-1). The z operator cos(theta) is
Delta m = 0 and Hermitian, coupling l -> l +- 1 with the same c_lm
coefficients used by the propagation z-dipole (basis.c_lm):

    <l+1, m| cos(theta) |l, m> = c_lm(l,   m) = sqrt(((l+1)^2 - m^2)/((2l+1)(2l+3)))
    <l-1, m| cos(theta) |l, m> = c_lm(l-1, m)

Left/right circular harmonics follow from eps_+-(omega) = FFT(<x..> +- i <y..>)
in the spectrum post-pass; z-polarised emission from FFT(<z..>).

The stored accel_z = -E_z(t) - <dV/dz> is the full physical z-emission
(the -E term is not left to postprocessing).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

import cupy as cp
import numpy as np

from gpu_tdse.basis import c_lm
from gpu_tdse.grid import GridRadialArrays
from gpu_tdse.lm_index import lm_idx, nlm_total
from gpu_tdse.observables.base import Observable
from gpu_tdse.wavefunction import Wavefunction


def _xy_dipole_raise_tables(lmax: int):
    """Gather tables for the ``sin(theta) e^{i phi}`` (Delta m = +1) operator.

    For every source channel ``idx = (l, m)`` returns the target indices in the
    ``(l+1, m+1)`` and ``(l-1, m+1)`` strips and the matching coefficients.
    Invalid targets map to index 0 with coefficient 0 (safe gather).

    Returns:
        (t_plus, A_plus, t_minus, A_minus) as numpy arrays of length NLM.
    """
    NLM = nlm_total(lmax)
    t_plus = np.zeros(NLM, dtype=np.int64)
    t_minus = np.zeros(NLM, dtype=np.int64)
    A_plus = np.zeros(NLM, dtype=np.float64)
    A_minus = np.zeros(NLM, dtype=np.float64)
    for idx in range(NLM):
        l = int(math.isqrt(idx))
        m = idx - l * (l + 1)
        # -> (l+1, m+1)
        if (l + 1) <= lmax and abs(m + 1) <= (l + 1):
            t_plus[idx] = lm_idx(l + 1, m + 1)
            A_plus[idx] = -math.sqrt(
                (l + m + 1) * (l + m + 2) / ((2 * l + 1) * (2 * l + 3))
            )
        # -> (l-1, m+1)
        if (l - 1) >= 0 and abs(m + 1) <= (l - 1):
            t_minus[idx] = lm_idx(l - 1, m + 1)
            num = (l - m) * (l - m - 1)
            if num > 0:
                A_minus[idx] = math.sqrt(num / ((2 * l - 1) * (2 * l + 1)))
    return t_plus, A_plus, t_minus, A_minus


def _z_dipole_tables(lmax: int):
    """Gather tables for the ``cos(theta)`` (Delta m = 0) operator.

    For every source channel ``idx = (l, m)`` returns the target indices in the
    ``(l+1, m)`` and ``(l-1, m)`` strips and the matching REAL coefficients.
    Reuses ``basis.c_lm``:

        <l+1, m| cos(theta) |l, m> = c_lm(l,   m)
        <l-1, m| cos(theta) |l, m> = c_lm(l-1, m)

    Invalid targets map to index 0 with coefficient 0 (safe gather).

    Returns:
        (t_up, A_up, t_dn, A_dn) as numpy arrays of length NLM.
    """
    NLM = nlm_total(lmax)
    t_up = np.zeros(NLM, dtype=np.int64)
    t_dn = np.zeros(NLM, dtype=np.int64)
    A_up = np.zeros(NLM, dtype=np.float64)
    A_dn = np.zeros(NLM, dtype=np.float64)
    for idx in range(NLM):
        l = int(math.isqrt(idx))
        m = idx - l * (l + 1)
        # -> (l+1, m): <l+1, m| cos(theta) |l, m> = c_lm(l, m)
        if (l + 1) <= lmax:
            t_up[idx] = lm_idx(l + 1, m)
            A_up[idx] = c_lm(l, m)
        # -> (l-1, m): <l-1, m| cos(theta) |l, m> = c_lm(l-1, m)
        if (l - 1) >= abs(m):
            t_dn[idx] = lm_idx(l - 1, m)
            A_dn[idx] = c_lm(l - 1, m)
    return t_up, A_up, t_dn, A_dn


class HHGAccelerationElliptical(Observable):
    """Vector dipole-acceleration observable ``<x..>``, ``<y..>``, ``<z..>``.

    The in-plane pair ``<x..>(t)``, ``<y..>(t)`` is always recorded; the
    out-of-plane ``<z..>(t)`` is recorded alongside them under a new key and is
    identically zero for purely in-plane fields (z-reflection parity), so it is
    always safe/cheap to keep on.

    Args:
        ga: multi-m GridRadialArrays.
        dV_dr: analytic dV/dr, shape (Nr,).
        lmax: max angular momentum (= ga.grid.lmax); NLM = (lmax+1)**2.
        E_x_func / E_y_func / E_z_func: callables returning E_x/E_y/E_z(t);
            None -> 0.  The ``-E`` term is subtracted explicitly into the
            recorded acceleration (see module docstring).
        omega0_au / Ip_au / Up_au: laser metadata (stored).
        record_dipole: also record <x>(t), <y>(t), <z>(t).
    """

    def __init__(
        self,
        ga: GridRadialArrays,
        dV_dr: cp.ndarray,
        lmax: int,
        E_x_func: Optional[Callable[[float], float]] = None,
        E_y_func: Optional[Callable[[float], float]] = None,
        E_z_func: Optional[Callable[[float], float]] = None,
        omega0_au: Optional[float] = None,
        Ip_au: Optional[float] = None,
        Up_au: Optional[float] = None,
        record_dipole: bool = True,
    ) -> None:
        self.ga = ga
        self._dV_dr = dV_dr
        self.lmax = int(lmax)
        self._E_x_func = E_x_func
        self._E_y_func = E_y_func
        self._E_z_func = E_z_func
        self._omega0_au = omega0_au
        self._Ip_au = Ip_au
        self._Up_au = Up_au
        self._record_dipole = record_dipole

        t_plus, A_plus, t_minus, A_minus = _xy_dipole_raise_tables(self.lmax)
        self._t_plus = cp.asarray(t_plus)
        self._t_minus = cp.asarray(t_minus)
        self._A_plus = cp.asarray(A_plus.astype(np.complex128))
        self._A_minus = cp.asarray(A_minus.astype(np.complex128))

        # Delta m = 0 cos(theta) neighbour table for the z-channel (real coeffs).
        t_up, A_up, t_dn, A_dn = _z_dipole_tables(self.lmax)
        self._t_up = cp.asarray(t_up)
        self._t_dn = cp.asarray(t_dn)
        self._A_up = cp.asarray(A_up)  # float64
        self._A_dn = cp.asarray(A_dn)  # float64

        self._t_records: list[float] = []
        self._ax_records: list[cp.ndarray] = []
        self._ay_records: list[cp.ndarray] = []
        self._az_records: list[cp.ndarray] = []
        self._dx_records: list[cp.ndarray] = []
        self._dy_records: list[cp.ndarray] = []
        self._dz_records: list[cp.ndarray] = []

    def _Exy(self, t: float) -> tuple[float, float]:
        ex = float(self._E_x_func(t)) if self._E_x_func is not None else 0.0
        ey = float(self._E_y_func(t)) if self._E_y_func is not None else 0.0
        return ex, ey

    def _Ez(self, t: float) -> float:
        return float(self._E_z_func(t)) if self._E_z_func is not None else 0.0

    def _grad_plus(self, u: cp.ndarray, radial_weight: cp.ndarray) -> cp.ndarray:
        """G_+ = <psi| weight(r) * sin(theta) e^{i phi} |psi> (complex scalar).

        ``weight`` is dV/dr (acceleration) or r (dipole).
        """
        # Per source channel idx: conj(u[target]) * u[idx], integrated against weight.
        wu = radial_weight[None, :] * u  # (NLM, Nr)
        # overlap_plus[idx]  = sum_r weight * conj(u[t_plus[idx]]) * u[idx] * dr
        ov_plus = cp.sum(cp.conj(u[self._t_plus]) * wu, axis=1) * self.ga.dr
        ov_minus = cp.sum(cp.conj(u[self._t_minus]) * wu, axis=1) * self.ga.dr
        return cp.sum(self._A_plus * ov_plus + self._A_minus * ov_minus)

    def _grad_z(self, u: cp.ndarray, radial_weight: cp.ndarray) -> cp.ndarray:
        """G_z = <psi| weight(r) * cos(theta) |psi> (real scalar).

        ``weight`` is dV/dr (acceleration -> <dV/dz>) or r (dipole -> <z>).  The
        ``cos(theta)`` (Delta m = 0) operator is Hermitian, so the up/down
        neighbour sum is real up to round-off; the imaginary residue is dropped.
        """
        wu = radial_weight[None, :] * u  # (NLM, Nr)
        ov_up = cp.sum(cp.conj(u[self._t_up]) * wu, axis=1) * self.ga.dr
        ov_dn = cp.sum(cp.conj(u[self._t_dn]) * wu, axis=1) * self.ga.dr
        return cp.real(cp.sum(self._A_up * ov_up + self._A_dn * ov_dn))

    def record(self, psi: Wavefunction, t: float, step_idx: int) -> None:
        u = psi.array  # (NLM, Nr) reduced
        G_acc = self._grad_plus(u, self._dV_dr)  # <(dV/dr) sinθ e^{iφ}>
        G_acc_z = self._grad_z(u, self._dV_dr)  # <(dV/dr) cosθ> = <dV/dz>
        ex, ey = self._Exy(t)
        ez = self._Ez(t)
        # <x..> = -E_x - Re G ; <y..> = -E_y - Im G ; <z..> = -E_z - <dV/dz>
        self._t_records.append(t)
        self._ax_records.append(-ex - cp.real(G_acc))
        self._ay_records.append(-ey - cp.imag(G_acc))
        self._az_records.append(-ez - G_acc_z)
        if self._record_dipole:
            G_dip = self._grad_plus(u, self.ga.r)  # <r sinθ e^{iφ}> = <x>+i<y>
            self._dx_records.append(cp.real(G_dip))
            self._dy_records.append(cp.imag(G_dip))
            self._dz_records.append(self._grad_z(u, self.ga.r))  # <r cosθ> = <z>

    def finalise(self, out_dir: Path) -> None:
        if not self._t_records:
            return
        t_au = np.asarray(self._t_records, dtype=np.float64)
        ax = cp.asnumpy(cp.stack(self._ax_records)).astype(np.float64, copy=False)
        ay = cp.asnumpy(cp.stack(self._ay_records)).astype(np.float64, copy=False)
        az = cp.asnumpy(cp.stack(self._az_records)).astype(np.float64, copy=False)
        dt_au = float(t_au[1] - t_au[0]) if len(t_au) > 1 else np.nan

        omega0_au = float(self._omega0_au) if self._omega0_au is not None else np.nan
        Ip_au = float(self._Ip_au) if self._Ip_au is not None else np.nan
        Up_au = float(self._Up_au) if self._Up_au is not None else np.nan
        cutoff = Ip_au + 3.17 * Up_au if np.isfinite(Ip_au) and np.isfinite(Up_au) else np.nan

        if self._record_dipole and self._dx_records:
            dx = cp.asnumpy(cp.stack(self._dx_records)).astype(np.float64, copy=False)
            dy = cp.asnumpy(cp.stack(self._dy_records)).astype(np.float64, copy=False)
            dz = cp.asnumpy(cp.stack(self._dz_records)).astype(np.float64, copy=False)
        else:
            dx = np.array([], dtype=np.float64)
            dy = np.array([], dtype=np.float64)
            dz = np.array([], dtype=np.float64)

        np.savez(
            out_dir / "hhg_record_elliptical.npz",
            t_au=t_au,
            accel_x=ax, accel_y=ay, accel_z=az,
            dipole_x=dx, dipole_y=dy, dipole_z=dz,
            dt_au=np.array(dt_au),
            omega0_au=np.array(omega0_au),
            Ip_au=np.array(Ip_au), Up_au=np.array(Up_au),
            cutoff_omega_au=np.array(cutoff),
        )

    @property
    def records(self) -> np.ndarray:
        """(N, 3) array with columns [t, accel_x, accel_y] (backward compatible).

        The z-channel is exposed separately via :attr:`records_z` so this shape
        is unchanged for existing callers.
        """
        if not self._t_records:
            return np.empty((0, 3), dtype=np.float64)
        t_au = np.asarray(self._t_records, dtype=np.float64)
        ax = cp.asnumpy(cp.stack(self._ax_records)).astype(np.float64, copy=False)
        ay = cp.asnumpy(cp.stack(self._ay_records)).astype(np.float64, copy=False)
        return np.column_stack((t_au, ax, ay))

    @property
    def records_z(self) -> np.ndarray:
        """(N, 2) array with columns [t, accel_z]."""
        if not self._t_records:
            return np.empty((0, 2), dtype=np.float64)
        t_au = np.asarray(self._t_records, dtype=np.float64)
        az = cp.asnumpy(cp.stack(self._az_records)).astype(np.float64, copy=False)
        return np.column_stack((t_au, az))
