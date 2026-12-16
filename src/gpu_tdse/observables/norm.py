"""Norm and energy observable for the TDSE driver.

Records ||psi||^2 and Re<psi|H0_phys|psi> at every record_every steps.
Uses apply_H0_physical (Hermitian field-free) — never apply_H0_absorbing —
so that the reported energy is the physical expectation value uncontaminated
by the imaginary absorber.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import cupy as cp

from gpu_tdse.observables.base import Observable
from gpu_tdse.wavefunction import Wavefunction


class NormEnergy(Observable):
    """Records norm squared and field-free energy expectation per step.

    Args:
        H: RadialHamiltonian instance (uses apply_H0_physical).
        record_every: Record every this many steps (default 1).
    """

    def __init__(self, H, record_every: int = 1) -> None:
        self.H = H
        self.record_every = record_every
        self._records: list[tuple[float, float, float]] = []

    def record(self, psi: Wavefunction, t: float, step_idx: int) -> None:
        if step_idx % self.record_every != 0:
            return
        norm2 = psi.norm() ** 2
        energy = psi.inner(self.H.apply_H0_physical(psi.array)).real
        self._records.append((t, float(norm2), float(energy)))

    def finalise(self, out_dir: Path) -> None:
        """Write norm_energy.npy with columns [t, norm^2, energy].

        Args:
            out_dir: Output directory.
        """
        if not self._records:
            return
        data = np.array(self._records, dtype=np.float64)
        np.save(out_dir / "norm_energy.npy", data)

    @property
    def records(self) -> np.ndarray:
        """Returns (N, 3) array with columns [t, norm^2, energy]."""
        return np.array(self._records, dtype=np.float64)
