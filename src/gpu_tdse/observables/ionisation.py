"""Ionisation yield observable.

Tracks norm depletion as a proxy for ionisation probability when IAP is active.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np

from gpu_tdse.observables.base import Observable
from gpu_tdse.wavefunction import Wavefunction


class IonisationYield(Observable):
    """Records ionisation yield = 1 - ||psi||^2 at each step.

    Args:
        record_every: Record every this many steps (default 1).
    """

    def __init__(self, record_every: int = 1) -> None:
        self.record_every = record_every
        self._records: list[tuple[float, float]] = []

    def record(self, psi: Wavefunction, t: float, step_idx: int) -> None:
        if step_idx % self.record_every != 0:
            return
        yield_ = 1.0 - psi.norm() ** 2
        self._records.append((t, float(yield_)))

    def finalise(self, out_dir: Path) -> None:
        if not self._records:
            return
        data = np.array(self._records, dtype=np.float64)
        np.save(out_dir / "ionisation_yield.npy", data)

    @property
    def records(self) -> np.ndarray:
        return np.array(self._records, dtype=np.float64)
