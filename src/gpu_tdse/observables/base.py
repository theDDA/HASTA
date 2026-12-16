"""Abstract base class for TDSE observables.

Each observable accumulates a time series via record() called by the Driver
per step, then writes output files via finalise().
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path

from gpu_tdse.wavefunction import Wavefunction


class Observable(ABC):
    """Abstract observable interface."""

    @abstractmethod
    def record(self, psi: Wavefunction, t: float, step_idx: int) -> None:
        """Accumulate one time sample.

        Args:
            psi: Current wavefunction.
            t: Current time (end of step).
            step_idx: Step number (1-based).
        """

    @abstractmethod
    def finalise(self, out_dir: Path) -> None:
        """Write accumulated data to out_dir.

        Args:
            out_dir: Output directory (must already exist).
        """
