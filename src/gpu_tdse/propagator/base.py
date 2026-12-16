"""Abstract base class for TDSE propagators.

All propagators share the same interface so the driver, observables, and
post-passes are propagator-agnostic. The linear CN-BiCGSTAB (default), the
elliptical CN-BiCGSTAB both plug in behind this interface.

Key contract: A_t in step() is a real scalar (midpoint vector potential),
NOT a callable. The driver (driver.py) evaluates A_t_func(t + dt/2) and
passes the scalar here. Propagators never import pulses.py.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import cupy as cp


class Propagator(ABC):
    """Abstract propagator interface for real-time and imaginary-time TDSE steps."""

    @abstractmethod
    def step(self, u: cp.ndarray, t: float, dt: float, A_t: float) -> cp.ndarray:
        """Apply one real-time step from t to t+dt.

        Args:
            u: Wavefunction array, shape (lmax+1, Nr), complex.
            t: Current time (start of step).
            dt: Time step size.
            A_t: Vector potential at the midpoint t + dt/2 (real scalar).
                 The driver evaluates the pulse and supplies this value.

        Returns:
            Updated wavefunction array of same shape.
        """

    @abstractmethod
    def step_imag(self, u: cp.ndarray, dt: float) -> cp.ndarray:
        """Apply one imaginary-time step for ground-state search.

        Internally uses H.apply_H0_physical (Hermitian, no IAP, no laser).
        Per-step renormalisation is the orchestrator's responsibility.

        Args:
            u: Wavefunction array, shape (lmax+1, Nr), complex.
            dt: Imaginary-time step size (positive real number).

        Returns:
            Updated wavefunction array (un-normalised).
        """

    @abstractmethod
    def name(self) -> str:
        """Short identifier string for logging, e.g. 'cn-bicgstab-dt0.0500-tol1e-10-K1'."""

    @property
    def uses_vector_fields(self) -> bool:
        """Whether the driver should call ``step_vector(u, t, dt, A_x_left, A_y_left,
        A_x_mid, A_y_mid)`` with the two (A_x,A_y) field samples at t and t+dt/2.
        xy-plane elliptical propagators opt in (the field is a vector, not a scalar)."""
        return False
