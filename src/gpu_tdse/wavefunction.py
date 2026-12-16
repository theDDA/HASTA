"""Wavefunction container for the radial SAE-TDSE solver.

Wraps the reduced radial wavefunction u_lm(r) = r * R_lm(r) as a
complex CuPy array of shape (n_ang, Nr), where n_ang = lmax+1 on the
linear (single-m) path or n_ang = (lmax+1)**2 on the multi-m path.
The norm integral uses the rectangle rule:
||u||^2 = sum_{lm,j} |u_lm(r_j)|^2 * dr.
"""

from __future__ import annotations
import cupy as cp
from gpu_tdse.grid import GridRadialArrays


class Wavefunction:
    """Container for the reduced partial-wave wavefunction u_lm(r).

    Attributes:
        array: CuPy array of shape (n_ang, Nr), complex dtype, where
            n_ang = lmax+1 on the linear (single-m) path or
            n_ang = (lmax+1)**2 on the multi-m path.
        ga: GridRadialArrays providing grid metadata.
    """

    def __init__(self, array: cp.ndarray, ga: GridRadialArrays) -> None:
        n_ang = (
            ga.nlm_total
            if getattr(ga, "is_multi_m", False)
            else (ga.grid.lmax + 1)
        )
        expected = (n_ang, ga.grid.Nr)
        if array.shape != expected:
            raise ValueError(f"array shape {array.shape} != expected {expected}")
        self.array = array
        self.ga = ga

    @classmethod
    def zero(cls, ga: GridRadialArrays, complex_dtype) -> "Wavefunction":
        """Create a zero-initialised Wavefunction.

        Args:
            ga: GridRadialArrays instance.
            complex_dtype: CuPy complex dtype (cp.complex64 or cp.complex128).

        Returns:
            Zero-initialised Wavefunction.
        """
        n_ang = (
            ga.nlm_total
            if getattr(ga, "is_multi_m", False)
            else (ga.grid.lmax + 1)
        )
        arr = cp.zeros((n_ang, ga.grid.Nr), dtype=complex_dtype)
        return cls(arr, ga)

    @classmethod
    def from_array(cls, arr: cp.ndarray, ga: GridRadialArrays) -> "Wavefunction":
        """Wrap an existing array (validates shape).

        Args:
            arr: CuPy array of shape (n_ang, Nr), where n_ang = lmax+1
                on the linear (single-m) path or n_ang = (lmax+1)**2
                on the multi-m path.
            ga: GridRadialArrays instance.

        Returns:
            Wavefunction wrapping arr.
        """
        return cls(arr, ga)

    def norm(self) -> float:
        """L2 norm: sqrt(sum_{l,j} |u_l(r_j)|^2 * dr).

        Returns:
            Real non-negative float.
        """
        return float(cp.sqrt(cp.sum(cp.abs(self.array) ** 2) * self.ga.dr).real)

    def normalise(self) -> None:
        """Normalise in-place without copying the norm scalar to host."""
        norm2 = cp.sum(cp.abs(self.array) ** 2) * self.ga.dr
        n = cp.sqrt(norm2).real
        self.array = cp.where(n > 0, self.array / n, self.array)

    def inner(self, v: cp.ndarray) -> complex:
        """Inner product <self | v> = sum_{lm,j} conj(u_lm(j)) * v_lm(j) * dr.

        Args:
            v: CuPy array of shape (n_ang, Nr), where n_ang = lmax+1 on
                the linear (single-m) path or n_ang = (lmax+1)**2 on the
                multi-m path.

        Returns:
            Complex scalar.
        """
        return complex(cp.sum(cp.conj(self.array) * v) * self.ga.dr)

    def copy(self) -> "Wavefunction":
        """Return a deep copy."""
        return Wavefunction(self.array.copy(), self.ga)

    def __add__(self, other: "Wavefunction") -> "Wavefunction":
        return Wavefunction(self.array + other.array, self.ga)

    def __sub__(self, other: "Wavefunction") -> "Wavefunction":
        return Wavefunction(self.array - other.array, self.ga)

    def __mul__(self, scalar) -> "Wavefunction":
        return Wavefunction(self.array * scalar, self.ga)

    def __rmul__(self, scalar) -> "Wavefunction":
        return Wavefunction(scalar * self.array, self.ga)
