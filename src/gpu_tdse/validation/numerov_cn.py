"""Harness helpers for analytic hydrogen CN-Numerov validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.linalg import eig

from gpu_tdse.validation.hydrogen import hydrogenic_energy, state_label


@dataclass(frozen=True)
class ValidationGeometry:
    name: str
    rmax: float
    Nr: int
    lmax: int
    dr: float


@dataclass(frozen=True)
class BoundEigenpair:
    n: int | None
    ell: int
    energy: float
    vector: np.ndarray


GEOMETRIES: dict[str, ValidationGeometry] = {
    "small_fast": ValidationGeometry("small_fast", 60.0, 300, 4, 0.2),
    "small_dense": ValidationGeometry("small_dense", 120.0, 600, 4, 0.2),
    "medium_dense": ValidationGeometry("medium_dense", 200.0, 1000, 5, 0.2),
    "refined": ValidationGeometry("refined", 240.0, 2400, 5, 0.1),
}


def geometry_report(names: tuple[str, ...] | list[str]) -> list[dict[str, Any]]:
    return [asdict(GEOMETRIES[name]) for name in names]


def cn_phase(energy: float, dt: float, steps: int = 1) -> complex:
    """Return the exact field-free CN eigenvalue phase."""

    q = (1.0 - 0.5j * float(dt) * float(energy)) / (
        1.0 + 0.5j * float(dt) * float(energy)
    )
    return complex(q ** int(steps))


def cn_imag_cayley_factor(energy: float, dtau: float, steps: int = 1) -> float:
    """Return the CN-Cayley imaginary-time factor for an eigenvalue."""

    g = (1.0 - 0.5 * float(dtau) * float(energy)) / (
        1.0 + 0.5 * float(dtau) * float(energy)
    )
    return float(g ** int(steps))


def bohr_frequency(energy_a: float, energy_b: float) -> float:
    return float(abs(float(energy_a) - float(energy_b)))


def build_hydrogen_numerov_hamiltonian(
    geometry: ValidationGeometry,
    *,
    physical_l: int | None = None,
    real_dtype: Any = None,
):
    """Build the required Qprop-Numerov-backed hydrogen Hamiltonian."""

    import cupy as cp

    from gpu_tdse.grid import GridRadial, GridRadialArrays
    from gpu_tdse.hamiltonian import RadialHamiltonian
    from gpu_tdse.numerov import QpropNumerovOperator

    dtype = cp.float64 if real_dtype is None else real_dtype
    if physical_l is None:
        grid = GridRadial(geometry.rmax, geometry.Nr, geometry.lmax)
    else:
        grid = GridRadial(geometry.rmax, geometry.Nr, 0, l_min=int(physical_l))
    ga = GridRadialArrays(grid, dtype)
    V_radial = -ga.r_inv
    radial = QpropNumerovOperator(ga, V_radial, coulomb_Z=1.0, V_im=None)
    H = RadialHamiltonian(
        ga,
        V_radial,
        V_im=None,
        radial_operator=radial,
    )
    return ga, H


def numerov_channel_matrices(
    radial_operator: Any, row: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Extract dense ``A_l`` and ``M_l`` matrices for one Numerov channel."""

    h0 = radial_operator.h0_phys
    mass = h0.mass
    A = dense_tridiagonal(
        _asnumpy(h0.lower[row]), _asnumpy(h0.diag[row]), _asnumpy(h0.upper[row])
    )
    M = dense_tridiagonal(
        _asnumpy(mass.lower[row]), _asnumpy(mass.diag[row]), _asnumpy(mass.upper[row])
    )
    return A, M


def dense_tridiagonal(
    lower: np.ndarray, diag: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Return a dense matrix from row-indexed tridiagonal bands."""

    diag = np.asarray(diag)
    mat = np.diag(diag.astype(np.complex128, copy=False))
    if diag.size > 1:
        mat += np.diag(np.asarray(lower)[1:].astype(np.complex128, copy=False), k=-1)
        mat += np.diag(np.asarray(upper)[:-1].astype(np.complex128, copy=False), k=1)
    return mat


def solve_generalized_spectrum(
    A: np.ndarray,
    M: np.ndarray,
    *,
    ell: int,
    max_bound: int | None = None,
) -> list[BoundEigenpair]:
    """Solve ``A v = E M v`` and return negative-energy eigenpairs."""

    vals, vecs = eig(A, M, check_finite=False)
    order = np.argsort(vals.real)
    pairs: list[BoundEigenpair] = []
    for idx in order:
        if abs(vals[idx].imag) > 1e-9:
            continue
        energy = float(vals[idx].real)
        if energy >= 0.0:
            continue
        pairs.append(BoundEigenpair(None, int(ell), energy, vecs[:, idx].copy()))
        if max_bound is not None and len(pairs) >= int(max_bound):
            break
    return pairs


def expected_bound_state_rows(max_n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n in range(1, int(max_n) + 1):
        for ell in range(n):
            rows.append(
                {
                    "n": n,
                    "l": ell,
                    "label": state_label(n, ell),
                    "analytic_energy": hydrogenic_energy(n),
                }
            )
    return rows


def bicgstab_stats_gate(stats: dict[str, Any]) -> bool:
    """Return whether recorded CN stats satisfy the no-failure gate."""

    return (
        int(stats.get("n_failures", 0)) == 0
        and int(stats.get("n_nan_detected", 0)) == 0
    )


def report_skeleton(tier: str, max_n: int) -> dict[str, Any]:
    """Initialize a hydrogen-validation result report."""

    return {
        "tier": tier,
        "max_n": int(max_n),
        "grid_backend_config": {},
        "analytic_state_metrics": [],
        "numerov_operator_metrics": [],
        "generalized_spectrum_metrics": [],
        "cn_propagation_metrics": [],
        "bicgstab_stats": {},
        "gates": [],
    }


def _asnumpy(arr: Any) -> np.ndarray:
    if hasattr(arr, "get"):
        return arr.get()
    return np.asarray(arr)
