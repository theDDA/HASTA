"""Analytic hydrogen reference utilities on the repo radial grid."""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Any

import numpy as np
from scipy.special import eval_genlaguerre, gammaln


@dataclass(frozen=True)
class OffsetRadialGrid:
    """Minimal CPU grid with the repo offset convention."""

    rmax: float
    Nr: int

    @property
    def dr(self) -> float:
        return self.rmax / self.Nr

    @property
    def r(self) -> np.ndarray:
        return np.arange(1, self.Nr + 1, dtype=np.float64) * self.dr


def hydrogenic_energy(n: int, Z: float = 1.0) -> float:
    """Return the exact hydrogenic bound-state energy."""

    _validate_quantum_numbers(n, 0)
    return -(float(Z) ** 2) / (2.0 * int(n) ** 2)


def hydrogenic_reduced_u(
    ga: Any,
    n: int,
    ell: int,
    Z: float = 1.0,
    *,
    normalize: bool = True,
) -> Any:
    """Return ``u_nl(r) = r R_nl(r)`` on an offset grid.

    The returned array uses the same backend as ``ga.r`` when ``ga.r`` is a
    CuPy array; otherwise it is a NumPy array. Normalization uses the repo
    convention ``sum_j |u(r_j)|^2 dr = 1``.
    """

    _validate_quantum_numbers(n, ell)
    r = _radial_points_np(ga)
    rho = 2.0 * float(Z) * r / float(n)
    log_norm = 1.5 * np.log(2.0 * float(Z) / float(n))
    log_norm += 0.5 * (gammaln(n - ell) - np.log(2.0 * n) - gammaln(n + ell + 1))
    radial = (
        np.exp(log_norm)
        * np.exp(-0.5 * rho)
        * np.power(rho, ell)
        * eval_genlaguerre(n - ell - 1, 2 * ell + 1, rho)
    )
    u = r * radial
    if normalize:
        u = normalize_weighted(u, radial_dr(ga))
    return _to_grid_backend(u, ga)


def weighted_norm(u: Any, dr: float) -> float:
    """Return ``sqrt(sum |u|^2 dr)`` for one or more radial channels."""

    arr = _asnumpy(u)
    return float(np.sqrt(np.sum(np.abs(arr) ** 2) * float(dr)))


def normalize_weighted(u: Any, dr: float) -> np.ndarray:
    """Normalize an array in the repo ``dr`` norm."""

    arr = _asnumpy(u).astype(np.complex128 if np.iscomplexobj(u) else np.float64)
    norm = weighted_norm(arr, dr)
    if norm == 0.0:
        raise ValueError("cannot normalize a zero vector")
    return arr / norm


def weighted_overlap(a: Any, b: Any, dr: float) -> complex:
    """Return ``<a|b> dr`` using flattened channel/radial arrays."""

    aa = _asnumpy(a).reshape(-1)
    bb = _asnumpy(b).reshape(-1)
    if aa.shape != bb.shape:
        raise ValueError(f"shape mismatch: {aa.shape} != {bb.shape}")
    return complex(np.vdot(aa, bb) * float(dr))


def fidelity(a: Any, b: Any, dr: float) -> float:
    """Return normalized state fidelity in the ``dr`` norm."""

    na = weighted_norm(a, dr)
    nb = weighted_norm(b, dr)
    if na == 0.0 or nb == 0.0:
        return 0.0
    ov = weighted_overlap(a, b, dr) / (na * nb)
    return float(abs(ov) ** 2)


def phase_align(reference: Any, candidate: Any, dr: float) -> np.ndarray:
    """Rotate ``candidate`` by the phase that maximizes overlap with reference."""

    ref = _asnumpy(reference)
    cand = _asnumpy(candidate)
    ov = weighted_overlap(ref, cand, dr)
    if ov == 0.0:
        return cand
    return cand * np.exp(-1j * np.angle(ov))


def phase_aligned_error(reference: Any, candidate: Any, dr: float) -> float:
    """Return relative ``dr``-norm error after global phase alignment."""

    ref = _asnumpy(reference)
    aligned = phase_align(reference, candidate, dr)
    denom = weighted_norm(ref, dr)
    if denom == 0.0:
        raise ValueError("reference has zero norm")
    return weighted_norm(aligned - ref, dr) / denom


def radial_node_count(u: Any, *, relative_zero: float = 1e-10) -> int:
    """Count radial nodes from robust sign changes."""

    arr = np.real_if_close(_asnumpy(u).reshape(-1), tol=1000).real
    if arr.size == 0:
        return 0
    threshold = float(relative_zero) * float(np.max(np.abs(arr)))
    signs = np.sign(arr[np.abs(arr) > threshold])
    if signs.size < 2:
        return 0
    return int(np.count_nonzero(signs[1:] * signs[:-1] < 0.0))


def radial_dr(ga: Any) -> float:
    """Return the radial spacing for supported grid-like objects."""

    if hasattr(ga, "dr"):
        return float(ga.dr)
    grid = getattr(ga, "grid", ga)
    if hasattr(grid, "rmax") and hasattr(grid, "Nr"):
        return float(grid.rmax) / int(grid.Nr)
    raise TypeError("grid object must expose dr or grid/rmax/Nr")


def analytic_state_table(max_n: int) -> list[dict[str, int | float | str]]:
    """Return expected hydrogen labels, energies, and node counts."""

    rows: list[dict[str, int | float | str]] = []
    for n in range(1, int(max_n) + 1):
        for ell in range(n):
            rows.append(
                {
                    "n": n,
                    "l": ell,
                    "label": state_label(n, ell),
                    "energy": hydrogenic_energy(n),
                    "nodes": n - ell - 1,
                }
            )
    return rows


def state_label(n: int, ell: int) -> str:
    letters = "spdfghiklmnoqrtuvwxyz"
    suffix = letters[ell] if ell < len(letters) else f"l{ell}"
    return f"{n}{suffix}"


def radial_normalization_constant(n: int, ell: int, Z: float = 1.0) -> float:
    """Return the continuum normalization constant for ``R_nl``."""

    _validate_quantum_numbers(n, ell)
    num = (2.0 * float(Z) / float(n)) ** 3 * factorial(n - ell - 1)
    den = 2.0 * n * factorial(n + ell)
    return float(np.sqrt(num / den))


def _validate_quantum_numbers(n: int, ell: int) -> None:
    if int(n) < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if int(ell) < 0 or int(ell) >= int(n):
        raise ValueError(f"ell must satisfy 0 <= ell < n, got n={n}, ell={ell}")


def _radial_points_np(ga: Any) -> np.ndarray:
    if hasattr(ga, "r"):
        return _asnumpy(ga.r).astype(np.float64, copy=False)
    grid = getattr(ga, "grid", ga)
    if hasattr(grid, "rmax") and hasattr(grid, "Nr"):
        return OffsetRadialGrid(float(grid.rmax), int(grid.Nr)).r
    raise TypeError("grid object must expose r or rmax/Nr")


def _asnumpy(arr: Any) -> np.ndarray:
    if hasattr(arr, "get"):
        return arr.get()
    return np.asarray(arr)


def _to_grid_backend(arr: np.ndarray, ga: Any) -> Any:
    r = getattr(ga, "r", None)
    if r is not None and hasattr(r, "get"):
        import cupy as cp

        return cp.asarray(arr)
    return arr
