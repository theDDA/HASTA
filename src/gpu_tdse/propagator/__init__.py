"""Propagator implementations for the radial SAE-TDSE solver."""

from gpu_tdse.propagator.base import Propagator
from gpu_tdse.propagator.bicgstab import (
    BiCGSTABInfo,
    BiCGSTABWorkspace,
    bicgstab_solve,
)
from gpu_tdse.propagator.crank_nicolson import (
    CrankNicolsonBiCGSTABPropagator,
    cn_lhs_apply,
    cn_lhs_apply_imag,
    cn_rhs_build,
    cn_rhs_build_imag,
)
from gpu_tdse.propagator.precond_tridiag import (
    NumerovCNPreconditioner,
    TriDiagonalPreconditioner,
)

__all__ = [
    "Propagator",
    "BiCGSTABInfo",
    "BiCGSTABWorkspace",
    "bicgstab_solve",
    "CrankNicolsonBiCGSTABPropagator",
    "cn_lhs_apply",
    "cn_lhs_apply_imag",
    "cn_rhs_build",
    "cn_rhs_build_imag",
    "NumerovCNPreconditioner",
    "TriDiagonalPreconditioner",
]
