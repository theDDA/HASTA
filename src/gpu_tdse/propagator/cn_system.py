"""Crank-Nicolson system operators for the Qprop-Numerov radial backend."""

from __future__ import annotations

import cupy as cp

from dataclasses import dataclass

from gpu_tdse.propagator._numerov_cn_kernel import (
    cn_numerov_rt_apply,
    cn_numerov_rt_apply_c64,
    cn_numerov_rt_apply_into,
    cn_numerov_rt_apply_into_c64,
    cn_numerov_rt_apply_into_devA,
    cn_numerov_rt_apply_into_devA_c64,
    cn_numerov_rt_apply_into_devA_r0,
    cn_numerov_rt_apply_into_devA_r0_c64,
)


@dataclass
class NumerovCNWorkspace:
    """Scratch for ``cn_numerov_rt_apply_into``.

    ``out`` may be ``None`` for instances where the caller supplies the
    destination at call time (e.g. the BiCGSTAB ``matvec_into`` path rebinds
    ``out`` to the solver's destination buffer per call). Only ``du`` is
    used by the fused kernel chain in that case.
    """

    out: cp.ndarray | None
    du: cp.ndarray

    @classmethod
    def for_like(
        cls, u: cp.ndarray, *, with_out: bool = True, dtype=cp.complex128
    ) -> "NumerovCNWorkspace":
        out = cp.empty_like(u, dtype=dtype) if with_out else None
        return cls(
            out,
            cp.empty_like(u, dtype=dtype),
        )


class NumerovCNSystem:
    """Mass-multiplied Qprop-Numerov CN system."""

    def __init__(self, H):
        self.H = H
        self.rad = H.radial_operator

    def mass(self, u):
        return self.rad.apply_mass(u)

    def lhs(self, u, t_mid, A_mid, dt):
        return cn_numerov_rt_apply(self.rad, self.H, u, 0.5j * dt, A_mid, +1)

    def lhs_into(self, u, t_mid, A_mid, dt, workspace: NumerovCNWorkspace):
        return cn_numerov_rt_apply_into(
            self.rad,
            self.H,
            u,
            0.5j * dt,
            A_mid,
            +1,
            workspace.out,
            workspace.du,
        )

    def rhs(self, u, t_mid, A_mid, dt):
        return cn_numerov_rt_apply(self.rad, self.H, u, 0.5j * dt, A_mid, -1)

    def rhs_into(self, u, t_mid, A_mid, dt, workspace: NumerovCNWorkspace):
        return cn_numerov_rt_apply_into(
            self.rad,
            self.H,
            u,
            0.5j * dt,
            A_mid,
            -1,
            workspace.out,
            workspace.du,
        )

    # -- complex64 variants ------------------------------------------------
    def lhs_c64(self, u, t_mid, A_mid, dt):
        return cn_numerov_rt_apply_c64(self.rad, self.H, u, 0.5j * dt, A_mid, +1)

    def lhs_into_c64(self, u, t_mid, A_mid, dt, workspace: NumerovCNWorkspace):
        return cn_numerov_rt_apply_into_c64(
            self.rad,
            self.H,
            u,
            0.5j * dt,
            A_mid,
            +1,
            workspace.out,
            workspace.du,
        )

    def rhs_c64(self, u, t_mid, A_mid, dt):
        return cn_numerov_rt_apply_c64(self.rad, self.H, u, 0.5j * dt, A_mid, -1)

    def rhs_into_c64(self, u, t_mid, A_mid, dt, workspace: NumerovCNWorkspace):
        return cn_numerov_rt_apply_into_c64(
            self.rad,
            self.H,
            u,
            0.5j * dt,
            A_mid,
            -1,
            workspace.out,
            workspace.du,
        )

    # -- device-scalar-A variants (CUDA-graph capture) ---------------------
    def lhs_into_devA(
        self, u, A_dev, dt, workspace: NumerovCNWorkspace, *,
        field_free: bool = False,
    ):
        return cn_numerov_rt_apply_into_devA(
            self.rad, self.H, u, 0.5j * dt, A_dev, +1,
            workspace.out, workspace.du,
            field_free=field_free,
        )

    def rhs_into_devA(
        self, u, A_dev, dt, workspace: NumerovCNWorkspace, *,
        field_free: bool = False,
    ):
        return cn_numerov_rt_apply_into_devA(
            self.rad, self.H, u, 0.5j * dt, A_dev, -1,
            workspace.out, workspace.du,
            field_free=field_free,
        )

    def lhs_into_devA_c64(
        self, u, A_dev, dt, workspace: NumerovCNWorkspace, *,
        field_free: bool = False,
    ):
        return cn_numerov_rt_apply_into_devA_c64(
            self.rad, self.H, u, 0.5j * dt, A_dev, +1,
            workspace.out, workspace.du,
            field_free=field_free,
        )

    def rhs_into_devA_c64(
        self, u, A_dev, dt, workspace: NumerovCNWorkspace, *,
        field_free: bool = False,
    ):
        return cn_numerov_rt_apply_into_devA_c64(
            self.rad, self.H, u, 0.5j * dt, A_dev, -1,
            workspace.out, workspace.du,
            field_free=field_free,
        )

    def rhs_r0_into_devA(
        self, u, A_dev, dt, workspace: NumerovCNWorkspace, r0_out, *,
        field_free: bool = False,
    ):
        """RHS + warm-start initial residual in one pass (dual-output devA)."""
        return cn_numerov_rt_apply_into_devA_r0(
            self.rad, self.H, u, 0.5j * dt, A_dev, -1,
            workspace.out, r0_out, workspace.du,
            field_free=field_free,
        )

    def rhs_r0_into_devA_c64(
        self, u, A_dev, dt, workspace: NumerovCNWorkspace, r0_out, *,
        field_free: bool = False,
    ):
        """complex64 twin of :meth:`rhs_r0_into_devA`."""
        return cn_numerov_rt_apply_into_devA_r0_c64(
            self.rad, self.H, u, 0.5j * dt, A_dev, -1,
            workspace.out, r0_out, workspace.du,
            field_free=field_free,
        )

    def lhs_imag(self, u, dtau):
        pref = cp.asarray(0.5 * dtau, dtype=u.dtype)
        return self.mass(u) + pref * self.rad.apply_A_physical(u)

    def rhs_imag(self, u, dtau):
        pref = cp.asarray(0.5 * dtau, dtype=u.dtype)
        return self.mass(u) - pref * self.rad.apply_A_physical(u)


def make_cn_system(H):
    """Return the CN system for an H built around the Numerov radial operator."""
    if getattr(H, "radial_operator", None) is None:
        raise ValueError(
            "RadialHamiltonian must carry a QpropNumerovOperator radial_operator"
        )
    return NumerovCNSystem(H)
