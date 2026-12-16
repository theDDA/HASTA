"""Crank-Nicolson system for the elliptical (multi-m) Qprop-Numerov operator.

Sibling of :class:`gpu_tdse.propagator.cn_system.NumerovCNSystem` for the
elliptical xy-plane path. The *linear* production system applies
``M2·u ± 0.5j·dt·M2·H0(u)`` via a single fused RawKernel; here the same
mass-multiplied CN form is assembled operator-wise out of the already-
validated multi-m operator pieces — no new CUDA kernel.

Mass-matrix handling is **Form A**, matching the validated linear
``NumerovCNSystem``: mass-premultiply the FULL Hamiltonian
``H = H0(incl. IAP) + H_dip``, so the CN operators are

    lhs(u) = (M2 + pref·M2·H)·u
    rhs(u) = (M2 - pref·M2·H)·u            with pref = 0.5j·dt.

This is NOT "Form B" (``M2·u + pref·(A_abs·u + H_dip·u)``, i.e. mass-premultiply
H0 only and leave the dipole un-mass-weighted). Form A is required because the
M2-weighted inner product ``⟨ψ|M2|ψ⟩`` is the physical norm of the compact
Numerov discretisation; Form B leaks that norm at O(h²) under a CN step. The
``test_cn_elliptical_correctness`` gate G1 is built to fail for Form B.

The block-diagonal ``(M2 + pref·A_abs)`` preconditioner
(:class:`gpu_tdse.propagator.precond_tridiag.NumerovCNPreconditioner`) carries
over unchanged: it reads the operator's ``(NLM, Nr)`` H0/mass bands directly and
produces one tridiagonal block per ``(l, m)`` channel. The dipole is
off-diagonal in ``(l, m)`` and is deliberately *not* in the preconditioner.
"""

from __future__ import annotations

import cupy as cp

from gpu_tdse.propagator.bicgstab import (
    BiCGSTABInfo,
    BiCGSTABWorkspace,
    bicgstab_solve,
)
from gpu_tdse.propagator.precond_tridiag import (
    NumerovCNPreconditioner,
    make_cn_preconditioner,
)
from gpu_tdse.propagator._numerov_cn_elliptical_kernel import (
    build_elliptical_dipole_tables,
    cn_numerov_elliptical_rt_apply,
    cn_numerov_elliptical_rt_apply_c64,
    cn_numerov_elliptical_rt_apply_into,
    cn_numerov_elliptical_rt_apply_into_c64,
    cn_numerov_elliptical_rt_apply_into_devF,
    cn_numerov_elliptical_rt_apply_into_devF_c64,
    cn_numerov_elliptical_rt_apply_into_devF_r0,
    cn_numerov_elliptical_rt_apply_into_devF_r0_c64,
)


class EllipticalNumerovCNSystem:
    """Mass-multiplied (Form A) CN system for the elliptical multi-m operator.

    One clear responsibility: given the :class:`EllipticalRadialHamiltonian`
    ``H`` and a real-time step, expose the Form-A ``lhs``/``rhs`` matvecs, a
    matching block-diagonal preconditioner builder, and a single ``step`` that
    drives ``bicgstab_solve``.

    All matvecs are GPU-resident complex128 and take ONE midpoint field value
    ``(A_x, A_y)`` (the linear production midpoint convention).
    """

    def __init__(self, H, *, absorbing: bool = True, fused: bool = True) -> None:
        if getattr(H, "radial_operator", None) is None:
            raise ValueError(
                "EllipticalNumerovCNSystem requires H.radial_operator "
                "(QpropNumerovOperatorMultiM)"
            )
        self.H = H
        self.rad = H.radial_operator
        self.absorbing = bool(absorbing)
        # Fused single-pass RawKernel CN matvec (production path). The
        # operator-wise assembly (``fused=False``) stays available as the
        # bit-equality reference. The fused path requires the IAP-on-the-fly
        # contract (``A_abs`` band matvec), which mirrors the validated linear
        # ``NumerovCNSystem`` fused kernel; it is mathematically identical to
        # the operator-wise ``mass(apply_h0_absorbing(u))`` band round-trip.
        self.fused = bool(fused)
        self._dip_tables = None
        if self.fused:
            self._dip_tables = build_elliptical_dipole_tables(
                int(H.ga.grid.lmax)
            )
        # Persistent matvec scratch (du = D1·u), sized lazily to the (NLM, Nr)
        # state shape and reused across every matvec of every step. Replaces
        # the per-call ``cp.empty_like`` allocations in the allocating
        # ``cn_numerov_elliptical_rt_apply``.
        self._scratch_shape: tuple[int, int] | None = None
        self._du_scratch: cp.ndarray | None = None

    # -- Hamiltonian and CN matvecs (Form A) -------------------------------

    def mass(self, u: cp.ndarray) -> cp.ndarray:
        return self.rad.apply_mass(u)

    def apply_H(self, u: cp.ndarray, A_x: float, A_y: float) -> cp.ndarray:
        """Full real-time H applied to u: H0(+IAP if absorbing) + H_dip
        (elliptical Δm=±1 xy coupling)."""
        h0 = (
            self.rad.apply_h0_absorbing(u)
            if self.absorbing
            else self.rad.apply_h0_physical(u)
        )
        return h0 + self.H.apply_H_dip_only_cpu(u, A_x, A_y)

    def lhs(self, u: cp.ndarray, A_x: float, A_y: float, dt: float) -> cp.ndarray:
        """Form A: ``(M2 + pref·M2·H)·u`` with ``pref = 0.5j·dt``.

        Uses the fused single-pass RawKernel when ``self.fused`` (production);
        falls back to the operator-wise assembly (the bit-equality reference)
        otherwise. The fused kernel folds the IAP ``-i V_im`` on the fly only
        when ``self.absorbing`` (matching ``apply_h0_absorbing``); with
        ``absorbing=False`` it skips it (matching ``apply_h0_physical``).
        """
        pref = 0.5j * dt
        if self.fused:
            return cn_numerov_elliptical_rt_apply(
                self.rad, self._dip_tables, u, pref, A_x, A_y, +1,
                apply_iap=self.absorbing,
            )
        return self.mass(u) + pref * self.mass(self.apply_H(u, A_x, A_y))

    def rhs(self, u: cp.ndarray, A_x: float, A_y: float, dt: float) -> cp.ndarray:
        """Form A: ``(M2 - pref·M2·H)·u`` with ``pref = 0.5j·dt``."""
        pref = 0.5j * dt
        if self.fused:
            return cn_numerov_elliptical_rt_apply(
                self.rad, self._dip_tables, u, pref, A_x, A_y, -1,
                apply_iap=self.absorbing,
            )
        return self.mass(u) - pref * self.mass(self.apply_H(u, A_x, A_y))

    # -- allocation-free matvecs (Form A, into preallocated out) -----------

    def _ensure_scratch(self, like: cp.ndarray) -> None:
        shape = tuple(like.shape)
        if self._scratch_shape != shape:
            self._du_scratch = cp.empty(shape, dtype=cp.complex128)
            self._scratch_shape = shape

    def lhs_into(
        self, u: cp.ndarray, out: cp.ndarray, A_x: float, A_y: float, dt: float,
    ) -> cp.ndarray:
        """Form-A ``(M2 + pref·M2·H)·u`` written into ``out`` (no allocation).

        Fused path only; uses the persistent ``du`` scratch. Falls back
        to the allocating ``lhs`` (then copy) when ``not self.fused``.
        """
        if not self.fused:
            out[...] = self.lhs(u, A_x, A_y, dt)
            return out
        self._ensure_scratch(u)
        return cn_numerov_elliptical_rt_apply_into(
            self.rad, self._dip_tables, u, 0.5j * dt, A_x, A_y, +1, out,
            self._du_scratch, apply_iap=self.absorbing,
        )

    def rhs_into(
        self, u: cp.ndarray, out: cp.ndarray, A_x: float, A_y: float, dt: float,
    ) -> cp.ndarray:
        """Form-A ``(M2 - pref·M2·H)·u`` written into ``out`` (no allocation)."""
        if not self.fused:
            out[...] = self.rhs(u, A_x, A_y, dt)
            return out
        self._ensure_scratch(u)
        return cn_numerov_elliptical_rt_apply_into(
            self.rad, self._dip_tables, u, 0.5j * dt, A_x, A_y, -1, out,
            self._du_scratch, apply_iap=self.absorbing,
        )

    # -- device-field matvecs (CUDA-graph capture) --------------------------

    def lhs_into_devF(
        self, u: cp.ndarray, field_dev: cp.ndarray, dt: float, out: cp.ndarray,
        *, field_free: bool = False,
    ) -> cp.ndarray:
        """Form-A LHS ``(M2 + pref·M2·H)·u`` into ``out``, reading ``(|A|, eta)``
        from the device buffer ``field_dev`` (capture-safe). Fused path
        only; uses the persistent ``du`` scratch. ``field_free=True``
        (exact-zero-field steps only) skips the D1 solve and the dipole
        gathers — see the devF kernel wrapper."""
        if not self.fused:
            raise RuntimeError("lhs_into_devF requires the fused kernel path")
        self._ensure_scratch(u)
        return cn_numerov_elliptical_rt_apply_into_devF(
            self.rad, self._dip_tables, u, field_dev, 0.5j * dt, +1, out,
            self._du_scratch, apply_iap=self.absorbing, field_free=field_free,
        )

    def rhs_into_devF(
        self, u: cp.ndarray, field_dev: cp.ndarray, dt: float, out: cp.ndarray,
        *, field_free: bool = False,
    ) -> cp.ndarray:
        """Form-A RHS ``(M2 - pref·M2·H)·u`` into ``out`` (device field)."""
        if not self.fused:
            raise RuntimeError("rhs_into_devF requires the fused kernel path")
        self._ensure_scratch(u)
        return cn_numerov_elliptical_rt_apply_into_devF(
            self.rad, self._dip_tables, u, field_dev, 0.5j * dt, -1, out,
            self._du_scratch, apply_iap=self.absorbing, field_free=field_free,
        )

    def rhs_r0_into_devF(
        self, u: cp.ndarray, field_dev: cp.ndarray, dt: float, out: cp.ndarray,
        r0_out: cp.ndarray, *, field_free: bool = False,
    ) -> cp.ndarray:
        """Form-A RHS + warm-start initial residual in one pass (devF)."""
        if not self.fused:
            raise RuntimeError("rhs_r0_into_devF requires the fused kernel path")
        self._ensure_scratch(u)
        return cn_numerov_elliptical_rt_apply_into_devF_r0(
            self.rad, self._dip_tables, u, field_dev, 0.5j * dt, -1, out,
            r0_out, self._du_scratch,
            apply_iap=self.absorbing, field_free=field_free,
        )

    def rhs_r0_into_devF_c64(
        self, u, field_dev, dt, out, r0_out, du_scratch,
        *, field_free: bool = False,
    ):
        """c64 Form-A RHS + warm-start initial residual in one pass (devF)."""
        return cn_numerov_elliptical_rt_apply_into_devF_r0_c64(
            self.rad, self._dip_tables, u, field_dev, 0.5j * dt, -1, out,
            r0_out, du_scratch,
            apply_iap=self.absorbing, field_free=field_free,
        )

    # -- complex64 matvecs (mixed precision) --------------------------------

    def lhs_c64(self, u, A_x, A_y, dt):
        """complex64 Form-A LHS ``(M2 + pref·M2·H)·u`` (allocating)."""
        return cn_numerov_elliptical_rt_apply_c64(
            self.rad, self._dip_tables, u, 0.5j * dt, A_x, A_y, +1,
            apply_iap=self.absorbing,
        )

    def rhs_c64(self, u, A_x, A_y, dt):
        """complex64 Form-A RHS ``(M2 - pref·M2·H)·u`` (allocating)."""
        return cn_numerov_elliptical_rt_apply_c64(
            self.rad, self._dip_tables, u, 0.5j * dt, A_x, A_y, -1,
            apply_iap=self.absorbing,
        )

    def lhs_into_c64(self, u, out, A_x, A_y, dt, du_scratch):
        """complex64 Form-A LHS into ``out`` (caller-owned c64 scratch)."""
        return cn_numerov_elliptical_rt_apply_into_c64(
            self.rad, self._dip_tables, u, 0.5j * dt, A_x, A_y, +1, out,
            du_scratch, apply_iap=self.absorbing,
        )

    def rhs_into_c64(self, u, out, A_x, A_y, dt, du_scratch):
        """complex64 Form-A RHS into ``out`` (caller-owned c64 scratch)."""
        return cn_numerov_elliptical_rt_apply_into_c64(
            self.rad, self._dip_tables, u, 0.5j * dt, A_x, A_y, -1, out,
            du_scratch, apply_iap=self.absorbing,
        )

    def lhs_into_devF_c64(
        self, u, field_dev, dt, out, du_scratch, *, field_free: bool = False,
    ):
        """c64 Form-A LHS into ``out``, ``(|A|, eta)`` from a float32 device
        register (capture-safe; caller-owned persistent c64 scratch)."""
        return cn_numerov_elliptical_rt_apply_into_devF_c64(
            self.rad, self._dip_tables, u, field_dev, 0.5j * dt, +1, out,
            du_scratch, apply_iap=self.absorbing, field_free=field_free,
        )

    def rhs_into_devF_c64(
        self, u, field_dev, dt, out, du_scratch, *, field_free: bool = False,
    ):
        """c64 Form-A RHS into ``out`` (float32 device field register)."""
        return cn_numerov_elliptical_rt_apply_into_devF_c64(
            self.rad, self._dip_tables, u, field_dev, 0.5j * dt, -1, out,
            du_scratch, apply_iap=self.absorbing, field_free=field_free,
        )

    # -- preconditioner ----------------------------------------------------

    def make_preconditioner(self, dt: float, *, c64: bool = True):
        """Block-diagonal ``(M2 + pref·A_abs)`` preconditioner (no dipole).

        cuSPARSE batched tridiagonal solves: ``cgtsv2`` on a complex64 scratch
        by default (``c64=True``, the ``--precond-c64`` knob), exact ``zgtsv2``
        otherwise; see :func:`make_cn_preconditioner`. (The factor-once
        batched-Thomas backend was removed as measurably slower than
        cuSPARSE at production shapes.)
        """
        pref = 0.5j * dt
        return make_cn_preconditioner(
            self.rad, pref, absorbing=self.absorbing, c64=c64
        )

    # -- one CN step -------------------------------------------------------

    def step(
        self,
        psi: cp.ndarray,
        A_x: float,
        A_y: float,
        dt: float,
        *,
        precond: NumerovCNPreconditioner | None = None,
        workspace: BiCGSTABWorkspace | None = None,
        tol: float = 1e-10,
        maxiter: int = 200,
        sync_batch_K: int = 1,
    ) -> tuple[cp.ndarray, BiCGSTABInfo]:
        """One Form-A CN step at midpoint field ``(A_x, A_y)``.

        Solves ``lhs(psi_new) = rhs(psi_old)`` with BiCGSTAB warm-started at
        ``psi_old``. Returns ``(psi_new, info)``.
        """
        psi = psi.astype(cp.complex128, copy=False)
        if precond is None:
            precond = self.make_preconditioner(dt)

        # Build b into the workspace's persistent b-slot when available (the
        # elliptical path previously allocated b fresh every step); fall back to
        # a fresh allocation when no workspace / no b_buf is supplied.
        b_buf = getattr(workspace, "b_buf", None) if workspace is not None else None
        if b_buf is not None and tuple(b_buf.shape) == tuple(psi.shape):
            b = self.rhs_into(psi, b_buf, A_x, A_y, dt)
        else:
            b = self.rhs(psi, A_x, A_y, dt)

        def matvec(v: cp.ndarray) -> cp.ndarray:
            return self.lhs(v, A_x, A_y, dt)

        def matvec_into(src: cp.ndarray, dst: cp.ndarray) -> cp.ndarray:
            return self.lhs_into(src, dst, A_x, A_y, dt)

        # precond exposes apply_into (NumerovCNPreconditioner); use it to
        # avoid the per-call
        # allocate-then-copy that plain `dst[...] = precond(src)` incurs.
        precond_into = getattr(precond, "apply_into", None)

        x, info = bicgstab_solve(
            matvec,
            precond.apply,
            b,
            psi,
            tol=tol,
            maxiter=maxiter,
            sync_batch_K=sync_batch_K,
            workspace=workspace,
            matvec_into=matvec_into,
            precond_into=precond_into,
            precond_inplace=getattr(precond, "solve_inplace", None),
        )
        return x, info


def make_elliptical_cn_system(H, *, absorbing: bool = True):
    """Return the elliptical CN system for an ``EllipticalRadialHamiltonian``."""
    return EllipticalNumerovCNSystem(H, absorbing=absorbing)
