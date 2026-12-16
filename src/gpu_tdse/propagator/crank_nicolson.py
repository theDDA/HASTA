"""Crank-Nicolson matrix-free operators and the Route B propagator.

The implicit Crank-Nicolson step ``(M + i*dt/2 * M H) psi_new = (M - i*dt/2 * M H) psi``
is solved by preconditioned BiCGSTAB with the factor-once tridiagonal
block-diagonal preconditioner in :mod:`gpu_tdse.propagator.precond_tridiag`.

The plan keeps a clean separation:

- ``cn_lhs_apply`` / ``cn_rhs_build``: matrix-free CN operator for real time.
- ``cn_lhs_apply_imag`` / ``cn_rhs_build_imag``: field-free Hermitian ITP.
- ``CrankNicolsonBiCGSTABPropagator``: drop-in :class:`Propagator` with lazy
  preconditioner construction (real and imag bases keyed independently),
  fixed-``dt`` contract, complex64 warning + tol clamp, full iteration
  audit, warm-start cache management.

References
----------
NVIDIA "Incomplete-LU and Cholesky Preconditioned Iterative Methods"
whitepaper, Algorithm 2.
"""

from __future__ import annotations

import warnings
from typing import Optional

import cupy as cp

from gpu_tdse.propagator.base import Propagator
from gpu_tdse.propagator.bicgstab import (
    BiCGSTABInfo,
    BiCGSTABWorkspace,
    bicgstab_solve,
)
from gpu_tdse.propagator.cn_system import NumerovCNWorkspace, make_cn_system
from gpu_tdse.propagator.precond_tridiag import (
    NumerovCNPreconditioner,
    make_cn_preconditioner,
    make_cn_preconditioner_c64,
    precond_c64_enabled,
)

# ----------------------------------------------------------------------------
# Matrix-free Crank-Nicolson operators
# ----------------------------------------------------------------------------


def cn_lhs_apply(
    u: cp.ndarray,
    H,
    t_mid: float,
    A_mid: float,
    dt: float,
) -> cp.ndarray:
    """Return ``(I + i*dt/2 * H(t_mid, A_mid)) u`` (matrix-free)."""
    return make_cn_system(H).lhs(u, t_mid, A_mid, dt)


def cn_rhs_build(
    u: cp.ndarray,
    H,
    t_mid: float,
    A_mid: float,
    dt: float,
) -> cp.ndarray:
    """Return ``(I - i*dt/2 * H(t_mid, A_mid)) u`` (matrix-free)."""
    return make_cn_system(H).rhs(u, t_mid, A_mid, dt)


def cn_lhs_apply_imag(u: cp.ndarray, H, dt_imag: float) -> cp.ndarray:
    """Return ``(I + dt_imag/2 * H0_phys) u`` (field-free, Hermitian)."""
    return make_cn_system(H).lhs_imag(u, dt_imag)


def cn_rhs_build_imag(u: cp.ndarray, H, dt_imag: float) -> cp.ndarray:
    """Return ``(I - dt_imag/2 * H0_phys) u`` (field-free, Hermitian)."""
    return make_cn_system(H).rhs_imag(u, dt_imag)


# ----------------------------------------------------------------------------
# Propagator
# ----------------------------------------------------------------------------


class CrankNicolsonBiCGSTABPropagator(Propagator):
    """Implicit Crank-Nicolson step via preconditioned BiCGSTAB.

    Parameters
    ----------
    H
        :class:`gpu_tdse.hamiltonian.RadialHamiltonian`.
    dt
        Fixed real-time step. The preconditioner is factored once at first
        :meth:`step` call, so subsequent calls with a different ``dt`` raise
        ``RuntimeError``.
    tol, maxiter, sync_batch_K, eps_breakdown
        Forwarded to :func:`bicgstab_solve`.

    Notes
    -----
    - ``complex64`` Hamiltonians emit a ``UserWarning`` at construction and
      clamp ``tol`` to ``>= 1e-5``.
    - The real-time preconditioner is built lazily on the first
      :meth:`step` call and cached. The imaginary-time preconditioner is
      built lazily on the first :meth:`step_imag` call (keyed by ``dt_imag``)
      and rebuilt only if ``dt_imag`` changes between calls.
    - ``_x_prev`` is the warm-start cache for real-time. It is invalidated
      at the end of every :meth:`step_imag` call so an ITP -> RT transition
      does not reuse a stale guess.
    - ``dt`` is fixed for the propagator's lifetime.
    """

    _PRECISION_MODES = ("c128", "c64")

    def __init__(
        self,
        H,
        dt: float,
        *,
        tol: float = 1e-10,
        maxiter: int = 200,
        sync_batch_K: int = 1,
        eps_breakdown: float = 1e-30,
        precision: str = "c128",
        cuda_graph: bool = False,
        precond_c64: bool = True,
    ) -> None:
        self.H = H
        self.system = make_cn_system(H)
        # warm_extrap: fixed cubic (4-point) warm start, consumed by the
        # conditional step-graph runner (see step_graph_conditional.py);
        # not configurable. precond_c64 only matters on the c128 path
        # (c64 runs already solve in cgtsv2).
        self.warm_extrap = 3
        self.precond_c64 = precision == "c128" and precond_c64_enabled(precond_c64)
        if precision not in self._PRECISION_MODES:
            raise ValueError(
                f"precision must be one of {self._PRECISION_MODES}, "
                f"got {precision!r}"
            )
        self.precision = precision
        # CUDA-graph mode: "off" (default) or "step" (whole-step graph via
        # ConditionalLinearStepGraphRunner; the per-step eager path stays
        # fully eager so it can serve as the exact fallback). The device-A
        # buffer is lazily built (see ``_A_dev_c128``/``_A_dev_c64`` below).
        if cuda_graph in (False, None):
            mode = "off"
        elif isinstance(cuda_graph, str) and cuda_graph in ("off", "step"):
            mode = cuda_graph
        else:
            raise ValueError(
                f"cuda_graph must be False/None or one of 'off'/'step', "
                f"got {cuda_graph!r}"
            )
        self.cuda_graph_mode = mode
        self._step_graph_runner = None
        self._A_dev_c128: Optional[cp.ndarray] = None
        self._A_dev_c64: Optional[cp.ndarray] = None
        if float(dt) <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.dt = float(dt)

        # complex64 path: warn and clamp tol per plan.
        wf_dtype = getattr(H.V_radial, "dtype", None)
        is_complex64 = wf_dtype is not None and cp.dtype(wf_dtype) in (
            cp.dtype("complex64"),
            cp.dtype("float32"),
        )
        if is_complex64 and tol < 1e-5:
            warnings.warn(
                "CN-BiCGSTAB in complex64 is fragile; clamping tol to 1e-5. "
                "Use --propagation-precision c128 for reference-accuracy runs.",
                UserWarning,
                stacklevel=2,
            )
            tol = max(float(tol), 1e-5)

        self.tol = float(tol)
        self.maxiter = int(maxiter)
        self.sync_batch_K = int(sync_batch_K)
        self.eps_breakdown = float(eps_breakdown)

        self._precond_rt: Optional[NumerovCNPreconditioner] = None
        self._precond_rt_c64: Optional[NumerovCNPreconditioner] = None
        self._precond_imag: Optional[NumerovCNPreconditioner] = None
        self._imag_dt_key: Optional[float] = None

        self._x_prev: Optional[cp.ndarray] = None
        self._x_prev_c64: Optional[cp.ndarray] = None
        self._bicgstab_workspace_rt: Optional[BiCGSTABWorkspace] = None
        self._bicgstab_workspace_rt_c64: Optional[BiCGSTABWorkspace] = None
        self._bicgstab_workspace_imag: Optional[BiCGSTABWorkspace] = None
        self._iter_log: list[BiCGSTABInfo] = []
        self._iter_log_imag: list[BiCGSTABInfo] = []

    # -- Propagator interface --------------------------------------------
    def name(self) -> str:
        prec_suffix = "" if self.precision == "c128" else f"-{self.precision}"
        return (
            f"cn-bicgstab{prec_suffix}-dt{self.dt:.4f}"
            f"-tol{self.tol:.0e}-K{self.sync_batch_K}"
        )

    # -- lazy preconditioner constructors ---------------------------------
    def _ensure_rt_precond(self):
        if self._precond_rt is None:
            self._precond_rt = make_cn_preconditioner(
                self.H.radial_operator, 0.5j * self.dt, absorbing=True,
                c64=self.precond_c64,
            )
        return self._precond_rt

    def _ensure_rt_precond_c64(self):
        if self._precond_rt_c64 is None:
            self._precond_rt_c64 = make_cn_preconditioner_c64(
                self.H.radial_operator,
                0.5j * self.dt,
                absorbing=True,
            )
        return self._precond_rt_c64

    def _ensure_imag_precond(self, dt_imag: float) -> NumerovCNPreconditioner:
        key = float(dt_imag)
        if self._precond_imag is None or self._imag_dt_key != key:
            self._precond_imag = NumerovCNPreconditioner(
                self.H.radial_operator, pref=0.5 * key, absorbing=False
            )
            self._imag_dt_key = key
        return self._precond_imag

    # -- step (real time) -------------------------------------------------
    def step(self, u: cp.ndarray, t: float, dt: float, A_t: float) -> cp.ndarray:
        return self._dispatch_step(u, t, dt, A_lhs=A_t, A_rhs=A_t)

    def _dispatch_step(
        self,
        u: cp.ndarray,
        t: float,
        dt: float,
        *,
        A_lhs: float,
        A_rhs: float,
    ) -> cp.ndarray:
        """Route a real-time step to the configured precision mode.

        ``c128`` is the unchanged reference path. ``c64`` runs the state,
        matvec and preconditioner in complex64 while accumulating every
        BiCGSTAB dot/norm reduction in complex128 (mixed-reduce) so the solve
        converges below the pure-c64 floor.

        CONTRACT (both precisions): the returned array is the caller's to
        keep — it never aliases the BiCGSTAB workspace, so a later step
        cannot mutate a state the caller still holds.
        """
        if self.precision == "c128":
            return self._step_with_fields(u, t, dt, A_lhs=A_lhs, A_rhs=A_rhs)
        if abs(float(dt) - self.dt) > 1e-15:
            raise RuntimeError(
                "CrankNicolsonBiCGSTABPropagator requires fixed dt. "
                f"Constructed with dt={self.dt}, but step() received dt={dt}."
            )
        if self.precision == "c64":
            return self._step_c64(u, t, A_lhs=A_lhs, A_rhs=A_rhs)
        raise AssertionError(f"unhandled precision {self.precision!r}")

    def _step_with_fields(
        self,
        u: cp.ndarray,
        t: float,
        dt: float,
        *,
        A_lhs: float,
        A_rhs: float,
    ) -> cp.ndarray:
        if abs(float(dt) - self.dt) > 1e-15:
            raise RuntimeError(
                "CrankNicolsonBiCGSTABPropagator requires fixed dt. "
                f"Constructed with dt={self.dt}, but step() received dt={dt}. "
                "The preconditioner is factored on the first step() call "
                "and the factors are keyed to that dt; either pass the "
                "matching dt or rebuild the propagator."
            )
        pre = self._ensure_rt_precond()
        t_mid = float(t) + 0.5 * self.dt

        def matvec(v: cp.ndarray) -> cp.ndarray:
            return self.system.lhs(v, t_mid, A_lhs, self.dt)

        # Build workspace from `u`'s shape before issuing the RHS build,
        # then route RHS through `rhs_into` writing into `ws.b_buf`.
        # Eliminates the per-step 3xS*C fresh allocation that the legacy
        # `system.rhs(u, ...)` performed through `cn_numerov_rt_apply()`
        # (the non-_into variant) and pinned in the CuPy memory pool. The
        # fused Numerov CN kernel only supports complex128; a complex64
        # caller is upcast on entry and the result is downcast at return
        # below (see `x.astype(u.dtype, ...)`).
        ws_dtype = cp.complex128
        ws_shape = tuple(u.shape)
        if (
            self._bicgstab_workspace_rt is None
            or self._bicgstab_workspace_rt.shape != ws_shape
            or self._bicgstab_workspace_rt.dtype != ws_dtype
        ):
            # Allocate a typed-but-empty stand-in to drive `for_like`'s
            # dtype/shape inference without paying a separate allocation.
            seed = cp.empty(ws_shape, dtype=ws_dtype)
            self._bicgstab_workspace_rt = BiCGSTABWorkspace.for_like(seed)
            if hasattr(self.system, "lhs_into"):
                # The `cn` workspace's `out` slot is never read — matvec_into
                # rebinds it per call to the BiCGSTAB destination buffer.
                self._bicgstab_workspace_rt.cn = NumerovCNWorkspace.for_like(
                    seed, with_out=False
                )

        ws = self._bicgstab_workspace_rt
        if hasattr(self.system, "rhs_into") and ws.cn is not None:
            self.system.rhs_into(
                u, t_mid, A_rhs, self.dt,
                NumerovCNWorkspace(ws.b_buf, ws.cn.du),
            )
            b = ws.b_buf
        else:
            b = self.system.rhs(u, t_mid, A_rhs, self.dt)
        x0 = self._x_prev if self._x_prev is not None else u

        def matvec_into(v: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
            if (
                hasattr(self.system, "lhs_into")
                and self._bicgstab_workspace_rt.cn is not None
            ):
                cn_ws = self._bicgstab_workspace_rt.cn
                cn_call_ws = NumerovCNWorkspace(out, cn_ws.du)
                self.system.lhs_into(v, t_mid, A_lhs, self.dt, cn_call_ws)
                return out
            out[...] = matvec(v)
            return out

        x, info = bicgstab_solve(
            matvec,
            pre.apply,
            b,
            x0,
            tol=self.tol,
            maxiter=self.maxiter,
            eps_breakdown=self.eps_breakdown,
            sync_batch_K=self.sync_batch_K,
            workspace=self._bicgstab_workspace_rt,
            matvec_into=matvec_into,
            precond_into=pre.apply_into if hasattr(pre, "apply_into") else None,
            precond_inplace=getattr(pre, "solve_inplace", None),
        )
        self._iter_log.append(info)
        if not info.converged:
            raise RuntimeError(f"BiCGSTAB failed to converge at t={t}: {info}")
        self._x_prev = x
        # Return a FRESH array, never the solver workspace. `x` aliases
        # `ws.x`, which the next step overwrites in place, so a caller that
        # keeps the returned state (a warm-start experiment, a snapshot, a
        # hook that defers its read) silently saw it mutate. `_x_prev` may
        # keep aliasing: BiCGSTAB reads x0 once into ws.x (a no-op self-copy)
        # before the solve writes it. The c64 path already copies.
        return x.astype(u.dtype, copy=True)

    # -- c64 step paths ---------------------------------------------------
    def _ensure_c64_workspace(self, shape: tuple[int, ...]) -> BiCGSTABWorkspace:
        """Lazy c64 BiCGSTAB workspace + Numerov scratch for the c64 matvec."""
        # The c64 path accumulates the BiCGSTAB reductions in c128; forcing the
        # *scalar* buffers to c128 too lets the fused single-launch scalar
        # RawKernels fire (instead of the ~10-launch cp.where fallback) while
        # the vectors stay complex64.
        c128_scalars = self.precision == "c64"
        ws = self._bicgstab_workspace_rt_c64
        if ws is None or ws.shape != shape or ws.dtype != cp.complex64:
            seed = cp.empty(shape, dtype=cp.complex64)
            ws = BiCGSTABWorkspace.for_like(seed, c128_scalars=c128_scalars)
            ws.cn = NumerovCNWorkspace.for_like(
                seed, with_out=False, dtype=cp.complex64
            )
            self._bicgstab_workspace_rt_c64 = ws
        return ws

    def _c64_solve(
        self,
        u_c64: cp.ndarray,
        t_mid: float,
        A_lhs: float,
        A_rhs: float,
        *,
        x0: cp.ndarray,
        force_c128_reductions: bool,
    ) -> tuple[cp.ndarray, "BiCGSTABInfo"]:
        """One c64 CN solve. Returns (x_c64, info). Does not mutate caches."""
        pre = self._ensure_rt_precond_c64()
        ws = self._ensure_c64_workspace(tuple(u_c64.shape))

        def matvec(v: cp.ndarray) -> cp.ndarray:
            return self.system.lhs_c64(v, t_mid, A_lhs, self.dt)

        def matvec_into(v: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
            cn_ws = ws.cn
            self.system.lhs_into_c64(
                v, t_mid, A_lhs, self.dt,
                NumerovCNWorkspace(out, cn_ws.du),
            )
            return out

        self.system.rhs_into_c64(
            u_c64, t_mid, A_rhs, self.dt,
            NumerovCNWorkspace(ws.b_buf, ws.cn.du),
        )
        b = ws.b_buf

        # The c64 path accumulates BiCGSTAB reductions in c128, so it can
        # converge below the pure-c64 ~1e-5 floor: use 1e-6 (Argon 800nm/1e14
        # validation: 8x lower norm drift, 7x lower state error vs 1e-5, at
        # only ~13% more time).
        tol_floor = 1e-6 if force_c128_reductions else 1e-5

        x, info = bicgstab_solve(
            matvec,
            pre.apply,
            b,
            x0,
            tol=max(self.tol, tol_floor),
            maxiter=self.maxiter,
            eps_breakdown=self.eps_breakdown,
            sync_batch_K=self.sync_batch_K,
            workspace=ws,
            matvec_into=matvec_into,
            precond_into=pre.apply_into if hasattr(pre, "apply_into") else None,
            precond_inplace=getattr(pre, "solve_inplace", None),
            force_c128_reductions=force_c128_reductions,
        )
        return x, info

    def _step_c64(
        self,
        u: cp.ndarray,
        t: float,
        *,
        A_lhs: float,
        A_rhs: float,
    ) -> cp.ndarray:
        """c64 step (state/matvec/precond in complex64, c128 reductions).

        The dot/norm reductions accumulate in complex128/float64 so the solve
        converges below the pure-c64 ~1e-5 residual floor (tol clamped to 1e-6
        in :meth:`_c64_solve`).
        """
        t_mid = float(t) + 0.5 * self.dt
        u_c64 = cp.ascontiguousarray(u.astype(cp.complex64, copy=False))
        x0 = self._x_prev_c64 if self._x_prev_c64 is not None else u_c64
        x, info = self._c64_solve(
            u_c64, t_mid, A_lhs, A_rhs, x0=x0,
            force_c128_reductions=True,
        )
        self._iter_log.append(info)
        if not info.converged:
            raise RuntimeError(f"BiCGSTAB(c64) failed to converge at t={t}: {info}")
        # Persist a copy as warm-start (x aliases the workspace buffer).
        self._x_prev_c64 = x.copy()
        return x.copy().astype(u.dtype, copy=False)

    # -- step (imaginary time) --------------------------------------------
    def step_imag(self, u: cp.ndarray, dt: float) -> cp.ndarray:
        """One Cayley ITP step ``(I + dt/2 H_0)^{-1} (I - dt/2 H_0) u``.

        The Cayley factor satisfies ``|(1 - tau E / 2)/(1 + tau E / 2)| -> 1``
        as ``E -> infinity``, so grid-scale modes are damped only weakly. See
        :mod:`gpu_tdse.propagator.imag` ("Cayley vs. polynomial ITP damping")
        for the full discussion of damping behaviour.
        """
        dt_imag = float(dt)
        pre = self._ensure_imag_precond(dt_imag)

        def matvec(v: cp.ndarray) -> cp.ndarray:
            return self.system.lhs_imag(v, dt_imag)

        b = self.system.rhs_imag(u, dt_imag)
        if (
            self._bicgstab_workspace_imag is None
            or self._bicgstab_workspace_imag.shape != tuple(b.shape)
            or self._bicgstab_workspace_imag.dtype != b.dtype
        ):
            self._bicgstab_workspace_imag = BiCGSTABWorkspace.for_like(b)

        # K=1, maxiter=10: exact preconditioner converges in 1 (sometimes 2)
        # iters; batching past convergence wastes work and interferes with
        # the "iter <= 2" invariant.
        x, info = bicgstab_solve(
            matvec,
            pre.apply,
            b,
            u,
            tol=min(self.tol, 1e-12),
            maxiter=max(2, min(self.maxiter, 10)),
            eps_breakdown=self.eps_breakdown,
            sync_batch_K=1,
            workspace=self._bicgstab_workspace_imag,
            precond_into=pre.apply_into if hasattr(pre, "apply_into") else None,
            precond_inplace=getattr(pre, "solve_inplace", None),
        )
        self._iter_log_imag.append(info)
        if not info.converged:
            raise RuntimeError(f"BiCGSTAB ITP failed to converge: {info}")

        # Invalidate the real-time warm-start cache: an ITP -> RT transition
        # would otherwise reuse a guess from before the imaginary-time mode.
        self._x_prev = None
        return x.astype(u.dtype, copy=False)

    # -- whole-step graph runner (cuda_graph_mode == "step") ----------------
    def make_step_graph_runner(
        self,
        A_mid_table,
        n_steps: int,
        **runner_kwargs,
    ):
        """Build (and remember) the whole-step CUDA-graph runner.

        Works for both precision paths: c128 (reference) and c64-mixed-reduce
        (the runner allocates a complex64/c128-scalar workspace and routes the
        devA_c64 kernels + cgtsv2 preconditioner). The Driver calls this when
        ``cuda_graph_mode == "step"`` and hands the loop to the runner.
        Keyword arguments (``t0``, ``hooks``, ``check_every``) forward to
        :class:`gpu_tdse.propagator.step_graph_conditional.ConditionalLinearStepGraphRunner`.

        Returns ``None`` when the CUDA conditional-node path is unavailable
        (nvcc < 12.4, driver < 12.4, or ``GPU_TDSE_CN_COND=0``); the Driver
        then runs the eager loop.
        """
        from gpu_tdse.propagator import _cuda_graph_cond

        if not _cuda_graph_cond.available():
            return None

        from gpu_tdse.propagator.step_graph_conditional import (
            ConditionalLinearStepGraphRunner,
        )

        self._step_graph_runner = ConditionalLinearStepGraphRunner(
            self, A_mid_table, n_steps, **runner_kwargs,
        )
        return self._step_graph_runner

    # -- diagnostics ------------------------------------------------------
    def iteration_stats(self) -> dict:
        """Iteration counts and aggregate statistics across recorded steps.

        Returns ``{"n_steps": 0}`` if no real-time step has been recorded.
        In whole-step-graph mode the per-step rings own the record (eager
        fallback steps are folded into the rings by the runner).
        """
        runner = self._step_graph_runner
        if runner is not None:
            stats = runner.iteration_stats()
            if stats.get("n_steps", 0) > 0:
                return stats
        log = self._iter_log
        if not log:
            return {"n_steps": 0}

        import numpy as np

        iters = np.asarray([info.iters for info in log], dtype=np.float64)
        p25, p50, p95 = np.percentile(iters, [25, 50, 95])
        return {
            "n_steps": len(log),
            "iters_per_step": [int(info.iters) for info in log],
            "min_iters": int(np.min(iters)),
            "p25_iters": float(p25),
            "p50_iters": float(p50),
            "median_iters": float(p50),
            "p95_iters": float(p95),
            "max_iters": int(np.max(iters)),
            "n_failures": int(sum(1 for i in log if not i.converged)),
            "n_nan_detected": int(sum(1 for i in log if i.nan_detected)),
            "total_restarts": int(sum(i.restarts for i in log)),
            "total_omega_breakdowns": int(sum(i.omega_breakdowns for i in log)),
            "total_rho_breakdown_events": int(sum(i.rho_breakdown_events for i in log)),
        }
