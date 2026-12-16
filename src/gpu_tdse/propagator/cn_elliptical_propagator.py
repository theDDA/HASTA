"""Driver-compatible CN-BiCGSTAB wrapper for the elliptical Form-A CN system.

Thin :class:`gpu_tdse.propagator.base.Propagator` adapter around
:class:`gpu_tdse.propagator.cn_system_elliptical.EllipticalNumerovCNSystem`.
Its single real-time step solves ONE global Form-A Crank-Nicolson step
(midpoint field) via ``EllipticalNumerovCNSystem.step`` with a persistent
preconditioner + :class:`gpu_tdse.propagator.bicgstab.BiCGSTABWorkspace`
reused across steps (no per-step reallocation in the hot loop).

Field-sampling contract
------------------------
The elliptical driver loop drives the propagator through
``step_vector(u, t, dt, A_x_left, A_y_left, A_x_mid, A_y_mid)`` (two field
samples: left = A(t), mid = A(t + dt/2)). A global midpoint CN step needs only
the MIDPOINT vector potential ``(A_x_mid, A_y_mid)`` — this matches the linear
production midpoint convention and the
``EllipticalNumerovCNSystem.step`` signature exactly. The left-field arguments
are accepted (for driver compatibility) and ignored by the CN step, which is
the correct midpoint-rule behaviour. ``step`` (scalar A_t) is rejected: an
xy-plane field is a vector, not a scalar.

The last :class:`gpu_tdse.propagator.bicgstab.BiCGSTABInfo` from each step is
stashed on ``self.last_info`` and pushed to ``self.iteration_stats`` for
per-step iteration counts and residuals.
"""

from __future__ import annotations

import warnings

import cupy as cp

from gpu_tdse.propagator.base import Propagator
from gpu_tdse.propagator.bicgstab import (
    BiCGSTABInfo,
    BiCGSTABWorkspace,
    bicgstab_solve,
)
from gpu_tdse.propagator.cn_system_elliptical import EllipticalNumerovCNSystem
from gpu_tdse.propagator.precond_tridiag import (
    NumerovCNPreconditioner,
    make_cn_preconditioner_c64,
    precond_c64_enabled,
)

_VALID_PRECISIONS = ("c128", "c64")
# c64 reductions accumulate in c128 (mixed-reduce); the inner BiCGSTAB residual
# floors around 1e-6, so a tighter request cannot be met. Mirrors the linear
# crank_nicolson.py complex64 warn + tol clamp.
_C64_TOL_FLOOR = 1e-6


class CNBiCGSTABEllipticalPropagator(Propagator):
    """Elliptical (multi-m) global CN-BiCGSTAB propagator (Form A).

    Wraps :class:`EllipticalNumerovCNSystem`. Holds one preconditioner and one
    BiCGSTAB workspace for the run's ``(NLM, Nr)`` grid, both built lazily on
    the first step and reused thereafter (fixed-``dt`` contract).
    """

    uses_vector_fields = True
    #: this propagator's make_step_graph_runner takes the vector (A_x, A_y)
    #: midpoint tables; the Driver branches on this flag to allow the whole-step
    #: graph for a vector-field propagator (see driver.py).
    supports_vector_step_graph = True

    def __init__(
        self,
        H,
        dt: float,
        *,
        absorbing: bool = True,
        tol: float = 1e-10,
        maxiter: int = 200,
        sync_batch_K: int = 1,
        precision: str = "c128",
        cuda_graph: bool | str = False,
        precond_c64: bool = True,
    ) -> None:
        if float(dt) <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if precision not in _VALID_PRECISIONS:
            raise ValueError(
                f"precision must be one of {_VALID_PRECISIONS}, got {precision!r}"
            )
        radial_operator = getattr(H, "radial_operator", None)
        if radial_operator is None:
            raise ValueError(
                "CNBiCGSTABEllipticalPropagator requires H.radial_operator "
                "(QpropNumerovOperatorMultiM)"
            )
        ga = H.ga
        if not getattr(ga, "is_multi_m", False):
            raise ValueError(
                "CNBiCGSTABEllipticalPropagator requires a multi_m grid "
                "(grid.multi_m=True)"
            )

        # complex64 path: warn and clamp tol at construction (parity with the
        # linear crank_nicolson.py). The per-step solve also floors tol, but
        # clamping here keeps self.tol consistent with what is actually used.
        if precision == "c64" and float(tol) < _C64_TOL_FLOOR:
            warnings.warn(
                "CN-BiCGSTAB(elliptical) in complex64 is fragile; clamping tol "
                f"to {_C64_TOL_FLOOR:g}. Use --propagation-precision c128 for "
                "reference-accuracy runs.",
                UserWarning,
                stacklevel=2,
            )
            tol = max(float(tol), _C64_TOL_FLOOR)

        self.H = H
        self.dt = float(dt)
        self.absorbing = bool(absorbing)
        self.tol = float(tol)
        self.maxiter = int(maxiter)
        self.sync_batch_K = int(sync_batch_K)
        self.precision = str(precision)
        # warm_extrap: fixed cubic (4-point) warm start, consumed by the
        # conditional step-graph runner (see step_graph_conditional.py);
        # not configurable. precond_c64 only matters on the c128 path
        # (c64 runs already solve in cgtsv2).
        self.warm_extrap = 3
        self.precond_c64 = precision == "c128" and precond_c64_enabled(precond_c64)
        # BiCGSTAB safe-divide breakdown floor. The eager path uses
        # bicgstab_solve's default (1e-30); expose it so the whole-step graph's
        # conditional solve uses the SAME value (exact eager fallback agreement).
        self.eps_breakdown = 1e-30

        # CUDA-graph mode: "off" (default) or "step" (whole-step graph via
        # ConditionalEllipticalStepGraphRunner; the per-step eager step_vector
        # stays the exact fallback).
        if cuda_graph in (False, None):
            self.cuda_graph_mode = "off"
        elif isinstance(cuda_graph, str) and cuda_graph in ("off", "step"):
            self.cuda_graph_mode = cuda_graph
        else:
            raise ValueError(
                f"cuda_graph must be False/None or one of 'off'/'step', "
                f"got {cuda_graph!r}"
            )
        # Whole-step-graph state (built lazily by make_step_graph_runner). The
        # graph BiCGSTAB workspace uses a slot distinct from the eager
        # _workspace so the eager fallback cannot clobber the graph state.
        self._step_graph_runner = None
        self._graph_workspace_rt: BiCGSTABWorkspace | None = None

        self.lmax = int(ga.grid.lmax)
        self.Nr = int(ga.grid.Nr)
        self.nlm = int(ga.nlm_total)
        self.dr = float(ga.dr)

        self.system = EllipticalNumerovCNSystem(H, absorbing=self.absorbing)

        # Built lazily on the first step (keyed to self.dt) and reused.
        self._precond = None
        self._workspace: BiCGSTABWorkspace | None = None

        # Lazy c64 mixed-precision state. Built on first c64 step.
        self._precond_c64: NumerovCNPreconditioner | None = None
        self._ws_c64: BiCGSTABWorkspace | None = None
        self._du_c64: cp.ndarray | None = None
        self._x_prev_c64: cp.ndarray | None = None

        # Telemetry read by callers for diagnostics.
        self.last_info: BiCGSTABInfo | None = None
        self.iteration_stats: list[dict] = []

    # -- lazy persistent state ---------------------------------------------

    def _ensure_state(self, like: cp.ndarray) -> None:
        if self._precond is None:
            self._precond = self.system.make_preconditioner(
                self.dt, c64=self.precond_c64
            )
        if self._workspace is None:
            b = like.astype(cp.complex128, copy=False)
            self._workspace = BiCGSTABWorkspace.for_like(
                cp.empty((self.nlm, self.Nr), dtype=cp.complex128)
                if b.shape != (self.nlm, self.Nr)
                else b
            )

    # -- Propagator interface ----------------------------------------------

    def name(self) -> str:
        return (
            f"cn-bicgstab-elliptical-dt{self.dt:.4f}"
            f"-tol{self.tol:g}-K{self.sync_batch_K}"
        )

    def step_vector(
        self,
        u: cp.ndarray,
        t: float,
        dt: float,
        A_x_left: float,
        A_y_left: float,
        A_x_mid: float,
        A_y_mid: float,
    ) -> cp.ndarray:
        """One Form-A CN step at the MIDPOINT field.

        The left-field samples are accepted and ignored (midpoint rule).
        """
        if abs(float(dt) - self.dt) > 1e-15:
            raise RuntimeError(
                "CNBiCGSTABEllipticalPropagator requires fixed dt. "
                f"Constructed with dt={self.dt}, but step received dt={dt}."
            )
        if self.precision == "c64":
            return self._step_c64(u, float(A_x_mid), float(A_y_mid))
        # c128 reference path.
        self._ensure_state(u)
        psi_new, info = self.system.step(
            u,
            float(A_x_mid),
            float(A_y_mid),
            self.dt,
            precond=self._precond,
            workspace=self._workspace,
            tol=self.tol,
            maxiter=self.maxiter,
            sync_batch_K=self.sync_batch_K,
        )
        self._record(info)
        if not info.converged:
            # The c64 path and the linear c128 path both raise here; recording
            # `info` and returning a non-converged iterate silently corrupts
            # every later step (only the graph runner's attention flag caught
            # it, and only in graph mode).
            raise RuntimeError(f"BiCGSTAB failed to converge at t={t}: {info}")
        return psi_new

    def step(self, u: cp.ndarray, t: float, dt: float, A_t: float) -> cp.ndarray:
        raise RuntimeError(
            "CNBiCGSTABEllipticalPropagator uses vector fields; call "
            "step_vector(u, t, dt, A_x_left, A_y_left, A_x_mid, A_y_mid)."
        )

    def step_imag(self, u: cp.ndarray, dt: float) -> cp.ndarray:
        raise NotImplementedError(
            "CNBiCGSTABEllipticalPropagator has no imaginary-time path in v1; "
            "ground states are seeded from the linear CN-BiCGSTAB ITP."
        )

    # -- c64 mixed-precision paths -------------------------------------

    def _ensure_precond_c64(self):
        """Lazy c64 (cgtsv2) preconditioner, shared by the eager c64 path and
        the whole-step graph runner."""
        if self._precond_c64 is None:
            self._precond_c64 = make_cn_preconditioner_c64(
                self.system.rad, 0.5j * self.dt,
                absorbing=self.absorbing,
            )
        return self._precond_c64

    def _ensure_c64_state(self, shape, *, c128_scalars: bool):
        """Lazy c64 preconditioner + BiCGSTAB workspace + matvec scratch."""
        self._ensure_precond_c64()
        ws = self._ws_c64
        if ws is None or ws.shape != tuple(shape) or ws.dtype != cp.complex64:
            seed = cp.empty(shape, dtype=cp.complex64)
            ws = BiCGSTABWorkspace.for_like(seed, c128_scalars=c128_scalars)
            self._ws_c64 = ws
            self._du_c64 = cp.empty(shape, dtype=cp.complex64)
        return self._precond_c64, ws

    def _c64_bicgstab(self, b, x0, A_x, A_y, *, force_c128_reductions):
        """Solve ``A·x = b`` (explicit c64 RHS ``b``) at midpoint field."""
        pre, ws = self._ensure_c64_state(
            b.shape, c128_scalars=force_c128_reductions)
        du_s = self._du_c64

        def matvec(v):
            return self.system.lhs_c64(v, A_x, A_y, self.dt)

        def matvec_into(v, out):
            return self.system.lhs_into_c64(v, out, A_x, A_y, self.dt, du_s)

        tol_floor = 1e-6 if force_c128_reductions else 1e-5
        return bicgstab_solve(
            matvec,
            pre.apply,
            b,
            x0,
            tol=max(self.tol, tol_floor),
            maxiter=self.maxiter,
            sync_batch_K=self.sync_batch_K,
            workspace=ws,
            matvec_into=matvec_into,
            precond_into=pre.apply_into,
            precond_inplace=getattr(pre, "solve_inplace", None),
            force_c128_reductions=force_c128_reductions,
        )

    def _step_c64(self, u, A_x, A_y):
        """c64 vectors/matvec/precond; BiCGSTAB reductions accumulated in c128.

        Solves the full CN step ``LHS·x = RHS·u`` in c64. Returns a
        c64-precision step (~1e-6 residual) cast back to the input dtype.
        """
        u_c64 = cp.ascontiguousarray(u.astype(cp.complex64, copy=False))
        pre, ws = self._ensure_c64_state(u_c64.shape, c128_scalars=True)
        # b = RHS·u into the workspace b-slot (completes before the solve's
        # matvecs reuse the shared D1 output).
        self.system.rhs_into_c64(
            u_c64, ws.b_buf, A_x, A_y, self.dt, self._du_c64)
        x0 = self._x_prev_c64 if self._x_prev_c64 is not None else u_c64
        x, info = self._c64_bicgstab(
            ws.b_buf, x0, A_x, A_y, force_c128_reductions=True)
        self._record(info)
        if not info.converged:
            raise RuntimeError(f"BiCGSTAB(c64) failed to converge: {info}")
        self._x_prev_c64 = x.copy()
        return self._x_prev_c64.astype(u.dtype, copy=False)

    # -- whole-step graph runner (cuda_graph_mode == "step") ----------------

    def make_step_graph_runner(
        self,
        A_x_mid_table,
        A_y_mid_table,
        n_steps: int,
        **runner_kwargs,
    ):
        """Build (and remember) the whole-step CUDA-graph runner.

        Works for both precision paths: c128 (reference) and c64-mixed-reduce
        (complex64 workspace/devF_c64 matvec + cgtsv2 c64 preconditioner; the
        runner clamps tol to the mixed-reduce 1e-6 floor like ``_step_c64``).
        The Driver calls this when ``cuda_graph_mode == "step"`` and hands the
        loop to the runner. Takes the vector (A_x, A_y) midpoint tables; keyword
        arguments (``t0``, ``hooks``, ``check_every``) forward to
        :class:`gpu_tdse.propagator.step_graph_conditional.ConditionalEllipticalStepGraphRunner`.

        Returns ``None`` when the conditional-node path is unavailable; the
        Driver then runs the eager loop. The retired fixed-N step-graph
        family used to cover that case, but its unroll over-computed
        post-convergence gtsv2 solves and measured slower than eager at
        production NLM=225 — eager is the better fallback.
        """
        from gpu_tdse.propagator import _cuda_graph_cond

        if not _cuda_graph_cond.available():
            return None

        from gpu_tdse.propagator.step_graph_conditional import (
            ConditionalEllipticalStepGraphRunner,
        )

        self._step_graph_runner = ConditionalEllipticalStepGraphRunner(
            self, A_x_mid_table, A_y_mid_table, n_steps, **runner_kwargs,
        )
        return self._step_graph_runner

    # -- telemetry ---------------------------------------------------------

    def _record(self, info: BiCGSTABInfo) -> None:
        self.last_info = info
        self.iteration_stats.append(
            {
                "iters": int(info.iters),
                "converged": bool(info.converged),
                "final_residual": float(info.final_residual),
                "initial_residual": float(info.initial_residual),
                "restarts": int(info.restarts),
                "omega_breakdowns": int(info.omega_breakdowns),
                "rho_breakdown_events": int(info.rho_breakdown_events),
                "nan_detected": bool(info.nan_detected),
            }
        )
