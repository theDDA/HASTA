"""Shared fields, workspaces, hooks and telemetry for conditional CN graphs.

The executable runners live in step_graph_conditional.py. These base classes
supply linear and elliptical operator calls and eager recovery steps.
"""

from __future__ import annotations

import cupy as cp
import numpy as np

from gpu_tdse.propagator.bicgstab import (
    BiCGSTABWorkspace,
)
from gpu_tdse.propagator.cn_system import NumerovCNWorkspace

# Per-step dispatch between captured graph variants keyed by the step's
# EXACT-zero field components. Variant 0 = full, 2 = field-free (skip the D1
# M1-solve and every dipole gather when all components are exactly 0.0). The
# kernels' guarded dipole terms are exact zeros at zero field, so variant
# output is bit-identical to the baseline graph on the same steps — only
# executed work changes.
#
# Always on: measured +11.36% on a production run that is 50% field-free,
# ~0% on runs with no field-free steps (nothing to skip, so nothing to
# lose). A t-SURFF continuation is ~94% field-free.

FVAR_FULL = 0
FVAR_FIELD_FREE = 2


def zero_field_variants(A_x, A_y=None, *, enabled: bool = True):
    """Per-step field-variant schedule from exact-zero field components.

    Pure host math (testable without a GPU). ``A_y=None`` means the linear
    single-component case: ``A_x`` is the scalar table. Otherwise both ``A_x``
    and ``A_y`` (the in-plane elliptical field) must be exactly zero.
    """
    Ax = np.asarray(A_x, dtype=np.float64)
    fvar = np.zeros(Ax.shape, dtype=np.int64)
    if not enabled:
        return fvar
    if A_y is None:
        fvar[Ax == 0.0] = FVAR_FIELD_FREE
        return fvar
    Ay = np.asarray(A_y, dtype=np.float64)
    fvar[(Ax == 0.0) & (Ay == 0.0)] = FVAR_FIELD_FREE
    return fvar

_FIELD_LOAD_SRC = r"""
extern "C" __global__ void field_load_linear(
    const double* __restrict__ A_tab,
    const long long* __restrict__ counter,
    double* __restrict__ A_dev
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    A_dev[0] = A_tab[*counter];
}
"""

_FIELD_LOAD_ELL_SRC = r"""
extern "C" __global__ void field_load_elliptical(
    const double* __restrict__ xy0_tab,
    const double* __restrict__ xy1_tab,
    const long long* __restrict__ counter,
    double* __restrict__ field_dev
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    long long c = *counter;
    field_dev[0] = xy0_tab[c];
    field_dev[1] = xy1_tab[c];
}
"""

_FIELD_LOAD_F32_SRC = r"""
extern "C" __global__ void field_load_linear_f32(
    const double* __restrict__ A_tab,
    const long long* __restrict__ counter,
    float* __restrict__ A_dev
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    A_dev[0] = (float) A_tab[*counter];
}
"""

_FIELD_LOAD_ELL_F32_SRC = r"""
extern "C" __global__ void field_load_elliptical_f32(
    const double* __restrict__ xy0_tab,
    const double* __restrict__ xy1_tab,
    const long long* __restrict__ counter,
    float* __restrict__ field_dev
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    long long c = *counter;
    field_dev[0] = (float) xy0_tab[c];
    field_dev[1] = (float) xy1_tab[c];
}
"""

_COUNTER_INC_SRC = r"""
extern "C" __global__ void step_counter_increment(
    long long* __restrict__ counter
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    *counter += 1;
}
"""

field_load_linear_rawkernel = cp.RawKernel(_FIELD_LOAD_SRC, "field_load_linear")
field_load_elliptical_rawkernel = cp.RawKernel(
    _FIELD_LOAD_ELL_SRC, "field_load_elliptical"
)
# f32 twins for the c64-mixed-reduce path: the tables stay float64 (bit-
# identical host hypot/arctan2 conversion), the narrowing to float32 happens
# at the register write — exactly where the eager c64 path narrows via
# `_A_dev_c64[0] = cp.float32(A)`.
field_load_linear_f32_rawkernel = cp.RawKernel(
    _FIELD_LOAD_F32_SRC, "field_load_linear_f32"
)
field_load_elliptical_f32_rawkernel = cp.RawKernel(
    _FIELD_LOAD_ELL_F32_SRC, "field_load_elliptical_f32"
)
counter_increment_rawkernel = cp.RawKernel(
    _COUNTER_INC_SRC, "step_counter_increment"
)

# status_ring bitmask (mirrors set_cond_track in cuda/cond_graph.cu)
STATUS_NAN = 1
STATUS_UNCONVERGED = 2
STATUS_RHO_BD = 4
STATUS_RHO_FLOOR = 8


class StepGraphBase:
    """Common state for the conditional linear and elliptical runners."""

    #: propagator attribute name used to cache the graph BiCGSTAB workspace.
    _prop_ws_attr = "_bicgstab_workspace_rt"

    def __init__(
        self,
        prop,
        n_steps: int,
        *,
        t0: float = 0.0,
        check_every: int = 32,
        hooks: tuple = (),
    ) -> None:
        self.prop = prop
        self.system = prop.system
        self.dt = float(prop.dt)
        self.t0 = float(t0)
        self.n_steps = int(n_steps)
        self.check_every = max(1, int(check_every))
        self.hooks = tuple(hooks)
        # Working precision follows the propagator: c64 runs the mixed-reduce
        # contract (complex64 vectors, complex128 scalars, float64 residual/
        # threshold math) through the same conditional solver.
        self.work_dtype = (
            cp.complex64
            if str(getattr(prop, "precision", "c128")) == "c64"
            else cp.complex128
        )
        # Effective solve tolerance. c64-mixed-reduce clamps to the same 1e-6
        # floor the eager path applies (_c64_solve/_c64_bicgstab): a tighter
        # deck tol is unreachable at c64 vector precision and would trip
        # attention (maxiter) on every step. Identical tol keeps the graph's
        # stopping iterate bit-equal to the eager reference.
        self.tol = float(prop.tol)
        if self.work_dtype == cp.complex64:
            self.tol = max(self.tol, 1e-6)

        # Per-step field-variant schedule. Subclass _setup_fields overwrites
        # it from the field tables; steps with exactly-zero field components
        # run a reduced graph variant.
        self._fvar_of = np.zeros(self.n_steps, dtype=np.int64)
        # Variant baked into the capture currently being issued (host-side
        # state consulted by the subclass _build_rhs/_matvec_into seams).
        self._fvar_active = FVAR_FULL

        self._setup_fields()
        self.counter = cp.zeros((), dtype=cp.int64)
        self.iters_ring = cp.zeros((self.n_steps,), dtype=cp.int32)
        self.status_ring = cp.zeros((self.n_steps,), dtype=cp.int32)
        self.attention = cp.zeros((), dtype=cp.int32)

        self.pre = self._make_precond()
        # The inline-h0 kernels recompute the h0_phys bands in-kernel, so the
        # materialized bands are dead in the hot path once the
        # preconditioner is factored — release them. Skipped when observable
        # hooks are attached: a hook's H0 application inside the captured step
        # would trigger a band rebuild mid-capture.
        if not self.hooks:
            release = getattr(
                getattr(self.system, "rad", None), "release_h0_phys", None
            )
            if release is not None:
                release()
        # Field variants that have run one eager warmup step (per-variant lazy
        # machinery — D1 solver, z tables, cached casts — must be primed
        # outside stream capture before that variant's first capture).
        self._warmed_fvars: set[int] = set()
        self.graph_stream = cp.cuda.Stream(non_blocking=True)
        self._attention_trips = 0
        self._eager_fallback_steps = 0

        self.ws: BiCGSTABWorkspace | None = None
        self.u_checkpoint: cp.ndarray | None = None
        # c64 hook adapter: persistent complex128 view of the state for the
        # observable hooks (their kernels read cuDoubleComplex). None on c128
        # (hooks read ws.x directly) and when no hooks are attached.
        self._hook_x_scratch: cp.ndarray | None = None

    # -- field seams (subclass overrides) ----------------------------------
    def _setup_fields(self) -> None:
        raise NotImplementedError

    def _make_precond(self):
        raise NotImplementedError

    def _field_load(self) -> None:
        raise NotImplementedError

    def _build_rhs(self, ws) -> bool:
        """Build the CN RHS into ``ws.b_buf``.

        Returns True: the dual-output RHS kernel also writes the warm-start
        initial residual ``r0 = b - A x`` into ``ws.r``, so the BiCGSTAB
        preamble can skip its ``r = b - A x`` matvec.
        """
        raise NotImplementedError

    def _build_rhs_plain(self, ws) -> None:
        """Build ONLY the CN RHS into ``ws.b_buf`` (no warm-start residual).

        Used by the conditional runner's direct field-free step and its
        extrapolated-warm-start step, where ``r0 = b - A x0`` from the
        dual-output kernel is either unneeded or wrong (``x0 != psi_n``).
        """
        raise NotImplementedError

    def _matvec_into(self, v: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        raise NotImplementedError

    def _begin_eager_fallback(self) -> None:
        """Reset any propagator warm-start state before the eager suffix."""
        return None

    def _eager_step(self, j: int, u: cp.ndarray):
        """Run one eager step j from state ``u``. Returns ``(u_new, iters)``."""
        raise NotImplementedError

    # -- workspace ---------------------------------------------------------
    def _ensure_workspace(self, shape: tuple[int, ...]) -> BiCGSTABWorkspace:
        prop = self.prop
        c64 = self.work_dtype == cp.complex64
        # Per-precision cache slot: reuses the propagators' dual-slot
        # convention (`<attr>` for c128, `<attr>_c64` for the mixed workspace),
        # so the linear runner shares the eager path's workspace in either
        # precision and never clobbers the other precision's cache.
        attr = self._prop_ws_attr + ("_c64" if c64 else "")
        cached = getattr(prop, attr, None)
        if (
            cached is None
            or cached.shape != shape
            or cached.dtype != self.work_dtype
        ):
            seed = cp.empty(shape, dtype=self.work_dtype)
            if c64:
                cached = BiCGSTABWorkspace.for_like(seed, c128_scalars=True)
                cached.cn = NumerovCNWorkspace.for_like(
                    seed, with_out=False, dtype=cp.complex64
                )
            else:
                cached = BiCGSTABWorkspace.for_like(seed)
                cached.cn = NumerovCNWorkspace.for_like(seed, with_out=False)
            setattr(prop, attr, cached)
        self.ws = cached
        if (
            self.u_checkpoint is None
            or self.u_checkpoint.shape != shape
            or self.u_checkpoint.dtype != self.work_dtype
        ):
            self.u_checkpoint = cp.empty(shape, dtype=self.work_dtype)
        if self.hooks and c64:
            if (
                self._hook_x_scratch is None
                or self._hook_x_scratch.shape != shape
            ):
                self._hook_x_scratch = cp.empty(shape, dtype=cp.complex128)
        return self.ws

    # -- c64 hook adapter ----------------------------------------------------
    @property
    def hook_x(self) -> cp.ndarray:
        """complex128 view of the current state for observable hooks.

        c128: ``ws.x`` itself. c64: a persistent upcast scratch refreshed by
        :meth:`_sync_hook_x` inside the captured step (one extra psi-bandwidth
        pass on hook-recording steps, ~2% of a 4-iteration CN solve) — the
        hook kernels and recorders stay complex128 untouched.
        """
        if self._hook_x_scratch is not None:
            return self._hook_x_scratch
        return self.ws.x

    @property
    def hook_x0(self) -> cp.ndarray:
        """Initial-state view for sample-0 records: the scratch seeded from
        the caller's pre-quantization c128 u0, else the working state."""
        if self._hook_x_scratch is not None:
            return self._hook_x_scratch
        return self.ws.x

    def _sync_hook_x(self) -> None:
        """Refresh the c128 hook view from ``ws.x`` (no-op on c128).

        A plain dtype-converting device copy — allocation-free, safe inside
        CUDA-graph capture.
        """
        if self._hook_x_scratch is not None:
            self._hook_x_scratch[...] = self.ws.x

    def _bits_need_scratch(self, bits: int) -> bool:
        """Does this step's hook set include one that reads the scratch?"""
        return self._hook_x_scratch is not None and bool(bits)

    def _hook_eager_view(self, u: cp.ndarray) -> cp.ndarray:
        """Eager-fallback state view (see :attr:`hook_x`)."""
        if u.dtype == cp.complex128:
            return u
        self._hook_x_scratch[...] = u
        return self._hook_x_scratch

    # -- graph body ---------------------------------------------------------
    def _bits_of(self, j: int) -> int:
        """Hook-variant bitmask for step ``j`` (selects the graph flavour)."""
        bits = 0
        for i, hook in enumerate(self.hooks):
            if hook.wants_capture(j):
                bits |= 1 << i
        return bits


    # -- diagnostics ---------------------------------------------------------
    def iteration_stats(self) -> dict:
        """Return completed-step counts and their aggregate diagnostics."""
        n_done = int(self.counter.get())
        if n_done == 0:
            return {"n_steps": 0}
        iters = self.iters_ring[:n_done].get()
        status = self.status_ring[:n_done].get()
        p25, p50, p95 = np.percentile(iters, [25, 50, 95])
        return {
            "n_steps": n_done,
            "iters_per_step": iters.tolist(),
            "min_iters": int(iters.min()),
            "p25_iters": float(p25),
            "p50_iters": float(p50),
            "median_iters": float(p50),
            "p95_iters": float(p95),
            "max_iters": int(iters.max()),
            "n_failures": 0,
            "n_nan_detected": int(np.sum((status & STATUS_NAN) != 0)),
            "total_restarts": 0,
            "total_omega_breakdowns": 0,
            "total_rho_breakdown_events": int(
                np.sum((status & (STATUS_RHO_BD | STATUS_RHO_FLOOR)) != 0)
            ),
            "solver_mode": "conditional_graph",
            "attention_trips": self._attention_trips,
            "eager_fallback_steps": self._eager_fallback_steps,
        }


class LinearStepGraphBase(StepGraphBase):
    """Whole-step graph driver for :class:`CrankNicolsonBiCGSTABPropagator`
    (single scalar field ``A``, devA kernel).

    Parameters
    ----------
    prop
        The (c128) linear CN propagator. Its workspace, preconditioner,
        tolerance and dt are reused; the eager step path is the fallback.
    A_mid_table
        Host float64 midpoint field table, length ``n_steps`` (the same
        array the eager Driver indexes per step).
    n_steps
        Total number of steps this runner will execute.
    check_every
        Amortized host-check interval (steps per batch).
    hooks
        Observable hooks: objects with ``capture(runner)`` called inside the
        graph body and ``eager_write(step_idx, x)`` for fallback batches.
    """

    _prop_ws_attr = "_bicgstab_workspace_rt"

    def __init__(
        self,
        prop,
        A_mid_table,
        n_steps: int,
        *,
        t0: float = 0.0,
        check_every: int = 32,
        hooks: tuple = (),
    ) -> None:
        A_host = np.asarray(A_mid_table, dtype=np.float64)
        if A_host.ndim != 1 or A_host.size != int(n_steps):
            raise ValueError(
                f"A_mid_table must be 1-D of length {int(n_steps)}, "
                f"got shape {A_host.shape}"
            )
        self._A_tab_host = A_host
        self.A_tab = cp.asarray(A_host)
        super().__init__(
            prop, n_steps, t0=t0, check_every=check_every,
            hooks=hooks,
        )

    def _setup_fields(self) -> None:
        self._fvar_of = zero_field_variants(
            self._A_tab_host, None
        )
        if self.work_dtype == cp.complex64:
            # c64 devA kernels read a float32 field register (same buffer the
            # eager c64 path writes via `_A_dev_c64[0] = cp.float32(A)`).
            if self.prop._A_dev_c64 is None:
                self.prop._A_dev_c64 = cp.empty((), dtype=cp.float32).reshape(1)
            self.A_dev = self.prop._A_dev_c64
        else:
            if self.prop._A_dev_c128 is None:
                self.prop._A_dev_c128 = cp.empty((), dtype=cp.float64).reshape(1)
            self.A_dev = self.prop._A_dev_c128

    def _make_precond(self):
        if self.work_dtype == cp.complex64:
            return self.prop._ensure_rt_precond_c64()
        return self.prop._ensure_rt_precond()

    def _field_load(self) -> None:
        if self.work_dtype == cp.complex64:
            field_load_linear_f32_rawkernel(
                (1,), (1,), (self.A_tab, self.counter, self.A_dev)
            )
        else:
            field_load_linear_rawkernel(
                (1,), (1,), (self.A_tab, self.counter, self.A_dev)
            )

    def _build_rhs(self, ws) -> bool:
        # Dual-output RHS: writes b into ws.b_buf AND the warm-start residual
        # r0 = b - A*x0 into ws.r in one pass, so the BiCGSTAB preamble skips
        # its matvec (r is prefilled). Always returns True (r prefilled).
        cn_ws = NumerovCNWorkspace(ws.b_buf, ws.cn.du)
        rhs_r0_into = (
            self.system.rhs_r0_into_devA_c64
            if self.work_dtype == cp.complex64
            else self.system.rhs_r0_into_devA
        )
        rhs_r0_into(
            ws.x, self.A_dev, self.dt, cn_ws, ws.r,
            field_free=self._fvar_active == FVAR_FIELD_FREE,
        )
        return True

    def _build_rhs_plain(self, ws) -> None:
        rhs_into = (
            self.system.rhs_into_devA_c64
            if self.work_dtype == cp.complex64
            else self.system.rhs_into_devA
        )
        rhs_into(
            ws.x, self.A_dev, self.dt,
            NumerovCNWorkspace(ws.b_buf, ws.cn.du),
            field_free=self._fvar_active == FVAR_FIELD_FREE,
        )

    def _matvec_into(self, v: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        cn_ws = self.ws.cn
        lhs_into = (
            self.system.lhs_into_devA_c64
            if self.work_dtype == cp.complex64
            else self.system.lhs_into_devA
        )
        lhs_into(
            v, self.A_dev, self.dt,
            NumerovCNWorkspace(out, cn_ws.du),
            field_free=self._fvar_active == FVAR_FIELD_FREE,
        )
        return out

    def _begin_eager_fallback(self) -> None:
        self.prop._x_prev = None
        self.prop._x_prev_c64 = None

    def _eager_step(self, j: int, u: cp.ndarray):
        t = self.t0 + j * self.dt
        A = float(self._A_tab_host[j])
        # Pin K=1 for the fallback step: with sync_batch_K > 1 the eager
        # stopping iterate is not the K=1 iterate the graph solvers produce
        # (breaking the exact-recovery contract) and info.iters comes back
        # K-rounded rather than the stopping iteration.
        # _dispatch_step routes by propagator precision (c128 delegates to
        # _step_with_fields unchanged; c64 recovery goes through _step_c64 so
        # the replayed iterate stays within the mixed-reduce contract).
        K_save = self.prop.sync_batch_K
        self.prop.sync_batch_K = 1
        try:
            u = self.prop._dispatch_step(u, t, self.dt, A_lhs=A, A_rhs=A)
        finally:
            self.prop.sync_batch_K = K_save
        iters = int(self.prop._iter_log[-1].iters)
        return u, iters


class EllipticalStepGraphBase(StepGraphBase):
    """Planar CN graph driver with a two-element (|A|, eta) field register.

    Graph and eager workspaces remain separate so recovery preserves graph state.
    """

    _prop_ws_attr = "_graph_workspace_rt"

    def __init__(
        self,
        prop,
        A_x_mid_table,
        A_y_mid_table,
        n_steps: int,
        *,
        t0: float = 0.0,
        check_every: int = 32,
        hooks: tuple = (),
    ) -> None:
        Ax = np.asarray(A_x_mid_table, dtype=np.float64)
        Ay = np.asarray(A_y_mid_table, dtype=np.float64)
        if Ax.shape != (int(n_steps),) or Ay.shape != (int(n_steps),):
            raise ValueError(
                f"A_x_mid_table/A_y_mid_table must be 1-D of length "
                f"{int(n_steps)}, got {Ax.shape} / {Ay.shape}"
            )
        self._Ax_host = Ax
        self._Ay_host = Ay
        # Bit-identical to the eager per-step host math
        # (_numerov_cn_elliptical_kernel.py computes np.hypot/np.arctan2 on the
        # same float64 A_x/A_y each matvec).
        self._Amag_host = np.hypot(Ax, Ay)
        self._eta_host = np.arctan2(Ay, Ax)
        self.xy0_tab = cp.asarray(self._Amag_host)
        self.xy1_tab = cp.asarray(self._eta_host)
        self.Amag_tab = self.xy0_tab
        self.eta_tab = self.xy1_tab
        super().__init__(
            prop, n_steps, t0=t0, check_every=check_every,
            hooks=hooks,
        )

    def _setup_fields(self) -> None:
        self._fvar_of = zero_field_variants(self._Ax_host, self._Ay_host)
        # Two-element field register, layout [|A_xy|, eta].
        self.field_dev = cp.zeros(
            (2,),
            dtype=cp.float32 if self.work_dtype == cp.complex64 else cp.float64,
        )

    def _make_precond(self):
        prop = self.prop
        if self.work_dtype == cp.complex64:
            return prop._ensure_precond_c64()
        if prop._precond is None:
            prop._precond = prop.system.make_preconditioner(
                prop.dt, c64=getattr(prop, "precond_c64", True)
            )
        return prop._precond

    def _field_load(self) -> None:
        kern = (
            field_load_elliptical_f32_rawkernel
            if self.work_dtype == cp.complex64
            else field_load_elliptical_rawkernel
        )
        kern(
            (1,), (1,),
            (self.xy0_tab, self.xy1_tab, self.counter, self.field_dev),
        )

    def _variant_kwargs(self) -> dict:
        """devF kwargs for the field variant baked into the current capture."""
        return {"field_free": self._fvar_active == FVAR_FIELD_FREE}

    def _build_rhs(self, ws) -> bool:
        # Dual-output RHS (devF): b into ws.b_buf AND warm-start residual r0
        # into ws.r in one pass, so the BiCGSTAB preamble skips its matvec.
        kwargs = self._variant_kwargs()
        if self.work_dtype == cp.complex64:
            self.system.rhs_r0_into_devF_c64(
                ws.x, self.field_dev, self.dt, ws.b_buf, ws.r,
                ws.cn.du, **kwargs,
            )
        else:
            self.system.rhs_r0_into_devF(
                ws.x, self.field_dev, self.dt, ws.b_buf, ws.r, **kwargs,
            )
        return True

    def _build_rhs_plain(self, ws) -> None:
        kwargs = self._variant_kwargs()
        if self.work_dtype == cp.complex64:
            self.system.rhs_into_devF_c64(
                ws.x, self.field_dev, self.dt, ws.b_buf,
                ws.cn.du, **kwargs,
            )
        else:
            self.system.rhs_into_devF(
                ws.x, self.field_dev, self.dt, ws.b_buf, **kwargs
            )

    def _matvec_into(self, v: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        kwargs = self._variant_kwargs()
        if self.work_dtype == cp.complex64:
            cn_ws = self.ws.cn
            self.system.lhs_into_devF_c64(
                v, self.field_dev, self.dt, out, cn_ws.du, **kwargs,
            )
        else:
            self.system.lhs_into_devF(
                v, self.field_dev, self.dt, out, **kwargs
            )
        return out

    def _begin_eager_fallback(self) -> None:
        # step_vector routes by precision; the c64 eager step warm-starts from
        # _x_prev_c64, which must be cleared so the replayed first step
        # warm-starts from the checkpointed state (graph semantics).
        self.prop._x_prev_c64 = None

    def _eager_step(self, j: int, u: cp.ndarray):
        t = self.t0 + j * self.dt
        axm = float(self._Ax_host[j])
        aym = float(self._Ay_host[j])
        # Midpoint rule: the left-field args are ignored by step_vector; pass
        # the midpoint field for both so the eager step matches the graph field.
        # K pinned to 1 for the same exact-recovery reason as the linear
        # runner's _eager_step.
        K_save = self.prop.sync_batch_K
        self.prop.sync_batch_K = 1
        try:
            u = self.prop.step_vector(u, t, self.dt, axm, aym, axm, aym)
        finally:
            self.prop.sync_batch_K = K_save
        iters = int(self.prop.last_info.iters)
        return u, iters
