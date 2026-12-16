"""Whole-step CUDA graphs with device-side BiCGSTAB stopping.

A conditional WHILE node runs iterations until convergence or breakdown.
Zero-field steps use the exact block solve; other steps may extrapolate a
warm start. Failed batches rewind into the eager recovery path.
"""

from __future__ import annotations

import time
import warnings

import cupy as cp
import numpy as np

from gpu_tdse.propagator import _cuda_graph_cond as cg
from gpu_tdse.propagator.bicgstab import (
    _sqnorm_into,
    bicgstab_conditional_body_once,
    bicgstab_conditional_preamble,
)
from gpu_tdse.propagator.step_graph import (
    FVAR_FIELD_FREE,
    FVAR_FULL,
    EllipticalStepGraphBase,
    LinearStepGraphBase,
    counter_increment_rawkernel,
)

# Direct field-free step: the setter kernel is not launched, so the step's
# telemetry slots are written here (indexed by the device counter — capture
# safe, no host scalar baked). ``sqnorm`` holds ||x_new||^2 (one reduction
# after the solve): non-finite => NaN status bit + attention, so the batch
# check still rewinds through the eager fallback exactly as on a BiCGSTAB
# step (the setter's NaN tripwire is otherwise absent on direct steps).
_DIRECT_RECORD_SRC = r"""
extern "C" __global__ void zero_field_direct_record(
    int* __restrict__ iters_ring,
    int* __restrict__ status_ring,
    int* __restrict__ attention,
    const long long* __restrict__ counter,
    const double* __restrict__ sqnorm
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    long long c = *counter;
    iters_ring[c] = 0;
    if (isfinite(*sqnorm)) {
        status_ring[c] = 0;
    } else {
        status_ring[c] = 1;
        attention[0] = 1;
    }
}
"""
zero_field_direct_record_rawkernel = cp.RawKernel(
    _DIRECT_RECORD_SRC, "zero_field_direct_record"
)

# A2 fused extrapolate + history shift. One pass: reads x (= psi_n) and
# h1..hp (= psi_{n-1}..psi_{n-p}), writes x0 = sum c_i u_{n-i} into x when
# do_extrap != 0, and shifts hp <- h_{p-1} ... h1 <- psi_n. Unused history
# pointers (p < 3) are never dereferenced. Coefficients are baked host scalars
# in the vector's real precision (float32 on c64).
_EXTRAP_SRC = r"""
extern "C" __global__ void warm_extrap_NAME(
    T* __restrict__ x,
    T* __restrict__ h1,
    T* __restrict__ h2,
    T* __restrict__ h3,
    const S c0, const S c1, const S c2, const S c3,
    const int p, const int do_extrap, const long long n
) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    T u0 = x[i];
    T u1 = h1[i];
    T u2 = (p >= 2) ? h2[i] : u1;
    T u3 = (p >= 3) ? h3[i] : u2;
    if (do_extrap) {
        T r;
        r.x = c0 * u0.x + c1 * u1.x + c2 * u2.x + c3 * u3.x;
        r.y = c0 * u0.y + c1 * u1.y + c2 * u2.y + c3 * u3.y;
        x[i] = r;
    }
    if (p >= 3) h3[i] = u2;
    if (p >= 2) h2[i] = u1;
    h1[i] = u0;
}
"""
warm_extrap_c128_rawkernel = cp.RawKernel(
    _EXTRAP_SRC.replace("NAME", "c128").replace("T*", "double2*")
    .replace("T ", "double2 ").replace("const S", "const double"),
    "warm_extrap_c128",
)
warm_extrap_c64_rawkernel = cp.RawKernel(
    _EXTRAP_SRC.replace("NAME", "c64").replace("T*", "float2*")
    .replace("T ", "float2 ").replace("const S", "const float"),
    "warm_extrap_c64",
)
# Fourth-order (cubic, 4-point) explicit extrapolation coefficients for the
# production warm start: x0 = 4*u_n - 6*u_{n-1} + 4*u_{n-2} - u_{n-3}.
_EXTRAP_COEFFS_CUBIC = (4.0, -6.0, 4.0, -1.0)
_EXTRAP_THREADS = 256


def _capture_alloc_tripwire(size: int):
    """Refuse any CuPy pool request inside the captured region.

    A pointer allocated during capture is baked into the graph; even a
    transient temporary is a hazard, because its block goes back to the pool
    and a later allocation reuses it while the graph keeps writing there. A
    before/after ``used_bytes`` comparison misses exactly those (freed, or
    replacing an existing buffer), so the pool allocator itself is swapped
    out for the duration of the capture and raises at the allocating site.
    """
    raise RuntimeError(
        f"conditional step-graph capture requested {int(size)} bytes from "
        "the CuPy pool inside the captured region (baked pointer hazard) — "
        "every buffer must be allocated before capture (warmup / on_run_start)"
    )


# Warm-start order: fixed at cubic (4-point) extrapolation, the sole
# production configuration (not configurable).
_EXTRAP_ORDER = 3


class _ConditionalRunnerMixin:
    """Capture and replay conditional WHILE graphs. Field handling and eager
    fallback steps come from the linear and elliptical base classes.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Device iteration counter for the WHILE loop (reset to 0 per step by
        # the pre-loop setter kernel).
        self.k = cp.zeros((), dtype=cp.int32)
        # The conditional body is captured on its own stream (see module doc).
        self._body_stream = cp.cuda.Stream(non_blocking=True)
        # (bits, fvar, extrap_valid) -> (graph_ptr, exec_ptr). One member per
        # hook-variant x field-variant x warm-start flavour; fvar is
        # FVAR_FULL on steps with a nonzero field and a reduced variant on
        # exactly-zero-field steps (FVAR_FIELD_FREE steps are direct solves);
        # extrap_valid is 1 only on steps whose p-deep history is valid
        # (always 0 at p = 0).
        self._cond_graphs: dict[tuple[int, int, int], tuple[int, int]] = {}
        self._maxiter = int(self.prop.maxiter)

        # Warm-start order: fixed at cubic (4-point) extrapolation (see
        # _EXTRAP_ORDER above; not configurable).
        self._extrap_p = _EXTRAP_ORDER
        # c128 only: the c64 path clamps tol to the 1e-6 mixed-reduce floor,
        # so "tighten one decade" is not actionable there.
        if self.work_dtype != cp.complex64 and self.tol > 1e-11:
            warnings.warn(
                f"warm start order {self._extrap_p} at bicgstab_tol "
                f"{self.tol:g}: an extrapolated guess stops BiCGSTAB closer "
                "to the threshold, so the delivered accuracy at a fixed "
                "bicgstab_tol drops with the order (e.g. 1.1e-9 -> 1.8e-8 "
                "for cubic extrapolation at tol 1e-10). Tighten bicgstab_tol "
                "by one decade to recover the zero-extrapolation accuracy "
                "(matched-accuracy runs at 1e-11 still measured a 1.5x "
                "speedup).",
                RuntimeWarning, stacklevel=3,
            )
        # Direct field-free step: the EXACT full-precision solve. A
        # mixed-precision preconditioner exposes its exact c128 solver as
        # exact_solve_inplace; a plain NumerovCNPreconditioner's solve_inplace
        # is already exact in the runner's working precision.
        self._direct_solve = (
            getattr(self.pre, "exact_solve_inplace", None)
            or self.pre.solve_inplace
        )
        # Warm start: p history buffers (allocated in run(), work dtype) +
        # host count of consecutive valid entries (0..p); extrapolation
        # needs == p.
        self._hist: list[cp.ndarray] = []
        self._hist_n = 0
        self._extrap_kernel = (
            warm_extrap_c64_rawkernel
            if self.work_dtype == cp.complex64
            else warm_extrap_c128_rawkernel
        )

    # -- direct-step / warm-start helpers ----------------------------------
    @staticmethod
    def _is_direct(fvar: int) -> bool:
        return int(fvar) == FVAR_FIELD_FREE

    def _launch_extrap(self, *, do_extrap: bool) -> None:
        """Fused warm-start kernel on the current stream (capture-safe: no allocation).
        ``do_extrap=False`` only shifts the history (steps without a valid
        history, and the eager warmup)."""
        p = self._extrap_p
        ws = self.ws
        h = self._hist
        real = np.float32 if self.work_dtype == cp.complex64 else np.float64
        c = _EXTRAP_COEFFS_CUBIC
        n = int(ws.x.size)
        blocks = (n + _EXTRAP_THREADS - 1) // _EXTRAP_THREADS
        self._extrap_kernel(
            (blocks,), (_EXTRAP_THREADS,),
            (
                ws.x, h[0], h[1] if p >= 2 else h[0], h[2] if p >= 3 else h[0],
                real(c[0]), real(c[1]), real(c[2]), real(c[3]),
                np.int32(p), np.int32(1 if do_extrap else 0), np.int64(n),
            ),
        )

    def _issue_postamble(self, bits: int) -> None:
        if self._bits_need_scratch(bits):
            self._sync_hook_x()
        for i, hook in enumerate(self.hooks):
            if bits & (1 << i):
                hook.capture(self)
        counter_increment_rawkernel((1,), (1,), (self.counter,))

    def _issue_direct_step(self, bits: int) -> None:
        """Field-free body (eager warmup AND captured graph): one exact block solve
        instead of a BiCGSTAB iteration. At exactly zero field the CN LHS
        equals the preconditioner's bands, so ``x = P^-1 b`` is the CN
        solution to round-off (local check: true residual ~1e-15)."""
        ws = self.ws
        self._fvar_active = FVAR_FIELD_FREE
        self._field_load()
        self._build_rhs_plain(ws)
        self._direct_solve(ws.b_buf)
        ws.x[...] = ws.b_buf
        _sqnorm_into(
            ws.x, ws.r_sqnorm, _pre_validated=ws.fast_reductions_enabled,
            partials=ws.reduction_partials,
        )
        zero_field_direct_record_rawkernel(
            (1,), (1,),
            (self.iters_ring, self.status_ring, self.attention, self.counter,
             ws.r_sqnorm),
        )
        self._issue_postamble(bits)

    def _issue_preamble(self, extrap: bool) -> bool:
        """field_load -> RHS (+ warm-start extrapolate/shift) ->
        BiCGSTAB preamble. The warm-start residual path is chosen here: the
        dual-output r0 shortcut only when x0 = psi_n."""
        ws = self.ws
        self._field_load()
        if extrap:
            # x0 != psi_n: plain RHS from psi_n, then overwrite x with the
            # extrapolated guess; the preamble recomputes r = b - A x0.
            self._build_rhs_plain(ws)
            self._launch_extrap(do_extrap=True)
            r_prefilled = False
        else:
            r_prefilled = bool(self._build_rhs(ws))
            if self._extrap_p:
                self._launch_extrap(do_extrap=False)  # history shift only
        bicgstab_conditional_preamble(
            self._matvec_into, self.pre.apply_into, ws.b_buf, ws,
            tol=self.tol, r_prefilled=r_prefilled,
        )
        return r_prefilled

    # -- setter kernel launch (shared by pre-loop and in-loop) --------------
    def _launch_setter(self, handle: int, stream_ptr: int, *, pre: int) -> None:
        ws = self.ws
        cg.launch_set_cond(
            handle, stream_ptr,
            r_sqnorm=int(ws.r_sqnorm.data.ptr),
            threshold_sq=int(ws.threshold_sq.data.ptr),
            bd_thresh_sq=int(ws.bd_thresh_sq.data.ptr),
            rho_prev=int(ws.rho_prev.data.ptr),
            rho_bd=int(ws.rho_bd.data.ptr),
            k=int(self.k.data.ptr),
            maxiter=self._maxiter,
            iters_ring=int(self.iters_ring.data.ptr),
            counter=int(self.counter.data.ptr),
            attention=int(self.attention.data.ptr),
            status_ring=int(self.status_ring.data.ptr),
            eps_breakdown=float(getattr(self.prop, "eps_breakdown", 1e-30)),
            pre=pre,
        )

    # -- warmup: prime JIT + memory pool + advance exactly one step ---------
    def _warmup_step(
        self, bits: int, fvar: int = FVAR_FULL, step_idx: int = 0
    ) -> int:
        """Run step ``step_idx`` eagerly (host-bounded loop, no conditional
        node) to compile every kernel, prime the variant's lazy machinery, and
        populate the memory pool before capture, advancing the state by one
        step. Returns the iteration count. The warmup never extrapolates
        (x0 = psi_n) but does shift the warm-start history."""
        ws = self.ws
        self._fvar_active = int(fvar)
        if self._is_direct(fvar):
            self._issue_direct_step(bits)
            return 0
        self._issue_preamble(extrap=False)
        iters = 0
        th = float(ws.threshold_sq.get())
        for _ in range(self._maxiter):
            if float(ws.r_sqnorm.get()) <= th:
                break
            bicgstab_conditional_body_once(
                self._matvec_into, self.pre.apply_into, ws,
                precond_inplace=getattr(self.pre, "solve_inplace", None),
            )
            iters += 1
        # A hard/NaN warmup step must trip attention like any graph-launched
        # step — the batch check can only repair steps that were flagged. (NaN
        # makes the loop's `<= th` comparison False, so it exhausts maxiter;
        # the post-loop read catches both cases.)
        r_final = float(ws.r_sqnorm.get())
        if not np.isfinite(r_final):
            self.status_ring[step_idx] = np.int32(1)
            self.attention[...] = 1
        elif r_final > th:
            self.status_ring[step_idx] = np.int32(2)
            self.attention[...] = 1
        # record telemetry for the warmed step (counter still equals step_idx)
        self.iters_ring[step_idx] = np.int32(iters)
        self._issue_postamble(bits)
        return iters

    # -- capture the single conditional graph for a hook-variant ------------
    def _capture_conditional_graph(
        self, bits: int, fvar: int = FVAR_FULL, extrap: int = 0, *,
        warmup: bool, step_idx: int = 0,
    ) -> int:
        """Capture the whole-step graph for ``(bits, fvar, extrap)``.
        Returns steps advanced (1 if this call also ran the warmup, else 0)."""
        from gpu_tdse.propagator._cusparse_raw import CusparseStreamGuard
        from gpu_tdse.propagator.precond_tridiag import capture_safe_cusparse

        gs = self.graph_stream
        bs = self._body_stream
        advanced = 0
        direct = self._is_direct(fvar)

        with capture_safe_cusparse():
            if warmup:
                with CusparseStreamGuard(int(gs.ptr), restore_stream_ptr=0):
                    with gs:
                        self._warmup_step(bits, fvar, step_idx)
                gs.synchronize()
                advanced = 1
            self._fvar_active = int(fvar)

            gs.synchronize()
            try:
                cg.begin_capture_plain(int(gs.ptr), cg.CAPTURE_RELAXED)
                with cp.cuda.using_allocator(_capture_alloc_tripwire):
                    if direct:
                        with CusparseStreamGuard(int(gs.ptr), restore_stream_ptr=0):
                            with gs:
                                self._issue_direct_step(bits)
                    else:
                        # --- preamble (gtsv2 on the outer stream) ---
                        with CusparseStreamGuard(int(gs.ptr), restore_stream_ptr=0):
                            with gs:
                                self._issue_preamble(extrap=bool(extrap))
                            # handle live -> pre-setter (reads r0) -> WHILE node.
                            handle = cg.create_handle(int(gs.ptr), default_value=1)
                            self._launch_setter(handle, int(gs.ptr), pre=1)
                            body = cg.add_while_node(int(gs.ptr), handle)

                        # --- conditional body (captured on the body stream) ---
                        with CusparseStreamGuard(int(bs.ptr), restore_stream_ptr=0):
                            cg.begin_capture(int(bs.ptr), body, cg.CAPTURE_RELAXED)
                            with bs:
                                bicgstab_conditional_body_once(
                                    self._matvec_into, self.pre.apply_into,
                                    self.ws,
                                    precond_inplace=getattr(
                                        self.pre, "solve_inplace", None
                                    ),
                                )
                            self._launch_setter(handle, int(bs.ptr), pre=0)
                            cg.end_capture(int(bs.ptr))

                        # --- postamble (observables + counter) on the outer
                        # stream. Rebind cuSPARSE to gs: an observable hook's H0
                        # application (e.g. the norm-energy hook's D1 term) may
                        # issue a gtsv2, which must capture onto gs — not the
                        # default stream the body guard restored.
                        with CusparseStreamGuard(int(gs.ptr), restore_stream_ptr=0):
                            with gs:
                                self._issue_postamble(bits)

                graph = cg.end_capture(int(gs.ptr))
            except BaseException:
                # A mid-capture exception (e.g. inside a hook, or the
                # allocation tripwire) leaves the stream capture open,
                # poisoning all later work on gs/bs — close both captures
                # (and free the partial graphs they return) before
                # propagating.
                # Only streams that ARE capturing: cudaStreamEndCapture on
                # a non-capturing stream fails with cudaErrorIllegalState
                # and that error stays latched in the .so's runtime, so the
                # next set_cond launch's cudaGetLastError() reports it.
                for _s in (bs, gs):
                    if not cp.cuda.runtime.streamIsCapturing(int(_s.ptr)):
                        continue
                    try:
                        partial = cg.end_capture(int(_s.ptr))
                    except Exception:
                        continue
                    try:
                        cg.graph_destroy(partial)
                    except Exception:
                        pass
                raise

        # CAPTURE_RELAXED tripwire: under relaxed mode, work issued to a
        # non-capturing stream silently executes eagerly and drops out of
        # the graph. A healthy whole-step capture has dozens of nodes; a
        # near-empty one means the body escaped.
        n_nodes = cg.graph_num_nodes(graph)
        if n_nodes < 5:
            try:
                cg.graph_destroy(graph)
            except Exception:
                pass
            raise RuntimeError(
                f"conditional step-graph capture produced only {n_nodes} "
                "nodes — captured work escaped to eager execution "
                "(CAPTURE_RELAXED silent drop)"
            )

        exec_ = cg.instantiate(graph)
        cg.upload(exec_, int(gs.ptr))
        self._cond_graphs[(bits, int(fvar), int(extrap))] = (graph, exec_)
        return advanced

    # -- lifetime ------------------------------------------------------------
    def close(self) -> None:
        """Destroy captured graphs + executables (idempotent).

        CuPy frees device *memory* on GC, but cudaGraph_t/cudaGraphExec_t are
        driver handles that leak until process exit unless destroyed — one
        family per runner adds up across a long test session. Rings
        and telemetry stay valid after close() (plain CuPy arrays)."""
        graphs, self._cond_graphs = dict(self._cond_graphs), {}
        for graph, exec_ in graphs.values():
            try:
                cg.exec_destroy(exec_)
            except Exception:
                pass
            try:
                cg.graph_destroy(graph)
            except Exception:
                pass

    def __del__(self):  # best-effort; driver calls close() explicitly
        try:
            self.close()
        except Exception:
            pass

    def _graph_exec_for(
        self, bits: int, fvar: int, extrap: int, step_idx: int
    ) -> tuple[int, int]:
        key = (bits, int(fvar), int(extrap))
        entry = self._cond_graphs.get(key)
        if entry is not None:
            return entry[1], 0
        # Warm per FIELD variant (not just once): the eager warmup primes the
        # variant's lazy machinery (D1 solver, z tables, cached casts) outside
        # stream capture — a variant first captured mid-run must not trigger
        # lazy cuSPARSE construction inside the capture.
        advanced = self._capture_conditional_graph(
            bits, fvar, extrap, warmup=int(fvar) not in self._warmed_fvars,
            step_idx=step_idx,
        )
        self._warmed_fvars.add(int(fvar))
        return self._cond_graphs[key][1], advanced

    # -- host loop ----------------------------------------------------------
    def run(self, u0: cp.ndarray, *, progress_every: int = 100) -> cp.ndarray:
        shape = tuple(u0.shape)
        ws = self._ensure_workspace(shape)
        ws.x[...] = cp.ascontiguousarray(u0.astype(self.work_dtype, copy=False))
        self.counter[...] = 0
        self.attention[...] = 0
        self.k[...] = 0
        self._hist_n = 0
        if self._extrap_p and (
            len(self._hist) != self._extrap_p
            or self._hist[0].shape != shape
            or self._hist[0].dtype != self.work_dtype
        ):
            self._hist = [
                cp.empty(shape, dtype=self.work_dtype)
                for _ in range(self._extrap_p)
            ]
        if self._extrap_p:
            # Prime the kernel (JIT + module load) outside any capture; the
            # history it writes is discarded by _hist_n = 0.
            self._launch_extrap(do_extrap=False)

        if self._hook_x_scratch is not None:
            # Match eager initial-state semantics: record psi0 pre-quantization.
            self._hook_x_scratch[...] = u0
        for hook in self.hooks:
            hook.on_run_start(self)

        t_start = time.perf_counter()
        gs = self.graph_stream
        default_stream = cp.cuda.get_current_stream()
        # Step indices a hook needs as a batch boundary (SnapshotStepHook's
        # --snapshot-at): its on_batch_end runs after the attention/fallback
        # repair, so the state it copies must be the batch-final one. Clamping
        # a batch short changes no step arithmetic -- the per-step graph, the
        # field variant and the warm-start history are all keyed on j.
        stops = sorted(
            {int(h.n_snap) for h in self.hooks if hasattr(h, "n_snap")}
        )
        n = 0
        iter_min, iter_max = self._maxiter, 0
        while n < self.n_steps:
            m = min(self.check_every, self.n_steps - n)
            for s_stop in stops:
                if n < s_stop < n + m:
                    m = s_stop - n
                    break
            self.u_checkpoint[...] = ws.x

            ev_in = cp.cuda.Event(disable_timing=True)
            ev_in.record(default_stream)
            gs.wait_event(ev_in)

            for j in range(n, n + m):
                bits = self._bits_of(j)
                fv = int(self._fvar_of[j])
                direct = self._is_direct(fv)
                extrap = int(
                    not direct
                    and self._extrap_p > 0
                    and self._hist_n >= self._extrap_p
                )
                exec_, advanced = self._graph_exec_for(bits, fv, extrap, j)
                # History bookkeeping (host mirror of the device shift): a
                # direct step neither shifts nor extrapolates -> invalidate.
                self._hist_n = (
                    0 if direct else min(self._hist_n + 1, self._extrap_p)
                )
                if advanced:
                    continue  # warmup executed step j
                cg.launch(exec_, int(gs.ptr))

            ev_out = cp.cuda.Event(disable_timing=True)
            ev_out.record(gs)
            default_stream.wait_event(ev_out)

            gs.synchronize()
            if int(self.attention.get()) != 0:
                self._attention_trips += 1
                self._fallback_batch(n, m)

            batch_iters = self.iters_ring[n:n + m].get()
            iter_min = min(iter_min, int(batch_iters.min()))
            iter_max = max(iter_max, int(batch_iters.max()))

            for hook in self.hooks:
                hook.on_batch_end(self, n, m)

            n += m
            if progress_every > 0 and (
                n % progress_every < m or n == self.n_steps
            ):
                elapsed = time.perf_counter() - t_start
                print(
                    f"  step {n}/{self.n_steps}  "
                    f"t={self.t0 + n * self.dt:.4f}  elapsed={elapsed:.1f}s  "
                    f"[cond iters {iter_min}-{iter_max}]"
                )

        cp.cuda.runtime.deviceSynchronize()
        return ws.x

    def _fallback_batch(self, n: int, m: int) -> None:
        """Rewind the batch and rerun eagerly with the solver's restart logic."""
        ws = self.ws
        ws.x[...] = self.u_checkpoint
        self.counter[...] = n
        self.attention[...] = 0
        self.k[...] = 0
        # The eager re-run does not maintain the warm-start history buffers.
        self._hist_n = 0
        for hook in self.hooks:
            hook.on_fallback_rewind(self, n)

        self._eager_fallback_steps += m
        self._begin_eager_fallback()
        u = ws.x
        for j in range(n, n + m):
            u, iters = self._eager_step(j, u)
            self.iters_ring[j] = np.int32(iters)
            self.status_ring[j] = np.int32(0)
            for hook in self.hooks:
                hook.eager_write(j, self._hook_eager_view(u))
        if u is not ws.x:
            ws.x[...] = u
        self.counter[...] = n + m
        self.attention[...] = 0

    # -- diagnostics --------------------------------------------------------
    def iteration_stats(self) -> dict:
        stats = super().iteration_stats()
        if stats.get("n_steps", 0) == 0:
            return stats
        stats["solver_mode"] = "conditional_graph"
        stats["warm_extrap_order"] = int(self._extrap_p)
        stats["precond_c64"] = hasattr(self.pre, "exact_solve_inplace")
        return stats


class ConditionalLinearStepGraphRunner(
    _ConditionalRunnerMixin, LinearStepGraphBase
):
    """Linear CN-BiCGSTAB conditional dynamic-stop runner."""


class ConditionalEllipticalStepGraphRunner(
    _ConditionalRunnerMixin, EllipticalStepGraphBase
):
    """Elliptical CN-BiCGSTAB conditional dynamic-stop runner."""
