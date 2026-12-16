"""Real-time driver for the TDSE propagation loop.

The driver is the ONLY place where the pulse value seen by the propagator is
selected. The default propagator contract receives a scalar A_t value (the
midpoint of the step), not a callable. This enforces the propagator/pulse
separation in the interface contract.

The midpoint value can come from either:
  - a precomputed ``A_mid_table`` (length N_steps, float64): the preferred
    high-performance path, avoiding an ``A_t_func(t)`` host call per step.
  - the ``A_t_func`` callable, evaluated at ``t + dt/2`` per step. Fallback
    path, still used when no table is supplied (e.g. small unit tests,
    ad-hoc callable pulses).

Both paths are bit-identical when the table is built from the same
``A_t_func`` on the same midpoint grid.
"""

from __future__ import annotations
import time
from typing import Callable, Optional, Sequence
import cupy as cp
import numpy as np

from gpu_tdse.wavefunction import Wavefunction
from gpu_tdse.propagator.base import Propagator


class Driver:
    """Orchestrates the real-time TDSE loop.

    Attributes:
        propagator: The Propagator instance (e.g. CrankNicolsonBiCGSTABPropagator).
        psi: Current Wavefunction state.
        t0: Start time.
        t1: End time.
        dt: Time step.
        A_t_func: Callable returning the vector potential at a given time,
                  or None for field-free propagation. Used both inside the
                  step loop (when ``A_mid_table`` is not supplied) and by
                  callbacks that may still want to query the pulse.
        A_mid_table: Optional precomputed array of length ``N_steps`` holding
                  ``A_t_func(t0 + (n + 0.5) * dt)`` for ``n = 0..N_steps-1``.
                  When supplied, the step loop reads ``A_mid_table[n]``
                  instead of calling ``A_t_func``.
        callbacks: List of callables invoked per step with (psi, t, step_idx).
        progress_every: Print progress every this many steps.
    """

    def __init__(
        self,
        propagator: Propagator,
        psi: Wavefunction,
        t0: float,
        t1: float,
        dt: float,
        A_t_func: Optional[Callable[[float], float]] = None,
        callbacks: Optional[list] = None,
        progress_every: int = 100,
        A_mid_table: Optional[Sequence[float]] = None,
        A_x_left_table: Optional[Sequence[float]] = None,
        A_y_left_table: Optional[Sequence[float]] = None,
        A_x_mid_table: Optional[Sequence[float]] = None,
        A_y_mid_table: Optional[Sequence[float]] = None,
        graph_hooks: Optional[Sequence] = None,
    ) -> None:
        self.propagator = propagator
        self.psi = psi
        self.t0 = t0
        self.t1 = t1
        self.dt = dt
        self.A_t_func = A_t_func
        self.callbacks = callbacks or []
        self.graph_hooks = tuple(graph_hooks or ())
        self.progress_every = progress_every
        self._step_count = 0
        self._wall_time = 0.0

        N_steps_expected = int(round((t1 - t0) / dt))

        def _validate_table(
            name: str, table: Optional[Sequence[float]]
        ) -> Optional[np.ndarray]:
            if table is None:
                return None
            arr = np.asarray(table, dtype=np.float64)
            if arr.ndim != 1:
                raise ValueError(f"{name} must be 1-D; got ndim={arr.ndim}")
            if arr.size != N_steps_expected:
                raise ValueError(
                    f"{name} length {arr.size} != expected N_steps "
                    f"{N_steps_expected} for t0={t0}, t1={t1}, dt={dt}"
                )
            return arr

        self.A_mid_table = _validate_table("A_mid_table", A_mid_table)
        self.A_x_left_table = _validate_table("A_x_left_table", A_x_left_table)
        self.A_y_left_table = _validate_table("A_y_left_table", A_y_left_table)
        self.A_x_mid_table = _validate_table("A_x_mid_table", A_x_mid_table)
        self.A_y_mid_table = _validate_table("A_y_mid_table", A_y_mid_table)

    def run(self) -> Wavefunction:
        """Execute the time loop from t0 to t1.

        Returns:
            Final Wavefunction after propagation.
        """
        N_steps = int(round((self.t1 - self.t0) / self.dt))
        t_start = time.perf_counter()

        # Emit initial (n=0) sample before advancing the wavefunction
        for cb in self.callbacks:
            cb(self.psi, self.t0, 0)

        has_table = self.A_mid_table is not None
        has_func = self.A_t_func is not None
        use_vector_fields = bool(getattr(self.propagator, "uses_vector_fields", False))
        step_vector = getattr(self.propagator, "step_vector", None)
        if use_vector_fields:
            if not callable(step_vector):
                raise RuntimeError(
                    f"{self.propagator.name()} declares uses_vector_fields but no step_vector()."
                )
            missing = [
                nm
                for nm, tb in (
                    ("A_x_left_table", self.A_x_left_table),
                    ("A_y_left_table", self.A_y_left_table),
                    ("A_x_mid_table", self.A_x_mid_table),
                    ("A_y_mid_table", self.A_y_mid_table),
                )
                if tb is None
            ]
            if missing:
                raise RuntimeError(
                    f"vector-field propagator requires all 4 field tables; missing {missing}"
                )
        # -- whole-step CUDA-graph path (cuda_graph_mode == "step") ---------
        # The runner owns the loop: one graph launch per step, one host
        # check every ~check_every steps, exact eager fallback on anomaly.
        # step_graph_engaged/step_graph_blockers let the CLI distinguish "the
        # graph ran and the hooks recorded" from "fell back to eager with the
        # hooks dark" — finalising unfired hooks writes empty artifacts.
        self.step_graph_engaged = False
        self.step_graph_blockers: list = []
        runner_factory = getattr(self.propagator, "make_step_graph_runner", None)
        if (
            getattr(self.propagator, "cuda_graph_mode", "off") == "step"
            and not callable(runner_factory)
        ):
            self.step_graph_blockers = ["propagator has no make_step_graph_runner"]
        if (
            getattr(self.propagator, "cuda_graph_mode", "off") == "step"
            and callable(runner_factory)
        ):
            # A vector-field propagator can still take the whole-step graph if
            # its factory consumes the (A_x, A_y) midpoint tables (elliptical).
            vector_graph = use_vector_fields and getattr(
                self.propagator, "supports_vector_step_graph", False
            )
            blockers = []
            if use_vector_fields and not vector_graph:
                blockers.append("non-scalar field stepping")
            if not use_vector_fields and self.A_mid_table is None:
                blockers.append("no A_mid_table")
            if self.callbacks:
                blockers.append(
                    "per-step callbacks (attach graph_hooks instead)"
                )
            runner = None
            if blockers:
                self.step_graph_blockers = blockers
                import warnings

                warnings.warn(
                    "--cn-cuda-graph step requested but the whole-step graph "
                    f"cannot engage ({'; '.join(blockers)}); running the "
                    "eager loop.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                if vector_graph:
                    runner = runner_factory(
                        self.A_x_mid_table, self.A_y_mid_table, N_steps,
                        t0=self.t0, hooks=self.graph_hooks,
                    )
                else:
                    runner = runner_factory(
                        self.A_mid_table, N_steps, t0=self.t0,
                        hooks=self.graph_hooks,
                    )
            if not blockers and runner is None:
                # No conditional-node support on this box (nvcc < 12.4, driver
                # < 12.4, or GPU_TDSE_CN_COND=0); fall back to the eager loop.
                self.step_graph_blockers = ["conditional CUDA graph unavailable"]
                import warnings

                warnings.warn(
                    "--cn-cuda-graph step requested but the conditional "
                    "dynamic-stop graph is unavailable; running the eager "
                    "loop. Install a CUDA toolkit with nvcc >= 12.4 (or set "
                    "GPU_TDSE_NVCC) to enable it.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            if not self.step_graph_blockers:
                self.step_graph_engaged = True
                try:
                    result = runner.run(
                        self.psi.array, progress_every=self.progress_every
                    )
                    if result.dtype != self.psi.array.dtype:
                        # c64 runner: upcast back to the psi container dtype
                        # (mirrors the eager _step_c64 astype(u.dtype) return).
                        result = result.astype(self.psi.array.dtype)
                    self.psi.array = result
                finally:
                    # Conditional runners hold cudaGraph/Exec driver handles
                    # that only free explicitly; rings/telemetry survive.
                    _close = getattr(runner, "close", None)
                    if callable(_close):
                        _close()
                cp.cuda.runtime.deviceSynchronize()
                self._wall_time = time.perf_counter() - t_start
                self._step_count = N_steps
                return self.psi

        # Eager loop: drop any runner left over from a previous step-graph
        # run so iteration_stats() reports THIS run's _iter_log, not the old
        # runner's rings.
        if getattr(self.propagator, "_step_graph_runner", None) is not None:
            self.propagator._step_graph_runner = None

        for n in range(N_steps):
            t = self.t0 + n * self.dt
            if use_vector_fields:
                axl = float(self.A_x_left_table[n])
                ayl = float(self.A_y_left_table[n])
                axm = float(self.A_x_mid_table[n])
                aym = float(self.A_y_mid_table[n])
                self.psi.array = step_vector(
                    self.psi.array, t, self.dt, axl, ayl, axm, aym
                )
            else:
                # Driver supplies the propagator with a scalar midpoint A value.
                if has_table:
                    A_mid = float(self.A_mid_table[n])
                elif has_func:
                    A_mid = float(self.A_t_func(t + self.dt / 2))
                else:
                    A_mid = 0.0
                self.psi.array = self.propagator.step(self.psi.array, t, self.dt, A_mid)
            for cb in self.callbacks:
                cb(self.psi, t + self.dt, n + 1)
            if self.progress_every > 0 and (n + 1) % self.progress_every == 0:
                cp.cuda.runtime.deviceSynchronize()
                elapsed = time.perf_counter() - t_start
                print(
                    f"  step {n+1}/{N_steps}  t={t+self.dt:.4f}  elapsed={elapsed:.1f}s"
                )

        cp.cuda.runtime.deviceSynchronize()
        self._wall_time = time.perf_counter() - t_start
        self._step_count = N_steps
        return self.psi

    @property
    def timing(self) -> dict:
        """Timing summary after run() completes."""
        return {
            "wall_time_s": self._wall_time,
            "n_steps": self._step_count,
            "dt": self.dt,
            "propagator": self.propagator.name(),
        }
