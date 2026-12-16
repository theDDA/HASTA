"""gpu-tdse-propagate: real-time laser propagation with observables."""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)


def _effective_bicgstab_tol(prop) -> float:
    """Effective BiCGSTAB tolerance after the c64 clamp: c64 runs cannot
    reach below the mixed-reduce 1e-6 floor, so this reports what the
    solver actually used rather than the requested ``prop.tol``.
    """
    tol = float(prop.tol)
    if str(getattr(prop, "precision", "c128")) == "c64":
        tol = max(tol, 1e-6)
    return tol

def _precond_record(prop) -> dict:
    """Preconditioner backend the run solved with (cuSPARSE / PTA variant /
    the ``auto`` timing table) per solver the propagator built; ``None``
    entries are preconditioners the run never needed."""
    from gpu_tdse.propagator.precond_tridiag import describe_preconditioner

    rec = {"backend": "auto"}
    for name in ("_precond_rt", "_precond_rt_c64", "_precond", "_precond_c64"):
        if hasattr(prop, name):
            rec[name.lstrip("_")] = describe_preconditioner(getattr(prop, name))
    return rec



def _require_step_graph(args, *, elliptical: bool, c128: bool) -> None:
    """Refuse ``--cn-cuda-graph step`` up front when it cannot engage, so the
    CLI does not run the whole propagation eagerly with the in-graph
    observable hooks silently dark. Two blockers: elliptical + complex64
    (the step hooks are complex128-only) and no conditional-node CUDA
    toolchain (nvcc/driver < 12.4, or ``GPU_TDSE_CN_COND=0``). Use
    ``--cn-cuda-graph off`` to run eager on purpose.
    """
    if getattr(args, "cn_cuda_graph", "off") != "step":
        return
    if elliptical and not c128:
        raise NotImplementedError(
            "--cn-cuda-graph step is complex128-only on the elliptical path "
            "(EllipticalSurfaceStepHook / the norm-energy hook are "
            "complex128-only), but --dtype complex64 was requested. "
            "This used to fall back to the eager loop with a RuntimeWarning, "
            "1.3-1.9x slower than the graph and silently not what was asked "
            "for. Use --dtype complex128 (the default), or --cn-cuda-graph "
            "off to run the eager loop on purpose."
        )
    from gpu_tdse.propagator import _cuda_graph_cond

    if not _cuda_graph_cond.available():
        raise RuntimeError(
            "--cn-cuda-graph step requested but the CUDA conditional "
            "dynamic-stop graph is unavailable on this box: "
            f"{_cuda_graph_cond.probe_reason()}. The whole propagation would "
            "run eager with the in-graph observables dark and fail only at "
            "the end. Install a CUDA toolkit with nvcc >= 12.4 (or set "
            "GPU_TDSE_NVCC), or pass --cn-cuda-graph off to run the eager "
            "loop on purpose."
        )


def _ensure_step_graph_engaged(driver, graph_hooks) -> None:
    """Hard-stop if step-graph hooks were attached but the graph never engaged.

    The Driver can fall back to its eager loop after the CLI already cleared
    the eager callbacks; without this check the unfired hooks would silently
    finalise all-zero/NaN artifacts.
    """
    if graph_hooks and not getattr(driver, "step_graph_engaged", False):
        blockers = "; ".join(getattr(driver, "step_graph_blockers", [])) or (
            "unknown blocker"
        )
        raise RuntimeError(
            "step-graph hooks were attached but the whole-step graph never "
            f"engaged ({blockers}); the observable artifacts would be empty. "
            "Re-run with --cn-cuda-graph off (eager observables) or remove "
            "the blocker."
        )


def _resolve_snapshot_step(args, t0: float, dt: float, n_steps: int):
    """Step index for ``--snapshot-at``, or ``None`` when it was not given.

    ``phi_taup_snapshot.npy`` is psi(end-of-run) by default, which is the
    wrong state for i-SURFV on a deck that propagates past the pulse (the
    absorber has already eaten the continuum). ``--snapshot-at tau_p``
    captures psi mid-run instead. T must land exactly on a step boundary: the
    snapshot is a state the loop actually visits, never an interpolation.
    """
    T = getattr(args, "snapshot_at", None)
    if T is None:
        return None
    T = float(T)
    t_end = t0 + n_steps * dt
    if T < t0 - 1e-9 or T > t_end + 1e-9:
        raise ValueError(
            f"--snapshot-at {T!r} is outside the propagated window "
            f"[{t0!r}, {t_end!r}] a.u."
        )
    n_snap = int(round((T - t0) / dt))
    n_snap = min(max(n_snap, 0), n_steps)
    tol = 1e-9 * max(1.0, abs(T))
    if abs(T - (t0 + n_snap * dt)) > tol:
        raise ValueError(
            f"--snapshot-at {T!r} does not land on a step boundary: the "
            f"nearest is t = {t0 + n_snap * dt!r} (t0={t0!r}, dt={dt!r}, "
            f"tolerance {tol:.3g}). Pick a time that is an exact multiple of "
            "dt from t0."
        )
    return n_snap


def _snapshot_eager_callback(n_snap: int, holder: list):
    """Per-step callback that copies psi at step ``n_snap``.

    ``propagator.step`` returns a workspace VIEW that the next step overwrites,
    so the copy is mandatory.
    """

    def _cb(psi, t, n):
        if n == n_snap:
            holder.append(psi.array.copy())

    return _cb


def _write_snapshot_from(holder: list, out_dir) -> None:
    import cupy as cp
    import numpy as np

    if not holder:
        raise RuntimeError(
            "--snapshot-at: the requested step was never reached; no snapshot "
            "was captured."
        )
    np.save(Path(out_dir) / "phi_taup_snapshot.npy", cp.asnumpy(holder[-1]))


def _compute_linear_ground_state_radial(args, state_label, state_l, spec=None):
    """Compute the physical bound-state reduced radial u_{state_l}(r).

    Builds a temporary LINEAR (single-m) grid + ``RadialHamiltonian`` and
    runs ITP there, independent of the elliptical caller. When the resolved
    Tong-Lin ``spec`` carries ``valence_radial_index > 0`` for this state
    (e.g. Ar 3p, the 2nd l=1 bound state, not the lowest 2p), that excited
    radial state is selected via ``find_bound_state_by_radial_index``;
    otherwise the lowest state locked to ``state_l`` is used. Returns
    ``(u_row, bound_energy)``: the reduced radial array for the target l-row
    (ready to embed into the elliptical (NLM, Nr) array) and its energy.
    """
    import copy
    import cupy as cp
    from gpu_tdse.grid import GridRadial, GridRadialArrays
    from gpu_tdse.hamiltonian import RadialHamiltonian
    from gpu_tdse.ground_state import find_initial_state
    from gpu_tdse.cli.common import (
        _dtype_pairs,
        build_radial_operator,
        build_propagator,
    )
    from gpu_tdse.potential import coulomb_potential, tong_lin_potential, cutoff_potential

    real_dtype, complex_dtype = _dtype_pairs()[getattr(args, "dtype", "complex128")]

    # Temporary LINEAR grid (single m=0, multi_m=False).
    g_lin = GridRadial(
        rmax=args.rmax, Nr=args.Nr, lmax=args.lmax, m_set=(0,), multi_m=False
    )
    ga_lin = GridRadialArrays(g_lin, real_dtype)

    # Inner radial potential + optional Coulomb cutoff (same physics config).
    if args.atom == "H" and getattr(args, "potential_json", None) is None:
        V_inner = coulomb_potential(ga_lin, Z=1.0)
    else:
        from gpu_tdse.cli.common import resolve_tong_lin_spec

        spec = resolve_tong_lin_spec(args)
        V_inner = tong_lin_potential(ga_lin, spec)
    cutoff_Rco = getattr(args, "cutoff_Rco", None)
    cutoff_smoothing = getattr(args, "cutoff_smoothing", "cosine")
    if cutoff_Rco is not None:
        V_radial = cutoff_potential(V_inner, ga_lin, cutoff_Rco, cutoff_smoothing)
    else:
        V_radial = V_inner

    radial_op = build_radial_operator(args, ga_lin, V_radial, V_im=None)
    H_itp = RadialHamiltonian(
        ga_lin, V_radial, V_im=None, radial_operator=radial_op, m=0
    )

    # Select the correct radial state. For valence orbitals that are NOT the
    # lowest state of their l (e.g. Ar 3p is the 2nd l=1 bound state), the atom
    # spec records valence_radial_index; honour it so we do not collapse to the
    # deeper node-free state (2p) instead of the physical valence orbital.
    if spec is None and args.atom != "H":
        try:
            from gpu_tdse.cli.common import resolve_tong_lin_spec

            spec = resolve_tong_lin_spec(args)
        except Exception:
            spec = None
    radial_index = (
        int(spec.valence_radial_index)
        if spec is not None
        and getattr(spec, "valence_state", None) == state_label
        and getattr(spec, "valence_radial_index", None) is not None
        else 0
    )

    if getattr(args, "ground_state_method", "itp") == "eigensolver":
        from gpu_tdse.ground_state import (
            find_bound_state_by_radial_index_v2,
            find_initial_state_v2,
        )

        if radial_index > 0:
            psi0, _energy, _ = find_bound_state_by_radial_index_v2(
                ga_lin,
                H_itp,
                state_label=state_label,
                radial_index=radial_index,
                tol=args.itp_tol,
                max_iters=100,
                cache_path=None,
                complex_dtype=complex_dtype,
            )
        else:
            psi0, _energy, _ = find_initial_state_v2(
                ga_lin,
                H_itp,
                initial_state=state_label,
                tol=args.itp_tol,
                max_iters=100,
                cache_path=None,
                complex_dtype=complex_dtype,
                lock_l=state_l,
            )
    else:
        # Force the LINEAR CN-BiCGSTAB branch for the ITP propagator.
        args_lin = copy.copy(args)
        args_lin.polarisation = "linear"
        args_lin.propagator = "cn-bicgstab"

        if radial_index > 0:
            from gpu_tdse.ground_state import find_bound_state_by_radial_index

            psi0, _energy, _ = find_bound_state_by_radial_index(
                ga_lin,
                H_itp,
                lambda: build_propagator(args_lin, H_itp),
                state_label=state_label,
                radial_index=radial_index,
                dt_imag=args.dt_imag,
                tol=args.itp_tol,
                max_iters=args.itp_max_iters,
                progress_every=getattr(args, "progress_every", 100),
                cache_path=None,
                complex_dtype=complex_dtype,
            )
        else:
            prop_itp = build_propagator(args_lin, H_itp)
            psi0, _energy, _ = find_initial_state(
                ga_lin,
                H_itp,
                prop_itp,
                dt_imag=args.dt_imag,
                tol=args.itp_tol,
                max_iters=args.itp_max_iters,
                progress_every=getattr(args, "progress_every", 100),
                cache_path=None,
                initial_state=state_label,
                complex_dtype=complex_dtype,
                lock_l=state_l,
            )
    # psi0.array is (lmax+1, Nr); take the target l-row reduced radial.
    return cp.asnumpy(psi0.array[int(state_l)]), float(_energy)


def _run_elliptical(args, ctx, pulse, laser2, envelope, delay_TL):
    """Elliptical propagation branch: physical ground state + CN-BiCGSTAB.

    Builds the EllipticalRadialHamiltonian over the (NLM, Nr) multi-m grid,
    seeds psi0 with the physical bound state computed on a temporary linear
    grid (embedded into the requested (l0, m) channel), builds vector A(t)
    tables, runs the Driver, and writes run_config.json with the elliptical
    polarisation/ellipticity/helicity keys. When --rl is given, records the
    multi-m surface buffer via EllipticalSurfaceRecorder.
    """
    import numpy as np
    import cupy as cp
    from gpu_tdse.wavefunction import Wavefunction
    from gpu_tdse.lm_index import lm_idx
    from gpu_tdse.driver import Driver
    from gpu_tdse.io import write_run_config, write_timing
    from gpu_tdse.pulses import build_elliptical_A, EllipticalPulse
    from gpu_tdse.hamiltonian_elliptical import EllipticalRadialHamiltonian
    from gpu_tdse.numerov_elliptical import QpropNumerovOperatorMultiM
    from gpu_tdse.ground_state import parse_state_label

    ga = ctx.ga
    complex_dtype = ctx.complex_dtype

    # Build the elliptical multi-m radial operator + Hamiltonian (with IAP for
    # real-time propagation).  ctx was built want_iap=True, so ctx.V_im is set.
    coulomb_Z = getattr(ctx.radial_operator, "coulomb_Z", None)
    radial_ell = QpropNumerovOperatorMultiM(
        ga, ctx.V_radial, coulomb_Z=coulomb_Z, V_im=ctx.V_im
    )
    H_ell = EllipticalRadialHamiltonian(
        ga, ctx.V_radial, V_im=ctx.V_im, radial_operator=radial_ell
    )

    # Build elliptical propagator on the elliptical Hamiltonian.
    from gpu_tdse.cli.common import build_propagator
    prop_rt = build_propagator(args, H_ell)

    # Radial state is independent of m: compute on the temporary m=0 linear
    # grid, then embed into the seed channel. Initial state is resolved from
    # the atom spec's valence (e.g. Ar -> 3p), honouring valence_radial_index
    # so Ar 3p isn't collapsed to the deeper 2p.
    from gpu_tdse.cli.common import initial_state_label, potential_cache_fields

    ctx_spec = getattr(ctx, "spec", None)
    state_label = initial_state_label(args, ctx_spec)
    _, state_l = parse_state_label(state_label)
    if state_l is None:
        state_l = 0
    state_m = int(getattr(args, "m", 0))
    if abs(state_m) > state_l:
        raise ValueError(f"initial state {state_label} requires |m| <= {state_l}, got m={state_m}")
    psi0 = Wavefunction.zero(ga, complex_dtype)
    u_l0, bound_energy = _compute_linear_ground_state_radial(
        args, state_label, state_l, ctx_spec
    )
    psi0.array[lm_idx(state_l, state_m)] = cp.asarray(u_l0, dtype=complex_dtype)
    psi0.normalise()

    # Calibration enforcement (parity with the linear path): a run tagged as
    # a calibrated Tong-Lin atom must sit at the target Ip.
    potential_fields = potential_cache_fields(args, ctx_spec)
    target_ip = potential_fields.get("target_ip_au")
    if getattr(args, "require_calibrated_bound_state", False):
        if target_ip is None:
            raise ValueError(
                "--require-calibrated-bound-state needs target_ip_au metadata"
            )
        if potential_fields.get("potential_kind") == "tong_lin" and not (
            potential_fields.get("potential_calibration_hash")
        ):
            raise RuntimeError(
                "--require-calibrated-bound-state needs Tong-Lin calibration "
                "metadata with a potential_calibration_hash; run "
                "gpu-tdse-calibrate-potential and pass --potential-json."
            )
        err = abs(float(bound_energy) + float(target_ip))
        if err > args.bound_energy_tol:
            raise RuntimeError(
                f"Bound state {state_label} is not calibrated: "
                f"E={bound_energy:.12f}, target=-{target_ip:.12f}, "
                f"|error|={err:.3e} > {args.bound_energy_tol:.3e}"
            )

    # Timing: pulse window
    t0 = 0.0
    omega_au, E0_au, period_au, t1 = pulse.linear.au()
    T_L = 2.0 * np.pi / omega_au
    laser_start_TL = getattr(args, "laser_start_tl", 0.0)
    if laser_start_TL != 0.0:
        t1 = t1 + laser_start_TL * T_L
    T_pulse = t1
    if laser2 is not None:
        import warnings
        from gpu_tdse.pulses import recommended_window

        t_lo_c, t_hi_c = recommended_window(
            pulse.linear, envelope=envelope, laser2=laser2.linear,
            delay_TL=delay_TL, laser_start_TL=laser_start_TL, pad_TL=0.0,
        )
        if getattr(args, "pulse_window", "primary") == "composite":
            if t_lo_c < -1e-9:
                raise ValueError(
                    f"--pulse-window composite: the secondary pulse starts at "
                    f"t = {t_lo_c:.3f} a.u. < 0 and would be truncated; "
                    "shift both pulses with --laser-start-tl"
                )
            T_pulse = max(T_pulse, t_hi_c)
        elif t_hi_c > T_pulse + 1e-9 or t_lo_c < t0 - 1e-9:
            warnings.warn(
                "secondary pulse extends outside the primary window; pass "
                "--pulse-window composite (and --laser-start-tl if it starts "
                "before t=0) to cover it.", stacklevel=2,
            )
    N_extra = (
        int(round(args.hhg_postpulse_cycles * T_L / args.dt))
        if hasattr(args, "hhg_postpulse_cycles")
        else 0
    )
    if getattr(args, "t_final", None) is not None:
        t1_extended = float(args.t_final)
    elif N_extra > 0:
        t1_extended = T_pulse + N_extra * args.dt
    else:
        t1_extended = T_pulse
    if getattr(args, "max_steps", None) is not None:
        t1_extended = min(t1_extended, t0 + args.max_steps * args.dt)

    N_steps_run = int(round((t1_extended - t0) / args.dt))
    n_snap = _resolve_snapshot_step(args, t0, args.dt, N_steps_run)

    # Build vector tables: (A_x, A_y) at t_left and t_mid.
    t_left_arr = t0 + np.arange(N_steps_run) * args.dt
    t_mid_arr = t0 + (np.arange(N_steps_run) + 0.5) * args.dt
    t_samp_arr = t0 + np.arange(N_steps_run + 1) * args.dt

    # Ensure pulse is EllipticalPulse (it should be at this point)
    assert isinstance(pulse, EllipticalPulse), (
        f"Elliptical branch requires EllipticalPulse, got {type(pulse)}"
    )

    def _get_tables(t_arr):
        Ax, Ay = build_elliptical_A(
            t_arr,
            pulse,
            envelope=envelope,
            laser2=laser2,
            laser2_envelope=getattr(args, "laser2_envelope", "sin2"),
            delay_TL=delay_TL,
            laser_start_TL=laser_start_TL,
        )
        if hasattr(Ax, "get"):
            Ax = Ax.get()
        if hasattr(Ay, "get"):
            Ay = Ay.get()
        Ax = np.asarray(Ax, dtype=np.float64)
        Ay = np.asarray(Ay, dtype=np.float64)
        if N_extra > 0:
            Ax = np.where(t_arr > T_pulse, 0.0, Ax)
            Ay = np.where(t_arr > T_pulse, 0.0, Ay)
        return Ax, Ay

    A_x_left, A_y_left = _get_tables(t_left_arr)
    A_x_mid, A_y_mid = _get_tables(t_mid_arr)
    A_x_samp, A_y_samp = _get_tables(t_samp_arr)

    args.out.mkdir(parents=True, exist_ok=True)

    np.save(args.out / "A_x_t.npy", A_x_samp)
    np.save(args.out / "A_y_t.npy", A_y_samp)
    np.save(args.out / "t_arr.npy", t_samp_arr)

    # ── Norm/energy + vector HHG observables (parity with the linear path) ──
    from gpu_tdse.observables.norm import NormEnergy
    from gpu_tdse.observables.hhg_elliptical import HHGAccelerationElliptical

    # E = -dA/dt from the same vector A tables the propagation uses (they
    # already carry laser_start_TL, the second pulse, and post-pulse zeroing).
    Ex_tab = -np.gradient(A_x_samp, args.dt)
    Ey_tab = -np.gradient(A_y_samp, args.dt)
    # Out-of-plane field is always zero (xy-plane-only propagation); accel_z /
    # dipole_z remain legitimate HHG observables driven by this zero field.
    Ez_tab = np.zeros_like(Ex_tab)

    def _tab_lookup(tab):
        _n = tab.shape[0]

        def _f(t: float) -> float:
            i = int(round((float(t) - t0) / args.dt))
            if i < 0:
                i = 0
            elif i >= _n:
                i = _n - 1
            return float(tab[i])

        return _f

    _omega_meta = float(omega_au)
    _Up_meta = (float(E0_au) ** 2) / (4.0 * _omega_meta**2) if _omega_meta else None
    from gpu_tdse.units import IONIZATION_POTENTIAL_AU

    _Ip_meta = target_ip if target_ip is not None else IONIZATION_POTENTIAL_AU.get(args.atom)

    norm_obs = NormEnergy(H_ell, record_every=10)
    hhg_obs = HHGAccelerationElliptical(
        ga,
        ctx.dV_dr,
        ga.grid.lmax,
        E_x_func=_tab_lookup(Ex_tab),
        E_y_func=_tab_lookup(Ey_tab),
        E_z_func=_tab_lookup(Ez_tab),
        omega0_au=_omega_meta,
        Ip_au=_Ip_meta,
        Up_au=_Up_meta,
    )

    callbacks = [
        lambda psi, t, n: norm_obs.record(psi, t, n),
        lambda psi, t, n: hhg_obs.record(psi, t, n),
    ]
    snap_holder: list = []
    if n_snap is not None:
        callbacks.append(_snapshot_eager_callback(n_snap, snap_holder))
    graph_hooks: tuple = ()
    recorder = None
    if getattr(args, "rl", None) is not None:
        from gpu_tdse.recorder_elliptical import EllipticalSurfaceRecorder

        recorder = EllipticalSurfaceRecorder(
            ga,
            R_l=args.rl,
            lmax=ga.grid.lmax,
            out_path=args.out / "surface_buffer.h5",
            complex_dtype=complex_dtype,
            R_co=args.cutoff_Rco,
            W_im=args.W_im,
            radial_operator=radial_ell,
        )

        def _recorder_cb(psi, t, n, _rec=recorder):
            if n == 0:
                _rec.record_initial(psi, t, float(A_x_samp[0]), float(A_y_samp[0]))
            else:
                _rec.record(psi, t, float(A_x_samp[n]), float(A_y_samp[n]), n)

        callbacks.append(_recorder_cb)

    _require_step_graph(
        args, elliptical=True, c128=complex_dtype == cp.complex128
    )
    if getattr(args, "cn_cuda_graph", "off") == "step":
        from gpu_tdse.observables.step_hooks import (
            EllipticalSurfaceStepHook,
            HHGEllipticalStepHook,
            NormEnergyStepHook,
        )

        _hooks = [
            NormEnergyStepHook(H_ell, 10, N_steps_run, t0, args.dt),
            HHGEllipticalStepHook(
                hhg_obs, Ex_tab, Ey_tab, Ez_tab, N_steps_run, t0, args.dt
            ),
        ]
        if recorder is not None:
            _hooks.append(
                EllipticalSurfaceStepHook(
                    recorder,
                    N_steps_run,
                    t0,
                    args.dt,
                    A_x_samp,
                    A_y_samp,
                )
            )
        if n_snap is not None:
            from gpu_tdse.observables.step_hooks import SnapshotStepHook

            # Must stay LAST: hook bit-index (1 << i in enumerate(hooks)) keys
            # the captured graph flavour, so appending here preserves every
            # other hook's index.
            _hooks.append(SnapshotStepHook(n_snap, psi0.array.dtype))
        graph_hooks = tuple(_hooks)
        callbacks = []

    driver = Driver(
        prop_rt,
        psi0,
        t0=t0,
        t1=t1_extended,
        dt=args.dt,
        A_x_left_table=A_x_left,
        A_y_left_table=A_y_left,
        A_x_mid_table=A_x_mid,
        A_y_mid_table=A_y_mid,
        callbacks=callbacks,
        progress_every=getattr(args, "progress_every", 100),
        graph_hooks=graph_hooks,
    )
    driver.run()

    _ensure_step_graph_engaged(driver, graph_hooks)
    if graph_hooks:
        # Step-graph mode: the hooks (norm/energy, vector HHG, surface,
        # snapshot) each write their own artifact; the eager observables
        # recorded nothing.
        for _hook in graph_hooks:
            _hook.finalise(args.out)
        if recorder is not None and n_snap is None:
            recorder.save_snapshot(psi0, args.out)
    else:
        # Eager mode: finalise the norm/energy + vector HHG observables and the
        # optional surface recorder.
        norm_obs.finalise(args.out)
        hhg_obs.finalise(args.out)
        if n_snap is not None:
            _write_snapshot_from(snap_holder, args.out)
        if recorder is not None:
            if n_snap is None:
                recorder.save_snapshot(psi0, args.out)
            recorder.finalise(args.out)

    write_timing(
        args.out,
        {
            "stage": "propagate",
            **driver.timing,
            "lmax": getattr(args, "lmax", None),
            "Nr": getattr(args, "Nr", None),
        },
    )

    # Final wavefunction (parity with the linear propagate CLI).
    np.save(args.out / "psi_final.npy", cp.asnumpy(psi0.array))

    # Solver stats: the whole-step-graph runner's dict when it engaged
    # (--cn-cuda-graph step), else the eager per-step iteration_stats list.
    import json as _json
    runner = getattr(prop_rt, "_step_graph_runner", None)
    if runner is not None:
        _stats = runner.iteration_stats()
    else:
        _stats = {
            "n_steps": len(prop_rt.iteration_stats),
            "per_step": prop_rt.iteration_stats,
        }
    _stats["bicgstab_tol_effective"] = _effective_bicgstab_tol(prop_rt)
    _stats["precond_backend"] = _precond_record(prop_rt)
    with open(args.out / "bicgstab_iters.json", "w") as _f:
        _json.dump(_stats, _f, indent=2)

    # Build run_config.json with polarisation/ellipticity/helicity keys
    config = {
        "atom": args.atom,
        "propagator": args.propagator,
        "propagator_name": prop_rt.name(),
        "dt": args.dt,
        "lmax": args.lmax,
        "m": getattr(args, "m", 0),
        "polarisation": "elliptical",
        "bound_energy_au": float(bound_energy),
        "initial_norm2": 1.0,
        "propagation_start_time_au": float(t0),
        "ellipticity": float(pulse.ellipticity),
        "helicity": int(pulse.helicity),
        # Geometry + potential shape: i-SURFC's untruncated-potential guard
        # reads cutoff_Rco (and geometry) from run_config, so both must be
        # recorded here for elliptical runs too.
        "rmax": float(args.rmax),
        "Nr": int(args.Nr),
        "initial_state": getattr(args, "initial_state", None),
        # The snapshot i-SURFV/i-SURFC resolve from is psi(end-of-run), or
        # psi(--snapshot-at) when that was asked for; they verify this against
        # their tau_p rather than trusting the deck.
        "snapshot_time_au": float(
            t_samp_arr[-1] if n_snap is None else t0 + n_snap * args.dt
        ),
        "cutoff_Rco": getattr(args, "cutoff_Rco", None),
        "cutoff_smoothing": getattr(args, "cutoff_smoothing", None),
        "rl": getattr(args, "rl", None),
        "R_im": getattr(args, "R_im", None),
        "W_im": getattr(args, "W_im", None),
        "V_im_max": getattr(args, "V_im_max", None),
        "wavelength_nm": args.wavelength,
        "intensity_Wcm2": args.intensity,
        "Ndur": args.Ndur,
        "envelope": envelope,
        "omega0_au": float(omega_au),
        "E0_au": float(E0_au),
        "cep": args.cep,
        "delay": delay_TL,
        "laser2": getattr(args, "laser2", None),
        "laser2_envelope": getattr(args, "laser2_envelope", "sin2"),
        "ramp_cycles": getattr(args, "ramp_cycles", 2.0),
        "laser2_ramp_cycles": getattr(args, "laser2_ramp_cycles", 2.0),
        "pulse_window": getattr(args, "pulse_window", "primary"),
        # End of the selected field window (including secondary pulse); read
        # by gpu-tdse-hhg for its post-pulse t_f search. See the linear path.
        "laser_start_TL": laser_start_TL,
        "pulse_end_au": float(T_pulse),
        # Solver provenance, mirroring the linear path (precision, BiCGSTAB
        # settings actually used).
        "propagation_precision": getattr(args, "propagation_precision", None),
        "bicgstab_tol": getattr(args, "bicgstab_tol", None),
        # What the solver actually used: c64 clamps to the 1e-6 mixed-reduce
        # floor, so the requested value alone misreports the run.
        "bicgstab_tol_effective": _effective_bicgstab_tol(prop_rt),
        "bicgstab_maxiter": getattr(args, "bicgstab_maxiter", None),
        "bicgstab_sync_batch_K": getattr(args, "bicgstab_sync_batch_K", None),
        # Effective values (env overrides folded in at construction).
        "bicgstab_warm_extrap": getattr(prop_rt, "warm_extrap", None),
        "precond_c64": getattr(prop_rt, "precond_c64", None),
        "precond_backend": _precond_record(prop_rt),
    }
    # Record second-pulse EllipticalPulse metadata if present
    if isinstance(laser2, EllipticalPulse):
        config["laser2_ellipticity"] = float(laser2.ellipticity)
        config["laser2_helicity"] = int(laser2.helicity)
        import math
        config["laser2_angle_deg"] = float(math.degrees(laser2.axis_angle))
    write_run_config(args.out, config)
    print(f"Done (elliptical). Output in {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-propagate",
        description="Real-time TDSE propagation with laser pulse.",
    )
    from gpu_tdse.cli.common import (
        add_atom_version_args,
        add_grid_args,
        add_iap_args,
        add_propagator_args,
        add_itp_args,
        add_ground_state_method_arg,
        add_output_args,
        add_tsurff_args,
        add_radial_discretization_args,
        add_potential_args,
    )
    from gpu_tdse.cli.pulse_args import add_pulse_args

    add_grid_args(parser)
    add_potential_args(parser)
    add_atom_version_args(parser)
    add_radial_discretization_args(parser)
    add_iap_args(parser)
    add_propagator_args(parser)
    add_itp_args(parser)
    add_ground_state_method_arg(parser)
    add_output_args(parser)
    add_tsurff_args(parser)
    add_pulse_args(parser)
    parser.add_argument(
        "--pulse-window",
        choices=["primary", "composite"],
        default="primary",
        help="What defines the pulse end T_pulse (field zeroed and "
        "propagation stopped/extended beyond it). 'primary' (legacy "
        "default): the primary laser pulse only — a second pulse "
        "extending beyond it is truncated (warned). 'composite': the "
        "full extent of laser + secondary pulse (required for pump-probe "
        "scans where the delayed probe outlasts the pump).",
    )
    parser.add_argument(
        "--allow-no-cutoff",
        action="store_true",
        default=False,
        help="Downgrade the --rl-without-cutoff-Rco hard error to a warning. "
        "Use only if you understand that t-SURFF PES will be incorrect.",
    )
    parser.add_argument(
        "--allow-rl-le-alpha",
        action="store_true",
        default=False,
        help="Downgrade the R_l <= max|alpha(t)| hard error to a warning. "
        "Use only for diagnostic small-box runs where the t-SURFF Volkov "
        "post-window assumption is intentionally violated (the ionised "
        "electron quivers in/out of R_l during the pulse). Absolute PMD/PES "
        "yields from such runs are physically uncontrolled; the representation "
        "diagnostic (b_direct vs b_projected via tier1_cone_diagnostic.py) "
        "remains valid because the projection step is closure-independent.",
    )
    parser.add_argument(
        "--hhg-postpulse-cycles",
        type=int,
        default=0,
        metavar="N",
        help="Run N additional laser cycles after pulse end with A(t)=0 so "
        "⟨ż⟩ can reach zero for the infinite-time HHG recipe.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--t-final",
        type=float,
        default=None,
        metavar="T",
        help="Override the pulse-derived final propagation time in a.u. "
        "This keeps the configured field model active over the extended "
        "window, unlike --hhg-postpulse-cycles.",
    )
    parser.add_argument(
        "--snapshot-at",
        type=float,
        default=None,
        metavar="T",
        help="Write phi_taup_snapshot.npy as psi(T) (a.u.) from THIS run "
        "instead of psi(end-of-run). T must land exactly on a step boundary "
        "t0 + n*dt and be <= the final time. Lets an extended-window run "
        "(t_final > tau_p) hand i-SURFV the un-absorbed psi(tau_p) without a "
        "second propagation. psi_final.npy stays psi(end).",
    )
    return parser


def main(argv=None):
    from gpu_tdse.cli.common import (
        build_bound_spec,
        build_propagator,
        build_run_context,
        initial_state_label,
        potential_cache_fields,
    )
    from gpu_tdse.ground_state import parse_state_label
    from gpu_tdse.cli.pulse_args import parse_pulse_args

    args = build_parser().parse_args(argv)

    # -----------------------------------------------------------------------
    # Pure-Python validation (before any GPU/CUDA initialisation).
    # These checks only need numpy + pulses — no cupy, no grid.
    # -----------------------------------------------------------------------
    import numpy as np
    import warnings as _warnings
    from gpu_tdse.pulses import (
        build_elliptical_A,
        build_linear_A,
        build_linear_E,
        build_linear_alpha,
    )

    pulse, laser2 = parse_pulse_args(args)
    envelope = getattr(args, "envelope", "sin2")
    delay_TL = getattr(args, "delay", 0.0)
    laser_start_TL = getattr(args, "laser_start_tl", 0.0)

    def A_t_func(t: float) -> float:
        return float(
            build_linear_A(
                np.array([t]),
                pulse,
                envelope=envelope,
                laser2=laser2,
                laser2_envelope=getattr(args, "laser2_envelope", "sin2"),
                delay_TL=delay_TL,
                laser_start_TL=laser_start_TL,
            )[0]
        )

    def E_z_func(t: float) -> float:
        return float(
            build_linear_E(
                np.array([t]),
                pulse,
                envelope=envelope,
                laser2=laser2,
                laser2_envelope=getattr(args, "laser2_envelope", "sin2"),
                delay_TL=delay_TL,
                laser_start_TL=laser_start_TL,
            )[0]
        )

    if args.rl is not None:
        R_l = args.rl
        # Hard error when --cutoff-Rco is absent.
        if args.cutoff_Rco is None:
            _msg = (
                f"--rl={R_l} given without --cutoff-Rco. "
                "Volkov channel requires V=0 outside R_l (Tao-Scrinzi 2012 §2). "
                "Set --cutoff-Rco < --rl or t-SURFF PES will be incorrect."
            )
            if args.allow_no_cutoff:
                _warnings.warn(_msg, stacklevel=2)
            else:
                raise ValueError(_msg)
        elif R_l <= 2 * args.cutoff_Rco:
            raise RuntimeError(f"--rl={R_l} must be > 2*--cutoff-Rco={args.cutoff_Rco}")

        # Quiver-radius check: alpha(t) = +integral_0^t A(t') dt'. The
        # t-SURFF surface must lie outside the classical quiver amplitude, or
        # the Volkov-channel decomposition (Tao-Scrinzi 2012) breaks.
        _polarisation = getattr(args, "polarisation", "linear")
        if _polarisation == "elliptical":
            _omega_au, _E0_au, _period_au, _t1_quiver = pulse.linear.au()
        else:
            _omega_au, _E0_au, _period_au, _t1_quiver = pulse.au()
        if laser_start_TL != 0.0:
            # Shifted laser ends at S + tau_L; sample the whole window so the
            # quiver check still covers the laser (and the second pulse from t=0).
            _t1_quiver = _t1_quiver + laser_start_TL * _period_au
        _n_steps_quiver = int(round(_t1_quiver / args.dt))
        _t_arr_quiver = np.linspace(0.0, _t1_quiver, _n_steps_quiver + 1)

        def _alpha_from_A(_A_arr_quiver):
            # + sign: velocity gauge, alpha = integral A dt (not -integral)
            try:
                from scipy.integrate import cumulative_trapezoid as _cumtrapz

                return _cumtrapz(_A_arr_quiver, _t_arr_quiver, initial=0.0)
            except ImportError:
                _dt_q = _t_arr_quiver[1] - _t_arr_quiver[0]
                return np.cumsum(
                    np.concatenate(
                        (
                            [0.0],
                            0.5 * (_A_arr_quiver[:-1] + _A_arr_quiver[1:]) * _dt_q,
                        )
                    )
                )

        if _polarisation == "elliptical":
            _Ax_q, _Ay_q = build_elliptical_A(
                _t_arr_quiver,
                pulse,
                envelope=envelope,
                laser2=laser2,
                laser2_envelope=getattr(args, "laser2_envelope", "sin2"),
                delay_TL=delay_TL,
                laser_start_TL=laser_start_TL,
            )
            _A_components = []
            for _Aq in (_Ax_q, _Ay_q):
                if hasattr(_Aq, "get"):
                    _Aq = _Aq.get()
                _A_components.append(np.asarray(_Aq, dtype=float))
            _alpha_components = [_alpha_from_A(_Aq) for _Aq in _A_components]
            alpha_max = float(
                np.max(np.sqrt(sum(_a * _a for _a in _alpha_components)))
            )
        else:
            # Sample A(t) over the full array — build_linear_A accepts numpy arrays.
            # Fall back to np.vectorize only if a scalar-only callable is supplied.
            try:
                _A_arr_quiver = build_linear_A(
                    _t_arr_quiver,
                    pulse,
                    envelope=envelope,
                    laser2=laser2,
                    laser2_envelope=getattr(args, "laser2_envelope", "sin2"),
                    delay_TL=delay_TL,
                    laser_start_TL=laser_start_TL,
                )
                # Ensure result is a plain numpy array (build_linear_A may return
                # a cupy array if _t_arr_quiver were on device — it isn't here, but
                # be defensive).
                if hasattr(_A_arr_quiver, "get"):
                    _A_arr_quiver = _A_arr_quiver.get()
                _A_arr_quiver = np.asarray(_A_arr_quiver, dtype=float)
            except Exception:
                _A_arr_quiver = np.vectorize(A_t_func)(_t_arr_quiver)
            _alpha_t = _alpha_from_A(_A_arr_quiver)
            alpha_max = float(np.max(np.abs(_alpha_t)))
        if R_l <= alpha_max:
            _msg = (
                f"R_l={R_l} ≤ max|α(t)|={alpha_max:.3f}; the t-SURFF surface is "
                "inside the quiver radius. Increase R_l or shorten the pulse."
            )
            if args.allow_rl_le_alpha:
                _warnings.warn(_msg, stacklevel=2)
            else:
                raise ValueError(_msg)
        if R_l <= 2.0 * alpha_max:
            _warnings.warn(
                f"R_l={R_l} ≤ 2·max|α(t)|={alpha_max:.3f}; the t-SURFF surface is "
                "within twice the quiver radius. Consider increasing R_l.",
                stacklevel=2,
            )
    # -----------------------------------------------------------------------
    # GPU / CUDA initialisation starts here
    # -----------------------------------------------------------------------
    import cupy as cp
    from gpu_tdse.wavefunction import Wavefunction
    from gpu_tdse.ground_state import (
        find_bound_state_by_radial_index,
        find_initial_state,
    )
    from gpu_tdse.driver import Driver
    from gpu_tdse.observables.norm import NormEnergy
    from gpu_tdse.observables.hhg import HHGAcceleration
    from gpu_tdse.io import (
        write_timing,
        write_run_config,
        load_ground_state,
        _canonicalise_bound_config,
    )
    from gpu_tdse.units import IONIZATION_POTENTIAL_AU

    ctx = build_run_context(args, want_iap=True, want_dV_dr=True)

    # -----------------------------------------------------------------------
    # Elliptical branch: returns before the linear ground-state/ITP/observable
    # block below, which is (lmax+1, Nr)-shaped and incompatible with the
    # (NLM, Nr) multi-m wavefunction.
    # -----------------------------------------------------------------------
    if getattr(args, "polarisation", "linear") == "elliptical":
        _run_elliptical(args, ctx, pulse, laser2, envelope, delay_TL)
        return

    ga = ctx.ga
    spec = ctx.spec
    dV_dr = ctx.dV_dr
    complex_dtype = ctx.complex_dtype
    H_rt = ctx.H
    H_itp = ctx.H_itp
    radial_rt = ctx.radial_operator

    # Build propagator on the real-time Hamiltonian
    prop_rt = build_propagator(args, H_rt)

    # Load or compute ground state.  Build the canonical bound-state spec
    # using the same potential config (atom, cutoff_Rco, ...) that this
    # propagation will use, so a stale cache built for a different physics
    # config is rejected at load time rather than silently used.
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.ground_state or (args.out / "psi_initial.npz")
    state_label = initial_state_label(args, spec)
    _, state_l = parse_state_label(state_label)
    radial_index = (
        int(spec.valence_radial_index)
        if spec is not None
        and spec.valence_state == state_label
        and spec.valence_radial_index is not None
        else 0
    )
    bound_spec = build_bound_spec(
        args,
        spec,
        state_label=state_label,
        state_l=state_l,
        radial_index=radial_index,
    )
    canonical_config = _canonicalise_bound_config(bound_spec)
    potential_fields = potential_cache_fields(args, spec)
    target_ip = potential_fields.get("target_ip_au")
    target_energy = -float(target_ip) if target_ip is not None else None
    if cache and Path(cache).exists():
        psi0, bound_energy = load_ground_state(
            Path(cache),
            ga,
            complex_dtype,
            expected_spec=bound_spec,
        )
    elif getattr(args, "ground_state_method", "itp") == "eigensolver":
        from gpu_tdse.ground_state import (
            find_bound_state_by_radial_index_v2,
            find_initial_state_v2,
        )

        if radial_index > 0:
            psi0, bound_energy, _ = find_bound_state_by_radial_index_v2(
                ga,
                H_itp,
                state_label=state_label,
                radial_index=radial_index,
                tol=args.itp_tol,
                max_iters=100,
                cache_path=cache,
                complex_dtype=complex_dtype,
                canonical_config=canonical_config,
                target_energy=target_energy,
            )
        else:
            psi0, bound_energy, _ = find_initial_state_v2(
                ga,
                H_itp,
                initial_state=state_label,
                tol=args.itp_tol,
                max_iters=100,
                cache_path=cache,
                complex_dtype=complex_dtype,
                canonical_config=canonical_config,
                lock_l=state_l,
            )
    else:
        if radial_index > 0:
            psi0, bound_energy, _ = find_bound_state_by_radial_index(
                ga,
                H_itp,
                lambda: build_propagator(args, H_itp),
                state_label=state_label,
                radial_index=radial_index,
                dt_imag=args.dt_imag,
                tol=args.itp_tol,
                max_iters=args.itp_max_iters,
                progress_every=args.progress_every,
                cache_path=cache,
                complex_dtype=complex_dtype,
                canonical_config=canonical_config,
                post_convergence_tau=getattr(args, "itp_extra_tau", 0.0),
            )
        else:
            prop_itp = build_propagator(args, H_itp)
            psi0, bound_energy, _ = find_initial_state(
                ga,
                H_itp,
                prop_itp,
                dt_imag=args.dt_imag,
                tol=args.itp_tol,
                max_iters=args.itp_max_iters,
                progress_every=args.progress_every,
                cache_path=cache,
                initial_state=state_label,
                complex_dtype=complex_dtype,
                canonical_config=canonical_config,
                post_convergence_tau=getattr(args, "itp_extra_tau", 0.0),
                lock_l=state_l,
            )

    if getattr(args, "require_calibrated_bound_state", False):
        if target_ip is None:
            raise ValueError(
                "--require-calibrated-bound-state needs target_ip_au metadata"
            )
        if potential_fields.get(
            "potential_kind"
        ) == "tong_lin" and not potential_fields.get("potential_calibration_hash"):
            raise RuntimeError(
                "--require-calibrated-bound-state needs Tong-Lin calibration metadata "
                "with a potential_calibration_hash; run gpu-tdse-calibrate-potential "
                "and pass --potential-json."
            )
        err = abs(float(bound_energy) + float(target_ip))
        if err > args.bound_energy_tol:
            raise RuntimeError(
                f"Bound state {state_label} is not calibrated: "
                f"E={bound_energy:.12f}, target=-{target_ip:.12f}, "
                f"|error|={err:.3e} > {args.bound_energy_tol:.3e}"
            )

    # Build callbacks
    norm_obs = NormEnergy(H_itp, record_every=10)  # use physical H for energy
    # Compute pulse-derived metadata for HHG cutoff annotation.
    _omega_au_meta, _E0_au_meta, _, _ = pulse.au()
    Ip_au_meta = (
        target_ip if target_ip is not None else IONIZATION_POTENTIAL_AU.get(args.atom)
    )
    Up_au_meta = (_E0_au_meta**2) / (4.0 * _omega_au_meta**2)
    hhg_obs = HHGAcceleration(
        ga,
        dV_dr,
        ga.grid.lmax,
        m=args.m,
        A_t_func=A_t_func,
        E_z_func=E_z_func,
        omega0_au=_omega_au_meta,
        Ip_au=Ip_au_meta,
        Up_au=Up_au_meta,
    )

    callbacks = [
        lambda psi, t, n: norm_obs.record(psi, t, n),
        lambda psi, t, n: hhg_obs.record(psi, t, n),
    ]

    # Optional surface recorder
    recorder = None
    if args.rl is not None:
        from gpu_tdse.recorder import SurfaceRecorder

        recorder = SurfaceRecorder(
            ga,
            R_l=args.rl,
            lmax=ga.grid.lmax,
            m=args.m,
            out_path=args.out / "surface_buffer.h5",
            complex_dtype=complex_dtype,
            R_co=args.cutoff_Rco,
            W_im=args.W_im,
            radial_operator=radial_rt,
        )

        def _recorder_cb(psi, t, n, _rec=recorder):
            if n == 0:
                _rec.record_initial(psi, t)
            else:
                _rec.record(psi, t, n)

        callbacks.append(_recorder_cb)

    # Compute total propagation time from pulse
    t0 = 0.0
    omega_au, E0_au, period_au, t1 = pulse.au()

    # --hhg-postpulse-cycles: extend propagation beyond the pulse with A(t)=0
    T_L = 2 * np.pi / omega_au
    if laser_start_TL != 0.0:
        # Shifted laser is on [S, S + tau_L]; default window / post-pulse
        # logic must track the shifted end.
        t1 = t1 + laser_start_TL * T_L
    T_pulse = t1  # primary-pulse end time
    if laser2 is not None:
        from gpu_tdse.pulses import recommended_window

        _t_lo_c, _t_hi_c = recommended_window(
            pulse,
            envelope=envelope,
            laser2=laser2,
            delay_TL=delay_TL,
            laser_start_TL=laser_start_TL,
            pad_TL=0.0,
            post_pulse_TL=0.0,
        )
        if getattr(args, "pulse_window", "primary") == "composite":
            if _t_lo_c < t0 - 1e-9:
                raise ValueError(
                    f"--pulse-window composite: the secondary pulse starts at "
                    f"t = {_t_lo_c:.3f} a.u. < 0 and would be truncated; "
                    f"shift both pulses with --laser-start-tl >= "
                    f"{(-_t_lo_c) / T_L:.3f}"
                )
            T_pulse = max(T_pulse, _t_hi_c)
        elif _t_hi_c > T_pulse + 1e-9 or _t_lo_c < t0 - 1e-9:
            _warnings.warn(
                f"secondary pulse extends outside the primary window "
                f"([{_t_lo_c:.1f}, {_t_hi_c:.1f}] vs [0, {T_pulse:.1f}] a.u.) "
                "and will be truncated under --pulse-window primary; pass "
                "--pulse-window composite (and --laser-start-tl if it starts "
                "before t=0) to cover it.",
                stacklevel=2,
            )
    N_extra = int(round(args.hhg_postpulse_cycles * T_L / args.dt))
    if args.t_final is not None:
        if args.t_final < t0:
            raise ValueError("--t-final must be >= t0")
        t1_extended = float(args.t_final)
    elif N_extra > 0:
        t1_extended = T_pulse + N_extra * args.dt
        # Wrap A_t_func and E_z_func so they return 0 for t > T_pulse
        _A_t_func_pulse = A_t_func
        _E_z_func_pulse = E_z_func

        def A_t_func(t: float) -> float:  # noqa: F811
            if t > T_pulse:
                return 0.0
            return _A_t_func_pulse(t)

        def E_z_func(t: float) -> float:  # noqa: F811
            if t > T_pulse:
                return 0.0
            return _E_z_func_pulse(t)

        # hhg_obs captured the pre-wrap E_z_func at construction; rebind so
        # the recorded acceleration uses Ez=0 in the post-pulse window,
        # consistent with the zeroed A-table (matters for two-pulse fields,
        # which have a nonzero analytic Ez tail past T_pulse).
        hhg_obs._E_z_func = E_z_func

    else:
        t1_extended = T_pulse

    if args.max_steps is not None:
        if args.max_steps < 0:
            raise ValueError("--max-steps must be non-negative")
        t1_extended = min(t1_extended, t0 + args.max_steps * args.dt)

    N_steps_run = int(round((t1_extended - t0) / args.dt))
    n_snap = _resolve_snapshot_step(args, t0, args.dt, N_steps_run)
    snap_holder: list = []
    if n_snap is not None:
        callbacks.append(_snapshot_eager_callback(n_snap, snap_holder))

    def _build_A_table(sample_times: np.ndarray) -> np.ndarray:
        A_table = build_linear_A(
            sample_times,
            pulse,
            envelope=envelope,
            laser2=laser2,
            laser2_envelope=getattr(args, "laser2_envelope", "sin2"),
            delay_TL=delay_TL,
            laser_start_TL=laser_start_TL,
        )
        if hasattr(A_table, "get"):
            A_table = A_table.get()
        A_table = np.asarray(A_table, dtype=np.float64)
        if N_extra > 0:
            # Post-pulse: A(t) = 0 for t > T_pulse (mirrors A_t_func above).
            A_table = np.where(sample_times > T_pulse, 0.0, A_table)
        return A_table

    # Precompute the per-step midpoint A_mid_table once: bit-exact equivalent
    # to ``A_t_func(t0 + (n + 0.5) * dt)`` per step, with zero per-step
    # Python overhead.
    t_mid_arr = t0 + (np.arange(N_steps_run) + 0.5) * args.dt
    A_mid_table = _build_A_table(t_mid_arr)

    # Whole-step CUDA-graph mode: observables run as in-graph hooks (device
    # ring buffers indexed by the device step counter) instead of per-step
    # Python callbacks. Ez table uses the same callable the eager observable
    # would evaluate (hhg_obs._Ez).
    graph_hooks: tuple = ()
    # Both precision paths take the step graph: c64 runs the mixed-reduce
    # runner and the hooks read the c128 hook_x upcast view.
    _require_step_graph(args, elliptical=False, c128=True)
    _step_mode = getattr(args, "cn_cuda_graph", "off") == "step"
    if _step_mode:
        from gpu_tdse.observables.step_hooks import (
            HHGStepHook,
            NormEnergyStepHook,
            SurfaceStepHook,
        )

        Ez_tab = np.array(
            [hhg_obs._Ez(t0 + s * args.dt) for s in range(N_steps_run + 1)],
            dtype=np.float64,
        )
        _hooks = [
            NormEnergyStepHook(H_itp, 10, N_steps_run, t0, args.dt),
            HHGStepHook(hhg_obs, Ez_tab, N_steps_run, t0, args.dt),
        ]
        if recorder is not None:
            _hooks.append(SurfaceStepHook(recorder, N_steps_run, t0, args.dt))
        if n_snap is not None:
            from gpu_tdse.observables.step_hooks import SnapshotStepHook

            # Must stay LAST: hook bit-index (1 << i in enumerate(hooks)) keys
            # the captured graph flavour, so appending here preserves every
            # other hook's index.
            _hooks.append(SnapshotStepHook(n_snap, psi0.array.dtype))
        graph_hooks = tuple(_hooks)
        callbacks = []

    driver = Driver(
        prop_rt,
        psi0,
        t0=t0,
        t1=t1_extended,
        dt=args.dt,
        A_t_func=A_t_func,
        A_mid_table=A_mid_table,
        callbacks=callbacks,
        progress_every=args.progress_every,
        graph_hooks=graph_hooks,
    )
    driver.run()

    # Save A(t) samples needed by t-SURFF/i-SURFV post-passes
    n_steps = int(round((t1_extended - t0) / args.dt))
    t_arr = np.arange(n_steps + 1) * args.dt + t0
    A_arr = np.array([A_t_func(t) for t in t_arr])
    np.save(args.out / "A_t.npy", A_arr)
    np.save(args.out / "t_arr.npy", t_arr)
    try:
        alpha_arr = build_linear_alpha(
            t_arr,
            pulse,
            envelope=envelope,
            laser2=laser2,
            laser2_envelope=getattr(args, "laser2_envelope", "sin2"),
            delay_TL=delay_TL,
            laser_start_TL=laser_start_TL,
        )
        if hasattr(alpha_arr, "get"):
            alpha_arr = alpha_arr.get()
        alpha_arr = np.asarray(alpha_arr, dtype=np.float64)
        if N_extra > 0:
            alpha_end = float(
                build_linear_alpha(
                    np.array([T_pulse]),
                    pulse,
                    envelope=envelope,
                    laser2=laser2,
                    laser2_envelope=getattr(args, "laser2_envelope", "sin2"),
                    delay_TL=delay_TL,
                    laser_start_TL=laser_start_TL,
                )[0]
            )
            alpha_arr = np.where(t_arr > T_pulse, alpha_end, alpha_arr)
        np.save(args.out / "alpha_t.npy", alpha_arr)
    except NotImplementedError as exc:
        _warnings.warn(
            f"Not saving analytic alpha_t.npy: {exc}. "
            "Post-pass can still use --alpha-mode trapezoid explicitly.",
            stacklevel=2,
        )

    # Finalise observables (hooks write the same artifact files in step mode;
    # SurfaceStepHook.finalise flushes the tiles and closes the HDF5).
    _ensure_step_graph_engaged(driver, graph_hooks)
    if graph_hooks:
        for _hook in graph_hooks:
            _hook.finalise(args.out)
        if recorder is not None and n_snap is None:
            recorder.save_snapshot(psi0, args.out)
    else:
        norm_obs.finalise(args.out)
        hhg_obs.finalise(args.out)
        if n_snap is not None:
            _write_snapshot_from(snap_holder, args.out)
        if recorder is not None:
            if n_snap is None:
                recorder.save_snapshot(psi0, args.out)
            recorder.finalise(args.out)

    # Save final wavefunction
    np.save(args.out / "psi_final.npy", cp.asnumpy(psi0.array))

    write_timing(
        args.out,
        {
            "stage": "propagate",
            **driver.timing,
            "lmax": getattr(args, "lmax", None),
            "Nr": getattr(args, "Nr", None),
        },
    )
    if hasattr(prop_rt, "iteration_stats"):
        import json

        _stats = prop_rt.iteration_stats()
        if _stats.get("n_steps", 0) > 0:
            _stats["bicgstab_tol_effective"] = _effective_bicgstab_tol(prop_rt)
            _stats["precond_backend"] = _precond_record(prop_rt)
            (args.out / "bicgstab_iters.json").write_text(json.dumps(_stats, indent=2))
    cutoff_omega_au_meta = (
        Ip_au_meta + 3.17 * Up_au_meta if Ip_au_meta is not None else None
    )
    write_run_config(
        args.out,
        {
            "atom": args.atom,
            "propagator": args.propagator,
            "propagator_name": prop_rt.name(),
            "dt": args.dt,
            "lmax": args.lmax,
            "m": args.m,
            "initial_state": state_label,
            "bound_energy_au": float(bound_energy),
            "potential": potential_fields,
            "wavelength_nm": args.wavelength,
            "intensity_Wcm2": args.intensity,
            "Ndur": args.Ndur,
            "envelope": envelope,
            "omega0_au": _omega_au_meta,
            "E0_au": _E0_au_meta,
            "cep": args.cep,
            "chirp_xi": float(getattr(pulse, "chirp_xi", 0.0)),
            "gauss_tau_au": (
                float(pulse.gauss_tau_au)
                if getattr(pulse, "gauss_tau_au", None) is not None
                else None
            ),
            "delay": delay_TL,
            "delay_convention": "laser_start_minus_laser2_start_TL",
            "laser_start_TL": laser_start_TL,
            "laser2": args.laser2,
            "laser2_envelope": getattr(args, "laser2_envelope", "sin2"),
            "ramp_cycles": getattr(args, "ramp_cycles", 2.0),
            "laser2_ramp_cycles": getattr(args, "laser2_ramp_cycles", 2.0),
            # True end of all field activity (pulse + laser_start_TL shift +
            # composite two-pulse window); gpu-tdse-hhg's post-pulse t_f search needs
            # this since the FT boundary term vanishes only once the field is
            # off (Bandrauk 2009).
            "pulse_end_au": float(T_pulse),
            "Ip_au": Ip_au_meta,
            "Up_au": Up_au_meta,
            "cutoff_omega_au": cutoff_omega_au_meta,
            # Record the Coulomb-cutoff geometry so the i-SURFC
            # untruncated-potential guard can verify this run carries the full
            # -Z/r tail.
            "snapshot_time_au": float(
                t_arr[-1] if n_snap is None else t0 + n_snap * args.dt
            ),
            # Geometry + polarisation, matching the elliptical run_config's keys.
            "polarisation": "linear",
            "rmax": float(args.rmax),
            "Nr": int(args.Nr),
            "rl": getattr(args, "rl", None),
            "R_im": getattr(args, "R_im", None),
            "W_im": getattr(args, "W_im", None),
            "V_im_max": getattr(args, "V_im_max", None),
            "cutoff_Rco": getattr(args, "cutoff_Rco", None),
            "cutoff_smoothing": getattr(args, "cutoff_smoothing", None),
            "bicgstab_tol": getattr(args, "bicgstab_tol", None),
            # What the solver actually used: c64 clamps to the 1e-6
            # mixed-reduce floor, so the requested value alone misreports it.
            "bicgstab_tol_effective": _effective_bicgstab_tol(prop_rt),
            "bicgstab_maxiter": getattr(args, "bicgstab_maxiter", None),
            "bicgstab_sync_batch_K": getattr(args, "bicgstab_sync_batch_K", None),
            # Effective values (env overrides folded in at construction).
            "bicgstab_warm_extrap": getattr(prop_rt, "warm_extrap", None),
            "precond_c64": getattr(prop_rt, "precond_c64", None),
            "precond_backend": _precond_record(prop_rt),
            "propagation_precision": getattr(args, "propagation_precision", "c64"),
        },
    )
    print(f"Done. Output in {args.out}")


if __name__ == "__main__":
    main()
