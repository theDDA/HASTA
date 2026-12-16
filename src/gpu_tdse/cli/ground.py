"""gpu-tdse-ground: find and cache the ground state via ITP."""

from __future__ import annotations
import argparse


def _run_active_angular_itp(
    args,
    *,
    ga,
    spec,
    state_l: int,
    real_dtype,
    complex_dtype,
    cache,
    canonical_config,
    save_ground_state,
    expand_angular_wavefunction,
    itp_call,
):
    """Build a single-l "active angular" grid and run an ITP on it.

    ``itp_call(active_ga, active_H)`` supplies the actual ITP; this helper
    builds the cut-down grid/potential/Hamiltonian, then expands the
    converged psi back to the full lmax and persists the cache.
    """
    from gpu_tdse.grid import GridRadial, GridRadialArrays
    from gpu_tdse.hamiltonian import RadialHamiltonian
    from gpu_tdse.potential import (
        coulomb_potential,
        cutoff_potential,
        tong_lin_potential,
    )

    from gpu_tdse.cli.common import build_radial_operator

    active_grid = GridRadial(
        rmax=args.rmax, Nr=args.Nr, lmax=0, m_set=(args.m,), l_min=state_l
    )
    active_ga = GridRadialArrays(active_grid, real_dtype)
    if args.atom == "H" and args.potential_json is None:
        active_V_inner = coulomb_potential(active_ga, Z=1.0)
    else:
        active_V_inner = tong_lin_potential(active_ga, spec)
    if args.cutoff_Rco is not None:
        active_V_radial = cutoff_potential(
            active_V_inner, active_ga, args.cutoff_Rco, args.cutoff_smoothing
        )
    else:
        active_V_radial = active_V_inner
    active_radial = build_radial_operator(args, active_ga, active_V_radial, V_im=None)
    active_H = RadialHamiltonian(
        active_ga,
        active_V_radial,
        V_im=None,
        radial_operator=active_radial,
        m=args.m,
    )
    active_psi, energy, timing = itp_call(active_ga, active_H)
    psi = expand_angular_wavefunction(active_psi, ga)
    save_ground_state(cache, psi, energy, canonical_config=canonical_config)
    timing = {
        **timing,
        "active_angular": True,
        "active_l_indices": [state_l],
        "itp_internal_lmax": 0,
        "saved_lmax": args.lmax,
    }
    return psi, energy, timing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-ground",
        description="Find the SAE ground state via imaginary-time propagation.",
    )
    from gpu_tdse.cli.common import (
        add_atom_version_args,
        add_grid_args,
        add_propagator_args,
        add_itp_args,
        add_ground_state_method_arg,
        add_output_args,
        add_tsurff_args,
        add_radial_discretization_args,
        add_potential_args,
    )

    add_grid_args(parser)
    add_potential_args(parser)
    add_atom_version_args(parser)
    add_radial_discretization_args(parser)
    add_propagator_args(parser, default_propagator="cn-bicgstab")
    add_itp_args(parser)
    add_ground_state_method_arg(parser)
    add_output_args(parser)
    # --cutoff-Rco/--cutoff-smoothing: the bound-state cache hash includes
    # cutoff_Rco, so a cached ground state and the propagation that loads it
    # must agree on the cutoff.
    add_tsurff_args(parser)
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

    args = build_parser().parse_args(argv)

    from gpu_tdse.ground_state import (
        expand_angular_wavefunction,
        find_bound_state_by_radial_index,
        find_initial_state,
    )
    from gpu_tdse.io import (
        save_ground_state,
        write_timing,
        write_run_config,
        _canonicalise_bound_config,
    )

    ctx = build_run_context(args, want_iap=False, want_dV_dr=False)
    ga = ctx.ga
    spec = ctx.spec
    real_dtype = ctx.real_dtype
    complex_dtype = ctx.complex_dtype
    H = ctx.H

    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.ground_state or (args.out / "psi_initial.npz")

    # Build canonical config from CLI args so io.py can hash it into the cache.
    state_label = initial_state_label(args, spec)
    _, state_l = parse_state_label(state_label)
    if state_l > args.lmax:
        raise ValueError(
            f"Initial state {state_label!r} needs l={state_l}, but lmax={args.lmax}"
        )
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

    if getattr(args, "ground_state_method", "itp") == "eigensolver":
        from gpu_tdse.ground_state import (
            find_bound_state_by_radial_index_v2,
            find_initial_state_v2,
        )

        if radial_index > 0:
            psi, energy, timing = find_bound_state_by_radial_index_v2(
                ga,
                H,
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
            psi, energy, timing = find_initial_state_v2(
                ga,
                H,
                initial_state=state_label,
                tol=args.itp_tol,
                max_iters=100,
                cache_path=cache,
                complex_dtype=complex_dtype,
                canonical_config=canonical_config,
                lock_l=state_l,
            )
    elif radial_index > 0:
        if cache.exists():
            psi, energy, timing = find_bound_state_by_radial_index(
                ga,
                H,
                lambda: build_propagator(args, H),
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
            psi, energy, timing = _run_active_angular_itp(
                args,
                ga=ga,
                spec=spec,
                state_l=state_l,
                real_dtype=real_dtype,
                complex_dtype=complex_dtype,
                cache=cache,
                canonical_config=canonical_config,
                save_ground_state=save_ground_state,
                expand_angular_wavefunction=expand_angular_wavefunction,
                itp_call=lambda active_ga, active_H: find_bound_state_by_radial_index(
                    active_ga,
                    active_H,
                    lambda: build_propagator(args, active_H),
                    state_label=state_label,
                    radial_index=radial_index,
                    dt_imag=args.dt_imag,
                    tol=args.itp_tol,
                    max_iters=args.itp_max_iters,
                    progress_every=args.progress_every,
                    cache_path=None,
                    complex_dtype=complex_dtype,
                    canonical_config=None,
                    post_convergence_tau=getattr(args, "itp_extra_tau", 0.0),
                ),
            )
    else:
        if cache.exists():
            prop = build_propagator(args, H)
            psi, energy, timing = find_initial_state(
                ga,
                H,
                prop,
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
        else:
            psi, energy, timing = _run_active_angular_itp(
                args,
                ga=ga,
                spec=spec,
                state_l=state_l,
                real_dtype=real_dtype,
                complex_dtype=complex_dtype,
                cache=cache,
                canonical_config=canonical_config,
                save_ground_state=save_ground_state,
                expand_angular_wavefunction=expand_angular_wavefunction,
                itp_call=lambda active_ga, active_H: find_initial_state(
                    active_ga,
                    active_H,
                    build_propagator(args, active_H),
                    dt_imag=args.dt_imag,
                    tol=args.itp_tol,
                    max_iters=args.itp_max_iters,
                    progress_every=args.progress_every,
                    cache_path=None,
                    initial_state=state_label,
                    complex_dtype=complex_dtype,
                    canonical_config=None,
                    post_convergence_tau=getattr(args, "itp_extra_tau", 0.0),
                    lock_l=state_l,
                ),
            )

    print(f"Ground-state energy: {energy:.10f} a.u.")
    timing = {
        "stage": "ground",
        **timing,
        "lmax": getattr(args, "lmax", None),
        "Nr": getattr(args, "Nr", None),
    }
    write_timing(args.out, timing)
    config = vars(args)
    config["energy_au"] = energy
    config["resolved_initial_state"] = state_label
    config["potential"] = potential_cache_fields(args, spec)
    write_run_config(args.out, config)


if __name__ == "__main__":
    main()
