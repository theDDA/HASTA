"""gpu-tdse-calibrate-potential: CN-ITP Tong-Lin bound-state calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path


def _json_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _format_ip_str(target_ip_au: float) -> str:
    """Render an Ip a.u. value as a filename-safe string (e.g. 0.5791551 -> '0p5791551')."""
    return f"{float(target_ip_au):.7f}".replace(".", "p")


def _write_calibrated_registry_json(
    atoms_dir: Path,
    *,
    atom: str,
    state_label: str,
    target_ip_au: float,
    fit_param: str,
    fitted_coefficients: tuple[float, float, float, float, float, float, float],
    source: str,
    occupancy_by_m: dict | None,
) -> Path:
    """Write a calibrated AtomSpec-schema JSON under atoms_data/calibrated/.

    Filename: ``<atom>_<state>_ip<ip_str>_<param>_v<YYYYMMDD>.json``.
    Version: ``calibrated:<atom>:<state>:ip<ip_str>:<param>:v<YYYYMMDD>``.
    """
    ip_str = _format_ip_str(target_ip_au)
    today_str = date.today().strftime("%Y%m%d")
    version = f"calibrated:{atom}:{state_label}:ip{ip_str}:{fit_param}:v{today_str}"
    filename = f"{atom}_{state_label}_ip{ip_str}_{fit_param}_v{today_str}.json"

    Z_c = float(fitted_coefficients[0])
    a_list = [float(x) for x in fitted_coefficients[1:]]
    occupancy = (
        {str(k): int(v) for k, v in occupancy_by_m.items()}
        if occupancy_by_m
        else None
    )
    payload = {
        "atom": atom,
        "state_label": state_label,
        "Z_c": Z_c,
        "a": a_list,
        "target_ip_au": float(target_ip_au),
        "occupancy": occupancy,
        "version": version,
        "source": source,
    }
    atoms_dir.mkdir(parents=True, exist_ok=True)
    out_path = atoms_dir / filename
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-calibrate-potential",
        description="Fit a Tong-Lin coefficient so CN imaginary-time propagation matches a target Ip.",
    )
    from gpu_tdse.cli.common import (
        add_atom_version_args,
        add_grid_args,
        add_potential_args,
        add_tsurff_args,
        add_radial_discretization_args,
        add_propagator_args,
        add_itp_args,
        add_ground_state_method_arg,
    )

    add_grid_args(parser)
    add_potential_args(parser)
    add_atom_version_args(parser)
    add_tsurff_args(parser)
    add_radial_discretization_args(parser)
    add_propagator_args(parser, default_propagator="cn-bicgstab")
    add_itp_args(parser)
    add_ground_state_method_arg(parser)
    parser.add_argument(
        "--fit-param",
        choices=["a3"],
        default="a3",
        help="Tong-Lin coefficient to fit (default a3)",
    )
    parser.add_argument(
        "--fit-bracket",
        type=float,
        default=1.0,
        help="Symmetric bracket around raw coefficient (default 1.0)",
    )
    parser.add_argument(
        "--fit-xtol",
        type=float,
        default=1e-7,
        help="Root-finder absolute tolerance on fitted coefficient",
    )
    parser.add_argument(
        "--fit-maxiter", type=int, default=20, help="Maximum root-finder iterations"
    )
    parser.add_argument(
        "--energy-tol",
        type=float,
        default=1e-6,
        help="Required final |E + target_ip| in a.u.",
    )
    parser.add_argument(
        "--overlap-tol",
        type=float,
        default=1e-8,
        help="Maximum allowed overlap with projected lower states",
    )
    parser.add_argument(
        "--m-degeneracy-tol",
        type=float,
        default=1e-8,
        help="Allowed final-energy difference between m=0 and m=1 "
        "field-free checks for p/d/... states",
    )
    parser.add_argument(
        "--skip-m-degeneracy-check",
        action="store_true",
        default=False,
        help="Skip the extra m=1 field-free ITP validation run",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Output calibration JSON path"
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print ITP progress every N steps (default 100)",
    )

    # Production Argon defaults from the plan.
    parser.set_defaults(
        atom="Ar",
        initial_state="3p",
        rmax=380.0,
        Nr=38000,
        lmax=1,
        cutoff_Rco=80.0,
        cutoff_smoothing="cosine",
        radial_discretization="qprop-numerov",
        propagator="cn-bicgstab",
        dt=0.025,
        dt_imag=0.02,
        itp_tol=1e-10,
        m=0,
    )
    return parser


# Public alias used by gpu_tdse.config schema introspection.
build_parser = _build_arg_parser


def main(argv=None):
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    from scipy.optimize import brentq

    from gpu_tdse.cli.common import (
        _dtype_pairs,
        build_propagator,
        build_radial_operator,
        make_grid_and_arrays,
        resolve_tong_lin_spec,
    )
    from gpu_tdse.ground_state import (
        count_radial_nodes,
        find_bound_state_by_radial_index,
        parse_state_label,
    )
    from gpu_tdse.hamiltonian import RadialHamiltonian
    from gpu_tdse.potential import cutoff_potential, tong_lin_potential

    real_dtype, complex_dtype = _dtype_pairs()[getattr(args, "dtype", "complex128")]
    ga, _ = make_grid_and_arrays(args, real_dtype)

    base_spec = resolve_tong_lin_spec(args)
    target_ip = base_spec.target_ip_au
    if target_ip is None:
        raise ValueError("Selected Tong-Lin spec has no target_ip_au")
    state_label = args.initial_state
    _, target_l = parse_state_label(state_label)
    radial_index = (
        int(base_spec.valence_radial_index)
        if base_spec.valence_state == state_label
        and base_spec.valence_radial_index is not None
        else 0
    )

    def build_H_for_a3(a3_value: float, *, m_value: int | None = None):
        spec = base_spec.with_overrides(a3=float(a3_value))
        V_inner = tong_lin_potential(ga, spec)
        V_radial = (
            cutoff_potential(V_inner, ga, args.cutoff_Rco, args.cutoff_smoothing)
            if args.cutoff_Rco is not None
            else V_inner
        )
        radial = build_radial_operator(args, ga, V_radial, V_im=None)
        H = RadialHamiltonian(
            ga,
            V_radial,
            V_im=None,
            radial_operator=radial,
            m=args.m if m_value is None else int(m_value),
        )
        return spec, H

    eval_log: list[dict] = []

    def evaluate(a3_value: float, *, m_value: int | None = None, log: bool = True):
        spec, H = build_H_for_a3(a3_value, m_value=m_value)
        if getattr(args, "ground_state_method", "itp") == "eigensolver":
            from gpu_tdse.ground_state import find_bound_state_by_radial_index_v2

            psi, energy, timing = find_bound_state_by_radial_index_v2(
                ga,
                H,
                state_label=state_label,
                radial_index=radial_index,
                tol=args.itp_tol,
                max_iters=100,
                cache_path=None,
                complex_dtype=complex_dtype,
                canonical_config=None,
                # Shift-invert straight to the valence energy and certify by
                # node count, instead of lowest-first deflation (which
                # mis-orders channels with a deep unresolved core, e.g. Ar
                # l=1 2p at -8.4 a.u.).
                target_energy=-float(target_ip),
            )
        else:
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
                cache_path=None,
                complex_dtype=complex_dtype,
                canonical_config=None,
                post_convergence_tau=getattr(args, "itp_extra_tau", 0.0),
            )
        nodes = count_radial_nodes(ga, psi.array, target_l)
        overlaps = timing.get("projector_overlaps", [])
        row_m = int(args.m if m_value is None else m_value)
        row = {
            "a3": float(a3_value),
            "m": row_m,
            "energy_au": float(energy),
            "error_au": float(energy + target_ip),
            "nodes": int(nodes),
            "projector_overlaps": [float(x) for x in overlaps],
        }
        if log:
            eval_log.append(row)
        print(
            f"a3={a3_value:.10f}  m={row_m}  E={energy:.12f}  "
            f"E+Ip={energy + target_ip:+.3e}  nodes={nodes}"
        )
        return float(energy), psi, timing, spec

    raw_a3 = base_spec.a3
    lo = raw_a3 - args.fit_bracket
    hi = raw_a3 + args.fit_bracket
    E_lo, _, _, _ = evaluate(lo)
    E_hi, _, _, _ = evaluate(hi)
    f_lo = E_lo + target_ip
    f_hi = E_hi + target_ip
    if f_lo * f_hi > 0:
        raise RuntimeError(
            f"Target not bracketed for {args.fit_param}: "
            f"[{lo}, {hi}] gives errors {f_lo:+.3e}, {f_hi:+.3e}"
        )

    def f_root(a3_value: float) -> float:
        E, _, _, _ = evaluate(a3_value)
        return E + target_ip

    a3_eff = float(
        brentq(
            f_root,
            lo,
            hi,
            xtol=args.fit_xtol,
            maxiter=args.fit_maxiter,
        )
    )
    energy, psi, timing, fitted_spec = evaluate(a3_eff)
    err = abs(energy + target_ip)
    if err > args.energy_tol:
        raise RuntimeError(
            f"Final calibrated energy error {err:.3e} exceeds {args.energy_tol:.3e}"
        )
    nodes = count_radial_nodes(ga, psi.array, target_l)
    if nodes != radial_index:
        raise RuntimeError(
            f"Final state has {nodes} radial nodes; expected {radial_index}"
        )
    overlaps = [float(x) for x in timing.get("projector_overlaps", [])]
    if overlaps and max(overlaps) > args.overlap_tol:
        raise RuntimeError(
            f"Final lower-state overlap {max(overlaps):.3e} exceeds {args.overlap_tol:.3e}"
        )
    m_degeneracy = None
    if target_l > 0 and not args.skip_m_degeneracy_check:
        energy_m1, _, timing_m1, _ = evaluate(a3_eff, m_value=1, log=False)
        m_degeneracy = {
            "m0_energy_au": float(energy),
            "m1_energy_au": float(energy_m1),
            "abs_delta_au": float(abs(energy_m1 - energy)),
            "m1_nodes": int(timing_m1.get("nodes", -1)),
            "m1_projector_overlaps": [
                float(x) for x in timing_m1.get("projector_overlaps", [])
            ],
        }
        if m_degeneracy["abs_delta_au"] > args.m_degeneracy_tol:
            raise RuntimeError(
                "m=0/m=1 field-free energy mismatch "
                f"{m_degeneracy['abs_delta_au']:.3e} exceeds "
                f"{args.m_degeneracy_tol:.3e}"
            )

    calibration = {
        "fit_param": args.fit_param,
        "fit_value": a3_eff,
        "target_ip_au": float(target_ip),
        "target_energy_au": -float(target_ip),
        "final_energy_au": float(energy),
        "final_abs_error_au": float(err),
        "state_label": state_label,
        "target_l": int(target_l),
        "radial_index": int(radial_index),
        "nodes": int(nodes),
        "projector_overlaps": overlaps,
        "m_degeneracy": m_degeneracy,
        "grid": {
            "rmax": float(args.rmax),
            "Nr": int(args.Nr),
            "dr": float(ga.dr),
            "lmax": int(args.lmax),
            "m": int(args.m),
        },
        "cutoff": {
            "Rco": args.cutoff_Rco,
            "smoothing": args.cutoff_smoothing,
        },
        "numerics": {
            "radial_discretization": args.radial_discretization,
            "propagator": args.propagator,
            "dtype": getattr(args, "dtype", "complex128"),
            "dt_imag": args.dt_imag,
            "itp_tol": args.itp_tol,
            "itp_extra_tau": getattr(args, "itp_extra_tau", 0.0),
            "bicgstab_tol": getattr(args, "bicgstab_tol", None),
            "bicgstab_maxiter": getattr(args, "bicgstab_maxiter", None),
            "bicgstab_sync_batch_K": getattr(args, "bicgstab_sync_batch_K", None),
        },
        "evaluations": eval_log,
    }
    calibration["calibration_hash"] = _json_hash(calibration)

    payload = {
        "kind": "tong_lin_calibration",
        "potential_spec": {
            **fitted_spec.to_dict(),
            "calibrated_overrides": {"a3": a3_eff},
            "calibration": calibration,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Wrote calibrated potential to {args.out}")

    # Mirror the calibrated spec into the central atoms registry so the
    # versioned filename is Git-traceable. Best-effort: --out has already
    # been written above, so a read-only package install must not turn a
    # successful calibration into a nonzero exit.
    fitted_coeffs = fitted_spec.with_overrides(a3=a3_eff).coefficients_tuple
    occupancy = dict(fitted_spec.occupancy_by_m) if fitted_spec.occupancy_by_m else None
    atoms_dir = Path(__file__).resolve().parent.parent / "atoms_data" / "calibrated"
    try:
        registry_path = _write_calibrated_registry_json(
            atoms_dir,
            atom=str(fitted_spec.atom),
            state_label=str(state_label),
            target_ip_au=float(target_ip),
            fit_param=str(args.fit_param),
            fitted_coefficients=fitted_coeffs,
            source=str(fitted_spec.source),
            occupancy_by_m=occupancy,
        )
        print(f"Mirrored calibrated spec to {registry_path}")
    except OSError as exc:
        # read-only / permission-denied package dir: keep --out, warn, continue.
        print(
            f"WARNING: could not mirror calibrated spec into {atoms_dir} "
            f"({exc}); the requested --out ({args.out}) was written "
            "successfully and is unaffected."
        )


if __name__ == "__main__":
    main()
