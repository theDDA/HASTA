"""gpu-tdse-pmd: PMD angular reconstruction."""

from __future__ import annotations
import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-pmd",
        description="Reconstruct PMD from t-SURFF amplitudes.",
    )
    parser.add_argument(
        "--amplitude", type=Path, required=True, help="Path to tsurff_amplitude.npy"
    )
    parser.add_argument(
        "--isurfv-correction",
        type=Path,
        default=None,
        help="Path to isurfv_amplitude_correction.npy (optional)",
    )
    parser.add_argument(
        "--theta-N",
        type=int,
        default=181,
        help="Number of theta grid points (default 181)",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--cartesian-grid",
        type=str,
        default=None,
        help=(
            "k_perp_max:N_perp:k_z_max:N_z; writes "
            "pmd_kperp_kz on k_perp>=0 and pmd_kxkz on "
            "signed k_x with 2*N_perp-1 points"
        ),
    )
    parser.add_argument(
        "--cartesian-cube",
        type=str,
        default=None,
        help=(
            "Elliptical only: k_xy_max:N_xy:k_z_max:N_z; resample the spherical "
            "b(k,theta,phi) PMD onto the full (k_x,k_y,k_z) cube "
            "(pmd_cube.npy + pmd_cube_axes.npz). Needs a theta-resolved grid "
            "(N_theta>=2)."
        ),
    )
    parser.add_argument(
        "--polarization-plane",
        type=str,
        default=None,
        help=(
            "Elliptical only: k_xy_max:N_xy; the k_z=0 (theta=pi/2) (k_x,k_y) "
            "polarization-plane map (pmd_plane_kxky.npy + pmd_plane_axes.npz). "
            "Works with the single-slice attoclock deck (N_theta==1)."
        ),
    )
    parser.add_argument(
        "--m",
        type=int,
        default=None,
        help=(
            "Fixed magnetic quantum number for angular reconstruction. If "
            "omitted, the m recorded in the sibling pmd_axes.npz (written by "
            "t-SURFF) is used; if given, it must match (mismatch is a hard "
            "error). Falls back to 0 when pmd_axes.npz records no m."
        ),
    )
    parser.add_argument(
        "--postpass-precision",
        choices=("c128", "c64"),
        default="c128",
        help=(
            "Linear-algebra precision for the PMD angular reconstruction "
            "(default c128). With c64 the chi = a_total @ Y.T GEMM runs in "
            "complex64; the result is upcast back to complex128 before the "
            "|chi|^2 magnitude so the PMD is unchanged in dtype."
        ),
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    import time as _time

    import numpy as np

    from gpu_tdse.io import write_timing
    from gpu_tdse.postpass.pmd import run_pmd

    # Resolve m from the sibling pmd_axes.npz (written by t-SURFF) so a fixed-m
    # buffer is not silently reconstructed at m=0. An explicit --m must match.
    axes_path = Path(args.amplitude).parent / "pmd_axes.npz"
    axes_m = None
    if axes_path.exists():
        _axes = np.load(axes_path)
        if "m" in _axes.files:
            axes_m = int(_axes["m"])
    if args.m is not None and axes_m is not None and int(args.m) != axes_m:
        raise ValueError(
            f"--m {int(args.m)} disagrees with the m={axes_m} recorded in "
            f"{axes_path}. Pass the matching --m (or omit it to adopt the "
            "amplitude's m)."
        )
    m_eff = int(args.m) if args.m is not None else (axes_m if axes_m is not None else 0)

    # Input amplitude resolution (mmap: shape only, no full load).
    amp_shape = tuple(int(n) for n in np.load(args.amplitude, mmap_mode="r").shape)

    t0 = _time.perf_counter()
    run_pmd(
        args.amplitude,
        args.out_dir,
        args.isurfv_correction,
        args.theta_N,
        args.cartesian_grid,
        cartesian_cube=args.cartesian_cube,
        polarization_plane=args.polarization_plane,
        m=m_eff,
        precision=args.postpass_precision,
    )
    wall_s = _time.perf_counter() - t0

    detail = {
        "amplitude_shape": list(amp_shape),
        "k_N": amp_shape[0],
        "theta_N": int(args.theta_N),
        "m": m_eff,
        "precision": args.postpass_precision,
        "with_isurfv": args.isurfv_correction is not None,
        "cartesian_grid": args.cartesian_grid,
        "cartesian_cube": args.cartesian_cube,
        "polarization_plane": args.polarization_plane,
    }
    pmd_path = args.out_dir / "pmd.npy"
    if pmd_path.exists():
        detail["pmd_shape"] = list(
            int(n) for n in np.load(pmd_path, mmap_mode="r").shape
        )
    write_timing(args.out_dir, {"stage": "pmd", "wall_time_s": wall_s, **detail})
    print(f"PMD done. Output in {args.out_dir}")


if __name__ == "__main__":
    main()
