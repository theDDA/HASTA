"""gpu-tdse-pmd-combine: incoherent PMD probability combination."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-pmd-combine",
        description="Combine PMD probability arrays with occupancy weights.",
    )
    parser.add_argument(
        "--pmd",
        type=Path,
        action="append",
        required=True,
        help="Path to pmd.npy. Repeat once per component.",
    )
    parser.add_argument(
        "--weight",
        type=float,
        action="append",
        required=True,
        help="Occupancy weight. Repeat once per component.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--normalise-by-weight-sum",
        action="store_true",
        default=False,
        help="Save per-electron average instead of shell-summed probability.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    from gpu_tdse.postpass.pmd import run_pmd_combine

    run_pmd_combine(
        args.pmd,
        args.weight,
        args.out_dir,
        normalise_by_weight_sum=args.normalise_by_weight_sum,
    )
    print(f"PMD combination done. Output in {args.out_dir}")


if __name__ == "__main__":
    main()
