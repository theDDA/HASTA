#!/usr/bin/env python3
"""Convert Qprop DAT outputs to compact reference arrays with source hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCES_DIR = HERE / "references"

CASES = ("longwave", "hhg", "attoclock", "vortex", "lissajous")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_qprop_polar(paths: list[Path], ntheta: int, nphi: int):
    """Read E, k, theta, phi, k|a|², Re(a), Im(a); rows vary phi fastest."""
    x = np.vstack([np.loadtxt(p) for p in paths])
    if x.ndim != 2 or x.shape[1] != 7:
        raise ValueError(f"expected 7 columns, got shape {x.shape}")
    nrows = x.shape[0]
    cell = ntheta * nphi
    if nrows % cell:
        raise ValueError(
            f"{nrows} rows not divisible by ntheta*nphi={cell}; "
            f"check --ntheta/--nphi against the case's tsurff.param"
        )
    nk = nrows // cell
    shp = (nk, ntheta, nphi)
    return dict(
        E=x[:, 0].reshape(shp)[:, 0, 0],
        k=x[:, 1].reshape(shp)[:, 0, 0],
        theta=x[:, 2].reshape(shp)[0, :, 0],
        phi=x[:, 3].reshape(shp)[0, 0, :],
        prob=x[:, 4].reshape(shp),  # dP/(dE dOmega) = k*|a|^2
    )




def write_bundle(case: str, arrays: dict, provenance: dict) -> None:
    out_dir = REFERENCES_DIR / case
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "reference.npz"
    np.savez_compressed(npz_path, **arrays)
    prov_path = out_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, sort_keys=False) + "\n")
    size_kb = npz_path.stat().st_size / 1024
    print(f"wrote {npz_path} ({size_kb:.1f} KiB) and {prov_path}")




def build_pmd(args) -> None:
    paths = [Path(p) for p in args.polar]
    for p in paths:
        if not p.exists():
            raise SystemExit(f"no such file: {p}")
    d = load_qprop_polar(paths, args.ntheta, args.nphi)
    if args.nphi == 1 and args.ntheta > 1:
        arrays = dict(k=d["k"], theta=d["theta"], z=d["prob"][:, :, 0])
    elif args.ntheta == 1:
        arrays = dict(k=d["k"], phi=d["phi"], z=d["prob"][:, 0, :])
    else:
        raise ValueError("Expected an axisymmetric PMD or a polarization-plane PMD")
    provenance = dict(
        case=args.case,
        kind="pmd",
        method=args.method,
        observable="PMD dP/(dE dOmega) = k|a|^2",
        ntheta=args.ntheta,
        nphi=args.nphi,
        nk=int(d["k"].size),
        k_range=[float(d["k"].min()), float(d["k"].max())],
        source_description=args.source_desc,
        source_files=[
            dict(basename=p.name, sha256=sha256_of(p), bytes=p.stat().st_size)
            for p in paths
        ],
        params=dict(kv.split("=", 1) for kv in args.param),
        note=args.note,
    )
    write_bundle(args.case, arrays, provenance)


def build_hhg(args) -> None:
    p = Path(args.obser)
    if not p.exists():
        raise SystemExit(f"no such file: {p}")
    x = np.genfromtxt(p).T
    if x.shape[0] < 7:
        raise ValueError(
            f"{p}: expected >=7 columns (T, ..., -d2s1/dt2, -d2s2/dt2), "
            f"got {x.shape[0]}"
        )
    T = x[0]
    d2s1, d2s2 = x[5], x[6]
    arrays = dict(
        T=T.astype(np.float64),
        d2s1=d2s1.astype(np.float64),
        d2s2=d2s2.astype(np.float64),
    )
    provenance = dict(
        case="hhg",
        kind="hhg",
        method=None,
        observable="dipole acceleration time series (-d^2<s1>/dt^2, -d^2<s2>/dt^2), "
        "columns 5/6 of real_prop_obser.dat",
        n_samples=int(T.size),
        t_range=[float(T.min()), float(T.max())],
        source_description=args.source_desc,
        source_files=[
            dict(basename=p.name, sha256=sha256_of(p), bytes=p.stat().st_size)
        ],
        params=dict(kv.split("=", 1) for kv in args.param),
        note=args.note,
    )
    write_bundle("hhg", arrays, provenance)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=CASES)
    ap.add_argument("--polar", nargs="+", default=[],
                     help="Qprop *_polar[_N].dat file(s), rank-ordered")
    ap.add_argument("--obser", default=None, help="Qprop real_prop_obser.dat (hhg only)")
    ap.add_argument("--ntheta", type=int, default=None)
    ap.add_argument("--nphi", type=int, default=None)
    ap.add_argument("--method", choices=["isurfv", "tsurff"], default="isurfv")
    ap.add_argument("--source-desc", required=True,
                     help="Generic (no absolute path / hostname) description of "
                          "where this Qprop output came from")
    ap.add_argument("--param", action="append", default=[],
                     help="key=value Qprop tsurff.param/propagate.param entry to "
                          "record in provenance (repeatable)")
    ap.add_argument("--note", default=None,
                     help="Free-text caveat to record in provenance.json")
    args = ap.parse_args(argv)

    if args.case == "hhg":
        if not args.obser:
            raise SystemExit("--obser is required for case=hhg")
        build_hhg(args)
    else:
        if not args.polar or args.ntheta is None or args.nphi is None:
            raise SystemExit(f"--polar, --ntheta, --nphi are required for case={args.case}")
        build_pmd(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
