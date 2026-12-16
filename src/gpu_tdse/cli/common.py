"""Shared argparse helpers for gpu-tdse CLI commands.

All CLIs share these argument groups: grid, laser, numerics, output.
Pulse args come from gpu_tdse.cli.pulse_args (add_pulse_args / parse_pulse_args).
"""

from __future__ import annotations
import argparse
import warnings
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


def _normalise_precision(value: str) -> str:
    """Validate ``--propagation-precision`` to the two supported modes.

    ``c128`` and ``c64`` are the only modes. ``c64-mixed-reduce`` (the old name
    for the kept c64 path) is accepted as an alias. The retired ``c64-full`` /
    ``c64-refine`` variants raise a clear error pointing at ``c64``.
    """
    v = str(value)
    if v in ("c128", "c64"):
        return v
    if v == "c64-mixed-reduce":
        return "c64"
    if v in ("c64-full", "c64-refine"):
        raise argparse.ArgumentTypeError(
            f"--propagation-precision {v!r} was removed; use 'c64' "
            "(complex64 vectors with complex128 reductions) or 'c128'."
        )
    raise argparse.ArgumentTypeError(
        f"--propagation-precision must be 'c128' or 'c64', got {value!r}"
    )


def add_grid_args(parser: argparse.ArgumentParser) -> None:
    """Add grid specification arguments."""
    g = parser.add_argument_group("grid")
    g.add_argument(
        "--rmax", type=float, default=200.0, help="Radial grid max (a.u., default 200)"
    )
    g.add_argument(
        "--Nr",
        type=int,
        default=2000,
        help="Number of radial grid points (default 2000)",
    )
    g.add_argument(
        "--lmax", type=int, default=30, help="Maximum angular momentum (default 30)"
    )
    g.add_argument(
        "--atom",
        type=str,
        default="H",
        choices=["H", "He", "Ne", "Ar", "Kr", "Xe", "Rb"],
        help="Atom (default H)",
    )
    g.add_argument(
        "--m",
        type=int,
        default=0,
        help="Fixed magnetic quantum number for linear z-polarisation (default 0)",
    )


def add_potential_args(parser: argparse.ArgumentParser) -> None:
    """Add SAE potential selection / calibration arguments."""
    g = parser.add_argument_group("potential")
    g.add_argument(
        "--potential-json",
        type=Path,
        default=None,
        help="Tong-Lin potential/calibration JSON overriding the built-in atom table",
    )
    g.add_argument(
        "--initial-state",
        type=str,
        default=None,
        help="Initial bound-state label for ITP/cache "
        "(default: valence state from the potential spec, or 1s for H)",
    )
    g.add_argument(
        "--require-calibrated-bound-state",
        action="store_true",
        default=False,
        help="Refuse real-time propagation if the loaded/computed bound-state "
        "energy is farther than --bound-energy-tol from the potential "
        "target_ip_au metadata.",
    )
    g.add_argument(
        "--bound-energy-tol",
        type=float,
        default=1e-6,
        help="Allowed |E + target_ip_au| when --require-calibrated-bound-state "
        "is set (default 1e-6 a.u.)",
    )


def add_atom_version_args(parser: argparse.ArgumentParser) -> None:
    """Add the ``--atom-version`` selector for the central atoms registry."""
    g = parser.add_argument_group("atom version")
    g.add_argument(
        "--atom-version",
        type=str,
        default="tong-lin-2005",
        help="Version label routed to gpu_tdse.atoms.get_atom. "
        "Default 'tong-lin-2005' selects the canonical published Tong-Lin "
        "2005 coefficients; calibrated JSONs use "
        "'calibrated:<atom>:<state>:ip<...>:<param>:v<YYYYMMDD>'.",
    )


def add_iap_args(parser: argparse.ArgumentParser) -> None:
    """Add imaginary absorbing potential arguments."""
    g = parser.add_argument_group("absorber")
    g.add_argument(
        "--R-im", type=float, default=150.0, help="IAP start radius (a.u., default 150)"
    )
    g.add_argument(
        "--W-im", type=float, default=50.0, help="IAP width (a.u., default 50)"
    )
    g.add_argument(
        "--V-im-max",
        type=float,
        default=100.0,
        help="IAP peak strength (a.u., default 100)",
    )


def add_propagator_args(
    parser: argparse.ArgumentParser,
    *,
    default_propagator: str = "cn-bicgstab",
) -> None:
    """Add propagator selection arguments."""
    g = parser.add_argument_group("numerics")
    g.add_argument(
        "--propagator",
        type=str,
        default=default_propagator,
        choices=["cn-bicgstab", "cn-bicgstab-elliptical"],
        help="Propagator type (default %(default)s)",
    )
    g.add_argument(
        "--bicgstab-tol",
        type=float,
        default=1e-10,
        help="BiCGSTAB relative tolerance (cn-bicgstab only, default 1e-10)",
    )
    g.add_argument(
        "--bicgstab-maxiter",
        type=int,
        default=200,
        help="BiCGSTAB max iterations per step (cn-bicgstab, default 200)",
    )
    g.add_argument(
        "--bicgstab-sync-batch-K",
        type=int,
        default=1,
        help="BiCGSTAB host-sync batch size K (cn-bicgstab, default 1)",
    )
    g.add_argument(
        "--no-precond-c64",
        dest="precond_c64",
        action="store_false",
        default=True,
        help="Use the exact complex128 (zgtsv2) preconditioner in a c128 run "
        "instead of the default complex64 (cgtsv2) one inside the c128 "
        "BiCGSTAB (faster, same iteration count). Ignored on "
        "--propagation-precision c64. GPU_TDSE_PRECOND_C64=0/1, when set, "
        "overrides this.",
    )
    g.add_argument(
        "--dt", type=float, default=0.05, help="Time step (a.u., default 0.05)"
    )
    g.add_argument(
        "--dtype",
        type=str,
        default="complex128",
        choices=["complex64", "complex128"],
        help="Floating-point dtype (default complex128)",
    )
    g.add_argument(
        "--propagation-precision",
        type=_normalise_precision,
        default="c64",
        help="Precision for the cn-bicgstab hot path: 'c64' (default; "
        "state/matvec/precond in complex64 with all BiCGSTAB dot/norm "
        "reductions accumulated in complex128) or 'c128' (complex128 "
        "reference). Both the linear and elliptical propagators expose "
        "exactly these two. The legacy 'c64-mixed-reduce' is accepted as an "
        "alias for 'c64'.",
    )
    g.add_argument(
        "--cn-cuda-graph",
        type=str,
        default="step",
        choices=["off", "step"],
        help="CUDA-graph capture mode for cn-bicgstab (default 'step'). "
        "'off' is the eager per-step host loop. 'step' "
        "captures the ENTIRE CN step (field load from a device table, RHS "
        "build, BiCGSTAB with device convergence tracking, counter "
        "increment) and replays it once per step: the CUDA conditional "
        "WHILE-node dynamic-stop graph (nvcc >= 12.4 to build the setter "
        "kernel; GPU_TDSE_CN_COND=0 disables it). Both c64 and c128 check "
        "a device attention flag per batch and re-solve anomalous batches "
        "through the exact eager path. There is NO fixed-N fallback: when "
        "the conditional graph is unavailable (no nvcc, elliptical c64) "
        "gpu-tdse-propagate refuses to start rather than propagate with its "
        "in-graph observables dark — pass 'off' to run eager on purpose. "
        "Default is 'step' because the conditional dynamic-stop graph is a "
        "strict win on both linear and elliptical.",
    )


def add_radial_discretization_args(parser: argparse.ArgumentParser) -> None:
    """Add radial-backend tuning arguments.

    FD4 was removed; the production path is unconditionally the
    Bauer-Koval/Qprop compact Numerov operator. ``--radial-discretization``
    is kept as a no-op alias for old launch scripts.
    """
    g = parser.add_argument_group("radial discretization")
    g.add_argument(
        "--radial-discretization",
        choices=["qprop-numerov"],
        default="qprop-numerov",
        help=(
            "Radial operator backend (only 'qprop-numerov' is supported; "
            "FD4 was retired in the Phase-7 shrink)."
        ),
    )
    g.add_argument(
        "--numerov-coulomb-Z",
        type=float,
        default=None,
        help=(
            "Coulomb charge Z for the Bauer-Koval Eq. 36 l=0 Numerov corner. "
            "Defaults to 1.0 for --atom H; leave unset for Tong-Lin/SAE atoms."
        ),
    )


def add_itp_args(parser: argparse.ArgumentParser) -> None:
    """Add imaginary-time propagation arguments."""
    g = parser.add_argument_group("itp")
    g.add_argument(
        "--dt-imag", type=float, default=0.05, help="ITP time step (a.u., default 0.05)"
    )
    g.add_argument(
        "--itp-tol",
        type=float,
        default=1e-9,
        help="ITP convergence tolerance (default 1e-9)",
    )
    g.add_argument(
        "--itp-max-iters",
        type=int,
        default=3_000_000,
        help="ITP max iterations (default 3000000)",
    )
    g.add_argument(
        "--itp-extra-tau",
        type=float,
        default=0.0,
        help="Extra imaginary time after convergence to flush excited-state "
        "contamination (a.u., default 0). Use ~100 when R_l > 30.",
    )


def add_ground_state_method_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--ground-state-method {itp,eigensolver}`` (default ``eigensolver``)."""
    parser.add_argument(
        "--ground-state-method",
        choices=["itp", "eigensolver"],
        default="eigensolver",
        help="Ground-state finder: 'eigensolver' (shift-invert inverse/RQI v2, "
        "default) or 'itp' (imaginary-time).",
    )


def add_output_args(parser: argparse.ArgumentParser) -> None:
    """Add output directory arguments."""
    g = parser.add_argument_group("output")
    g.add_argument("--out", type=Path, required=True, help="Output directory")
    g.add_argument(
        "--ground-state",
        type=Path,
        default=None,
        help="Path to cached ground state .npz file",
    )
    g.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N steps (default 100)",
    )


def add_tsurff_args(parser: argparse.ArgumentParser) -> None:
    """Add t-SURFF surface arguments."""
    g = parser.add_argument_group("tsurff")
    g.add_argument(
        "--rl", type=float, default=None, help="t-SURFF surface radius (a.u.)"
    )
    g.add_argument(
        "--cutoff-Rco",
        type=float,
        default=None,
        help="Coulomb cutoff radius (required with --rl)",
    )
    g.add_argument(
        "--cutoff-smoothing",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "qprop-linear"],
        help="Cutoff smoothing type (default cosine). "
        "'qprop-linear' matches Qprop's scalarpot exactly: "
        "additive V(r) = Z*(-1/R_co + (r-R_co)/R_co²) in the "
        "taper region, used for apples-to-apples comparison "
        "with qprop_v3.2.",
    )


def elliptical_theta_grid(theta_N: int) -> np.ndarray:
    """Polar-angle sampling grid for an xy-plane (elliptical) post-pass.

    theta is an evaluation coordinate for the pointwise spherical-harmonic
    sum b(k,theta,phi) = sum_lm a_lm Y_lm(theta,phi), not a quadrature node,
    so a polarization-plane run needs exactly one row: ``theta_N=1`` returns
    ``theta=pi/2`` rather than ``linspace``'s degenerate ``theta=0`` pole.
    ``theta_N > 1`` falls back to the endpoint-inclusive
    ``linspace(0, pi, theta_N)`` for theta-resolved output.
    """
    if int(theta_N) == 1:
        return np.array([0.5 * np.pi])
    if int(theta_N) == 3:
        warnings.warn(
            "theta_N=3 samples [0, pi/2, pi]: for an xy-plane field the two "
            "poles carry no signal and cost 2/3 of the direction loop. This "
            "was the workaround for theta_N=1 landing on theta=0; theta_N=1 "
            "is now the pi/2 plane itself. Did you mean theta_N=1?",
            stacklevel=2,
        )
    return np.linspace(0.0, np.pi, int(theta_N))


def postpass_theta_grid(polarisation: str, theta_N: int) -> np.ndarray:
    """theta sampling for a post-pass axes record, by polarisation.

    Only the elliptical path collapses to the pi/2 plane. A LINEAR run's polar
    axis is the physics axis -- the PMD is a function of theta about z -- so it
    keeps the endpoint-inclusive ``linspace(0, pi, theta_N)`` and must not
    inherit the elliptical theta_N=1 shortcut (nor its theta_N=3 warning).
    """
    if polarisation == "elliptical":
        return elliptical_theta_grid(theta_N)
    return np.linspace(0.0, np.pi, int(theta_N))


def _dtype_pairs():
    """Return the (real, complex) cupy dtype map used across CLIs.

    Importing cupy is deferred to call time so that argparse-only modules
    (e.g. unit tests that just inspect ``add_*_args``) don't pay the GPU
    import cost.
    """
    import cupy as cp

    return {
        "complex64": (cp.float32, cp.complex64),
        "complex128": (cp.float64, cp.complex128),
    }


def make_grid_and_arrays(args, real_dtype=None):
    """Build GridRadial and GridRadialArrays from parsed args.

    Args:
        args: Parsed argparse namespace.
        real_dtype: CuPy real dtype. Derived from args.dtype if None.

    Returns:
        (ga, GridRadial) tuple.
    """
    from gpu_tdse.grid import GridRadial, GridRadialArrays

    if real_dtype is None:
        dtype_name = getattr(args, "dtype", "complex128")
        real_dtype, _ = _dtype_pairs()[dtype_name]
    m = int(getattr(args, "m", 0))
    multi_m = (getattr(args, "polarisation", "linear") == "elliptical")
    g = GridRadial(rmax=args.rmax, Nr=args.Nr, lmax=args.lmax, m_set=(m,), multi_m=multi_m)
    ga = GridRadialArrays(g, real_dtype)
    return ga, g


def resolve_tong_lin_spec(args):
    """Return the Tong-Lin spec selected by parsed CLI args."""
    from gpu_tdse.potential import get_tong_lin_spec

    return get_tong_lin_spec(
        getattr(args, "atom", "H"),
        potential_json=getattr(args, "potential_json", None),
        atom_version=getattr(args, "atom_version", None),
    )


def initial_state_label(args, spec=None) -> str:
    """Resolve the requested initial state label."""
    explicit = getattr(args, "initial_state", None)
    if explicit:
        return str(explicit)
    if spec is not None and getattr(spec, "valence_state", None):
        return str(spec.valence_state)
    return "1s"


def potential_cache_fields(args, spec=None) -> dict:
    """Return potential fields that belong in the bound-state cache key."""
    atom = getattr(args, "atom", "H")
    if atom == "H" and getattr(args, "potential_json", None) is None:
        return {
            "potential_kind": "coulomb",
            "potential_coefficients": {"Z": 1.0},
            "potential_source": "Coulomb",
            "potential_calibration_hash": None,
            "target_ip_au": 0.5,
        }
    if spec is None:
        spec = resolve_tong_lin_spec(args)
    cal = dict(getattr(spec, "calibration", {}) or {})
    return {
        "potential_kind": "tong_lin",
        "potential_coefficients": spec.effective_coefficients,
        "potential_source": spec.source,
        "potential_calibration_hash": cal.get("calibration_hash"),
        "target_ip_au": spec.target_ip_au,
    }


def build_propagator(args, H):
    """Build a Propagator from parsed args and an existing RadialHamiltonian.

    Args:
        args: Parsed argparse namespace.
        H: RadialHamiltonian instance (ignored for elliptical propagators
           that have no Hamiltonian coupling yet).

    Returns:
        Propagator instance.

    ``--polarisation elliptical`` dispatches to
    :class:`CNBiCGSTABEllipticalPropagator` (the sole elliptical path:
    global CN on the fused Numerov kernel with cuSPARSE tridiagonal solves)
    regardless of ``--propagator``. Linear runs use
    :class:`CrankNicolsonBiCGSTABPropagator`.
    """
    prop_type = getattr(args, "propagator", "cn-bicgstab")
    polarisation = getattr(args, "polarisation", "linear")
    # --- elliptical propagators ---
    if polarisation == "elliptical":
        # Bare "cn-bicgstab" also maps here so elliptical runs default to CN.
        if prop_type in ("cn-bicgstab-elliptical", "cn-bicgstab"):
            from gpu_tdse.propagator.cn_elliptical_propagator import (
                CNBiCGSTABEllipticalPropagator,
            )

            return CNBiCGSTABEllipticalPropagator(
                H,
                dt=args.dt,
                tol=getattr(args, "bicgstab_tol", 1e-10),
                maxiter=getattr(args, "bicgstab_maxiter", 200),
                sync_batch_K=getattr(args, "bicgstab_sync_batch_K", 1),
                precision=getattr(args, "propagation_precision", "c64"),
                cuda_graph=getattr(args, "cn_cuda_graph", "off"),
                precond_c64=getattr(args, "precond_c64", True),
            )
        raise ValueError(
            f"propagator '{prop_type}' is not valid with "
            "--polarisation elliptical; use 'cn-bicgstab-elliptical' (the sole "
            "elliptical path; 'cn-bicgstab-elliptical-native' was removed — "
            "see git tag elliptical-native-record)."
        )
    # --- linear propagators (polarisation == 'linear') ---
    from gpu_tdse.propagator.crank_nicolson import CrankNicolsonBiCGSTABPropagator

    return CrankNicolsonBiCGSTABPropagator(
        H,
        dt=args.dt,
        tol=getattr(args, "bicgstab_tol", 1e-10),
        maxiter=getattr(args, "bicgstab_maxiter", 200),
        sync_batch_K=getattr(args, "bicgstab_sync_batch_K", 1),
        precision=getattr(args, "propagation_precision", "c64"),
        cuda_graph=getattr(args, "cn_cuda_graph", "off"),
        precond_c64=getattr(args, "precond_c64", True),
    )


def build_radial_operator(args, ga, V_radial, V_im=None):
    """Build the Qprop-Numerov radial operator for the chosen atom.

    Numerov is the only supported backend; legacy
    ``--radial-discretization`` values other than the default are ignored.

    For a multi-m grid (``--polarisation elliptical``) returns the
    per-channel :class:`QpropNumerovOperatorMultiM` (bands shaped
    ``(NLM, Nr)``); otherwise the single-m :class:`QpropNumerovOperator`
    (bands ``(lmax+1, Nr)``).
    """
    Z = getattr(args, "numerov_coulomb_Z", None)
    if Z is None and getattr(args, "atom", "H") == "H":
        Z = 1.0
    if getattr(ga, "is_multi_m", False):
        from gpu_tdse.numerov_elliptical import QpropNumerovOperatorMultiM

        return QpropNumerovOperatorMultiM(ga, V_radial, coulomb_Z=Z, V_im=V_im)
    from gpu_tdse.numerov import QpropNumerovOperator

    return QpropNumerovOperator(ga, V_radial, coulomb_Z=Z, V_im=V_im)


@dataclass
class RunContext:
    """Shared preamble outputs assembled by :func:`build_run_context`.

    Holds the grid, potential pieces, IAP (optional), radial operator(s) and
    Hamiltonian(s) that every "real" CLI builds before doing its own work.
    The exact set of populated fields depends on ``want_iap`` and
    ``want_dV_dr``:

    - ``want_iap=True`` populates ``V_im``, ``H`` (with IAP) and ``H_itp`` (no IAP).
    - ``want_iap=False`` leaves ``V_im`` and ``H_itp`` as ``None``; the single
      ``H`` is the no-IAP variant.
    - ``want_dV_dr=True`` populates ``dV_dr`` (with the cutoff smoothing applied
      consistently with ``V_radial``).
    """

    ga: Any
    g: Any
    spec: Any  # TongLinSpec or None for raw-Coulomb H
    V_inner: Any
    V_radial: Any
    radial_operator: Any
    H: Any
    complex_dtype: Any
    real_dtype: Any
    V_im: Optional[Any] = None
    dV_dr: Optional[Any] = None
    radial_operator_itp: Optional[Any] = None
    H_itp: Optional[Any] = None


def build_run_context(args, *, want_iap: bool = False, want_dV_dr: bool = False) -> RunContext:
    """Build the shared CLI preamble bundle.

    Resolves dtypes, builds the grid, the inner radial potential (raw
    Coulomb for H, Tong-Lin otherwise, plus analytic dV/dr when
    ``want_dV_dr``), applies the Coulomb cutoff when ``args.cutoff_Rco`` is
    set, and builds the Hamiltonian(s). When ``want_iap``, ``ctx.H`` carries
    the IAP and a second no-IAP ``ctx.H_itp`` is built for imaginary-time
    work; otherwise ``ctx.H`` is the single no-IAP Hamiltonian.
    """
    from gpu_tdse.hamiltonian import RadialHamiltonian
    from gpu_tdse.potential import (
        coulomb_dVdr,
        coulomb_potential,
        cutoff_dVdr,
        cutoff_potential,
        iap_potential,
        tong_lin_dVdr,
        tong_lin_potential,
    )

    dtype_name = getattr(args, "dtype", "complex128")
    real_dtype, complex_dtype = _dtype_pairs()[dtype_name]

    ga, g = make_grid_and_arrays(args, real_dtype)

    spec = None
    if args.atom == "H" and getattr(args, "potential_json", None) is None:
        V_inner = coulomb_potential(ga, Z=1.0)
        dVdr_inner = coulomb_dVdr(ga, Z=1.0) if want_dV_dr else None
    else:
        spec = resolve_tong_lin_spec(args)
        V_inner = tong_lin_potential(ga, spec)
        dVdr_inner = tong_lin_dVdr(ga, spec) if want_dV_dr else None

    cutoff_Rco = getattr(args, "cutoff_Rco", None)
    cutoff_smoothing = getattr(args, "cutoff_smoothing", "cosine")
    if cutoff_Rco is not None:
        V_radial = cutoff_potential(V_inner, ga, cutoff_Rco, cutoff_smoothing)
        if want_dV_dr:
            dV_dr = cutoff_dVdr(
                dVdr_inner, V_inner, ga, cutoff_Rco, cutoff_smoothing
            )
        else:
            dV_dr = None
    else:
        V_radial = V_inner
        dV_dr = dVdr_inner

    m = int(getattr(args, "m", 0))

    V_im = None
    radial_operator_itp = None
    H_itp = None
    if want_iap:
        V_im = iap_potential(ga, args.R_im, args.W_im, args.V_im_max)
        radial_operator = build_radial_operator(args, ga, V_radial, V_im=V_im)
        H = RadialHamiltonian(
            ga, V_radial, V_im=V_im, radial_operator=radial_operator, m=m
        )
        radial_operator_itp = build_radial_operator(args, ga, V_radial, V_im=None)
        H_itp = RadialHamiltonian(
            ga, V_radial, V_im=None, radial_operator=radial_operator_itp, m=m
        )
    else:
        radial_operator = build_radial_operator(args, ga, V_radial, V_im=None)
        H = RadialHamiltonian(
            ga, V_radial, V_im=None, radial_operator=radial_operator, m=m
        )

    return RunContext(
        ga=ga,
        g=g,
        spec=spec,
        V_inner=V_inner,
        V_radial=V_radial,
        radial_operator=radial_operator,
        H=H,
        complex_dtype=complex_dtype,
        real_dtype=real_dtype,
        V_im=V_im,
        dV_dr=dV_dr,
        radial_operator_itp=radial_operator_itp,
        H_itp=H_itp,
    )


def build_bound_spec(args, spec, *, state_label: str, state_l: int, radial_index: int) -> dict:
    """Build the canonical bound-state cache key dict.

    Hashed by :func:`gpu_tdse.io._canonicalise_bound_config` to gate the
    on-disk bound-state cache.
    """
    return {
        "atom": args.atom,
        "atom_version": getattr(args, "atom_version", "tong-lin-2005"),
        **potential_cache_fields(args, spec),
        "cutoff_Rco": getattr(args, "cutoff_Rco", None),
        "cutoff_smoothing": getattr(args, "cutoff_smoothing", "cosine"),
        "dtype": args.dtype,
        "m_set": [args.m],
        "initial_state_label": state_label,
        "target_l": state_l,
        "radial_index": radial_index,
        "propagator": args.propagator,
        "dt_imag": args.dt_imag,
        "itp_tol": args.itp_tol,
        "itp_extra_tau": getattr(args, "itp_extra_tau", 0.0),
        "bicgstab_tol": getattr(args, "bicgstab_tol", None),
        "bicgstab_maxiter": getattr(args, "bicgstab_maxiter", None),
        "bicgstab_sync_batch_K": getattr(args, "bicgstab_sync_batch_K", None),
        "rmax": args.rmax,
        "Nr": args.Nr,
        "lmax": args.lmax,
    }


def timing_lmax(ga) -> int | None:
    """``lmax`` for a stage timing payload, as a JSON-safe ``int`` or ``None``.

    ``GridRadialArrays`` carries ``lmax`` on its ``.grid``, not on itself.
    Failures are swallowed to ``None``: a timing record is diagnostic and
    must never be able to sink a stage that has already succeeded.
    """
    for obj in (getattr(ga, "grid", None), ga):
        if obj is None:
            continue
        try:
            return int(getattr(obj, "lmax"))
        except (AttributeError, TypeError, ValueError):
            continue
    return None
