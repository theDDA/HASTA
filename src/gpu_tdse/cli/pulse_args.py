"""Pulse CLI argument definitions and Namespace -> pulse-object parsing.

Extracted verbatim from ``gpu_tdse.pulses`` (which is a physics module and
should not own argparse wiring). ``gpu_tdse.pulses`` re-exports these three
names via a module ``__getattr__`` shim, so existing imports keep working:

    from gpu_tdse.pulses import add_pulse_args, parse_pulse_args
"""

from __future__ import annotations

import argparse
import math
import sys


def add_pulse_args(p):
    """Attach laser + pulse-shape CLI options to an argparse parser.

    Adds --wavelength, --intensity, --Ndur (the three fundamental laser params)
    plus envelope choice, CEP, and an optional second pulse.
    """
    laser = p.add_argument_group("laser")
    laser.add_argument(
        "--wavelength",
        type=float,
        default=800.0,
        help="Laser wavelength in nm (default 800). " "Ignored if --omega-au is given.",
    )
    laser.add_argument(
        "--intensity",
        type=float,
        default=1e14,
        help="Peak intensity in W/cm² (default 1e14). " "Ignored if --E0-au is given.",
    )
    laser.add_argument(
        "--Ndur",
        type=float,
        default=6.0,
        help="Pulse duration in optical cycles (default 6)",
    )
    laser.add_argument(
        "--omega-au",
        type=float,
        default=None,
        help="Angular frequency ω in atomic units. Overrides "
        "--wavelength when given. Use this for Qprop-style "
        "apples-to-apples comparisons where the source of "
        "truth is in a.u. (e.g. ω = 0.0228 for the Qprop "
        "long-wavelength example).",
    )
    laser.add_argument(
        "--E0-au",
        type=float,
        default=None,
        help="Peak electric field E₀ in atomic units. Overrides "
        "--intensity when given.",
    )
    g = p.add_argument_group("pulse shape")
    g.add_argument(
        "--envelope",
        choices=[
            "sin2",
            "flat-top-sin2",
            "sin2-E",
            "cossqr",
            "gaussian",
        ],
        default="sin2",
        help="Laser envelope. Default 'sin2' matches the MATLAB "
        "ees_s.m / pmd_s.m source. 'flat-top-sin2' is the "
        "Qprop HHG-example envelope: 2-cycle sin² ramps + "
        "flat-top body. 'sin2-E' is a sin² envelope on E "
        "over [0, Ndur*T]. 'gaussian' needs "
        "--gauss-tau-au or --gauss-fwhm-int-fs; --Ndur then sets "
        "only the hard truncation window.",
    )
    g.add_argument(
        "--cep",
        type=float,
        default=0.0,
        help="Carrier-envelope phase phi in rad (default 0).",
    )
    g.add_argument(
        "--chirp-xi",
        type=float,
        default=0.0,
        dest="chirp_xi",
        help="Dimensionless linear-chirp parameter xi (default 0 = no "
        "chirp). Adds the quadratic carrier phase xi*t^2/tau^2 with "
        "instantaneous frequency omega + 2*xi*t/tau^2 (xi > 0 = "
        "up-chirp). Supported for 'gaussian' and 'cossqr' envelopes. "
        "NOTE: the pulse duration you pass must already be the "
        "chirp-broadened tau(xi) = tau0*sqrt(1+xi^2).",
    )
    g.add_argument(
        "--gauss-tau-au",
        type=float,
        default=None,
        dest="gauss_tau_au",
        help="Gaussian E-field envelope width parameter tauG in a.u. "
        "(envelope exp(-t^2/tauG^2)); 'gaussian' envelope only. "
        "Mutually exclusive with --gauss-fwhm-int-fs.",
    )
    g.add_argument(
        "--gauss-fwhm-int-fs",
        type=float,
        default=None,
        dest="gauss_fwhm_int_fs",
        help="Gaussian INTENSITY-FWHM in fs; converted to tauG = "
        "FWHM/sqrt(2 ln 2) in a.u. 'gaussian' envelope only. "
        "Mutually exclusive with --gauss-tau-au.",
    )
    g.add_argument(
        "--ramp-cycles",
        type=float,
        default=2.0,
        help="Cycles in each sin² ramp of 'flat-top-sin2' (default 2).",
    )
    g.add_argument(
        "--laser2",
        nargs=4,
        type=float,
        default=None,
        metavar=("LAMBDA_NM", "I_WCM2", "N_CYCLES", "PHI"),
        help="Add a second pulse. The second value is intensity in W/cm^2 "
        "(total intensity for any --laser2-ellipticity). "
        "Shape and PHI convention follow --laser2-envelope (default sin2).",
    )
    g.add_argument(
        "--laser2-field-mvcm",
        nargs=4,
        type=float,
        default=None,
        metavar=("LAMBDA_NM", "E_MVCM", "N_CYCLES", "PHI"),
        help="Add a second pulse, specifying peak field "
        "strength in MV/cm instead of intensity.",
    )
    g.add_argument(
        "--laser2-envelope",
        choices=["sin2", "sin2-E", "cossqr", "flat-top-sin2"],
        default="sin2",
        help="Second-pulse envelope, independent of --envelope (default "
        "sin2). All choices use the same start-to-start --delay. "
        "cossqr is unchirped; Gaussian second pulses require the Python API.",
    )
    g.add_argument(
        "--laser2-ramp-cycles",
        type=float,
        default=2.0,
        help="Cycles of the second pulse in each sin² ramp of "
        "'flat-top-sin2' (default 2).",
    )
    g.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Laser pulse-start delay from the second pulse start, "
        "in laser periods T_L. Default 0 means both starts coincide.",
    )
    g.add_argument(
        "--laser-start-tl",
        type=float,
        default=0.0,
        help="Shift the laser pulse start to t = laser_start_TL*T_L "
        "(start-anchored envelopes only). The delay is measured "
        "from the shifted start, so --laser-start-tl equal to --delay "
        "puts the second pulse start at exactly t=0.",
    )
    g.add_argument(
        "--auto-window",
        action="store_true",
        help="Override --t0/--tf with a window covering both "
        "pulses + 1 T_L padding.",
    )

    # -- Elliptical polarisation ------------------------------------------
    epol = p.add_argument_group("elliptical polarisation")
    epol.add_argument(
        "--polarisation",
        choices=["linear", "elliptical"],
        default="linear",
        help="Polarisation type.  'linear' (default) returns a LinearPulse "
        "unchanged.  'elliptical' wraps in an EllipticalPulse using "
        "--ellipticity and --helicity.",
    )

    def _bounded_ellipticity(s):
        v = float(s)
        if v < 0.0 or v > 1.0:
            raise argparse.ArgumentTypeError(
                f"--ellipticity must be in [0, 1], got {v!r}"
            )
        return v

    epol.add_argument(
        "--ellipticity",
        type=_bounded_ellipticity,
        default=0.0,
        metavar="EPS",
        help="Ellipticity ε ∈ [0, 1].  0 = linear (A_y=0); 1 = circular. "
        "The intensity is the total over both axes. Default 0.",
    )
    epol.add_argument(
        "--helicity",
        type=int,
        choices=[-1, 0, 1],
        default=+1,
        help="Helicity: +1 (σ⁺, CCW, drives 2p₊₁) or "
        "-1 (σ⁻, CW, drives 2p₋₁). "
        "0 is accepted and treated as +1 for the phase shift "
        "(A_y = 0 when ε=0 anyway). Default +1.",
    )

    def _bounded_laser2_ellipticity(s):
        v = float(s)
        if v < 0.0 or v > 1.0:
            raise argparse.ArgumentTypeError(
                f"--laser2-ellipticity must be in [0, 1], got {v!r}"
            )
        return v

    epol.add_argument(
        "--laser2-ellipticity",
        type=_bounded_laser2_ellipticity,
        default=0.0,
        metavar="EPS2",
        help="Second-pulse ellipticity ε ∈ [0, 1].  0 = linear (default); "
        "1 = circular. The intensity is the total over both axes.",
    )
    epol.add_argument(
        "--laser2-helicity",
        type=int,
        choices=[-1, 0, 1],
        default=+1,
        help="Second-pulse helicity: +1 (σ⁺, CCW) or -1 (σ⁻, CW). Default +1.",
    )
    epol.add_argument(
        "--laser2-angle",
        type=float,
        default=0.0,
        metavar="DEG",
        help="Second-pulse major-axis orientation in degrees; the primary "
        "major axis is +x. 0 = +x (default); a linear second pulse at 90° "
        "lies along y.",
    )

    return p


def parse_pulse_args(args):
    """Build LinearPulse (or EllipticalPulse) objects from parsed CLI args.

    If ``--omega-au`` and/or ``--E0-au`` are given, they override the
    physical CLI flags (used for AU-source-of-truth comparison with Qprop;
    see ``LinearPulse.from_au``).

    Returns ``(pulse, laser2_or_None)``: ``--polarisation linear`` (default)
    gives a plain ``LinearPulse``; ``--polarisation elliptical`` wraps it
    (and any second pulse) in ``EllipticalPulse``.
    """
    from gpu_tdse.pulses import (
        EllipticalPulse,
        Ia,
        LinearPulse,
        Ta,
        intensity_wcm2_from_field_mvcm,
        oma,
    )

    omega_au = getattr(args, "omega_au", None)
    E0_au = getattr(args, "E0_au", None)
    if omega_au is not None or E0_au is not None:
        # Fill missing piece from the physical CLI to remain self-consistent.
        if omega_au is None:
            omega_au = oma / args.wavelength
        if E0_au is None:
            E0_au = math.sqrt(args.intensity / Ia)
        linear = LinearPulse.from_au(omega_au, E0_au, args.Ndur, args.cep)
    else:
        linear = LinearPulse(args.wavelength, args.intensity, args.Ndur, args.cep)

    # --- gaussian-envelope / chirp options ---------------------------------
    envelope = getattr(args, "envelope", "sin2")
    chirp_xi = float(getattr(args, "chirp_xi", 0.0) or 0.0)
    gauss_tau_au = getattr(args, "gauss_tau_au", None)
    gauss_fwhm_int_fs = getattr(args, "gauss_fwhm_int_fs", None)
    if gauss_tau_au is not None and gauss_fwhm_int_fs is not None:
        raise ValueError("Use only one of --gauss-tau-au and --gauss-fwhm-int-fs")
    if gauss_fwhm_int_fs is not None:
        # intensity FWHM of exp(-2 t^2/tauG^2) is tauG*sqrt(2 ln 2)
        gauss_tau_au = (
            gauss_fwhm_int_fs * 1.0e-15 / Ta / math.sqrt(2.0 * math.log(2.0))
        )
        args.gauss_tau_au = gauss_tau_au  # canonical value for run_config
    if envelope == "gaussian":
        if gauss_tau_au is None:
            raise ValueError(
                "envelope 'gaussian' requires --gauss-tau-au or --gauss-fwhm-int-fs"
            )
    elif gauss_tau_au is not None:
        raise ValueError(
            f"--gauss-tau-au/--gauss-fwhm-int-fs only valid with "
            f"--envelope gaussian (got {envelope!r})"
        )
    if chirp_xi != 0.0 and envelope not in {"gaussian", "cossqr"}:
        raise ValueError(
            f"--chirp-xi is supported only for 'gaussian' and 'cossqr' "
            f"envelopes (got {envelope!r})"
        )
    if getattr(args, "polarisation", "linear") != "linear" and (
        envelope == "gaussian" or chirp_xi != 0.0
    ):
        raise NotImplementedError(
            "gaussian/chirped pulses are implemented for --polarisation linear only"
        )
    linear.chirp_xi = chirp_xi
    linear.ramp_cycles = float(getattr(args, "ramp_cycles", 2.0))
    linear.gauss_tau_au = gauss_tau_au
    if envelope == "gaussian":
        _omega_g, _E0_g, _T_g, _tau_win = linear.au()
        edge = math.exp(-((_tau_win / 2.0) ** 2) / (gauss_tau_au * gauss_tau_au))
        if edge > 1e-4:
            print(
                f"Warning: gaussian envelope at the hard window edge is "
                f"{edge:.2e} of peak (window {_tau_win:.1f} a.u. vs tauG "
                f"{gauss_tau_au:.1f} a.u.); increase --Ndur.",
                file=sys.stderr,
            )

    laser2_spec = getattr(args, "laser2", None)
    laser2_field_spec = getattr(args, "laser2_field_mvcm", None)
    if laser2_spec is not None and laser2_field_spec is not None:
        raise ValueError("Use only one of --laser2 and --laser2-field-mvcm")
    if laser2_field_spec is not None:
        laser2_spec = [
            laser2_field_spec[0],
            intensity_wcm2_from_field_mvcm(laser2_field_spec[1]),
            laser2_field_spec[2],
            laser2_field_spec[3],
        ]
        # Keep downstream metadata canonical for t-SURFF reconstruction.
        args.laser2 = laser2_spec
    laser2 = None
    if laser2_spec is not None:
        laser2 = LinearPulse(laser2_spec[0], laser2_spec[1], laser2_spec[2], laser2_spec[3])
        laser2.ramp_cycles = float(getattr(args, "laser2_ramp_cycles", 2.0))

    polarisation = getattr(args, "polarisation", "linear")
    if polarisation == "linear":
        return linear, laser2

    # Elliptical path
    ellipticity = getattr(args, "ellipticity", 0.0)
    helicity = getattr(args, "helicity", +1)

    # Warn if helicity is non-zero but has no effect (ε = 0)
    if ellipticity == 0.0 and helicity != 0:
        print(
            f"Warning: --helicity {helicity} ignored because --ellipticity 0.0"
            " (no circular component).",
            file=sys.stderr,
        )

    # helicity=0 means "default handedness" (+1): a zero phase offset
    # between major/minor axes yields a linear, not elliptical, field
    # (Bauer 2017 §1.5.6). Remap so every downstream phase shift sees +-1.
    if helicity == 0:
        helicity = +1

    pulse = EllipticalPulse(
        linear=linear, ellipticity=ellipticity, helicity=helicity
    )

    # Wrap the second pulse as EllipticalPulse (arbitrary xy-polarisation)
    if laser2 is not None:
        laser2_ellipticity = getattr(args, "laser2_ellipticity", 0.0)
        laser2_helicity = getattr(args, "laser2_helicity", +1)
        if laser2_helicity == 0:  # 0 -> +1 (see the primary-pulse remap above)
            laser2_helicity = +1
        laser2_angle_deg = getattr(args, "laser2_angle", 0.0)
        laser2 = EllipticalPulse(
            linear=laser2,
            ellipticity=laser2_ellipticity,
            helicity=laser2_helicity,
            axis_angle=math.radians(laser2_angle_deg),
        )

    return pulse, laser2


def maybe_apply_auto_window(args, laser, laser2):
    """If --auto-window is set, overwrite args.t0/args.tf using recommended_window."""
    from gpu_tdse.pulses import recommended_window

    if not getattr(args, "auto_window", False):
        return args
    t0, tf = recommended_window(
        laser,
        envelope=args.envelope,
        laser2=laser2,
        delay_TL=args.delay,
        laser_start_TL=getattr(args, "laser_start_tl", 0.0),
        pad_TL=1.0,
        post_pulse_TL=1.0,
    )
    args.t0 = float(t0)
    args.tf = float(tf)
    return args
