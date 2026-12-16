"""Single-active-electron potentials for the radial TDSE solver.

All quantities in atomic units. The offset radial grid (r[0]=dr, never r=0)
means Coulomb and Tong-Lin are finite everywhere on the grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping

import cupy as cp

TONG_LIN_2005_SOURCE = (
    "Tong and Lin, J. Phys. B 38, 2593 (2005), " "doi:10.1088/0953-4075/38/15/001"
)
NIST_AR_IP_SOURCE = "NIST ASD Ar first ionization energy, 15.7596119 eV"
HARTREE_EV = 27.211386245988


@dataclass(frozen=True)
class TongLinPotentialSpec:
    """Six-parameter Tong-Lin SAE model plus bound-state metadata.

    The potential is

        V(r) = -[Zc + a1 exp(-a2 r) + a3 r exp(-a4 r) + a5 exp(-a6 r)] / r.

    ``calibrated_overrides`` records production-grid corrections such as the
    Argon ``a3_eff`` fit. Raw coefficients remain available for provenance.
    """

    atom: str
    Zc: float
    a1: float
    a2: float
    a3: float
    a4: float
    a5: float
    a6: float
    target_ip_au: float | None = None
    valence_state: str | None = None
    valence_l: int | None = None
    valence_radial_index: int | None = None
    occupancy_by_m: dict[int, int] = field(default_factory=dict)
    source: str = TONG_LIN_2005_SOURCE
    calibrated_overrides: dict[str, float] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)

    @property
    def raw_coefficients(self) -> dict[str, float]:
        return {
            "Zc": self.Zc,
            "a1": self.a1,
            "a2": self.a2,
            "a3": self.a3,
            "a4": self.a4,
            "a5": self.a5,
            "a6": self.a6,
        }

    @property
    def effective_coefficients(self) -> dict[str, float]:
        coeffs = dict(self.raw_coefficients)
        coeffs.update({k: float(v) for k, v in self.calibrated_overrides.items()})
        return coeffs

    @property
    def coefficients_tuple(
        self,
    ) -> tuple[float, float, float, float, float, float, float]:
        c = self.effective_coefficients
        return (c["Zc"], c["a1"], c["a2"], c["a3"], c["a4"], c["a5"], c["a6"])

    def with_overrides(self, **overrides: float) -> "TongLinPotentialSpec":
        merged = dict(self.calibrated_overrides)
        merged.update({k: float(v) for k, v in overrides.items() if v is not None})
        return TongLinPotentialSpec(
            atom=self.atom,
            Zc=self.Zc,
            a1=self.a1,
            a2=self.a2,
            a3=self.a3,
            a4=self.a4,
            a5=self.a5,
            a6=self.a6,
            target_ip_au=self.target_ip_au,
            valence_state=self.valence_state,
            valence_l=self.valence_l,
            valence_radial_index=self.valence_radial_index,
            occupancy_by_m=dict(self.occupancy_by_m),
            source=self.source,
            calibrated_overrides=merged,
            calibration=dict(self.calibration),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "tong_lin",
            "atom": self.atom,
            "raw_coefficients": self.raw_coefficients,
            "effective_coefficients": self.effective_coefficients,
            "target_ip_au": self.target_ip_au,
            "valence_state": self.valence_state,
            "valence_l": self.valence_l,
            "valence_radial_index": self.valence_radial_index,
            "occupancy_by_m": {str(k): int(v) for k, v in self.occupancy_by_m.items()},
            "source": self.source,
            "calibrated_overrides": dict(self.calibrated_overrides),
            "calibration": dict(self.calibration),
        }


# Valence-shell metadata for the seven canonical Tong-Lin 2005 atoms.
# Coefficients (Z_c, a1..a6) and target_ip_au are now loaded lazily from the
# central registry in :mod:`gpu_tdse.atoms` (JSON under ``atoms_data/``); the
# valence-shell info below is the missing piece needed to construct a
# :class:`TongLinPotentialSpec` from an :class:`AtomSpec`.
_VALENCE_INFO: dict[str, dict[str, Any]] = {
    "H": {
        "valence_state": "1s",
        "valence_l": 0,
        "valence_radial_index": 0,
        "occupancy_by_m": {0: 1},
    },
    "He": {
        "valence_state": "1s",
        "valence_l": 0,
        "valence_radial_index": 0,
        "occupancy_by_m": {0: 2},
    },
    "Ne": {
        "valence_state": "2p",
        "valence_l": 1,
        "valence_radial_index": 0,
        "occupancy_by_m": {0: 2, 1: 4},
    },
    "Ar": {
        "valence_state": "3p",
        "valence_l": 1,
        "valence_radial_index": 1,
        "occupancy_by_m": {0: 2, 1: 4},
    },
    "Kr": {
        "valence_state": "4p",
        "valence_l": 1,
        "valence_radial_index": 2,
        "occupancy_by_m": {0: 2, 1: 4},
    },
    "Xe": {
        "valence_state": "5p",
        "valence_l": 1,
        "valence_radial_index": 3,
        "occupancy_by_m": {0: 2, 1: 4},
    },
    "Rb": {
        "valence_state": "5s",
        "valence_l": 0,
        "valence_radial_index": 4,
        "occupancy_by_m": {0: 1},
    },
}


def _spec_from_atom_record(atom_spec) -> TongLinPotentialSpec:
    """Build a :class:`TongLinPotentialSpec` from a :class:`gpu_tdse.atoms.AtomSpec`."""
    atom = atom_spec.atom
    a = atom_spec.a
    valence = _VALENCE_INFO.get(atom, {})
    return TongLinPotentialSpec(
        atom=atom,
        Zc=float(atom_spec.Z_c),
        a1=float(a[0]),
        a2=float(a[1]),
        a3=float(a[2]),
        a4=float(a[3]),
        a5=float(a[4]),
        a6=float(a[5]),
        target_ip_au=float(atom_spec.target_ip_au),
        valence_state=valence.get("valence_state"),
        valence_l=valence.get("valence_l"),
        valence_radial_index=valence.get("valence_radial_index"),
        occupancy_by_m=dict(valence.get("occupancy_by_m", {})),
        source=atom_spec.source,
    )


def _coerce_occupancy(raw: Mapping[Any, Any] | None) -> dict[int, int]:
    if not raw:
        return {}
    return {int(k): int(v) for k, v in raw.items()}


def _spec_from_mapping(
    data: Mapping[str, Any], *, default_atom: str | None = None
) -> TongLinPotentialSpec:
    coeffs = data.get("effective_coefficients") or data.get("coefficients") or data
    raw_coeffs = data.get("raw_coefficients") or coeffs
    overrides = data.get("calibrated_overrides") or {}
    if "fit_param" in data and "fit_value" in data:
        overrides = {**overrides, str(data["fit_param"]): float(data["fit_value"])}

    atom = str(data.get("atom", default_atom or "custom"))
    return TongLinPotentialSpec(
        atom=atom,
        Zc=float(raw_coeffs.get("Zc", raw_coeffs.get("Z_c", 1.0))),
        a1=float(raw_coeffs["a1"]),
        a2=float(raw_coeffs["a2"]),
        a3=float(raw_coeffs["a3"]),
        a4=float(raw_coeffs["a4"]),
        a5=float(raw_coeffs.get("a5", 0.0)),
        a6=float(raw_coeffs.get("a6", 0.0)),
        target_ip_au=(
            None
            if data.get("target_ip_au") is None
            else float(data.get("target_ip_au"))
        ),
        valence_state=data.get("valence_state"),
        valence_l=(
            None if data.get("valence_l") is None else int(data.get("valence_l"))
        ),
        valence_radial_index=(
            None
            if data.get("valence_radial_index") is None
            else int(data.get("valence_radial_index"))
        ),
        occupancy_by_m=_coerce_occupancy(data.get("occupancy_by_m")),
        source=str(data.get("source", "user-supplied Tong-Lin JSON")),
        calibrated_overrides={str(k): float(v) for k, v in overrides.items()},
        calibration=dict(data.get("calibration", {})),
    )


def load_tong_lin_spec(
    path: Path | str, *, default_atom: str | None = None
) -> TongLinPotentialSpec:
    """Load a Tong-Lin spec or calibration metadata JSON file."""
    data = json.loads(Path(path).read_text())
    if data.get("potential_spec"):
        data = data["potential_spec"]
    return _spec_from_mapping(data, default_atom=default_atom)


def get_tong_lin_spec(
    atom: str | TongLinPotentialSpec,
    *,
    potential_json: Path | str | None = None,
    overrides: Mapping[str, float] | None = None,
    atom_version: str | None = None,
) -> TongLinPotentialSpec:
    """Resolve a built-in or JSON Tong-Lin potential spec.

    Parameters
    ----------
    atom : str or TongLinPotentialSpec
        Atom symbol (``"H"``, ``"He"``, ...) or an already-resolved spec.
    potential_json : path, optional
        Path to a user-supplied JSON (e.g. from ``gpu-tdse-calibrate-potential``).
        When given, this overrides the registry lookup.
    overrides : mapping, optional
        Coefficient overrides (e.g. ``{"a3": a3_eff}``).
    atom_version : str, optional
        Version label routed to :func:`gpu_tdse.atoms.get_atom`. ``None`` or
        ``"tong-lin-2005"`` selects the canonical published spec.
    """
    if isinstance(atom, TongLinPotentialSpec):
        spec = atom
    elif potential_json is not None:
        spec = load_tong_lin_spec(potential_json, default_atom=atom)
        # Guard against a stale / wrong --potential-json: if the CLI names a
        # concrete atom and the JSON also names a concrete (non-fallback) atom,
        # they must agree. Otherwise the run is labelled (and cached/hashed) as
        # `atom` while silently using another element's coefficients / target Ip.
        requested = str(atom).strip()
        loaded = str(spec.atom).strip()
        if (
            requested
            and requested.lower() != "custom"
            and loaded
            and loaded.lower() != "custom"
            and loaded.lower() != requested.lower()
        ):
            raise ValueError(
                f"--atom {requested!r} disagrees with the atom {loaded!r} in "
                f"{potential_json!s}. The calibration JSON selects a different "
                "element than the CLI --atom label; pass the matching JSON (or "
                "the matching --atom) so the run is not mislabelled."
            )
    else:
        from gpu_tdse.atoms import get_atom

        try:
            atom_record = get_atom(str(atom), version=atom_version)
        except KeyError as exc:
            from gpu_tdse.atoms import ATOMS as _ATOMS

            known = ", ".join(sorted(_ATOMS))
            raise KeyError(
                f"Unknown Tong-Lin atom {atom!r}; known: {known}"
            ) from exc
        spec = _spec_from_atom_record(atom_record)
    if overrides:
        spec = spec.with_overrides(**{str(k): float(v) for k, v in overrides.items()})
    return spec


def coulomb_potential(ga, Z: float = 1.0) -> cp.ndarray:
    """Coulomb potential V(r) = -Z/r, shape (Nr,).

    Args:
        ga: GridRadialArrays instance.
        Z: Nuclear charge.

    Returns:
        cp.ndarray of shape (Nr,).
    """
    return -Z * ga.r_inv


def coulomb_dVdr(ga, Z: float = 1.0) -> cp.ndarray:
    """Analytic derivative dV/dr = Z/r^2 for Coulomb potential.

    Args:
        ga: GridRadialArrays instance.
        Z: Nuclear charge.

    Returns:
        cp.ndarray of shape (Nr,).
    """
    return Z * ga.r_inv2


def tong_lin_potential(
    ga,
    atom: str | TongLinPotentialSpec,
    *,
    potential_json: Path | str | None = None,
    overrides: Mapping[str, float] | None = None,
) -> cp.ndarray:
    """Six-parameter Tong-Lin SAE potential.

    Args:
        ga: GridRadialArrays instance.
        atom: Atom string or :class:`TongLinPotentialSpec`.
        potential_json: Optional JSON/calibration file overriding built-ins.
        overrides: Optional coefficient overrides, e.g. ``{"a3": a3_eff}``.

    Returns:
        cp.ndarray of shape (Nr,).
    """
    Z_c, a1, a2, a3, a4, a5, a6 = get_tong_lin_spec(
        atom, potential_json=potential_json, overrides=overrides
    ).coefficients_tuple
    r = ga.r
    g = Z_c + a1 * cp.exp(-a2 * r) + a3 * r * cp.exp(-a4 * r) + a5 * cp.exp(-a6 * r)
    return -g * ga.r_inv


def tong_lin_dVdr(
    ga,
    atom: str | TongLinPotentialSpec,
    *,
    potential_json: Path | str | None = None,
    overrides: Mapping[str, float] | None = None,
) -> cp.ndarray:
    """Analytic derivative dV/dr for the Tong-Lin SAE potential.

    Let ``g(r) = Zc + a1 exp(-a2 r) + a3 r exp(-a4 r) + a5 exp(-a6 r)``
    and ``V(r) = -g(r)/r``. Then ``dV/dr = -g'(r)/r + g(r)/r^2``.

    Args:
        ga: GridRadialArrays instance.
        atom: Atom string or :class:`TongLinPotentialSpec`.
        potential_json: Optional JSON/calibration file overriding built-ins.
        overrides: Optional coefficient overrides.

    Returns:
        cp.ndarray of shape (Nr,).
    """
    Z_c, a1, a2, a3, a4, a5, a6 = get_tong_lin_spec(
        atom, potential_json=potential_json, overrides=overrides
    ).coefficients_tuple
    r = ga.r
    exp2 = cp.exp(-a2 * r)
    exp4 = cp.exp(-a4 * r)
    exp6 = cp.exp(-a6 * r)
    g = Z_c + a1 * exp2 + a3 * r * exp4 + a5 * exp6
    gp = -a1 * a2 * exp2 + a3 * exp4 - a3 * a4 * r * exp4 - a5 * a6 * exp6
    return -gp * ga.r_inv + g * ga.r_inv2


def cutoff_potential(
    V_inner: cp.ndarray,
    ga,
    R_co: float,
    smoothing: str = "cosine",
    *,
    Z: float = 1.0,
) -> cp.ndarray:
    """Cut-off potential that tapers V_inner to zero beyond 2*R_co.

    Region 1 (r <= R_co):   V_cut = V_inner
    Region 2 (R_co < r <= 2*R_co): smooth taper to 0
    Region 3 (r > 2*R_co):  V_cut = 0

    Args:
        V_inner: Inner potential array, shape (Nr,).
        ga: GridRadialArrays instance.
        R_co: Cutoff radius.
        smoothing: One of:
            - ``"cosine"`` (default, C¹): ``V_inner * 0.5(1+cos(pi(r-R_co)/R_co))``
            - ``"linear"`` (C⁰): ``V_inner * (2*R_co - r) / R_co``
            - ``"qprop-linear"`` (Qprop scalarpot, C⁰): replaces the inner
              potential in the taper region with the additive Qprop expression
              ``Z * (-1/R_co + (r - R_co) / R_co^2)`` which is C⁰ at both
              endpoints and exactly matches Qprop's ``scalarpot::operator()``
              in qprop_v3.2 (see ``src/long-wavelength/potentials.hh``).
              ``Z`` must match the nuclear charge of ``V_inner``.

    Returns:
        cp.ndarray of shape (Nr,).
    """
    r = ga.r
    # Qprop convention: inner is r < R_co, taper is R_co <= r < 2*R_co,
    # outer is r >= 2*R_co. V is continuous at both joints. dV/dr is
    # discontinuous at r = 2*R_co (drops from 1/R_co^2 to 0).
    in_zero = r >= 2.0 * R_co
    in_taper = (r >= R_co) & (r < 2.0 * R_co)
    if smoothing == "cosine":
        taper = 0.5 * (1.0 + cp.cos(cp.pi * (r - R_co) / R_co))
        V_taper = V_inner * taper
    elif smoothing == "linear":
        taper = (2.0 * R_co - r) / R_co
        V_taper = V_inner * taper
    elif smoothing == "qprop-linear":
        # Qprop's scalarpot: V(r) = Z*(-1/R_co + (r-R_co)/R_co^2)
        # at R_co <= r < 2*R_co. At r=R_co this equals -Z/R_co (= V_inner if
        # V_inner is Coulomb); at r=2*R_co it equals 0. Note: V_inner is not
        # used inside the taper region in this mode — Qprop replaces it.
        V_taper = Z * (-1.0 / R_co + (r - R_co) / R_co**2)
    else:
        raise ValueError(f"Unknown smoothing: {smoothing!r}")
    V_cut = cp.where(in_zero, 0.0, cp.where(in_taper, V_taper, V_inner))
    return V_cut


def cutoff_dVdr(
    dVdr_inner: cp.ndarray,
    V_inner: cp.ndarray,
    ga,
    R_co: float,
    smoothing: str = "cosine",
    *,
    Z: float = 1.0,
) -> cp.ndarray:
    """Analytic derivative of the cut-off potential.

    Args:
        dVdr_inner: Analytic dV/dr of the inner potential, shape (Nr,).
        V_inner: Inner potential array, shape (Nr,).
        ga: GridRadialArrays instance.
        R_co: Cutoff radius.
        smoothing: ``"cosine"``, ``"linear"``, or ``"qprop-linear"`` (see
            :func:`cutoff_potential`).
        Z: Nuclear charge (only used by ``"qprop-linear"``).

    Returns:
        cp.ndarray of shape (Nr,).
    """
    r = ga.r
    in_zero = r >= 2.0 * R_co
    in_taper = (r >= R_co) & (r < 2.0 * R_co)
    if smoothing == "cosine":
        s = 0.5 * (1.0 + cp.cos(cp.pi * (r - R_co) / R_co))
        dsdr = -0.5 * (cp.pi / R_co) * cp.sin(cp.pi * (r - R_co) / R_co)
        taper_deriv = dVdr_inner * s + V_inner * dsdr
    elif smoothing == "linear":
        # Constant derivative in taper region (sign from V_inner being negative)
        taper_deriv = dVdr_inner * ((2.0 * R_co - r) / R_co) + V_inner * (-1.0 / R_co)
    elif smoothing == "qprop-linear":
        # Qprop's scalarpot derivative: d/dr[Z*(-1/R_co + (r-R_co)/R_co^2)]
        #                              = Z / R_co^2 (constant in taper)
        taper_deriv = cp.full_like(r, Z / R_co**2)
    else:
        raise ValueError(f"Unknown smoothing: {smoothing!r}")
    return cp.where(in_zero, 0.0, cp.where(in_taper, taper_deriv, dVdr_inner))


def iap_potential(ga, R_im: float, W_im: float, V_im_max: float = 100.0) -> cp.ndarray:
    """Imaginary absorbing potential V_im(r) = V_im_max * H(r-R_im) * ((r-R_im)/W_im)^16.

    Stored as the real positive coefficient; the -i factor is applied in
    apply_H0_absorbing. See Tulsky-Bauer 2020 §2 / Mosert-Bauer 2016 §3 (IAP form).

    Args:
        ga: GridRadialArrays instance.
        R_im: Start of the absorber region.
        W_im: Width of the absorber region.
        V_im_max: Peak imaginary potential strength (default 100 a.u.).

    Returns:
        cp.ndarray of shape (Nr,).
    """
    r = ga.r
    x = (r - R_im) / W_im
    return cp.where(r > R_im, V_im_max * x**16, 0.0)
