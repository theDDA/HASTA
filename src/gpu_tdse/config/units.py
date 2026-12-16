"""Quantity parsing and lab-unit conversions for run.toml values.

A unit-bearing value is either a bare number (interpreted in the *native*
unit of the flag it targets — nm for ``wavelength``, W/cm^2 for
``intensity``, a.u. otherwise) or a string ``"<number> <unit>"``.

Conversion constants come from :mod:`gpu_tdse.pulses` (the declared source
of truth used by the propagation itself) — never redefined here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Speed of light for frequency -> vacuum wavelength. SI exact value.
C_M_PER_S = 299_792_458.0


def _pulse_constants():
    # gpu_tdse.units holds the pulse constants without importing cupy,
    # unlike gpu_tdse.pulses (whose array builders need cupy at import) —
    # keeps config parsing usable on a CPU-only host.
    from gpu_tdse import units

    return units


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str | None  # normalised unit token, None for bare numbers
    raw: object  # original TOML value, for error messages


_QUANTITY_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$"
)

# Normalisation map: lowercase token (with ^2/² stripped to '2') -> canonical.
_UNIT_ALIASES = {
    # wavelength
    "nm": "nm",
    "um": "um",
    "µm": "um",
    "micron": "um",
    # frequency
    "hz": "Hz",
    "thz": "THz",
    "phz": "PHz",
    # photon energy
    "ev": "eV",
    # intensity
    "w/cm2": "W/cm2",
    "wcm2": "W/cm2",
    "tw/cm2": "TW/cm2",
    "pw/cm2": "PW/cm2",
    # E-field
    "mv/cm": "MV/cm",
    "kv/cm": "kV/cm",
    "v/cm": "V/cm",
    "gv/m": "GV/m",
    "v/m": "V/m",
    # time
    "fs": "fs",
    "as": "as",
    "ps": "ps",
    # angle
    "deg": "deg",
    "degree": "deg",
    "degrees": "deg",
    "rad": "rad",
    # atomic units / cycles
    "au": "au",
    "a.u.": "au",
    "cycles": "cycles",
    "cycle": "cycles",
    "tl": "cycles",
}


def _normalise_unit(token: str) -> str | None:
    t = token.strip().replace("²", "2").replace("^2", "2")
    t = t.lower()
    if not t:
        return None
    if t in _UNIT_ALIASES:
        return _UNIT_ALIASES[t]
    raise ValueError(f"unknown unit {token!r}")


def parse_quantity(value: object) -> Quantity:
    """Parse a TOML value into a :class:`Quantity`.

    int/float -> bare number (unit None). str -> ``"<number> <unit>"``.
    """
    if isinstance(value, bool):
        raise ValueError(f"expected a number or '<number> <unit>' string, got {value!r}")
    if isinstance(value, (int, float)):
        return Quantity(float(value), None, value)
    if isinstance(value, str):
        m = _QUANTITY_RE.match(value)
        if not m:
            raise ValueError(
                f"cannot parse quantity {value!r} (expected '<number> <unit>')"
            )
        num, unit_tok = m.groups()
        try:
            unit = _normalise_unit(unit_tok) if unit_tok else None
        except ValueError as exc:
            raise ValueError(f"in {value!r}: {exc}") from None
        return Quantity(float(num), unit, value)
    raise ValueError(f"expected a number or string quantity, got {value!r}")


# ---------------------------------------------------------------------------
# Kind-specific conversions: each returns the value in the CLI flag's
# native unit.
# ---------------------------------------------------------------------------


def wavelength_nm(q: Quantity) -> float:
    """'wavelength' -> nm (native unit of --wavelength)."""
    if q.unit in (None, "nm"):
        return q.value
    if q.unit == "um":
        return q.value * 1e3
    raise ValueError(f"wavelength accepts nm/um, got {q.raw!r}")


def frequency_to_wavelength_nm(q: Quantity) -> float:
    """'frequency' -> vacuum wavelength in nm (lambda = c/f)."""
    scale = {"Hz": 1.0, "THz": 1e12, "PHz": 1e15}
    if q.unit not in scale:
        raise ValueError(f"frequency accepts Hz/THz/PHz, got {q.raw!r}")
    f_hz = q.value * scale[q.unit]
    return C_M_PER_S / f_hz * 1e9


def photon_energy_to_omega_au(q: Quantity) -> float:
    """'photon_energy' -> omega in a.u. (eV / Wa)."""
    p = _pulse_constants()
    if q.unit == "eV":
        return q.value / p.Wa
    if q.unit in (None, "au"):
        return q.value
    raise ValueError(f"photon_energy accepts eV/au, got {q.raw!r}")


def intensity_wcm2(q: Quantity) -> float:
    """'intensity' -> W/cm^2 (native unit of --intensity)."""
    p = _pulse_constants()
    if q.unit in (None, "W/cm2"):
        return q.value
    if q.unit == "TW/cm2":
        return q.value * 1e12
    if q.unit == "PW/cm2":
        return q.value * 1e15
    if q.unit == "au":
        return q.value * p.Ia
    raise ValueError(f"intensity accepts W/cm2, TW/cm2, PW/cm2, au, got {q.raw!r}")


def field_to_au(q: Quantity) -> float:
    """'field' -> E0 in a.u. (Ea converts a.u. -> V/cm)."""
    p = _pulse_constants()
    if q.unit in (None, "au"):
        return q.value
    v_per_cm = _field_v_per_cm(q)
    return v_per_cm / p.Ea


def field_to_mvcm(q: Quantity) -> float:
    """'field' -> MV/cm (native unit of --laser2-field-mvcm / --z-field-mvcm)."""
    p = _pulse_constants()
    if q.unit in (None, "au"):
        return q.value * p.Ea / 1e6
    return _field_v_per_cm(q) / 1e6


def _field_v_per_cm(q: Quantity) -> float:
    scale = {"MV/cm": 1e6, "kV/cm": 1e3, "V/cm": 1.0, "GV/m": 1e7, "V/m": 1e-2}
    if q.unit not in scale:
        raise ValueError(
            f"field accepts MV/cm, kV/cm, V/cm, GV/m, V/m, au, got {q.raw!r}"
        )
    return q.value * scale[q.unit]


def time_to_fs(q: Quantity) -> float:
    """Duration -> fs (native unit of --gauss-fwhm-int-fs)."""
    p = _pulse_constants()
    if q.unit == "fs":
        return q.value
    if q.unit == "as":
        return q.value * 1e-3
    if q.unit == "ps":
        return q.value * 1e3
    if q.unit == "au":
        return q.value * p.Ta * 1e15
    raise ValueError(f"time accepts fs/as/ps/au, got {q.raw!r}")


def angle_deg(q: Quantity) -> float:
    """Angle -> degrees (native unit of --laser2-angle)."""
    import math

    if q.unit in (None, "deg"):
        return q.value
    if q.unit == "rad":
        return math.degrees(q.value)
    raise ValueError(f"angle accepts deg/rad, got {q.raw!r}")


def angle_rad(q: Quantity) -> float:
    """Angle -> radians (native unit of --cep)."""
    import math

    if q.unit in (None, "rad"):
        return q.value
    if q.unit == "deg":
        return math.radians(q.value)
    raise ValueError(f"angle accepts rad/deg, got {q.raw!r}")


def cycles(q: Quantity) -> float:
    """Duration in optical cycles (native unit of --Ndur / n_cycles)."""
    if q.unit in (None, "cycles"):
        return q.value
    raise ValueError(
        f"this key takes optical cycles (bare number or 'N cycles'), got {q.raw!r}"
    )
