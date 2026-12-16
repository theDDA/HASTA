"""Atomic-unit constants and unit-conversion helpers.

All internal physics uses atomic units (m_e = hbar = e = 1). Cupy-free, so
that CPU-only config parsing/validation (:mod:`gpu_tdse.config.units`) never
has to import an array backend; :mod:`gpu_tdse.pulses` imports these
constants rather than defining its own copies. ``IONIZATION_POTENTIAL_AU``
re-derives values from :mod:`gpu_tdse.atoms`.
"""

import math

from gpu_tdse.atoms import ionization_potential_au

# Atomic-unit conversion constants.
Ia = 3.50944758e16  # a.u. intensity to W/cm^2
Ea = 5.14220826e9  # a.u. E-field to V/cm
oma = 45.5633526  # omega(a.u.) = oma / lambda(nm)
Wa = 27.2113962  # a.u. energy to eV
Ta = 2.41888433e-17  # a.u. time to seconds


def phys_to_au(wavelength_nm: float, intensity_Wcm2: float):
    """Return (omega, E0, period) in a.u. for given wavelength + intensity."""
    omega = oma / wavelength_nm
    E0 = math.sqrt(intensity_Wcm2 / Ia)
    period = 2.0 * math.pi / omega
    return omega, E0, period


def intensity_wcm2_from_field_mvcm(E_MV_cm: float) -> float:
    """Convert field strength in MV/cm to intensity in W/cm^2.

    I = c * eps0 * E^2 / 2, with MV/cm -> V/m and W/m^2 -> W/cm^2.
    """
    E_V_m = E_MV_cm * 1.0e8
    c = 2.998e8
    eps0 = 8.854e-12
    return 0.5 * c * eps0 * E_V_m**2 * 1.0e-4

__all__ = [
    "Ia",
    "Ea",
    "oma",
    "Wa",
    "Ta",
    "phys_to_au",
    "intensity_wcm2_from_field_mvcm",
    "IONIZATION_POTENTIAL_AU",
]

IONIZATION_POTENTIAL_AU = {
    a: ionization_potential_au(a) for a in ("H", "He", "Ne", "Ar", "Kr", "Xe", "Rb")
}
