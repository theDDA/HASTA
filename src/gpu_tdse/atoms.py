"""Central registry of atomic potential coefficients + ionization potentials.

Single source of truth for:
- Tong-Lin (2005) SAE coefficients for H, He, Ne, Ar, Kr, Xe, Rb.
- Target ionization potentials per (atom, state).
- Calibrated coefficient overrides written by gpu-tdse-calibrate-potential.

Data is loaded from JSON under `atoms_data/`:
- atoms_data/tong_lin_2005/<atom>.json  : canonical published coefficients.
- atoms_data/calibrated/<atom>_<state>_ip<...>_<param>_v<date>.json
                                          : versioned calibrated overrides.

Each JSON has the same schema (AtomSpec). The `version` field is the
cite-able identifier, e.g. "tong-lin-2005" or
"calibrated:Ar:3p:ip0p5791551:a3:v20260513".
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

_DATA_ROOT = Path(__file__).parent / "atoms_data"


@dataclass(frozen=True)
class AtomSpec:
    atom: str
    state_label: str | None
    Z_c: float
    a: tuple[float, float, float, float, float, float]
    target_ip_au: float
    occupancy: Mapping[int, int] | None
    version: str
    source: str
    sha256: str

    @classmethod
    def from_json(cls, path: Path) -> "AtomSpec":
        data = json.loads(path.read_text())
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        sha = hashlib.sha256(canonical).hexdigest()
        occ = {int(k): int(v) for k, v in data["occupancy"].items()} if data.get("occupancy") else None
        return cls(
            atom=data["atom"],
            state_label=data.get("state_label"),
            Z_c=float(data["Z_c"]),
            a=tuple(float(x) for x in data["a"]),
            target_ip_au=float(data["target_ip_au"]),
            occupancy=occ,
            version=data["version"],
            source=data["source"],
            sha256=sha,
        )


def _load_directory(d: Path) -> dict[tuple[str, str | None, str], AtomSpec]:
    out: dict[tuple[str, str | None, str], AtomSpec] = {}
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        spec = AtomSpec.from_json(p)
        out[(spec.atom, spec.state_label, spec.version)] = spec
    return out


_TONG_LIN_2005 = _load_directory(_DATA_ROOT / "tong_lin_2005")
_CALIBRATED = _load_directory(_DATA_ROOT / "calibrated")

ATOMS: dict[str, AtomSpec] = {
    spec.atom: spec for (atom, state, ver), spec in _TONG_LIN_2005.items() if state is None
}
CALIBRATED: dict[tuple[str, str | None, str], AtomSpec] = _CALIBRATED


def get_atom(atom: str, *, state: str | None = None, version: str | None = None) -> AtomSpec:
    """Look up an AtomSpec by (atom, state, version).

    version=None means "use the canonical Tong-Lin 2005 spec for this atom".
    """
    if version is None or version == "tong-lin-2005":
        key = (atom, None, "tong-lin-2005")
        if key in _TONG_LIN_2005:
            return _TONG_LIN_2005[key]
        raise KeyError(f"No Tong-Lin 2005 spec for atom {atom!r}")
    key = (atom, state, version)
    if key in _CALIBRATED:
        return _CALIBRATED[key]
    raise KeyError(f"No calibrated spec for ({atom}, {state}, {version!r})")


def ionization_potential_au(atom: str, *, state: str | None = None,
                            version: str | None = None) -> float:
    return get_atom(atom, state=state, version=version).target_ip_au


def load_atom_json(path: str | Path) -> AtomSpec:
    """Load a user-supplied JSON (e.g. from calibrate-potential --out)."""
    return AtomSpec.from_json(Path(path))


def list_known() -> list[AtomSpec]:
    by_sha: dict[str, AtomSpec] = {}
    for spec in (*_TONG_LIN_2005.values(), *_CALIBRATED.values()):
        by_sha[spec.sha256] = spec
    return sorted(
        by_sha.values(),
        key=lambda s: (s.atom, s.state_label or "", s.version),
    )
