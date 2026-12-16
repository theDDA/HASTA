"""I/O helpers: ground-state caching and run-output directory management.

Ground-state cache format: numpy .npz with keys:
  psi              — complex array shape (lmax+1, Nr)
  energy           — scalar float
  grid_spec        — pickled GridRadial (stored as object array)
  dtype            — string dtype name
  canonical_config — pickled dict of bound-state-relevant config keys
  config_hash      — sha256 hex digest of canonical_config (sorted JSON)
"""

from __future__ import annotations
import hashlib
import json
import os
import time
import warnings
from pathlib import Path
import numpy as np

# cupy and gpu_tdse.wavefunction/grid are imported lazily inside the functions
# that require a CUDA device so that the pure helper functions in this module
# (_canonicalise_bound_config, _config_hash) remain importable on CPU-only
# machines for testing purposes.

# Keys that are part of the bound-state canonical config (IAP keys excluded).
#
# The retired ``radial_discretization`` and ``numerov_coulomb_Z`` keys are
# stripped silently when present in old cache files (see
# ``_canonicalise_bound_config`` below): the discretisation is always
# Numerov, and the Coulomb-cusp Z choice is part of the potential metadata
# (``cutoff_Z`` for SAE atoms, implicit Z=1 for hydrogen).
_CANONICAL_KEYS = (
    "atom",
    "atom_version",
    "potential_kind",
    "potential_coefficients",
    "potential_source",
    "potential_calibration_hash",
    "target_ip_au",
    "cutoff_Rco",
    "cutoff_smoothing",
    "cutoff_Z",
    "dtype",
    "m_set",
    "initial_state_label",
    "target_l",
    "radial_index",
    "propagator",
    "dt_imag",
    "itp_tol",
    "itp_extra_tau",
    "bicgstab_tol",
    "bicgstab_maxiter",
    "bicgstab_sync_batch_K",
    "rmax",
    "Nr",
    "lmax",
)

# Keys that may appear in a *spec* (or in a cached canonical_config) that we
# now ignore. Any incoming spec value for these is silently dropped before
# hashing; any value cached under one of these keys is also ignored on load.
_RETIRED_KEYS = frozenset({"radial_discretization", "numerov_coulomb_Z"})


def _canonicalise_bound_config(spec: dict) -> dict:
    """Return a deterministic dict containing only bound-state-relevant keys.

    IAP keys (``V_im_max``, ``R_im``, ``W_im``) are intentionally excluded so
    that changing the absorber strength does not invalidate the cache.

    ``m_set`` is normalised to a sorted list (JSON-serialisable).
    ``cutoff_Z`` is included only when present in *spec*.

    Retired keys (``radial_discretization``, ``numerov_coulomb_Z``) are
    silently dropped; the discretisation is always Numerov and the
    Coulomb-cusp Z choice is part of the potential metadata.

    Args:
        spec: Full configuration dict (may contain any keys).

    Returns:
        Canonical dict with a stable, reproducible key order.
    """
    canonical: dict = {}
    for key in _CANONICAL_KEYS:
        if key == "cutoff_Z" and key not in spec:
            # Optional — only include when explicitly set
            continue
        if key == "atom_version":
            # Backwards-compat: caches missing the key resolve to "tong-lin-2005"
            # so old caches still hash-match. We omit the key entirely when its
            # value is the default ("tong-lin-2005" or None) so the digest
            # remains identical to caches produced before this key existed.
            val = spec.get(key)
            if val is None or val == "tong-lin-2005":
                continue
            canonical[key] = val
            continue
        canonical[key] = spec.get(key)
    # Normalise m_set to a sorted list regardless of how it was supplied
    if "m_set" in canonical and canonical["m_set"] is not None:
        canonical["m_set"] = sorted(canonical["m_set"])
    return canonical


def _strip_retired_keys(canonical: dict) -> dict:
    """Return ``canonical`` with retired keys removed.

    Used when comparing a cached canonical_config (which may still contain
    the retired ``radial_discretization`` / ``numerov_coulomb_Z`` entries)
    against the current canonical form, which omits them entirely.
    """
    return {k: v for k, v in canonical.items() if k not in _RETIRED_KEYS}


def _config_hash(canonical: dict) -> str:
    """Return the sha256 hex digest of the canonical config dict."""
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def save_ground_state(
    path: Path,
    psi: Wavefunction,
    energy: float,
    canonical_config: dict | None = None,
) -> None:
    """Save ground state to a .npz cache file.

    Args:
        path: Output file path (should have .npz extension).
        psi: Normalised ground-state wavefunction.
        energy: Ground-state energy expectation value.
        canonical_config: Optional bound-state canonical config dict produced
            by :func:`_canonicalise_bound_config`.  When supplied, the dict
            and its sha256 hash are embedded in the archive so that
            :func:`load_ground_state` can validate future loads.
    """
    import cupy as cp  # lazy import — only needed for GPU array ops

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    psi_np = cp.asnumpy(psi.array)
    g = psi.ga.grid
    grid_spec = np.array(
        {
            "rmax": g.rmax,
            "Nr": g.Nr,
            "lmax": g.lmax,
            "m_set": list(g.m_set),
            "l_min": getattr(g, "l_min", 0),
        },
        dtype=object,
    )
    save_kwargs: dict = dict(
        psi=psi_np,
        energy=np.float64(energy),
        grid_spec=grid_spec,
        dtype=np.array(str(psi.array.dtype)),
    )
    if canonical_config is not None:
        save_kwargs["canonical_config"] = np.array(canonical_config, dtype=object)
        save_kwargs["config_hash"] = np.array(_config_hash(canonical_config))
    np.savez_compressed(path, **save_kwargs)


def load_ground_state(
    path: Path,
    ga: GridRadialArrays,
    complex_dtype,
    expected_spec: dict | None = None,
) -> tuple[Wavefunction, float]:
    """Load a cached ground state from a .npz file.

    Args:
        path: Path to the .npz file.
        ga: GridRadialArrays (must match the cache).
        complex_dtype: CuPy complex dtype.
        expected_spec: If provided, the bound-state canonical config is
            recomputed from this dict and compared with the hash stored in
            the cache.  A mismatch raises :exc:`ValueError` with a diff-style
            message listing the differing keys.  Pass ``None`` (default) for
            backward-compatible silent loading.

    Returns:
        (psi, energy) tuple.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if grid spec does not match *ga*, or if *expected_spec* is
            given and the canonical config hash does not match.
    """
    data = np.load(path, allow_pickle=True)
    # Validate grid metadata if present
    if "grid_spec" in data:
        cached = data["grid_spec"].item()
        g = ga.grid
        mismatches = []
        for key, val in [
            ("rmax", g.rmax),
            ("Nr", g.Nr),
            ("lmax", g.lmax),
            ("l_min", getattr(g, "l_min", 0)),
        ]:
            if key == "l_min" and key not in cached:
                continue
            if cached.get(key) != val:
                mismatches.append(f"{key}: cached={cached.get(key)}, current={val}")
        if mismatches:
            raise ValueError(
                f"Ground-state cache {path} grid mismatch: {'; '.join(mismatches)}"
            )

    # Validate canonical config hash when caller supplies expected_spec
    if expected_spec is not None and "config_hash" in data:
        expected_canonical = _canonicalise_bound_config(expected_spec)
        expected_digest = _config_hash(expected_canonical)
        stored_digest = str(data["config_hash"])
        if expected_digest != stored_digest:
            # Backwards-compat: an old cache may still carry the retired
            # radial_discretization / numerov_coulomb_Z keys in its canonical
            # config and hash. Strip them and re-hash before declaring a
            # mismatch.
            try:
                stored_canonical: dict = data["canonical_config"].item()
            except Exception:
                stored_canonical = {}
            stored_stripped = _strip_retired_keys(stored_canonical)
            if _config_hash(stored_stripped) == expected_digest:
                pass  # backwards-compat hit; accept the cache
            else:
                diff_lines = []
                all_keys = sorted(set(expected_canonical) | set(stored_stripped))
                for k in all_keys:
                    ev = expected_canonical.get(k, "<missing>")
                    sv = stored_stripped.get(k, "<missing>")
                    if ev != sv:
                        diff_lines.append(f"  {k}: cached={sv!r}, expected={ev!r}")
                diff_msg = (
                    "\n".join(diff_lines)
                    if diff_lines
                    else "  (hash differs but no key-level diff found)"
                )
                raise ValueError(
                    f"Ground-state cache {path} config mismatch:\n{diff_msg}"
                )

    import cupy as cp  # lazy import — only needed for GPU array ops
    from gpu_tdse.wavefunction import Wavefunction

    psi_np = data["psi"].astype(np.dtype(str(data["dtype"])))
    energy = float(data["energy"])
    psi_cp = cp.asarray(psi_np, dtype=complex_dtype)
    psi = Wavefunction.from_array(psi_cp, ga)
    return psi, energy


# Keys rendered first (in this order) on the one-line timing summary; any
# remaining keys follow in insertion order. `stage`/`wall_time_s` are the
# fixed prefix and are handled separately.
_TIMING_SUMMARY_ORDER = (
    "propagator",
    "n_steps",
    "n_iters",
    "lmax",
    "Nr",
    "R_l",
    "k_N",
    "k_min",
    "k_max",
    "n_theta",
    "theta_N",
    "phi_N",
    "surface_samples",
    "expansion_scheme",
    "precision",
    "m",
)


def format_timing_line(payload: dict) -> str:
    """Render a timing payload as one uniform human-readable log line.

    ``[timing] <stage>  wall=<s>s  key=value  key=value ...`` — the same shape
    for every pipeline stage so the run logs line up. Only keys other than
    ``stage``/``wall_time_s`` become ``key=value`` pairs; ``_TIMING_SUMMARY_ORDER``
    controls their leading order, the rest follow in insertion order.
    """
    stage = str(payload.get("stage", "?"))
    wall = payload.get("wall_time_s")
    head = f"[timing] {stage:<11}"
    if isinstance(wall, (int, float)):
        head += f" wall={float(wall):8.2f}s"
    skip = {"stage", "wall_time_s"}
    keys = [k for k in _TIMING_SUMMARY_ORDER if k in payload and k not in skip]
    keys += [k for k in payload if k not in skip and k not in keys]
    parts = [f"{k}={payload[k]}" for k in keys]
    return head + ("  " + "  ".join(parts) if parts else "")


def write_timing(out_dir: Path, payload: dict, *, announce: bool | None = None) -> None:
    """Write a timing dictionary to timing.json (and log a uniform summary).

    Args:
        out_dir: Output directory.
        payload: Timing data dict. Include a ``stage`` key and a
            ``wall_time_s`` key for the summary line; any extra keys (grid
            resolution, precision, counts, …) are both persisted and echoed on
            the summary line. Values that ``json`` cannot encode are written as
            ``repr`` with a warning rather than raising -- see below.
        announce: If True, print ``format_timing_line(payload)`` to stdout.
            Defaults to printing whenever ``stage`` is present, so post-pass
            and propagator stages self-report identically in the run log.

    A timing record is diagnostic and is written *after* the stage's physics
    outputs, so it must never be the thing that fails a run that has already
    succeeded. A stray non-encodable value (a numpy scalar, a mock, an object
    a caller forgot to coerce) therefore degrades to its ``repr`` plus a
    warning instead of raising ``TypeError`` with the results already on disk.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        text = json.dumps(payload, indent=2)
    except TypeError:
        safe = {}
        bad = []
        for key, value in payload.items():
            try:
                json.dumps(value)
            except TypeError:
                bad.append(key)
                value = repr(value)
            safe[key] = value
        warnings.warn(
            f"timing.json: non-serialisable value(s) for {sorted(bad)} in stage "
            f"{payload.get('stage', '?')!r}; recorded as repr(). The stage's "
            "outputs are unaffected.",
            RuntimeWarning,
            stacklevel=2,
        )
        payload = safe
        text = json.dumps(safe, indent=2)
    with open(out_dir / "timing.json", "w") as f:
        f.write(text)
    if announce is None:
        announce = "stage" in payload
    if announce:
        print(format_timing_line(payload), flush=True)


def write_run_config(out_dir: Path, config: dict) -> None:
    """Write run configuration to run_config.json.

    Stamps ``deck`` with ``$GPU_TDSE_DECK``, which the generated pipeline plan
    exports (see ``gpu_tdse.config.plan.build_plan``).  ``null`` there means the
    run was launched from hand-assembled CLI flags rather than a TOML deck, so
    its parameters exist nowhere but that shell history -- the one thing a run
    directory could not otherwise tell you about itself.

    Args:
        out_dir: Output directory.
        config: Configuration dict.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {**config, "deck": os.environ.get("GPU_TDSE_DECK")}
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
