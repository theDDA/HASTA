"""Shared helpers for tsurff / isurfv post-pass modules."""

from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn


def trapezoid_time_weights(t, *, xp=np):
    """Uniform-grid time weights: dt internally, dt/2 at each endpoint."""
    w = xp.full(t.shape, float(t[1] - t[0]), dtype=xp.float64)
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def spherical_bessel_ladder(
    k_np: np.ndarray, R_l: float, L: int, *, xp=np
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (j_l, j_{l+1}, dj_l/d(kr)) on the kR grid.

    Output shapes: (N_k, L), (N_k, L), (N_k, L).

    Mirrors the closed-form recurrence dj_l/d(kr) = (l / (kR)) j_l(kR) - j_{l+1}(kR)
    used in scheme-1 (tsurff.py) and i-SURFV (isurfv.py).

    ``xp=numpy`` (default): host ``scipy.special.spherical_jn``. ``xp=cupy``: GPU
    RawKernel (Miller downward recurrence, ``_bessel_gpu``) so the (N_k, L) tables
    never round-trip through host scipy; the two agree to ~1e-11. cupy ships no
    ``spherical_jn`` of its own, hence the custom kernel.
    """
    if xp is not np:
        from gpu_tdse.postpass._bessel_gpu import spherical_bessel_ladder_gpu

        k_dev = (
            k_np if hasattr(k_np, "get")
            else xp.asarray(np.asarray(k_np, dtype=np.float64))
        )
        return spherical_bessel_ladder_gpu(k_dev, R_l, L)
    k_np = np.asarray(k_np, dtype=np.float64)
    z = k_np * float(R_l)
    orders = np.arange(L + 1)[:, None]
    bessel = spherical_jn(orders, z[None, :]).T  # (N_k, L+1)
    jl = bessel[:, :L].copy()
    jlp1 = bessel[:, 1 : L + 1].copy()
    ell = np.arange(L, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        deriv = np.where(
            z[:, None] > 1e-30,
            (ell[None, :] / z[:, None]) * jl - jlp1,
            0.0,
        )
    return jl, jlp1, deriv


# ─── Coulomb-continuum admissibility (i-SURFC) ────────────────────────────


def require_untruncated_potential(
    run_config: dict | None,
    *,
    method: str,
    cli_cutoff_Rco: float | None = None,
) -> dict:
    """Raise unless the run is verified to carry the full ``-Z/r`` tail.

    i-SURFC projects onto exact Coulomb scattering states with
    ``eta = -Z/k``, which requires an untruncated potential. This is
    mutually exclusive with t-SURFF / i-SURFV, whose Volkov channel requires
    the opposite (``V = 0`` outside ``R_l``, i.e. a cutoff). Fails CLOSED: a
    missing ``cutoff_Rco`` key is treated as unverifiable, not as proof of
    no cutoff.

    Args:
        run_config: Parsed ``run_config.json``; ``None`` means it was missing.
        method: Name used in the error text (e.g. ``"i-SURFC"``).
        cli_cutoff_Rco: A cutoff passed to the post-pass itself, if it takes
            one (it would truncate the post-pass's own potential).

    Returns:
        ``{"cutoff_Rco": None, "cutoff_verified": True}`` on success.
    """
    tail = (
        f" {method} requires the untruncated -Z/r tail and this check has no "
        "override: a truncated run needs t-SURFF / i-SURFV instead (their "
        "Volkov channel requires the opposite -- V = 0 outside R_l). "
        "Re-propagate without a cutoff."
    )
    if cli_cutoff_Rco is not None:
        raise ValueError(
            f"{method}: --cutoff-Rco {cli_cutoff_Rco} was passed to the "
            "post-pass, truncating its own potential." + tail
        )
    if run_config is None:
        raise ValueError(
            f"{method}: run_config.json not found, so the propagation cannot "
            "be verified as untruncated." + tail
        )
    if "cutoff_Rco" not in run_config:
        raise ValueError(
            f"{method}: run_config.json records no 'cutoff_Rco' key, so a "
            "truncated potential cannot be ruled out (older elliptical runs "
            "omit it). A missing key is not proof of absence." + tail
        )
    cutoff = run_config.get("cutoff_Rco")
    if cutoff is not None:
        raise ValueError(
            f"{method}: the run used cutoff_Rco = {cutoff}, so its potential "
            "is short-range and its continuum is FREE, not Coulomb." + tail
        )
    return {"cutoff_Rco": None, "cutoff_verified": True}


def require_snapshot_at_tau_p(run_config, tau_p, *, method: str) -> dict:
    """Verify ``phi_taup_snapshot.npy`` really is ``psi(tau_p)``.

    ``cli.propagate`` saves the snapshot at the END of the run unless
    ``--snapshot-at`` moved it, so a deck that propagates past the pulse
    without that flag seeds the resolvent with an already-absorbed state.
    Compares the recorded ``snapshot_time_au`` against ``tau_p``.

    Fails OPEN on an older run predating ``snapshot_time_au``, and skips
    when ``tau_p`` is unknown.

    Args:
        run_config: Parsed ``run_config.json``; ``None`` means it was missing.
        tau_p: The pulse-end time this post-pass is resolving at.
        method: Name used in the error text (e.g. ``"i-SURFV"``).

    Returns:
        ``{"snapshot_time_au": <t or None>, "snapshot_verified": bool}``.
    """
    if not run_config or tau_p is None:
        return {"snapshot_time_au": None, "snapshot_verified": False}
    t_snap = run_config.get("snapshot_time_au")
    if t_snap is None:
        return {"snapshot_time_au": None, "snapshot_verified": False}
    t_snap = float(t_snap)
    # One propagation step of slack for sub-step rounding near t_final.
    dt = run_config.get("dt")
    tol = max(2.0 * float(dt), 1e-6) if dt else 1e-6
    if abs(t_snap - float(tau_p)) > tol:
        raise ValueError(
            f"{method}: phi_taup_snapshot.npy is psi(t={t_snap:.10g}) but "
            f"tau_p = {float(tau_p):.10g} (tolerance {tol:.3g}). The snapshot "
            "is not psi(tau_p), so this run went past the pulse and the "
            "resolvent would be seeded with an already-absorbed state. "
            "Re-run the propagation with --snapshot-at <tau_p> (the deck "
            "planner passes it automatically when [isurfv] tau_p is pinned), "
            "or pass the snapshot from such a run."
        )
    return {"snapshot_time_au": t_snap, "snapshot_verified": True}


# Absorption budget, as a fraction of the ionised yield rather than an
# absolute norm-loss threshold: at 1e14 W/cm2 the ionised fraction is itself
# only 1e-3..1e-2, so loss must be judged RELATIVE to the signal extracted.
DEFAULT_MAX_ABSORBED_FRAC = 0.05


def measure_snapshot_absorption(snapshot_path, dr: float, ground_path=None) -> dict:
    """Measure ``|phi(tau_p)|^2`` and ``|<psi0|phi>|^2`` from files on disk.

    Both are diagnostics for :func:`require_absorption_below_ionised`, and both
    degrade to ``None`` (never raise) when the file is missing, unreadable or
    the wrong shape -- the *gate* decides what an unmeasurable value means.

    Args:
        snapshot_path: ``phi_taup_snapshot.npy`` (reduced ``u``, ``(chan, Nr)``).
        dr: Radial step of the snapshot grid.
        ground_path: ``psi_initial.npz`` written by ``gpu-tdse-propagate``
            (key ``psi``). ``None`` skips the overlap.

    Returns:
        ``{"snapshot_norm2": float|None, "ground_overlap2": float|None}``.
    """
    from pathlib import Path

    out: dict = {"snapshot_norm2": None, "ground_overlap2": None}
    try:
        phi = np.asarray(np.load(snapshot_path))
        out["snapshot_norm2"] = float((np.abs(phi) ** 2).sum() * float(dr))
    except Exception:  # noqa: BLE001 - diagnostic; the gate handles None
        return out
    if ground_path is None or not Path(ground_path).exists():
        return out
    try:
        with np.load(ground_path, allow_pickle=True) as data:
            psi0 = np.asarray(data["psi"])
            grid = data["grid_spec"].item() if "grid_spec" in data else {}
            canonical = data["canonical_config"].item() if "canonical_config" in data else {}
        projected_phi = phi
        if psi0.shape != phi.shape:
            # Elliptical propagation seeds only the target l row of a
            # fixed-m cache into (l,m); reconstruct that state from metadata
            # since shape alone can't identify the magnetic quantum number.
            import json

            config = json.loads((Path(snapshot_path).parent / "run_config.json").read_text())
            ell = int(canonical["target_l"])
            m = int(config["m"])
            row = ell - int(grid.get("l_min", 0))
            state = config.get("resolved_initial_state") or config.get("initial_state")
            if (
                config.get("polarisation") != "elliptical"
                or state != canonical["initial_state_label"]
                or abs(m) > ell
                or not 0 <= ell <= int(config["lmax"])
                or psi0.ndim != 2
                or not 0 <= row < psi0.shape[0]
                or phi.shape != ((int(config["lmax"]) + 1) ** 2, psi0.shape[1])
                or int(grid["Nr"]) != psi0.shape[1]
                or not np.isclose(float(grid["rmax"]) / int(grid["Nr"]), dr, rtol=1e-12, atol=0)
            ):
                return out
            psi0 = psi0[row]
            norm0 = float(np.vdot(psi0, psi0).real * float(dr))
            if not np.isfinite(norm0) or norm0 <= 0:
                return out
            psi0 = psi0 / np.sqrt(norm0)  # propagation normalises the seed
            projected_phi = phi[ell * (ell + 1) + m]
        out["ground_overlap2"] = float(
            abs((np.conjugate(psi0) * projected_phi).sum() * float(dr)) ** 2
        )
    except Exception:  # noqa: BLE001 - diagnostic; the gate handles None
        pass
    return out


def require_absorption_below_ionised(
    snapshot_norm2,
    ground_overlap2,
    *,
    method: str,
    max_loss_frac: float = DEFAULT_MAX_ABSORBED_FRAC,
    fallback_tol: float | None = None,
    allow_absorbed: bool = False,
    override_flag: str = "--allow-absorbed-snapshot",
    initial_norm2: float = 1.0,
) -> dict:
    """Refuse when the absorber ate a significant fraction of the ionised yield.

    i-SURFC assumes the continuum is still in the box at ``tau_p``
    (``a(t_x) = 0``, Morales 2016 p.4); flux the absorber has taken by then
    is missing from the amplitude with no t-SURFF term to recover it.

    Gate: ``loss <= max_loss_frac * ionised``, with
    ``loss = N_ref - |phi(tau_p)|^2`` and
    ``ionised = N_ref - |<psi0|phi>|^2`` (``N_ref`` = ``initial_norm2``,
    default 1). Loss is judged relative to the ionised yield since an
    absolute threshold is meaningless when the signal itself is ~1e-3.

    When ``ionised`` is unmeasurable there is no scale to judge loss
    against, so the result is never marked verified; ``fallback_tol``
    decides whether that is fatal (``None`` downgrades it to a warning).

    Args:
        snapshot_norm2: ``|phi(tau_p)|^2``; ``None`` means unmeasurable.
        ground_overlap2: ``|<psi0|phi(tau_p)>|^2``; ``None`` means unmeasurable.
        method: Name used in the error text (e.g. ``"i-SURFC"``).
        max_loss_frac: Absorbed norm allowed, as a fraction of the ionised yield.
        fallback_tol: Absolute loss ceiling applied when the ionised fraction
            is unmeasurable. ``None`` downgrades that case to a warning.
        allow_absorbed: Downgrade the refusal to a warning.
        override_flag: CLI flag named in the error text.
        initial_norm2: Norm reference before absorption, with any deliberate
            projected population already removed; defaults to one.

    Returns:
        Dict of what was measured, for the run metadata.
    """
    import logging

    log = logging.getLogger(__name__)
    reference = float(initial_norm2)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("initial_norm2 must be finite and positive")
    loss = None if snapshot_norm2 is None else reference - float(snapshot_norm2)
    ionised = None if ground_overlap2 is None else reference - float(ground_overlap2)
    budget = None if ionised is None else float(max_loss_frac) * ionised
    report = {
        "norm_loss": loss,
        "initial_norm2": reference,
        "ionised_fraction": ionised,
        "absorption_budget": budget,
        "max_loss_frac": float(max_loss_frac),
        "absorption_verified": False,
    }

    if loss is None or ionised is None:
        missing = "the snapshot norm" if loss is None else "the ground-state overlap"
        msg = (
            f"{method}: cannot measure {missing}, so absorption cannot be "
            "judged against the ionised yield. An absorbed continuum is "
            "silent -- the spectrum still looks plausible. Point "
            "--ground-state at the run's psi_initial.npz to have it checked."
        )
        if loss is None or fallback_tol is None or loss <= fallback_tol:
            log.warning("%s", msg)
            return report
        msg += (
            f" Meanwhile the absolute fallback fired: loss {loss:.3e} > "
            f"{fallback_tol:.1e}. Pass {override_flag} to override."
        )
    elif loss > budget:
        msg = (
            f"{method}: the absorber took {loss:.3e} of the norm by tau_p, "
            f"which is {loss / ionised:.1%} of the ionised yield "
            f"{ionised:.3e} (budget {max_loss_frac:.0%} = {budget:.3e}). That "
            "flux is missing from the amplitude and nothing recovers it. "
            "Enlarge the box / push the absorber out, or pass "
            f"{override_flag} to override."
        )
    else:
        report["absorption_verified"] = True
        return report

    if allow_absorbed:
        log.warning("%s [overridden]", msg)
        return report
    raise ValueError(msg)


def default_ground_state(snapshot_path):
    """First existing ``psi_initial.npz`` for the run that wrote *snapshot_path*.

    Checks beside the snapshot, then the sibling ``ground/`` directory
    (decks place the snapshot under ``m{m}/propagation/`` and the ground
    state under ``m{m}/ground/``).

    Returns ``None`` when neither exists (the gate then warns).
    """
    from pathlib import Path

    snap = Path(snapshot_path)
    for cand in (
        snap.parent / "psi_initial.npz",
        snap.parent.parent / "ground" / "psi_initial.npz",
    ):
        if cand.exists():
            return cand
    return None
