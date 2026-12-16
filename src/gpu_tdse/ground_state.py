"""Imaginary-time propagation (ITP) orchestrator for ground-state search.

The orchestrator is propagator-agnostic: any Propagator that implements
step_imag plugs in via the Propagator ABC. The key separation:
  - step_imag() calls H.apply_H0_physical (Hermitian, no IAP, no laser)
  - RadialHamiltonian for ITP must be built with V_im=None

Per-step renormalisation and convergence checking live here, not in the propagator.

Reference: Bauer-Koval 2006 §2.3.
"""

from __future__ import annotations
import time
from pathlib import Path
from typing import Optional
import numpy as np
import cupy as cp

from gpu_tdse.grid import GridRadialArrays
from gpu_tdse.wavefunction import Wavefunction
from gpu_tdse.propagator.base import Propagator


def parse_state_label(label: str) -> tuple[int | None, int]:
    """Return ``(n, l)`` for labels such as ``1s``, ``2p``, ``3d``.

    ``n`` may be ``None`` for generic labels like ``p``.  Only the angular
    momentum is used by the propagation operator; ``n`` controls the seed.
    """
    label = str(label).strip().lower()
    if not label:
        return None, 0
    l_map = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
    letter = label[-1]
    if letter not in l_map:
        return None, 0
    n_part = label[:-1]
    n = int(n_part) if n_part.isdigit() else None
    return n, l_map[letter]


def angular_row_for_l(ga: GridRadialArrays, l: int) -> int:
    """Return the row index that stores physical angular momentum ``l``."""
    l_min = int(getattr(ga.grid, "l_min", 0))
    row = int(l) - l_min
    if row < 0 or row > ga.grid.lmax:
        raise ValueError(
            f"Angular channel l={l} is outside grid range "
            f"[{l_min}, {l_min + ga.grid.lmax}]"
        )
    return row


def seed_state_array(ga: GridRadialArrays, label: str, complex_dtype) -> cp.ndarray:
    """Build a deterministic single-l seed for imaginary-time propagation."""
    arr = cp.zeros((ga.grid.lmax + 1, ga.grid.Nr), dtype=complex_dtype)
    n, l = parse_state_label(label)
    row = angular_row_for_l(ga, l)
    r = ga.r
    if n is None or n <= l:
        n = l + 1
    # Hydrogenic-ish reduced radial seed u=rR.  For excited p states include
    # simple polynomial nodes; Gram-Schmidt projection is still the real guard.
    scale = max(float(n), 1.0)
    seed = r ** (l + 1) * cp.exp(-r / scale)
    radial_nodes = max(0, n - l - 1)
    if radial_nodes > 0:
        for q in range(radial_nodes):
            seed = seed * (1.0 - r / (scale * (q + 2.0)))
    arr[row, :] = seed
    return arr


def expand_angular_array(
    arr: cp.ndarray,
    source_ga: GridRadialArrays,
    target_ga: GridRadialArrays,
) -> cp.ndarray:
    """Expand a compact angular array into ``target_ga``'s angular layout."""
    if arr.shape != (source_ga.grid.lmax + 1, source_ga.grid.Nr):
        raise ValueError(
            f"array shape {arr.shape} != source grid "
            f"{(source_ga.grid.lmax + 1, source_ga.grid.Nr)}"
        )
    if source_ga.grid.Nr != target_ga.grid.Nr:
        raise ValueError("source and target radial grids must have the same Nr")
    out = cp.zeros((target_ga.grid.lmax + 1, target_ga.grid.Nr), dtype=arr.dtype)
    source_l_min = int(getattr(source_ga.grid, "l_min", 0))
    target_l_min = int(getattr(target_ga.grid, "l_min", 0))
    for source_row in range(source_ga.grid.lmax + 1):
        physical_l = source_l_min + source_row
        target_row = physical_l - target_l_min
        if 0 <= target_row <= target_ga.grid.lmax:
            out[target_row, :] = arr[source_row, :]
    return out


def expand_angular_wavefunction(
    psi: Wavefunction,
    target_ga: GridRadialArrays,
) -> Wavefunction:
    """Return ``psi`` expanded into ``target_ga``'s angular layout."""
    return Wavefunction.from_array(
        expand_angular_array(psi.array, psi.ga, target_ga), target_ga
    )


def _inner_array(ga: GridRadialArrays, a: cp.ndarray, b: cp.ndarray) -> complex:
    return complex(cp.sum(cp.conj(a) * b) * ga.dr)


def orthogonalise_array(
    ga: GridRadialArrays,
    arr: cp.ndarray,
    projectors: list[cp.ndarray] | tuple[cp.ndarray, ...],
) -> cp.ndarray:
    """Remove components parallel to previously converged states."""
    out = arr
    for proj in projectors:
        denom = _inner_array(ga, proj, proj)
        if abs(denom) > 0.0:
            out = out - (_inner_array(ga, proj, out) / denom) * proj
    return out


def projector_overlaps(
    ga: GridRadialArrays,
    arr: cp.ndarray,
    projectors: list[cp.ndarray] | tuple[cp.ndarray, ...],
) -> list[float]:
    """Absolute overlaps with projectors, after normalising by projector norm."""
    vals: list[float] = []
    norm_arr = abs(_inner_array(ga, arr, arr)) ** 0.5
    for proj in projectors:
        norm_proj = abs(_inner_array(ga, proj, proj)) ** 0.5
        denom = norm_arr * norm_proj
        vals.append(0.0 if denom == 0.0 else abs(_inner_array(ga, proj, arr)) / denom)
    return vals


def count_radial_nodes(
    ga: GridRadialArrays,
    arr: cp.ndarray,
    l: int,
    *,
    rel_threshold: float = 1e-4,
) -> int:
    """Count sign changes in the real radial channel away from tiny tails."""
    row_idx = angular_row_for_l(ga, l)
    row = cp.asnumpy(cp.real(arr[row_idx, :]))
    mag = np.abs(row)
    if mag.size == 0 or mag.max() == 0.0:
        return 0
    mask = mag > rel_threshold * mag.max()
    signs = np.sign(row[mask])
    signs = signs[signs != 0]
    if signs.size < 2:
        return 0
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def find_initial_state(
    ga: GridRadialArrays,
    H,
    propagator: Propagator,
    dt_imag: float = 0.05,
    tol: float = 1e-10,
    max_iters: int = 3_000_000,
    progress_every: int = 100,
    cache_path: Optional[Path] = None,
    initial_state: str = "1s",
    complex_dtype=None,
    canonical_config: Optional[dict] = None,
    post_convergence_tau: float = 0.0,
    projectors: Optional[list[cp.ndarray]] = None,
    lock_l: Optional[int] = None,
) -> tuple[Wavefunction, float, dict]:
    """Find the ground state via imaginary-time propagation.

    If cache_path exists, loads and returns the cached state.
    Otherwise runs ITP until energy convergence, then saves to cache_path.

    Important: the RadialHamiltonian passed in must have V_im=None.
    Including the IAP in H during ITP introduces a complex bias.

    Args:
        ga: GridRadialArrays.
        H: RadialHamiltonian with V_im=None (Hermitian field-free).
        propagator: Any Propagator. step_imag() is used.
        dt_imag: Imaginary-time step size (default 0.05).
        tol: Convergence threshold on |E - E_prev| (default 1e-10).
        max_iters: Maximum ITP iterations (default 3_000_000).
        progress_every: Log energy every this many steps (default 100); 0
            disables progress logging.
        cache_path: If given, try to load from here; save on success.
        initial_state: Seed label: "1s" (default) or other angular seeds.
        complex_dtype: CuPy complex dtype. Defaults to cp.complex128.
        canonical_config: Optional bound-state canonical config dict from
            :func:`gpu_tdse.io._canonicalise_bound_config`.  Embedded in the
            saved cache so future loads can validate consistency.
        post_convergence_tau: Extra imaginary time to run after energy
            convergence (default 0). Each a.u. suppresses excited-state
            contamination by exp(-ΔE × τ). Set to ~100 a.u. when R_l is large
            enough that excited-state tails pollute the surface.
        projectors: Optional converged states to Gram-Schmidt out after each
            imaginary-time step. Used to target excited states such as Ar 3p.
        lock_l: Optional angular channel to keep; other l rows are zeroed after
            each step. Defaults to the l parsed from ``initial_state``.

    Returns:
        (psi, energy, timing) where psi is the normalised ground state,
        energy is the converged energy expectation, and timing is a dict.
    """
    import cupy as cp

    if complex_dtype is None:
        complex_dtype = cp.complex128

    # Try loading cached state.  When canonical_config is supplied we
    # forward it as expected_spec so the cache's stored hash is validated;
    # mismatches raise ValueError instead of silently returning a state
    # built for a different physics config.
    if cache_path is not None and Path(cache_path).exists():
        from gpu_tdse.io import load_ground_state

        psi, energy = load_ground_state(
            Path(cache_path),
            ga,
            complex_dtype,
            expected_spec=canonical_config,
        )
        return psi, energy, {"source": "cache", "cache_path": str(cache_path)}

    projectors = list(projectors or [])
    _, parsed_l = parse_state_label(initial_state)
    if lock_l is None:
        lock_l = parsed_l

    # Seed the wavefunction
    psi = Wavefunction.zero(ga, complex_dtype)
    psi.array = seed_state_array(ga, initial_state, complex_dtype)
    if lock_l is not None:
        mask = cp.zeros((ga.grid.lmax + 1,), dtype=bool)
        mask[angular_row_for_l(ga, int(lock_l))] = True
        psi.array = cp.where(mask[:, None], psi.array, cp.zeros_like(psi.array))
    if projectors:
        psi.array = orthogonalise_array(ga, psi.array, projectors)
    psi.normalise()

    t_start = time.perf_counter()
    E_prev = float("inf")
    energy = float("nan")

    for it in range(max_iters):
        psi.array = propagator.step_imag(psi.array, dt_imag)
        if lock_l is not None:
            mask = cp.zeros((ga.grid.lmax + 1,), dtype=bool)
            mask[angular_row_for_l(ga, int(lock_l))] = True
            psi.array = cp.where(mask[:, None], psi.array, cp.zeros_like(psi.array))
        if projectors:
            psi.array = orthogonalise_array(ga, psi.array, projectors)
        psi.normalise()

        if progress_every and it % progress_every == 0:
            energy = float(psi.inner(H.apply_H0_physical(psi.array)).real)
            delta = abs(energy - E_prev)
            elapsed = time.perf_counter() - t_start
            print(
                f"  ITP iter {it:7d}  E = {energy:.10f}  dE = {delta:.3e}  t={elapsed:.1f}s"
            )
            if delta < tol and it > 0:
                print(f"  ITP converged at iter {it} with dE = {delta:.3e}")
                break
            E_prev = energy

    # Extra imaginary-time flush to suppress excited-state contamination
    if post_convergence_tau > 0.0:
        extra_steps = max(1, int(round(post_convergence_tau / dt_imag)))
        print(
            f"  ITP post-convergence flush: {extra_steps} steps "
            f"({extra_steps * dt_imag:.1f} a.u. imaginary time)"
        )
        for _i in range(extra_steps):
            psi.array = propagator.step_imag(psi.array, dt_imag)
            if lock_l is not None:
                mask = cp.zeros((ga.grid.lmax + 1,), dtype=bool)
                mask[angular_row_for_l(ga, int(lock_l))] = True
                psi.array = cp.where(mask[:, None], psi.array, cp.zeros_like(psi.array))
            if projectors:
                psi.array = orthogonalise_array(ga, psi.array, projectors)
            psi.normalise()
        print(f"  Flush complete.")

    # Final energy
    energy = float(psi.inner(H.apply_H0_physical(psi.array)).real)
    wall_time = time.perf_counter() - t_start

    # Save to cache
    if cache_path is not None:
        from gpu_tdse.io import save_ground_state

        save_ground_state(
            Path(cache_path), psi, energy, canonical_config=canonical_config
        )

    timing = {
        "source": "itp",
        "n_iters": it + 1,
        "dt_imag": dt_imag,
        "energy_au": energy,
        "wall_time_s": wall_time,
        "propagator": propagator.name(),
    }
    return psi, energy, timing


def find_bound_state_by_radial_index(
    ga: GridRadialArrays,
    H,
    propagator_factory,
    *,
    state_label: str,
    radial_index: int,
    dt_imag: float = 0.05,
    tol: float = 1e-10,
    max_iters: int = 3_000_000,
    progress_every: int = 100,
    cache_path: Optional[Path] = None,
    complex_dtype=None,
    canonical_config: Optional[dict] = None,
    post_convergence_tau: float = 0.0,
) -> tuple[Wavefunction, float, dict]:
    """Find the ``radial_index``-th bound state within one l channel.

    ``radial_index=0`` is the lowest state of that l.  ``radial_index=1`` is
    the next state after projecting out the lowest one, which is the Ar 3p use
    case in the Tong-Lin calibration flow.
    """
    if radial_index < 0:
        raise ValueError("radial_index must be non-negative")
    if complex_dtype is None:
        complex_dtype = cp.complex128
    if cache_path is not None and Path(cache_path).exists():
        from gpu_tdse.io import load_ground_state

        psi, energy = load_ground_state(
            Path(cache_path),
            ga,
            complex_dtype,
            expected_spec=canonical_config,
        )
        return psi, energy, {"source": "cache", "cache_path": str(cache_path)}

    _, l = parse_state_label(state_label)
    projectors: list[cp.ndarray] = []
    energies: list[float] = []
    psi = None
    energy = float("nan")
    timing: dict = {}
    for idx in range(radial_index + 1):
        prop = propagator_factory()
        psi, energy, timing = find_initial_state(
            ga,
            H,
            prop,
            dt_imag=dt_imag,
            tol=tol,
            max_iters=max_iters,
            progress_every=progress_every,
            cache_path=None,
            initial_state=state_label,
            complex_dtype=complex_dtype,
            canonical_config=None,
            post_convergence_tau=post_convergence_tau,
            projectors=projectors,
            lock_l=l,
        )
        projectors.append(psi.array.copy())
        energies.append(float(energy))

    assert psi is not None
    if cache_path is not None:
        from gpu_tdse.io import save_ground_state

        save_ground_state(
            Path(cache_path), psi, energy, canonical_config=canonical_config
        )
    timing = {
        **timing,
        "state_label": state_label,
        "target_l": l,
        "radial_index": radial_index,
        "lower_state_energies_au": energies[:-1],
        "energy_au": energy,
        "nodes": count_radial_nodes(ga, psi.array, l),
        "projector_overlaps": projector_overlaps(ga, psi.array, projectors[:-1]),
    }
    return psi, energy, timing


def find_initial_state_v2(
    ga: GridRadialArrays,
    H,
    *,
    dt_imag: float = 0.05,          # accepted, unused (signature parity with ITP)
    tol: float = 1e-11,
    max_iters: int = 100,
    progress_every: int = 100,      # accepted, unused
    cache_path: Optional[Path] = None,
    initial_state: str = "1s",
    complex_dtype=None,
    canonical_config: Optional[dict] = None,
    post_convergence_tau: float = 0.0,   # accepted, no-op (residual certifies purity)
    projectors: Optional[list[cp.ndarray]] = None,
    lock_l: Optional[int] = None,
    sigma0: Optional[float] = None,
    **_ignored,
) -> tuple[Wavefunction, float, dict]:
    """Ground state via shift-invert eigensolver (v2). Drop-in for find_initial_state.

    Solves the per-l Numerov generalized eigenproblem ``A_l x = E M x`` for the
    lowest (or deflated) eigenpair. Reports energy identically to
    :func:`find_initial_state` and Euclidean-normalises the output, so it is a
    drop-in replacement whose result and cache are interchangeable.
    """
    import time

    from gpu_tdse.eigensolver import lowest_eigenpair, _rayleigh, _xp, _deflate
    from gpu_tdse.eigensolver_backends import cusparse_make_solver

    if complex_dtype is None:
        complex_dtype = cp.complex128

    if cache_path is not None and Path(cache_path).exists():
        from gpu_tdse.io import load_ground_state

        psi, energy = load_ground_state(
            Path(cache_path), ga, complex_dtype, expected_spec=canonical_config
        )
        return psi, energy, {"source": "cache", "cache_path": str(cache_path)}

    if post_convergence_tau and post_convergence_tau > 0.0:
        print("  [v2] post_convergence_tau ignored (eigen-residual certifies purity)")

    _, parsed_l = parse_state_label(initial_state)
    if lock_l is None:
        lock_l = parsed_l
    row = angular_row_for_l(ga, int(lock_l))

    rad = H.radial_operator
    h0 = rad.h0_phys
    A_bands = (h0.lower[row], h0.diag[row], h0.upper[row])
    M_bands = (
        h0.mass.lower[row].astype(cp.complex128),
        h0.mass.diag[row].astype(cp.complex128),
        h0.mass.upper[row].astype(cp.complex128),
    )
    dr = float(ga.dr)

    x0 = seed_state_array(ga, initial_state, complex_dtype)[row].copy()

    deflate = tuple((p[row] if p.ndim == 2 else p) for p in (projectors or []))

    if sigma0 is None:
        # Estimate the target eigenvalue from the *deflated* seed's Rayleigh
        # quotient (so excited states estimate their own energy, not the
        # already-deflated lower one), then shift just below it. The margin is
        # adaptive so the target — the lowest eigenvalue remaining after
        # deflation — is the one nearest sigma0.
        xp = _xp(x0)
        xs = _deflate(x0, deflate, M_bands, xp) if deflate else x0
        xs = xs / (xp.abs(xs) ** 2).sum() ** 0.5
        E_est = _rayleigh(A_bands, M_bands, xs, dr, xp)
        sigma0 = float(E_est) - max(0.02, 0.1 * abs(float(E_est)))

    t_start = time.perf_counter()
    E, x, info = lowest_eigenpair(
        A_bands, M_bands, sigma0=sigma0, x0=x0, dr=dr,
        make_solver=cusparse_make_solver, deflate=deflate,
        tol=tol, maxiter=int(max_iters),
    )
    if info["residual"] is not None and info["residual"] > max(tol * 10, 1e-8):
        raise RuntimeError(f"eigensolver failed to converge: {info}")

    psi = Wavefunction.zero(ga, complex_dtype)
    psi.array[row, :] = x.astype(complex_dtype, copy=False)
    psi.normalise()
    energy = float(psi.inner(H.apply_H0_physical(psi.array)).real)
    wall_time = time.perf_counter() - t_start

    if cache_path is not None:
        from gpu_tdse.io import save_ground_state

        save_ground_state(
            Path(cache_path), psi, energy, canonical_config=canonical_config
        )

    timing = {
        "source": "eigensolver",
        "n_iters": info["n_iters"],
        "residual": info["residual"],
        "sigma_final": info["sigma_final"],
        "singular_hits": info["singular_hits"],
        "energy_au": energy,
        "wall_time_s": wall_time,
        "propagator": "eigensolver",
    }
    return psi, energy, timing


def find_bound_state_by_radial_index_v2(
    ga: GridRadialArrays,
    H,
    *,
    state_label: str,
    radial_index: int,
    tol: float = 1e-11,
    max_iters: int = 100,
    cache_path: Optional[Path] = None,
    complex_dtype=None,
    canonical_config: Optional[dict] = None,
    sigma0: Optional[float] = None,
    target_energy: Optional[float] = None,
    **_ignored,
) -> tuple[Wavefunction, float, dict]:
    """Shift-invert finder for the radial_index-th state of one l (v2).

    Two strategies:

    * **Energy-targeted** (``target_energy`` given): shift-invert directly at
      ``target_energy`` with a node-correct seed and *no* deflation, then
      certify the state by its radial node count (``nodes == radial_index``).
      This is the robust path when the target energy is known (e.g. potential
      calibration to a fixed ``I_p``). It side-steps the deep-core problem that
      breaks lowest-first deflation: e.g. Ar l=1 has a 2p core near -8.4 a.u.
      far below the 3p valence, so a valence-shaped seed's Rayleigh shift never
      reaches the core and deflation-by-index mis-orders the states.
    * **Deflation** (``target_energy`` None): find idx+1 states bottom-up,
      deflating each. Correct only when shift-invert converges lowest-first for
      every step (fine for hydrogenic channels without a deep unresolved core).
    """
    if radial_index < 0:
        raise ValueError("radial_index must be non-negative")
    if complex_dtype is None:
        complex_dtype = cp.complex128
    if cache_path is not None and Path(cache_path).exists():
        from gpu_tdse.io import load_ground_state

        psi, energy = load_ground_state(
            Path(cache_path), ga, complex_dtype, expected_spec=canonical_config
        )
        return psi, energy, {"source": "cache", "cache_path": str(cache_path)}

    _, l = parse_state_label(state_label)
    letter = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}.get(int(l), "g")

    if target_energy is not None:
        # Node-correct seed for the radial_index-th state of this l (n = l+1+idx).
        seed_label = f"{l + 1 + radial_index}{letter}"
        # Shift *below* the target rather than on it: a fixed shift coinciding
        # with the eigenvalue makes (A - sigma*M) singular and the inverse
        # iteration stalls (residual floors ~1e-6). The margin keeps the shift
        # nearest to the target state (isolated valence) while staying regular.
        te = float(target_energy)
        sigma_eff = te - max(0.05, 0.1 * abs(te))
        psi, energy, timing = find_initial_state_v2(
            ga, H, initial_state=seed_label, tol=tol, max_iters=max_iters,
            cache_path=None, complex_dtype=complex_dtype, canonical_config=None,
            lock_l=l, sigma0=sigma_eff,
        )
        nodes = count_radial_nodes(ga, psi.array, l)
        if int(nodes) != int(radial_index):
            raise RuntimeError(
                f"energy-targeted eigensolver locked onto the wrong state: "
                f"got E={energy:.6f} with {nodes} radial nodes, expected "
                f"radial_index={radial_index} ({radial_index} nodes). "
                f"Adjust target_energy (sigma0={target_energy})."
            )
        if cache_path is not None:
            from gpu_tdse.io import save_ground_state

            save_ground_state(
                Path(cache_path), psi, energy, canonical_config=canonical_config
            )
        timing = {
            **timing,
            "state_label": state_label,
            "target_l": l,
            "radial_index": radial_index,
            "target_energy_au": float(target_energy),
            "strategy": "energy-targeted",
            "energy_au": energy,
            "nodes": int(nodes),
            "projector_overlaps": [],
        }
        return psi, energy, timing

    projectors: list[cp.ndarray] = []
    energies: list[float] = []
    psi = None
    energy = float("nan")
    timing: dict = {}
    for _idx in range(radial_index + 1):
        # Node-correct seed for the idx-th state of this l: principal quantum
        # number n = l + 1 + idx (e.g. l=1 idx=1 -> "3p", a 1-node seed), so the
        # deflated shift-invert starts from a vector with the right structure.
        seed_label = f"{l + 1 + _idx}{letter}"
        psi, energy, timing = find_initial_state_v2(
            ga, H, initial_state=seed_label, tol=tol, max_iters=max_iters,
            cache_path=None, complex_dtype=complex_dtype, canonical_config=None,
            projectors=projectors, lock_l=l, sigma0=sigma0,
        )
        projectors.append(psi.array.copy())
        energies.append(float(energy))

    assert psi is not None
    if cache_path is not None:
        from gpu_tdse.io import save_ground_state

        save_ground_state(
            Path(cache_path), psi, energy, canonical_config=canonical_config
        )
    timing = {
        **timing,
        "state_label": state_label,
        "target_l": l,
        "radial_index": radial_index,
        "lower_state_energies_au": energies[:-1],
        "energy_au": energy,
        "nodes": count_radial_nodes(ga, psi.array, l),
        "projector_overlaps": projector_overlaps(ga, psi.array, projectors[:-1]),
    }
    return psi, energy, timing


def resolve_ground_state_finders(method: str):
    """Return ``(find_initial_state_fn, find_bound_state_fn)`` for ``method``.

    ``method``: ``"itp"`` (default production) or ``"eigensolver"`` (v2
    shift-invert).
    """
    if method == "itp":
        return find_initial_state, find_bound_state_by_radial_index
    if method == "eigensolver":
        return find_initial_state_v2, find_bound_state_by_radial_index_v2
    raise ValueError(f"unknown ground-state method {method!r}")
