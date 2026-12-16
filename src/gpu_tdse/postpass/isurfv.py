"""i-SURFV post-pass for slow-electron PES correction.

Tulsky-Bauer 2020: after the laser pulse ends at tau_p, the remaining
post-pulse propagation needed for low-energy electron convergence is
replaced by a spectral resolvent step, avoiding expensive long
post-propagation.

Sign convention (matches tsurff.py):
    (E_k I - H_l) g = phi_l   =>  g = (E_k I - H_l)^{-1} phi_l

Amplitude combination at the amplitude level (not spectrum level):
    a_total = a_tsurff + delta_a_isurfv
    dP/dE = sqrt(2E) * sum_l |a_total_l|^2

Prefactor (Tulsky-Bauer 2020 Eq. 19): Eq. 16 uses (-i)^(l+1) with an
un-evaluated time integral; Eq. 17 evaluates it, contributing a factor of
i, so Eq. 19's closed form uses prefactor (-i)^l with phase
e^{i E_k tau_p}. delta_a therefore carries the SAME overall sign as the
t-SURFF amplitude it is added to. Morales 2016 Eq. (16) agrees
independently. Qprop's own ``tsurffSpectrum.hh`` applies this prefactor
to a resolvent built in the opposite (H_l - E) convention (``gfunc.cc``),
so its i-SURFV correction carries the opposite sign from this
implementation.

Reference: Tulsky-Bauer 2020 Eqs. 17-19; Qprop v3.2
``src/base/gfunc.h`` ("Applies a Green's function operator 1/(H-Ek)").
"""

from __future__ import annotations

import warnings
import json
import logging
import os
from pathlib import Path
from typing import Optional
import numpy as np
import cupy as cp
import cupyx.scipy.sparse as cpsp

from gpu_tdse.postpass._numerov_kernels import (
    apply_numerov_row_dot as _numerov_d1_at_surface,
)

log = logging.getLogger(__name__)


def _positive_chunk_size(value: int | None, default: int = 64) -> int:
    if value is None:
        return default
    value = int(value)
    if value <= 0:
        raise ValueError(f"energy_chunk_size must be positive, got {value}")
    return value


# Both tridiagonal backends index a chunk with 32-bit arithmetic: the raw
# Doolittle kernels compute a per-system offset from an int thread id, and
# cuSPARSE's gtsv2 size query wraps at 2**31 workspace elements. So a resolvent
# chunk must stay under 2**31 (B * n_channels * Nr) cells whichever backend
# runs it.
_MAX_CHUNK_CELLS = 2**31


def _cap_chunk_cells(chunk_size: int, n_channels: int, Nr: int, what: str) -> int:
    """Shrink ``chunk_size`` until ``chunk_size * n_channels * Nr < 2**31``."""
    per_energy = max(int(n_channels) * int(Nr), 1)
    cap = max(1, (_MAX_CHUNK_CELLS - 1) // per_energy)
    if chunk_size <= cap:
        return chunk_size
    if cap * per_energy >= _MAX_CHUNK_CELLS:
        raise ValueError(
            f"{what}: a single energy is {per_energy} cells, at or past the "
            f"2**31 32-bit indexing ceiling of the tridiagonal backends"
        )
    warnings.warn(
        f"{what}: energy chunk {chunk_size} -> {cap} "
        f"({chunk_size * per_energy} cells exceeds the 2**31 32-bit indexing "
        f"ceiling of the tridiagonal backends).",
        stacklevel=2,
    )
    return cap


def build_resolvent_iap(
    r: cp.ndarray,
    R_im: float,
    W_im: float,
    V_im_max: float,
    imag_width_factor: float,
    rmax: float,
) -> tuple[cp.ndarray, dict]:
    """Build a post-pass-only imaginary absorbing potential for the resolvent solve.

    Uses the same R_im and V_im_max as the propagation IAP but with a wider
    absorbing region: W_im_res = imag_width_factor * W_im.  This suppresses
    IAP-reflection artefacts in the low-energy PES (Tulsky-Bauer 2020 use
    factor ~10; see isurfv-imag-width-factor in tsurff.param).

    Formula (same power law as Eq. 6 in Tulsky-Bauer 2020):
        V_im(r) = V_im_max * ((r - R_im) / W_im_res)^16   for r >= R_im
        V_im(r) = 0                                         for r < R_im
    Clipped to r <= rmax.

    Args:
        r: Radial grid, shape (Nr,).
        R_im: Start of absorber region (a.u.).
        W_im: Propagation absorber width (a.u.).
        V_im_max: Peak absorber strength (a.u.).
        imag_width_factor: Multiplier for W_im in the resolvent solve.
        rmax: Grid maximum radius.

    Returns:
        (V_im_resolvent, metadata) where metadata contains:
            factor, W_im_res, V_im_rmax (value at rmax).
    """
    W_im_res = imag_width_factor * W_im
    if R_im + W_im_res > rmax:
        # Evaluate at rmax using the formula
        xi = (rmax - R_im) / W_im_res if W_im_res > 0 else 0.0
        V_im_rmax = float(V_im_max * xi**16)
        log.warning(
            "isurfv resolvent IAP: R_im + W_im_res = %.3f + %.3f = %.3f > rmax = %.3f. "
            "V_im(rmax) = %.6e (absorber does not fully contain the grid). "
            "Consider reducing --isurfv-imag-width-factor.",
            R_im,
            W_im_res,
            R_im + W_im_res,
            rmax,
            V_im_rmax,
        )
    else:
        V_im_rmax = 0.0

    r_np = cp.asnumpy(r)
    xi = (
        np.where(r_np >= R_im, (r_np - R_im) / W_im_res, 0.0)
        if W_im_res > 0
        else np.zeros_like(r_np)
    )
    V_im_arr = np.where(r_np >= R_im, V_im_max * xi**16, 0.0)
    # Recompute rmax value from array for metadata
    V_im_rmax = float(V_im_arr[-1])

    metadata = {
        "isurfv_imag_width_factor": float(imag_width_factor),
        "W_im_res": float(W_im_res),
        "V_im_rmax": V_im_rmax,
    }
    return cp.asarray(V_im_arr, dtype=cp.float64), metadata


def load_snapshot_padded(snapshot_path, nb_expected: int, Nr: int) -> np.ndarray:
    """Load phi(tau_p) and zero-pad it onto the resolvent radial grid.

    The resolvent grid extends beyond the propagation box (Qprop's
    g/g_small mechanism) so the wider resolvent absorber has room; the
    snapshot is zero-padded onto it at the same dr, with the absorber
    onset unchanged at R_im. Solving on the unpadded propagation grid
    instead leaves the resolvent unregularised.

    Shared by the linear and elliptical paths: the channel count is the
    only thing that differs (``lmax+1`` vs ``NLM``), and it is passed in.

    Args:
        snapshot_path: ``phi_taup_snapshot.npy``, shape (nb, Nr_prop).
        nb_expected: channels the resolvent grid expects.
        Nr: radial points on the resolvent grid (>= Nr_prop).

    Returns:
        Array of shape ``(nb_expected, Nr)``, zero beyond the propagation grid.
    """
    phi_np = np.load(snapshot_path)
    if phi_np.shape[0] != int(nb_expected):
        raise ValueError(
            f"snapshot channels={phi_np.shape[0]} does not match i-SURFV grid "
            f"channels={nb_expected}; use the same lmax for propagation and resolvent"
        )
    if phi_np.shape[1] > int(Nr):
        raise ValueError(
            f"snapshot Nr={phi_np.shape[1]} exceeds i-SURFV grid Nr={Nr}; "
            "use a resolvent grid at least as large as the propagation grid"
        )
    if phi_np.shape[1] < int(Nr):
        padded = np.zeros((phi_np.shape[0], int(Nr)), dtype=phi_np.dtype)
        padded[:, : phi_np.shape[1]] = phi_np
        phi_np = padded
    return phi_np


def build_radial_matrix(
    ga,
    ell: int,
    V_radial: cp.ndarray,
    V_im: Optional[cp.ndarray],
    *,
    radial_operator,
) -> cpsp.csr_matrix:
    """Build the per-l radial Hamiltonian matrix H_l as a sparse CSR matrix.

    Uses the Numerov compact operator's tridiagonal bands and converts to a
    dense intermediate to recover the post-multiplication ``M^{-1} A_l``
    Hamiltonian operator (the physical H_l, which is what i-SURFV consumes).

    Args:
        ga: GridRadialArrays.
        ell: Angular momentum quantum number.
        V_radial: SAE potential, shape (Nr,).
        V_im: IAP (positive real), shape (Nr,), or None.
        radial_operator: Required QpropNumerovOperator instance.

    Returns:
        H_l CSR matrix, shape (Nr, Nr), complex.
    """
    h0 = (
        radial_operator.h0_absorbing_bands()
        if V_im is not None
        else radial_operator.h0_phys
    )
    from gpu_tdse.propagator.precond_tridiag import tridiag_to_csr

    M = tridiag_to_csr(
        h0.mass.lower[ell, :], h0.mass.diag[ell, :], h0.mass.upper[ell, :]
    )
    A = tridiag_to_csr(h0.lower[ell, :], h0.diag[ell, :], h0.upper[ell, :])
    H_dense = cp.linalg.solve(M.toarray(), A.toarray())
    return cpsp.csr_matrix(H_dense)


def build_numerov_resolvent_matrix(radial_operator, E_k: float, ell: int):
    """Build ``(E M2p - A, M2p)`` for one Numerov channel."""

    from gpu_tdse.propagator.precond_tridiag import tridiag_to_csr

    h0 = radial_operator.h0_phys
    M = tridiag_to_csr(
        h0.mass.lower[ell, :], h0.mass.diag[ell, :], h0.mass.upper[ell, :]
    )
    A = tridiag_to_csr(h0.lower[ell, :], h0.diag[ell, :], h0.upper[ell, :])
    return E_k * M - A, M



def _downgrade_batch_overflow(backend: str, n_systems: int, Nr: int, what: str) -> str:
    """Fall back to the raw kernels when cuSPARSE cannot take this batch.

    gtsv2 asks for ~8-9.5x the band data in scratch and its size query wraps at
    2**31 workspace elements, so a production resolvent chunk (energy chunk x
    channels of length Nr) either OOMs or gets a garbage size -- the decks work
    around it by pinning ``tridiag_backend = "raw"`` by hand. The raw Doolittle
    kernels need no scratch, have no ceiling, and agree to rel-L2 1.2e-12, so
    downgrade rather than fail.
    """
    if backend == "raw":
        return backend
    from gpu_tdse.propagator.precond_tridiag import gtsv_workspace_ok

    ok, _nbytes, reason = gtsv_workspace_ok(n_systems, Nr)
    if ok:
        return backend
    warnings.warn(f"{what}: {reason}; falling back to the raw backend.", stacklevel=2)
    return "raw"


def solve_resolvent(
    ga,
    _unused_D2_csr,
    V_radial: cp.ndarray,
    V_im: Optional[cp.ndarray],
    phi: cp.ndarray,
    E_arr: cp.ndarray,
    j_l: int,
    _unused_D1_csr=None,
    *,
    radial_operator,
    energy_chunk_size: int | None = 128,
    tridiag_backend: str | None = None,
    precision: str = "c128",
) -> tuple[cp.ndarray, cp.ndarray]:
    """Solve (E_k I - H_l) g = phi_l for each (E_k, l) and extract g at j_l.

    Uses the Numerov mass-multiplied form ``(E_k M - A_l) g = M phi`` with
    batched tridiagonal kernels.

    Args:
        ga: GridRadialArrays.
        _unused_D2_csr: legacy FD4 parameter — ignored (kept for backwards-
            compat call signatures).
        V_radial: SAE potential, shape (Nr,).
        V_im: IAP (positive real), shape (Nr,). Required for the resolvent
            to be well-defined at real E_k > 0.
        phi: Reduced snapshot, shape (lmax+1, Nr).
        E_arr: Energy grid E_k = k^2/2, shape (N_E,).
        j_l: Surface grid index for extraction.
        _unused_D1_csr: legacy FD4 parameter — ignored.
        radial_operator: Required QpropNumerovOperator instance.
        energy_chunk_size: Number of k-grid energies per resolvent solve chunk.
        tridiag_backend: ``"raw"`` (default) or ``"cusparse"``.
        precision: ``"c128"`` (default) or ``"c64"``. With ``"c64"`` the
            batched tridiagonal resolvent solve runs in complex64: the
            per-energy ``(E_k M - A_l)`` bands and the ``M phi`` right-hand
            side are assembled in complex64 and solved with the
            ``cgtsv2StridedBatch`` cuSPARSE routine (the raw Doolittle
            kernels are complex128-only, so ``precision="c64"`` forces the
            cuSPARSE backend regardless of ``tridiag_backend``; if the batch
            is too large for cuSPARSE and falls back to the raw kernels, the
            c64 request is dropped with a warning and the solve runs in
            complex128). The
            extracted ``g`` / ``g'`` at the surface are upcast back to
            complex128 at the return boundary so the amplitude assembly in
            :func:`isurfv_amplitude_correction` is unchanged. The
            ``"c128"`` path is byte-for-byte identical to the
            pre-mixed-precision solve.

    Returns:
        (g_at_Rl, gp_at_Rl): each shape (N_E, lmax+1), complex128.
        Values are in REDUCED form (g = u, not R = u/r).
    """
    if radial_operator is None:
        raise ValueError(
            "solve_resolvent requires a QpropNumerovOperator radial_operator"
        )
    if not callable(getattr(radial_operator, "apply_d1", None)):
        raise RuntimeError(
            "Numerov i-SURFV requires compact Numerov D1 for derivative extraction"
        )
    if precision not in ("c128", "c64"):
        raise ValueError(f"precision must be 'c128' or 'c64', got {precision!r}")
    from gpu_tdse.numerov import QpropNumerovOperator
    from gpu_tdse.propagator._tri_kernels import (
        tri_lu_apply,
        tri_lu_factor_inplace,
        tri_spmv,
    )
    from gpu_tdse.propagator.precond_tridiag import TriDiagonalPreconditioner

    lmax = ga.grid.lmax
    nb = lmax + 1
    N_E = len(E_arr)
    chunk_size = _cap_chunk_cells(
        _positive_chunk_size(energy_chunk_size), nb, int(ga.grid.Nr),
        "linear i-SURFV",
    )
    c64 = precision == "c64"
    # The raw Doolittle kernels (_tri_kernels) are complex128-only, so the
    # c64 resolvent solve goes through cuSPARSE cgtsv2StridedBatch.
    backend = "cusparse" if c64 else (tridiag_backend or "raw")
    backend = _downgrade_batch_overflow(
        backend, min(chunk_size, N_E) * nb, int(ga.grid.Nr), "linear i-SURFV"
    )
    if c64 and backend == "raw":
        # The raw Doolittle kernels are complex128-only and check shapes, not
        # dtypes, so complex64 bands would be read as 16-byte elements: silent
        # garbage. The c64 request loses to the backend downgrade.
        warnings.warn(
            "linear i-SURFV: precision='c64' requested but the batch was "
            "downgraded to the raw (complex128-only) tridiagonal backend; "
            "solving in complex128 instead.",
            stacklevel=2,
        )
        c64 = False
    solve_dtype = cp.complex64 if c64 else cp.complex128

    rad_res = QpropNumerovOperator(
        ga,
        V_radial,
        coulomb_Z=getattr(radial_operator, "coulomb_Z", None),
        V_im=V_im,
    )
    h0 = rad_res.h0_absorbing_bands() if V_im is not None else rad_res.h0_phys
    # ``rhs = M phi`` is assembled in complex128 (the cheap tri_spmv), then
    # cast to the solve dtype for the batched solve.
    phi_row = cp.ascontiguousarray(phi.astype(cp.complex128, copy=False))
    rhs = tri_spmv(h0.mass.lower, h0.mass.diag, h0.mass.upper, phi_row)
    if c64:
        rhs = rhs.astype(cp.complex64)
    g_at_Rl = cp.zeros((N_E, nb), dtype=cp.complex128)
    gp_at_Rl = cp.zeros((N_E, nb), dtype=cp.complex128)

    d1_row = cp.ascontiguousarray(
        rad_res.d1_row_at(j_l).astype(cp.float64, copy=False)
    )
    rhs_chunk_base = rhs[None, :, :]
    if N_E == 0:
        return g_at_Rl, gp_at_Rl
    from gpu_tdse.postpass._resolvent_workspace import ResolventWorkspace

    workspace = ResolventWorkspace(
        requested_B=min(chunk_size, N_E), nb=nb, Nr=int(ga.grid.Nr),
        dtype=solve_dtype,
    )
    chunk_size = workspace.B
    h_lower = h0.lower.astype(solve_dtype, copy=False)
    h_diag = h0.diag.astype(solve_dtype, copy=False)
    h_upper = h0.upper.astype(solve_dtype, copy=False)
    solvers = {}
    out128 = (cp.empty((chunk_size, nb, ga.grid.Nr), dtype=cp.complex128)
              if c64 else None)
    for i0 in range(0, N_E, chunk_size):
        i1 = min(i0 + chunk_size, N_E)
        E_chunk = E_arr[i0:i1].astype(solve_dtype)
        B = int(i1 - i0)

        (lower_3d, diag_3d, upper_3d, lower, diag, upper,
         _, rhs_chunk) = workspace.for_chunk(B)
        # The Numerov mass/Hamiltonian bands are complex128 (or real); the
        # multiply/subtract write into the solve-dtype output buffers, so
        # the band assembly itself happens in complex64 for the c64 path.
        cp.multiply(E_chunk[:, None, None], h0.mass.lower[None, :, :], out=lower_3d)
        lower_3d -= h_lower[None, :, :]
        cp.multiply(E_chunk[:, None, None], h0.mass.diag[None, :, :], out=diag_3d)
        diag_3d -= h_diag[None, :, :]
        cp.multiply(E_chunk[:, None, None], h0.mass.upper[None, :, :], out=upper_3d)
        upper_3d -= h_upper[None, :, :]

        rhs_chunk[:] = cp.broadcast_to(rhs_chunk_base, (B, nb, ga.grid.Nr)).reshape(
            B * nb, ga.grid.Nr
        )

        if backend == "raw":
            tri_lu_factor_inplace(lower, diag, upper)
            tri_lu_apply(lower, diag, upper, rhs_chunk, rhs_chunk)
            out = rhs_chunk.reshape(B, nb, ga.grid.Nr)
        else:
            if B not in solvers:
                solvers[B] = TriDiagonalPreconditioner(
                    lower, diag, upper, adopt_bands=True,
                )
            solvers[B].solve_inplace(rhs_chunk)
            out = rhs_chunk.reshape(B, nb, ga.grid.Nr)
        # Upcast the surface values back to complex128 so the amplitude
        # assembly (and the d1 row-dot, which needs a complex128 input) is
        # unchanged.
        if c64:
            out128[:B] = out
            out = out128[:B]
        g_at_Rl[i0:i1, :] = out[:, :, j_l]
        gp_at_Rl[i0:i1, :] = _numerov_d1_at_surface(
            d1_row,
            cp.ascontiguousarray(out.reshape(B * nb, ga.grid.Nr)),
        ).reshape(B, nb)
    return g_at_Rl, gp_at_Rl


def isurfv_amplitude_correction(
    g_at_Rl: cp.ndarray,
    gp_at_Rl: cp.ndarray,
    k_arr: cp.ndarray,
    R_l: float,
    tau_p: float,
) -> cp.ndarray:
    """Compute i-SURFV amplitude correction delta_a_l(k).

    Converts reduced resolvent values to physical form, then applies
    Tulsky-Bauer 2020 Eq. 19.

    Args:
        g_at_Rl: Reduced resolvent values at j_l, shape (N_k, lmax+1).
        gp_at_Rl: Reduced resolvent derivative at j_l, shape (N_k, lmax+1).
        k_arr: Momentum grid, shape (N_k,).
        R_l: Surface radius.
        tau_p: Pulse end time.

    Returns:
        delta_a: Complex correction, shape (N_k, lmax+1).
    """
    from gpu_tdse.postpass._postpass_common import spherical_bessel_ladder

    N_k, lmax_p1 = g_at_Rl.shape
    lmax = lmax_p1 - 1

    # Tulsky-Bauer 2020 Eq. 18: H_l is the reduced radial Hamiltonian, so
    # the resolvent (E_k - H_l)^{-1} acting on the reduced wavefunction
    # phi_lm returns g(r) also in reduced form; Eq. 19's bracket uses g
    # directly, with no u/r conversion.
    g_red = g_at_Rl  # reduced g(R_l)
    gp_red = gp_at_Rl  # reduced ∂_r g at R_l

    # Spherical-Bessel ladder computed on-device (see _bessel_gpu).
    jl, _jl_p1, jl_deriv = spherical_bessel_ladder(k_arr, R_l, lmax + 1, xp=cp)
    ell = cp.arange(lmax + 1, dtype=cp.float64)

    # Eq. 19 (Tulsky-Bauer 2020): delta_a_l = (-i)^l / sqrt(2pi) * exp(i E_k tau_p) * [...]
    # Eq. 16 uses (-i)^(l+1) with an un-evaluated time integral; Eq. 17
    # evaluates it, contributing a factor of i: i * (-i)^(l+1) = (-i)^l.
    # No leading minus: g is the paper-form resolvent (E_k - H_l)^{-1} phi
    # that Eq. 19 is written for, so delta_a carries the same overall sign
    # as the t-SURFF amplitude it is added to (see module docstring).
    prefactor = cp.power(cp.complex128(-1j), ell.astype(cp.complex128)) / np.sqrt(
        2 * np.pi
    )
    phase = cp.exp(1j * (k_arr**2 / 2.0) * tau_p)

    # Eq. 19 uses the radial derivative of j_l(kr); jl_deriv is d/d(kr) j_l,
    # so d_r j_l(kR_l) = k * jl_deriv.
    bracket = R_l * (jl * (gp_red - g_red / R_l) - k_arr[:, None] * jl_deriv * g_red)
    return phase[:, None] * bracket * prefactor[None, :]


def run_isurfv(
    snapshot_path: Path,
    tsurff_amplitude_path: Path,
    ga,
    V_radial: cp.ndarray,
    V_im: cp.ndarray,
    k_arr: np.ndarray,
    R_l: float,
    j_l: int,
    tau_p: float,
    out_dir: Path,
    *,
    radial_operator,
    imag_width_factor: float = 1.0,
    R_im: float = 0.0,
    W_im: float = 0.0,
    V_im_max: float = 100.0,
    energy_chunk_size: int | None = 128,
    tridiag_backend: str | None = None,
    precision: str = "c128",
    alpha_p: float = 0.0,
    m: int = 0,
) -> None:
    """Run the full i-SURFV post-pass and write output files.

    Args:
        snapshot_path: Path to phi_taup_snapshot.npy (reduced, (lmax+1, Nr)).
        tsurff_amplitude_path: Path to tsurff_amplitude.npy (complex).
        ga: GridRadialArrays.
        V_radial: SAE potential.
        V_im: Propagation IAP (positive real, shape (Nr,)).  Not used directly
            in the resolvent solve — the resolvent uses a potentially wider IAP
            built from R_im / W_im / V_im_max / imag_width_factor.
        k_arr: Momentum grid.
        R_l: Surface radius.
        j_l: Grid index of surface.
        tau_p: Pulse end time.
        out_dir: Output directory.
        radial_operator: Required QpropNumerovOperator instance.
        imag_width_factor: Multiplies W_im for the post-pass resolvent IAP
            (Tulsky-Bauer 2020 recommend ~10).  Default 1.0 (same as propagation).
        R_im: IAP start radius (a.u.).  Must match the propagation run.
        W_im: IAP width (a.u.) used as the *base* width; resolvent uses
            W_im * imag_width_factor.
        V_im_max: IAP peak strength (a.u.).
        energy_chunk_size: Number of k-grid energies per resolvent solve chunk.
        tridiag_backend: Optional Numerov tridiagonal backend override
            (``"cusparse"`` or ``"raw"``). Defaults to ``"raw"``.
        precision: ``"c128"`` (default) or ``"c64"``. With ``"c64"`` the
            batched tridiagonal resolvent solve and its bands run in
            complex64 via cuSPARSE ``cgtsv2StridedBatch``; the extracted
            surface values are upcast to complex128 before the amplitude
            assembly, so the written correction / PES are produced from a
            complex128 ``delta_a``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # nlm_total is None on a linear grid (grid.py sets it only for multi_m),
    # so the channel count here is lmax+1.
    phi = cp.asarray(
        load_snapshot_padded(
            snapshot_path, int(ga.grid.lmax) + 1, int(ga.grid.Nr)
        )
    )
    a_tsurff = cp.asarray(np.load(tsurff_amplitude_path))
    k_cp = cp.asarray(k_arr)
    E_arr = k_cp**2 / 2.0

    # Build a post-pass-only resolvent IAP (wider absorber to suppress ringing).
    rmax_val = float(ga.grid.rmax)
    V_im_resolvent, iap_meta = build_resolvent_iap(
        ga.r, R_im, W_im, V_im_max, imag_width_factor, rmax_val
    )

    # Pick a safe initial chunk_size from free GPU memory via the auto-fit
    # governor (:mod:`gpu_tdse.postpass._isurfv_memory`); its closed-form
    # estimate accounts for the 4 batched complex128 bands per chunked
    # energy. The reactive halving loop below is the fallback for what the
    # closed form misses (allocator fragmentation, op scratch, cuSPARSE
    # workspace, etc.). GPU_TDSE_ISURFV_AUTOFIT=0 disables the governor and
    # lets the reactive loop handle everything.
    nb_est = int(ga.grid.lmax) + 1
    requested = _positive_chunk_size(energy_chunk_size)
    chunk_size = requested
    isurfv_runtime_config: "IsurfvConfig | None" = None
    if os.environ.get("GPU_TDSE_ISURFV_AUTOFIT", "1") != "0":
        from gpu_tdse.postpass._isurfv_memory import (
            IsurfvConfig,
            IsurfvOutOfMemoryError,
            autofit_isurfv,
        )

        try:
            free_b, _total_b = cp.cuda.runtime.memGetInfo()
            isurfv_runtime_config = autofit_isurfv(
                requested_chunk_size=requested,
                nb=nb_est,
                Nr=int(ga.grid.Nr),
                free_vram_bytes=int(free_b),
            )
            for note in isurfv_runtime_config.notes:
                log.warning("i-SURFV autofit: %s", note)
            chunk_size = isurfv_runtime_config.chunk_size
        except IsurfvOutOfMemoryError:
            # Governor refused even at the floor; let the reactive retry
            # loop attempt anyway in case actual free VRAM exceeds
            # memGetInfo()'s reported value.
            log.warning(
                "i-SURFV autofit refused at floor; falling back to "
                "reactive OOM retry from chunk_size=%d",
                chunk_size,
            )
        except Exception as _ex:
            log.debug(
                "i-SURFV memGetInfo / autofit failed (%s); using requested %d",
                _ex,
                requested,
            )

    while True:
        try:
            g_at_Rl, gp_at_Rl = solve_resolvent(
                ga,
                None,
                V_radial,
                V_im_resolvent,
                phi,
                E_arr,
                j_l,
                None,
                radial_operator=radial_operator,
                energy_chunk_size=chunk_size,
                tridiag_backend=tridiag_backend,
                precision=precision,
            )
            break
        except cp.cuda.memory.OutOfMemoryError as _oom:
            if chunk_size <= 1:
                raise
            new_chunk_size = max(1, chunk_size // 2)
            log.warning(
                "i-SURFV resolvent OOM with energy_chunk_size=%d; retrying with %d",
                chunk_size,
                new_chunk_size,
            )
            # The raised OutOfMemoryError's traceback pins solve_resolvent's
            # locals; clear it before retrying so free_all_blocks() can
            # reclaim the prior attempt's working set.
            import traceback as _tb
            _tb.clear_frames(_oom.__traceback__)
            del _oom
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            chunk_size = new_chunk_size
    delta_a = isurfv_amplitude_correction(g_at_Rl, gp_at_Rl, k_cp, R_l, tau_p)

    np.save(out_dir / "isurfv_amplitude_correction.npy", cp.asnumpy(delta_a))

    # Save i-SURFV metadata (factor, W_im_res, V_im_rmax) plus the
    # requested/used energy chunk size; ``isurfv_runtime.json`` below
    # carries the full autofit decision trail.
    iap_meta["energy_chunk_size_requested"] = _positive_chunk_size(energy_chunk_size)
    iap_meta["energy_chunk_size_used"] = int(chunk_size)
    # Frozen net displacement alpha_z(tau_p): the i-SURFV correction
    # carries the directional Volkov phase exp(i k alpha_p cos theta)
    # (Mosert-Bauer 2016 Eq. 18/26). Persisted so gpu-tdse-pmd applies it
    # in directional space rather than an incorrect l-basis add.
    iap_meta["alpha_p"] = float(alpha_p)
    np.savez(
        out_dir / "isurfv_meta.npz", **{k: np.array(v) for k, v in iap_meta.items()}
    )
    # Runtime audit JSON: the ``effective`` block records what actually ran,
    # which may differ from ``governor`` if the reactive retry loop fired.
    runtime_audit = {
        "requested_chunk_size": _positive_chunk_size(energy_chunk_size),
        "effective_chunk_size": int(chunk_size),
        "lmax_plus_1": int(ga.grid.lmax) + 1,
        "Nr": int(ga.grid.Nr),
    }
    if isurfv_runtime_config is not None:
        runtime_audit["governor"] = isurfv_runtime_config.to_json_dict()
    else:
        runtime_audit["governor"] = None  # autofit disabled or failed
    (out_dir / "isurfv_runtime.json").write_text(
        json.dumps(runtime_audit, indent=2) + "\n"
    )

    # Combined PES. When the net excursion alpha_p is zero the frozen Volkov
    # phase is unity and the angle-integrated PES is the l-basis Parseval sum
    # sum_l |a_tsurff_l + delta_a_l|^2 (bit-identical to before). When
    # alpha_p != 0 the correction carries exp(i k alpha_p cos theta), which is
    # angular, so Parseval no longer holds — reconstruct b(k, theta) with the
    # frozen phase on the correction and integrate |b|^2 over the sphere.
    E_arr_np = k_arr**2 / 2.0
    if float(alpha_p) == 0.0:
        a_total = a_tsurff + delta_a
        dP_dE = cp.asnumpy(cp.sqrt(2.0 * E_arr) * cp.sum(cp.abs(a_total) ** 2, axis=1))
    else:
        from gpu_tdse.postpass.pmd import pmd_from_amplitudes

        # m is fixed for the linear path; the stored correction/amplitude are the
        # m-channel barred partial waves. Integrate the reconstructed PMD over
        # (theta, phi): for a fixed m, int dphi = 2*pi and int sin(theta) dtheta.
        theta = cp.linspace(0.0, cp.pi, 361)
        pmd_kt, theta = pmd_from_amplitudes(
            cp.asarray(a_tsurff), k_cp, theta, delta_a,
            m=int(m), alpha_p=float(alpha_p),
        )
        w = cp.sin(theta)
        integrand = pmd_kt * w[None, :]  # (N_k, N_theta)
        dtheta = cp.diff(theta)  # (N_theta-1,)
        trapz = cp.sum(
            0.5 * (integrand[:, 1:] + integrand[:, :-1]) * dtheta[None, :], axis=1
        )
        dP_dE = cp.asnumpy(2.0 * cp.pi * trapz)
    pes_full = np.stack([E_arr_np, dP_dE], axis=1)
    np.save(out_dir / "pes_full.npy", pes_full)


# ─── Elliptical (multi-m, xy-plane) i-SURFV ──────────────────────────────
#
# Physics: after the pulse (t > tau_p), A = 0, so
#   * the helical Delta-m=+-1 dipole coupling vanishes — only the radial
#     KINETIC bracket survives in the t-SURFF tail integrand;
#   * alpha(t) = alpha(tau_p) ≡ alpha_p is frozen, so the DIRECTIONAL Volkov
#     phase  exp(i k s_d(tau_p)),  s_d = sin(theta)(cos(phi) alpha_x +
#     sin(phi) alpha_y),  factors OUT of the tail time
#     integral (constant for t > tau_p).
#
# The frozen-alpha tail integral is the i-SURFV resolvent (Tulsky-Bauer 2020
# Eqs. 16-17):
#     int_{tau_p}^inf  phi_lm(t) e^{i E_k t} dt
#         = i e^{i E_k tau_p} (E_k - H_l)^{-1} phi_lm(tau_p).
# Substituting into scheme-1's kinetic term (tsurff.py) and collapsing the
# prefactor  (-i)^{l+1} * i = (-i)^l  gives the directional correction on
# scheme-1's EXACT normalization (same R/sqrt(2pi), same (-i)^l), so it adds
# directly to the scheme-1 directional amplitude b(k,theta,phi):
#
#   delta_b(k,theta,phi) = (R/sqrt(2pi)) e^{i k s_d(tau_p)}
#       sum_lm (-i)^l e^{i E_k tau_p} [ j_l(g'_l - g_l/R_l) - k j'_l g_l ]_lm
#                Y_lm(theta,phi)
#
# with g_l = (E_k - H_l)^{-1} phi_lm at R_l, j'_l = k dj_l/d(kR).  The
# resolvent MATRIX (E_k - H_l) is m-INDEPENDENT (centrifugal ∝ l(l+1)); only
# the RHS phi_lm is m-dependent, so the batched tridiagonal solve runs over
# all NLM channels directly.
#
# NO leading minus (SAME as the linear ``isurfv_amplitude_correction``):
# ``solve_resolvent_elliptical`` solves the paper-form resolvent
# (E_k - H_l) g = phi, exactly the form TB Eq. 19 is written with, so
# delta_b carries the same overall sign as ``b_direct`` (scheme-1's
# +(-i)^{l+1}).


def solve_resolvent_elliptical(
    ga,
    V_radial: cp.ndarray,
    V_im: Optional[cp.ndarray],
    phi_nlm: cp.ndarray,
    E_arr: cp.ndarray,
    j_l: int,
    *,
    radial_operator,
    energy_chunk_size: int | None = 8,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Solve ``(E_k - H_l) g = phi_lm`` for all NLM channels; extract g, g' at j_l.

    Uses the multi-m Numerov mass-multiplied form ``(E_k M - A) g = M phi`` with
    batched tridiagonal kernels over ``NLM = (lmax+1)**2`` channels (the h0 bands
    from :class:`QpropNumerovOperatorMultiM` are already per-channel ``(NLM, Nr)``).

    Args:
        ga: multi-m GridRadialArrays.
        V_radial: SAE potential, shape (Nr,).
        V_im: resolvent IAP (positive real), shape (Nr,) or None.
        phi_nlm: reduced snapshot at tau_p, shape (NLM, Nr).
        E_arr: energy grid E_k = k^2/2, shape (N_E,).
        j_l: surface grid index for extraction.
        radial_operator: a QpropNumerovOperatorMultiM (used for coulomb_Z).
        energy_chunk_size: energies per resolvent solve chunk.

    Returns:
        (g_at_Rl, gp_at_Rl): each (N_E, NLM), complex, REDUCED form.
    """
    from gpu_tdse.numerov_elliptical import QpropNumerovOperatorMultiM
    from gpu_tdse.postpass._shared_resolvent import SharedLResolvent

    NLM = int(ga.nlm_total)
    Nr = int(ga.grid.Nr)
    N_E = len(E_arr)
    chunk_size = _cap_chunk_cells(
        _positive_chunk_size(energy_chunk_size), NLM, Nr, "elliptical i-SURFV",
    )

    rad_res = QpropNumerovOperatorMultiM(
        ga,
        V_radial,
        coulomb_Z=getattr(radial_operator, "coulomb_Z", None),
        V_im=V_im,
    )
    h0_perl = rad_res.h0_absorbing_bands() if V_im is not None else rad_res.h0_phys
    _li = rad_res.l_of_channel

    g = cp.empty((N_E, NLM), dtype=cp.complex128)
    gp = cp.empty_like(g)
    if N_E == 0:
        return g, gp
    shared = SharedLResolvent(h0_perl, phi_nlm, _li, min(chunk_size, N_E))
    row = cp.ascontiguousarray(rad_res.d1_row_at(j_l), dtype=cp.float64)
    for i0 in range(0, N_E, chunk_size):
        i1 = min(i0 + chunk_size, N_E)
        x = shared.solve(E_arr[i0:i1].astype(cp.complex128))
        g[i0:i1] = x[:, :, j_l]
        gp[i0:i1] = _numerov_d1_at_surface(
            row, x.reshape(-1, Nr)).reshape(-1, NLM)
    return g, gp


def isurfv_directional_correction_elliptical(
    g_at_Rl: cp.ndarray,
    gp_at_Rl: cp.ndarray,
    k_arr: cp.ndarray,
    R_l: float,
    tau_p: float,
    lmax: int,
    alpha_x_p: float,
    alpha_y_p: float,
    theta_grid,
    phi_grid,
    *,
    xp=cp,
    A_x_p: float | None = None,
    A_y_p: float | None = None,
    l_min: int = 0,
) -> np.ndarray:
    """Directional i-SURFV correction ``delta_b(k, theta, phi)``.

    ``l_min`` (default 0) restricts the partial-wave sum to ``l >= l_min``
    (the snapshot resolvent channels with ``l < l_min`` are dropped), so the
    i-SURFV slow-electron correction is filtered consistently with a
    ``l_min``-cut t-SURFF amplitude (Maxwell et al. 2021 ``l > 3``
    convention). Set ``l_min=4`` for the Maxwell cut.

    Built on scheme-1's exact normalization (see module-level derivation), so
    the return value adds directly to the scheme-1 directional amplitude.

    Args:
        g_at_Rl, gp_at_Rl: reduced resolvent value/derivative at R_l, (N_k, NLM).
        k_arr: momentum grid (N_k,).
        R_l: surface radius.
        tau_p: pulse end time.
        lmax: max angular momentum (NLM = (lmax+1)**2).
        alpha_x_p, alpha_y_p: frozen drift alpha_{x,y}(tau_p).
        A_x_p, A_y_p: optional terminal vector-potential samples. When
            provided, a warning is logged if any component is nonzero because
            the resolvent tail assumes field-free continuation after tau_p.
        theta_grid, phi_grid: direction grids (radians).
        xp: array module (cupy production / numpy).

    Returns:
        delta_b: (N_k, N_theta, N_phi), complex128 host numpy array.
    """
    from gpu_tdse.basis import y_lm_phi0
    from gpu_tdse.lm_index import nlm_total
    from gpu_tdse.postpass._postpass_common import spherical_bessel_ladder
    from gpu_tdse.postpass.tsurff.elliptical import EllipticalYTiles

    provided_A = [v for v in (A_x_p, A_y_p) if v is not None]
    if provided_A:
        A_norm = float(np.linalg.norm(np.asarray(provided_A, dtype=np.float64)))
        if A_norm != 0.0:
            log.warning(
                "elliptical i-SURFV: |A(tau_p)|=%.6e from provided components; "
                "the resolvent tail assumes field-free continuation after tau_p.",
                A_norm,
            )

    L = int(lmax) + 1
    NLM = nlm_total(int(lmax))
    th_np = np.asarray(theta_grid, dtype=np.float64)
    ph_np = np.asarray(phi_grid, dtype=np.float64)
    N_th, N_ph = th_np.size, ph_np.size

    k_host = (
        k_arr.get() if hasattr(k_arr, "get")
        else np.asarray(k_arr, dtype=np.float64)
    )
    k_xp = xp.asarray(np.asarray(k_host, dtype=np.float64))
    N_k = int(k_xp.size)

    # Bessel ladder: j_l and j'_l = k * dj_l/d(kR), shape (N_k, L).
    jl_xp, _jlp1, dj_dz = spherical_bessel_ladder(k_xp, R_l, L, xp=xp)
    j_deriv = k_xp[:, None] * dj_dz

    # Per-channel (l, m) decode, fully vectorised (mirrors
    # tsurff._elliptical_channel_maps; float-sqrt rounding corrected ±1).
    idx = np.arange(NLM, dtype=np.int64)
    l_of = np.sqrt(idx.astype(np.float64)).astype(np.int64)
    l_of = np.where((l_of + 1) * (l_of + 1) <= idx, l_of + 1, l_of)
    l_of = np.where(l_of * l_of > idx, l_of - 1, l_of)
    m_of = idx - l_of * (l_of + 1)
    l_idx = xp.asarray(l_of)

    # Kinetic bracket per (k, channel): j_l(g' - g/R_l) - k j'_l g.
    jl_chan = jl_xp[:, l_idx]
    jderiv_chan = j_deriv[:, l_idx]
    bracket = jl_chan * (gp_at_Rl - g_at_Rl / R_l) - jderiv_chan * g_at_Rl

    # Prefactor (-i)^l e^{i E_k tau_p} per (k, channel), no leading minus:
    # g IS the paper-form (E_k - H_l)^{-1} phi of TB Eq. 19, and the i from
    # Eq. 17 already collapsed (-i)^{l+1} -> (-i)^l.  Same overall sign as
    # b_direct; see the module-level derivation above.
    pref_l = xp.asarray((-1j) ** np.arange(L))
    pref_chan = pref_l[l_idx]
    E_arr = k_xp**2 / 2.0
    phase_E = xp.exp(1j * E_arr * float(tau_p))
    a_chan = pref_chan[None, :] * phase_E[:, None] * bracket  # (N_k, NLM)
    if int(l_min) > 0:
        # Drop channels with l < l_min so delta_b carries only l >= l_min,
        # matching an l_min-cut t-SURFF amplitude (Maxwell l > 3 convention).
        keep_chan = xp.asarray((l_of >= int(l_min)).astype(np.float64))
        a_chan = a_chan * keep_chan[None, :]
    R_over_sqrt2pi = float(R_l) / np.sqrt(2.0 * np.pi)

    # Y_lm(theta, phi) table assembled fully on device via the shared
    # t-SURFF gather, avoiding a per-channel host round-trip.
    Ybar_by_absm = {ma: y_lm_phi0(int(lmax), ma, th_np, xp=xp) for ma in range(L)}
    y_tiles = EllipticalYTiles(xp, l_of, m_of, Ybar_by_absm, ph_np)

    # Frozen directional Volkov phase on device:
    # s_d = sin(theta)(cos(phi) ax + sin(phi) ay).
    th_xp = xp.asarray(th_np)
    ph_xp = xp.asarray(ph_np)
    sd_flat = (
        xp.sin(th_xp)[:, None]
        * (
            xp.cos(ph_xp)[None, :] * float(alpha_x_p)
            + xp.sin(ph_xp)[None, :] * float(alpha_y_p)
        )
    ).reshape(N_th * N_ph)

    # Single GEMM over all directions:
    #   db[k, d] = R/sqrt(2pi) * exp(i k s_d) * sum_c a_chan[k, c] Y[d, c].
    D = N_th * N_ph
    db = xp.empty((N_k, D), dtype=xp.complex128)
    dir_chunk = y_tiles.chunk_size(D, N_k)
    for d0 in range(0, D, dir_chunk):
        d1 = min(d0 + dir_chunk, D)
        proj = a_chan @ y_tiles.tile(d0, d1).T  # (N_k, d) zgemm
        volkov = xp.exp(1j * k_xp[:, None] * sd_flat[None, d0:d1])
        db[:, d0:d1] = R_over_sqrt2pi * volkov * proj

    db = db.reshape(N_k, N_th, N_ph)
    return cp.asnumpy(db) if xp is not np else np.asarray(db)


def run_isurfv_elliptical(
    snapshot_path: Path,
    b_direct_path: Path,
    ga,
    V_radial: cp.ndarray,
    V_im: Optional[cp.ndarray],
    k_arr: np.ndarray,
    theta_grid,
    phi_grid,
    R_l: float,
    j_l: int,
    tau_p: float,
    alpha_x_p: float,
    alpha_y_p: float,
    out_dir: Path,
    *,
    radial_operator,
    A_x_p: float | None = None,
    A_y_p: float | None = None,
    imag_width_factor: float = 1.0,
    R_im: float = 0.0,
    W_im: float = 0.0,
    V_im_max: float = 100.0,
    energy_chunk_size: int | None = 8,
    l_min: int = 0,
) -> np.ndarray:
    """Run the elliptical (xy-plane) i-SURFV post-pass; write corrected b + PMD.

    ``l_min`` (default 0) restricts the directional ``delta_b`` correction to
    partial waves ``l >= l_min``; pair it with an ``l_min``-cut
    ``b_direct`` so ``b_total`` carries only ``l >= l_min`` (Maxwell et al.
    2021 ``l > 3`` convention).

    Combines the scheme-1 directional amplitude ``b(k,theta,phi)`` (from
    ``tsurff_amplitude_elliptical_scheme1`` over the truncated [0, tau_p] window)
    with the directional resolvent correction ``delta_b`` (see module derivation):
    ``b_total = b_direct + delta_b``.  Writes ``isurfv_amplitude_correction.npy``,
    ``tsurff_isurfv_amplitude.npy`` and ``pmd_isurfv.npy``.

    Returns the combined directional amplitude ``b_total``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    phi = cp.asarray(
        load_snapshot_padded(
            snapshot_path, int(ga.nlm_total), int(ga.grid.Nr)
        )
    )
    b_direct = np.load(b_direct_path)  # (N_k, N_theta, N_phi)
    k_cp = cp.asarray(np.asarray(k_arr, dtype=np.float64))
    E_arr = k_cp**2 / 2.0

    rmax_val = float(ga.grid.rmax)
    V_im_resolvent, iap_meta = build_resolvent_iap(
        ga.r, R_im, W_im, V_im_max, imag_width_factor, rmax_val
    )

    chunk = _positive_chunk_size(energy_chunk_size)
    while True:
        try:
            g_at_Rl, gp_at_Rl = solve_resolvent_elliptical(
                ga,
                V_radial,
                V_im_resolvent,
                phi,
                E_arr,
                j_l,
                radial_operator=radial_operator,
                energy_chunk_size=chunk,
            )
            break
        except cp.cuda.memory.OutOfMemoryError as _oom:
            if chunk <= 1:
                raise
            new_chunk = max(1, chunk // 2)
            log.warning(
                "elliptical i-SURFV resolvent OOM with chunk=%d; retrying with %d",
                chunk,
                new_chunk,
            )
            import traceback as _tb

            _tb.clear_frames(_oom.__traceback__)
            del _oom
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            chunk = new_chunk

    delta_b = isurfv_directional_correction_elliptical(
        g_at_Rl,
        gp_at_Rl,
        k_cp,
        R_l,
        tau_p,
        int(ga.grid.lmax),
        alpha_x_p,
        alpha_y_p,
        theta_grid,
        phi_grid,
        xp=cp,
        A_x_p=A_x_p,
        A_y_p=A_y_p,
        l_min=int(l_min),
    )

    b_total = np.asarray(b_direct) + delta_b
    np.save(out_dir / "isurfv_amplitude_correction.npy", delta_b)
    np.save(out_dir / "tsurff_isurfv_amplitude.npy", b_total)

    from gpu_tdse.postpass.pmd import pmd_elliptical

    pmd = np.asarray(pmd_elliptical(b_total, np.asarray(k_arr)))
    np.save(out_dir / "pmd_isurfv.npy", pmd)

    iap_meta["energy_chunk_size_used"] = int(chunk)
    iap_meta["alpha_x_p"] = float(alpha_x_p)
    iap_meta["alpha_y_p"] = float(alpha_y_p)
    iap_meta["tau_p"] = float(tau_p)
    np.savez(
        out_dir / "isurfv_meta.npz", **{k: np.array(v) for k, v in iap_meta.items()}
    )
    return b_total
