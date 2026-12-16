"""Linear-polarisation scheme-1 t-SURFF amplitude + shared time/angle helpers."""

from __future__ import annotations
import logging
import math
import os
import numpy as np
import h5py
from gpu_tdse.basis import y_lm_phi0
from gpu_tdse.postpass._gl_roots import cached_roots_legendre
from gpu_tdse.postpass._postpass_common import spherical_bessel_ladder, trapezoid_time_weights
from gpu_tdse.postpass._scheme1_workspace import Scheme1Workspace

log = logging.getLogger(__name__)


def _resolve_xp(arr):
    """Robustly detect cupy without relying on string slicing."""
    mod = type(arr).__module__
    if mod.startswith("cupy"):
        import cupy as cp

        return cp
    return np


# ─── Window function ────────────────────────────────────────────────────────


def half_hanning(t, T: float, *, xp=None):
    """Half-Hanning window: unity for t < T/2, cosine taper for t >= T/2.

    Mosert-Bauer 2016 Eq. 16.

    Args:
        t: Time array, shape (N_t,). May be numpy or cupy.
        T: Total propagation time.
        xp: Optional array module. If None, auto-detected from ``t``.

    Returns:
        Window array, shape (N_t,), same array module as input.
    """
    if xp is None:
        xp = _resolve_xp(t)
    half = T / 2.0
    taper = 0.5 * (1.0 - xp.cos(2.0 * np.pi * (T - t) / T))
    return xp.where(t < half, xp.ones_like(t), taper)


# ─── Alpha (vector-potential integral) ──────────────────────────────────────


def alpha_of_t(A_t, surface_t, *, xp=None):
    """Cumulative integral alpha(t) = +integral_0^t A(t') dt'.

    Uses scipy.integrate.cumulative_trapezoid with initial=0.0 so the
    output has the same shape as the input (no off-by-one shift).

    Args:
        A_t: Vector potential sampled at surface_t, shape (N_t,).
             May be numpy or cupy.
        surface_t: Actual sample times from the HDF5 buffer, shape (N_t,).
                   May be numpy or cupy.
        xp: Optional array module. If None, auto-detected from ``A_t``.

    Returns:
        alpha: cumulative integral, shape (N_t,), same type as A_t.
    """
    from scipy.integrate import cumulative_trapezoid

    if xp is None:
        xp = _resolve_xp(A_t)
    if xp is not np:
        A_np = xp.asnumpy(A_t)
        t_np = xp.asnumpy(surface_t)
    else:
        A_np = np.asarray(A_t)
        t_np = np.asarray(surface_t)
    alpha_np = cumulative_trapezoid(A_np, t_np, initial=0.0)
    if xp is np:
        return alpha_np
    return xp.asarray(alpha_np)


# ─── Scheme-1 → projected partial waves (Mosert-Bauer Eq. 30/35 barred) ─────


def _resolve_scheme1_theta_batch(xp, requested, n_theta, chunk_cap, N_t, L, n_i2):
    """Resolve the theta-block size for the batched scheme-1 GEMM path.

    ``requested=None`` -> memory-aware auto (default); ``<=1`` -> 1 (legacy
    per-theta loop); ``>1`` -> that value, capped to ``n_theta``. The auto
    path sizes the block so the batched scratch (phase buffers + GEMM
    outputs + assembly temporaries) fits a fraction of free device memory,
    capped at 128. Returns 1 when even a block of 2 would not fit.
    """
    if requested is not None:
        r = int(requested)
        return 1 if r <= 1 else min(r, n_theta)
    # per-theta-block device bytes: w + wA (2*N_t), I3+I4 (2*L), I2 (n_i2),
    # and the kin/cross1/cross2/b_l assembly temporaries (~4*L), all complex128.
    per_tb_bytes = int(chunk_cap) * 16 * (2 * int(N_t) + 6 * int(L) + int(n_i2))
    try:
        import cupy as cp

        free_bytes, _ = cp.cuda.Device().mem_info
    except Exception:
        return 1
    budget = 0.20 * float(free_bytes)
    tb = int(budget // max(1, per_tb_bytes))
    return max(1, min(tb, 128, int(n_theta)))



def _scheme1_batched_tile_epilogue(
    xp,
    I3b,
    I4b,
    I2b,
    jl_c,
    jlp1_c,
    jderiv_c,
    twoc_xp,
    twoic_xp,
    pref_l_xp,
    Y_inner_blk,
    Y_upper_blk,
    R_l,
    R_over_sqrt2pi,
    upper_count,
):
    """Directional amplitude ``b(k, theta)`` for one (theta-block, k-chunk)
    tile from the three GEMM outputs.

    Shapes: ``I3b`` / ``I4b`` are ``(TB, B, L)``, ``I2b`` is ``(TB, B, n_i2)``,
    ``jl_c`` / ``jlp1_c`` / ``jderiv_c`` are ``(1, B, L)``, ``Y_inner_blk`` /
    ``Y_upper_blk`` are ``(TB, L)``. Returns ``(TB, B)`` complex128.

    The default chain is byte-identical to the pre-extraction inline code.
    c64 GEMM outputs are upcast to complex128 before the chain (matching the
    per-theta c64 path's assembly numerics).
    """
    TB, B, L = I3b.shape
    if I3b.dtype != xp.complex128:
        I3b = I3b.astype(xp.complex128)
        I4b = I4b.astype(xp.complex128)
        I2b = I2b.astype(xp.complex128)
    kin_b = jl_c * (I4b - I3b / R_l) - jderiv_c * I3b
    cross1_b = twoc_xp[None, None, :] * jlp1_c * I2b[:, :, :L]
    cross2_b = xp.zeros((TB, B, L), dtype=xp.complex128)
    if upper_count:
        cross2_b[:, :, :upper_count] = (
            twoic_xp[:upper_count][None, None, :]
            * jl_c[:, :, :upper_count]
            * I2b[:, :, 1 : upper_count + 1]
        )
    b_l_b = pref_l_xp[None, None, :] * (
        (kin_b + cross2_b) * Y_inner_blk[:, None, :]
        + cross1_b * Y_upper_blk[:, None, :]
    )
    return R_over_sqrt2pi * xp.sum(b_l_b, axis=2)


def tsurff_amplitude_scheme1(
    buffer_path,
    A_t,
    alpha_t,
    surface_t,
    R_l: float,
    k_arr,
    lmax: int,
    *,
    m: int = 0,
    xp=np,
    n_theta: int = 361,
    apply_half_hanning: bool = True,
    chunk_k: int = 256,
    return_b_direct: bool = False,
    time_count: int | None = None,
    theta_grid=None,
    precision: str = "c128",
    theta_batch: int | None = None,
    return_theta_w: bool = False,
):
    """t-SURFF partial-wave amplitudes via the scheme-1 directional integral
    projected onto Y_{l,m}(theta, 0).

    Computes the angle-independent partial-wave amplitudes
    a_{l,m}(k) that Mosert-Bauer 2016 Eq. 30/35 ("barred" form) defines
    analytically. The directional amplitude b(k, theta) is integrated in
    time with the theta-dependent Volkov phase

        Phi(t, k, theta) = k^2 t/2 + k cos(theta) alpha(t)
        b(k, theta) = R_l / sqrt(2 pi) sum_l (-i)^(l+1) [
                kin_l(k) Y_{l,m}(theta, 0)
                + 2 c_{l,m} j_{l+1}(kR_l) Y_{l+1,m}(theta, 0) I_2(k, l)
                + 2i c_{l,m} j_l(kR_l)   Y_{l,m}  (theta, 0) I_2(k, l+1)
            ]
        a_{l,m}(k) = 2 pi int_0^pi b(k, theta) Y_{l,m}(theta, 0) sin(theta) dtheta

    where kin_l, I_2/I_3/I_4 follow the Mosert-Bauer 2016 / Qprop scheme-1
    structure (cross-channel ``c_{l,m}`` coupling with the +2 (real) /
    +2i (complex) prefactor pair from ``tsurffSpectrum.hh:967,969``).
    ``Y_{l,m}`` uses the no-Condon-Shortley convention to match
    :func:`gpu_tdse.postpass.pmd.spherical_harmonic_basis` — the consumer
    that reconstructs ``chi = sum_l a_l Y_{l,m}``.

    Args:
        buffer_path: Path to HDF5 surface buffer written by SurfaceRecorder.
        A_t: Vector potential array, shape ``(N_t,)``, aligned to
            ``surface_t``.
        alpha_t: Cumulative integral ``+int_0^t A(t') dt'``, shape ``(N_t,)``.
        surface_t: Sample times from the propagation, shape ``(N_t,)``.
        R_l: Surface radius (a.u.).
        k_arr: Momentum grid, shape ``(N_k,)``.
        lmax: Maximum angular momentum (channel count = ``lmax+1``).
        m: Fixed magnetic quantum number.
        xp: Array module. Use ``cupy`` for GPU acceleration; ``numpy`` is
            supported but slow on production buffers.
        n_theta: Lower bound on the number of Gauss-Legendre nodes for the
            angular quadrature on ``[0, pi]``. Default 361 matches the
            Qprop polar grid. The effective node count auto-scales up to
            ``max(n_theta, lmax + 2, lmax + ceil(k_max*max|alpha|/2) + 2)``
            so the ``Y_{l,m}`` projection of ``b(k, theta)`` (whose
            ``exp(i k cos(theta) alpha)`` factor carries Legendre content
            to degree ~``k*alpha``) stays alias-free; set
            ``GPU_TDSE_SCHEME1_ALLOW_UNDERTHETA=1`` to suppress the
            bandwidth term of the auto-scale.
        apply_half_hanning: If True, apply the Mosert-Bauer half-Hanning
            tail window to all surface integrands. Set False to match the
            i-SURFV (``tsurff-version=2``) convention where the window is
            disabled.
        chunk_k: GPU memory-tiling chunk size on the k axis. Each chunk
            allocates ``(chunk_k, N_t)`` complex128 phase + three
            ``(chunk_k, lmax+2)`` integrals per theta step.
        return_b_direct: If True, also return the directional amplitude
            ``b(k, theta)`` on the angular quadrature grid *before* the
            ``Y_{l,m}`` projection collapse — useful for distinguishing a
            projection-side (Nyquist) artefact in the projected ``a_l(k)``
            from a genuine feature present in the raw directional
            amplitude.
        return_theta_w: If True (only meaningful together with
            ``return_b_direct=True``), also return the exact quadrature
            weight ``theta_w`` for the returned ``theta_grid`` — the
            Gauss-Legendre ``q_th_np = 2*pi*w_gl`` weights this function
            builds internally to project ``b(k, theta)`` onto ``a_l(k)``
            (zero everywhere when the caller supplied an explicit
            ``theta_grid`` override, since there is no quadrature in that
            case). ``sum(f(theta_j) * theta_w[j])`` over the returned grid
            equals ``2*pi*int f(theta) sin(theta) dtheta`` exactly at this
            node count — the same integral a PES/PMD consumer would
            otherwise approximate with the trapezoid rule.
        precision: ``"c128"`` (default) or ``"c64"``. The amplitude is
            ~98% bound by the three cuBLAS ``zgemm`` calls on complex128
            operands (``w @ phi.T``, ``w @ dphi.T``, ``wA @ phi.T``). With
            ``precision="c64"`` those GEMMs run in complex64 (``cgemm``):
            the ``w`` / ``wA`` phase factors and the surface-data
            transposes are cast to complex64 just for the matmul, the
            products are accumulated, then the I2/I3/I4 results are upcast
            back to complex128 so every downstream operation (the
            kinetic/cross assembly, the ``Y_{l,m}`` projection, and the
            returned ``a_lm``) is unchanged. The Volkov phase build, the
            angular quadrature metadata, and the returned array all stay
            complex128. ``precision="c128"`` is byte-for-byte identical to
            the pre-mixed-precision path.

    Returns:
        a_lm: numpy ndarray, shape ``(N_k, lmax+1)``, complex128.
        If ``return_b_direct`` is True, returns a 3-tuple
        ``(a_lm, b_direct, theta_grid)`` where ``b_direct`` has shape
        ``(N_k, n_theta)`` complex128 and ``theta_grid`` is the angular
        quadrature grid of shape ``(n_theta,)`` in radians on ``[0, pi]``.
        If ``return_theta_w`` is also True, returns a 4-tuple
        ``(a_lm, b_direct, theta_grid, theta_w)`` with ``theta_w`` the
        quadrature weight array of shape ``(n_theta,)`` described above.

    Verification:
        Verified against a CPU brute-force reference that evaluates
        ``b(k, theta_j)`` at each angle independently (no analytic angular
        reduction) and projects via ``np.trapezoid``; the two paths must
        agree to complex rel-L2 <= 1e-10.
    """
    if precision not in ("c128", "c64"):
        raise ValueError(f"precision must be 'c128' or 'c64', got {precision!r}")
    # complex64 GEMM operands are only worthwhile on the GPU (cuBLAS cgemm);
    # on the numpy path the matmul stays complex128 (no cgemm benefit and the
    # numpy fallback's cost is temp allocation, not the BLAS call).
    _gemm_c64 = (precision == "c64") and (xp is not np)
    # c64 phase weights are written directly in complex64 by the batched
    # phase kernel, running the theta-batched GEMM path with no c128
    # intermediate, no per-theta loop, and no cast pass.
    _c64_direct = _gemm_c64

    # ── Load surface buffer ─────────────────────────────────────────────
    with h5py.File(buffer_path, "r") as f:
        time_slice = slice(None) if time_count is None else slice(0, int(time_count))
        surface_psi_np = f["surface_psi"][:, time_slice]  # (lmax+1, N_t), reduced
        surface_dpsi_np = f["surface_dpsi"][:, time_slice]  # (lmax+1, N_t)
        lmax_buf = int(f.attrs.get("lmax", surface_psi_np.shape[0] - 1))
        wf_form = f.attrs.get("wavefunction_form", "reduced")
    assert (
        wf_form == "reduced"
    ), f"Expected wavefunction_form='reduced', got '{wf_form}'."
    lmax = min(lmax, lmax_buf)
    L = lmax + 1
    n_i2 = L  # scheme-1 cross-channels use I_2[l] (l in [0, L-1]) and
    # I_2[l+1] only for l in [0, L-2], so I_2 up to index L-1 suffices.

    # ── Transfer to device, build window ───────────────────────────────
    phi_xp = xp.asarray(surface_psi_np[:n_i2, :])
    dphi_xp = xp.asarray(surface_dpsi_np[:L, :])
    A_xp = xp.asarray(np.asarray(A_t))
    alpha_xp = xp.asarray(np.asarray(alpha_t))
    t_xp = xp.asarray(np.asarray(surface_t))
    T = float(np.asarray(surface_t)[-1])
    win_xp = half_hanning(t_xp, T, xp=xp) if apply_half_hanning else xp.ones_like(t_xp)

    k_np = np.asarray(k_arr, dtype=np.float64)
    N_k = k_np.size
    N_t = t_xp.size

    # ── Angular quadrature: Gauss-Legendre in x = cos(theta) ───────────
    # The projection a_l(k) = 2pi ∫_0^pi b(k,θ) Y_{l,m}(θ) sinθ dθ becomes,
    # under x = cosθ, 2pi ∫_{-1}^{1} b·Y_{l,m} dx — a polynomial of degree
    # ≤ 2·lmax+1 in x, which Gauss-Legendre with N = lmax+2 nodes integrates
    # EXACTLY (alias-free at any lmax, unlike a uniform-θ trapezoid rule).
    # `n_theta` is a *lower bound*; the default auto-scales to lmax+2.
    n_theta_req = int(n_theta)
    n_theta = max(n_theta_req, lmax + 2)
    if n_theta > n_theta_req:
        log.debug(
            "scheme-1 angular projection: auto-scaled Gauss-Legendre nodes "
            "%d -> %d (= lmax+2) for an exact, alias-free projection at lmax=%d.",
            n_theta_req, n_theta, lmax,
        )
    # ── Domain guard (Volkov-phase angular bandwidth) ───────────────────
    # The lmax+2 floor above is exact only for the band-limited Y-channel
    # part of b(k,θ). The Volkov factor exp(i k cosθ α(t)) is NOT
    # band-limited (by Jacobi-Anger it carries Legendre content to degree
    # ~k·α), so the projected integrand needs
    #     N >= lmax + ceil(k_max·max|alpha| / 2) + 2
    # Gauss-Legendre nodes to stay alias-free. Auto-scale to this bound;
    # set GPU_TDSE_SCHEME1_ALLOW_UNDERTHETA=1 to keep the requested node
    # count instead.
    _k_abs_max = float(np.max(np.abs(k_np))) if k_np.size else 0.0
    _alpha_abs_max = float(xp.max(xp.abs(alpha_xp))) if N_t else 0.0
    _kalpha_max = _k_abs_max * _alpha_abs_max
    n_theta_band = lmax + int(math.ceil(0.5 * _kalpha_max)) + 2
    if n_theta < n_theta_band:
        _allow_undertheta = os.environ.get(
            "GPU_TDSE_SCHEME1_ALLOW_UNDERTHETA", "0"
        ) not in ("0", "", "false", "False")
        if _allow_undertheta:
            log.warning(
                "scheme-1 GL projection under-resolved (override): n_theta=%d "
                "< %d = lmax + ceil(k_max*max|alpha|/2) + 2 (lmax=%d, "
                "k_max=%.4g, max|alpha|=%.4g, k_max*max|alpha|=%.0f). The "
                "Volkov factor exp(i k cos(theta) alpha) carries Legendre "
                "content to degree ~k*alpha, so the a_l projection will alias "
                "it into low-l channels. Proceeding because "
                "GPU_TDSE_SCHEME1_ALLOW_UNDERTHETA=1.",
                n_theta, n_theta_band, lmax,
                _k_abs_max, _alpha_abs_max, _kalpha_max,
            )
        else:
            log.warning(
                "scheme-1 angular projection: auto-scaled Gauss-Legendre "
                "nodes %d -> %d (= lmax + ceil(k_max*max|alpha|/2) + 2; "
                "lmax=%d, k_max=%.4g, max|alpha|=%.4g, k_max*max|alpha|=%.0f) "
                "so the exp(i k cos(theta) alpha) Volkov bandwidth does not "
                "alias the a_l projection. Set "
                "GPU_TDSE_SCHEME1_ALLOW_UNDERTHETA=1 to keep the requested "
                "node count instead.",
                n_theta, n_theta_band, lmax,
                _k_abs_max, _alpha_abs_max, _kalpha_max,
            )
            n_theta = n_theta_band
    x_gl, w_gl = cached_roots_legendre(n_theta)
    # arccos maps ascending x∈[-1,1] to descending θ; flip to ascending θ on
    # [0, pi] so theta_grid is monotone for downstream consumers / plotting.
    theta_np = np.ascontiguousarray(np.arccos(x_gl)[::-1])
    # Solid-angle quadrature weight: 2pi * w_gl. The sinθ Jacobian is absorbed
    # by the x=cosθ substitution (∫ f(θ) sinθ dθ = ∫ f dx), so there is NO
    # explicit sinθ factor here (cf. the old 2pi·sinθ·trap_w).
    q_th_np = np.ascontiguousarray((2.0 * np.pi) * w_gl[::-1])
    # Spherical-harmonic basis on the SAME device as the solve: y_lm_phi0 with
    # xp=cupy runs the fused GPU recurrence (_ylm_gpu), so the (n_theta, lmax+2)
    # basis is built on-device with no host scipy/numpy round-trip.
    Y_full_xp = y_lm_phi0(lmax + 1, m, theta_np, xp=xp)  # (n_theta, lmax+2)

    # ── Explicit theta_grid override (directional b(k,θ) only) ──────────
    # When the caller supplies explicit polar angles, replace the GL grid
    # with those angles, zero the quadrature weights (so a_lm returns
    # zeros), and force b_direct collection. b(k,θ) is band-limited to
    # lmax, so it is exact at any θ regardless of node count.
    if theta_grid is not None:
        theta_np = np.ascontiguousarray(
            np.asarray(theta_grid, dtype=np.float64).ravel()
        )
        n_theta = int(theta_np.size)
        q_th_np = np.zeros(n_theta, dtype=np.float64)
        return_b_direct = True
        Y_full_xp = y_lm_phi0(lmax + 1, m, theta_np, xp=xp)

    # ── Precompute spherical Bessel and c_{l,m} (on device when xp=cupy) ─
    # Shared helper returns dj_l/d(kR); scheme-1 needs ∂_R j_l(kR) = k * dj/d(kR).
    # j_deriv = -k j_{l+1}(kR) + (l/R) j_l(kR); matches qprop scheme-1 alg.
    # spherical_bessel_ladder(..., xp=cupy) runs the Miller-recurrence RawKernel
    # so the (N_k, L) Bessel tables stay on-device (no host scipy round-trip).
    k_xp = xp.asarray(k_np)
    jl_xp, jlp1_xp, dj_dz_xp = spherical_bessel_ladder(k_xp, R_l, L, xp=xp)
    j_deriv_xp = k_xp[:, None] * dj_dz_xp
    ell_np = np.arange(L)
    c_arr_np = np.zeros(L, dtype=np.float64)
    m_abs = abs(int(m))
    for l in range(m_abs, L):
        c_arr_np[l] = np.sqrt(((l + 1) ** 2 - m_abs**2) / ((2 * l + 1) * (2 * l + 3)))
    pref_l_np = (-1j) ** (ell_np + 1)  # (-i)^(l+1)
    R_over_sqrt2pi = R_l / np.sqrt(2.0 * np.pi)

    # ── Accumulator: a_l(k) — built directly as Y-weighted theta sum ───
    # a_l(k) = Σ_j q_th_np[j] * b(k, theta_j) * Y_{l,m}(theta_j), where
    # b(k, theta_j) folds kin_l + cross1 + cross2 against Y_{l,m} on the
    # fly (avoids materialising b(k, theta) of shape (N_k, n_theta)).

    win_dt_xp = win_xp * trapezoid_time_weights(t_xp, xp=xp)
    twoc_xp = xp.asarray(2.0 * c_arr_np)
    twoic_xp = xp.asarray(2j * c_arr_np)
    pref_l_xp = xp.asarray(pref_l_np)
    a_lm_xp = xp.zeros((N_k, L), dtype=xp.complex128)
    # b_direct buffer: allocated only when return_b_direct=True; cost
    # (N_k, n_theta) complex128 is negligible vs. the GEMM working set.
    b_direct_xp = (
        xp.zeros((N_k, int(n_theta)), dtype=xp.complex128)
        if return_b_direct
        else None
    )

    # Y_full_xp rows are device views consumed directly in the loop below
    # (no per-iteration host-device transfer); the numpy path returns host
    # views, equally usable.
    cos_th_xp = xp.asarray(np.cos(theta_np))

    # ── Persistent scratch ──────────────────────────────────────────────
    # Allocate the (chunk_k, N_t) phase / w / wA buffers and the matmul
    # output (I3 / I4 / I2) buffers once, outside the theta×k0 loop;
    # for_chunk narrows the leading axis to the partial-tail width.
    chunk_cap = min(int(chunk_k), N_k)
    if chunk_cap < 1:
        chunk_cap = 1
    gemm_dtype = xp.complex64 if _gemm_c64 else xp.complex128
    # Scheme1Workspace (the per-theta loop's scratch) is constructed AFTER
    # the theta-batch decision below — the default batched path never
    # touches it, avoiding an up-front allocation that would shrink the
    # free-memory reading the theta-batch auto governor takes.

    # Materialize phi_xp[:L, :].T / dphi_xp.T / phi_xp[:n_i2, :].T as
    # C-contiguous buffers once outside the loop. ``xp.matmul(..., out=)``
    # requires a contiguous output and prefers contiguous inputs; the
    # repeated ``.T`` views (Fortran-ordered) would otherwise trigger an
    # internal copy on every iteration.
    #
    # For precision="c64" the surface-data transposes are cast to
    # complex64 once here so the dominant GEMM is a cgemm; the c128
    # transposes are not retained (the kinetic/cross assembly consumes
    # the upcast c128 I2/I3/I4, never phi.T directly).
    phi_T_xp = xp.ascontiguousarray(phi_xp[:L, :].T).astype(
        gemm_dtype, copy=False
    )  # (N_t, L)
    dphi_T_xp = xp.ascontiguousarray(dphi_xp.T).astype(
        gemm_dtype, copy=False
    )  # (N_t, L)
    phi_i2_T_xp = xp.ascontiguousarray(phi_xp[:n_i2, :].T).astype(
        gemm_dtype, copy=False
    )  # (N_t, n_i2)

    # ── Theta sweep ────────────────────────────────────────────────────
    upper_count = max(0, min(L, n_i2 - 1))  # cross2 (Y_{l,m}, I2[l+1]) cap

    # ── Batched-theta path ──────────────────────────────────────────────
    # Batch a block of TB theta values into each GEMM: phi_T / dphi_T /
    # phi_i2_T are theta-independent, so stacking TB thetas into the GEMM's
    # row dimension replaces TB per-theta GEMMs with one, collapsing the
    # per-theta launch overhead. The GL theta-node count is unchanged, so
    # the result is algebraically identical to the per-theta loop (parity
    # rel-L2 <= 1e-12). ``theta_batch=None`` -> memory-aware auto (default);
    # ``theta_batch=1`` forces the legacy per-theta loop; ``>1`` pins the
    # block size. The c64 GEMM path always uses the batched structure; the
    # numpy path always uses the per-theta loop.
    if xp is np or (_gemm_c64 and not _c64_direct):
        TB_cap = 1
    else:
        TB_cap = _resolve_scheme1_theta_batch(
            xp, theta_batch, n_theta, chunk_cap, N_t, L, n_i2
        )
    _use_theta_batch = TB_cap > 1
    if _use_theta_batch:
        from gpu_tdse.postpass._phase_kernel import (
            scheme1_phase_window_batched_apply,
        )

        cos_all_xp = xp.asarray(np.cos(theta_np), dtype=xp.float64)
        q_all_xp = xp.asarray(np.asarray(q_th_np, dtype=np.float64))
        # Flat (TB*chunk, N_t) phase buffers so partial tails stay
        # contiguous; on the direct-c64 path these are complex64 (the phase
        # kernel writes float directly and GEMMs run cgemm, then the
        # epilogue upcasts the small I tensors back to complex128).
        w_batch = xp.empty((TB_cap * chunk_cap, N_t), dtype=gemm_dtype)
        wA_batch = xp.empty((TB_cap * chunk_cap, N_t), dtype=gemm_dtype)
        I3_batch = xp.empty((TB_cap * chunk_cap, L), dtype=gemm_dtype)
        I4_batch = xp.empty((TB_cap * chunk_cap, L), dtype=gemm_dtype)
        I2_batch = xp.empty((TB_cap * chunk_cap, n_i2), dtype=gemm_dtype)
        for th0 in range(0, n_theta, TB_cap):
            th1 = min(th0 + TB_cap, n_theta)
            TB = th1 - th0
            cos_blk = cos_all_xp[th0:th1]                 # (TB,)
            q_blk = q_all_xp[th0:th1]                      # (TB,)
            Y_inner_blk = Y_full_xp[th0:th1, :L]           # (TB, L)
            Y_upper_blk = Y_full_xp[th0:th1, 1 : L + 1]    # (TB, L)
            for k0 in range(0, N_k, int(chunk_k)):
                k1 = min(k0 + int(chunk_k), N_k)
                B = k1 - k0
                nrow = TB * B
                w3 = w_batch[:nrow].reshape(TB, B, N_t)
                wA3 = wA_batch[:nrow].reshape(TB, B, N_t)
                scheme1_phase_window_batched_apply(
                    w3, wA3,
                    xp.ascontiguousarray(k_xp[k0:k1]),
                    t_xp, alpha_xp, win_dt_xp, A_xp, cos_blk,
                )
                w2 = w_batch[:nrow]
                wA2 = wA_batch[:nrow]
                I3v = I3_batch[:nrow]
                I4v = I4_batch[:nrow]
                I2v = I2_batch[:nrow]
                xp.matmul(w2, phi_T_xp, out=I3v)
                xp.matmul(w2, dphi_T_xp, out=I4v)
                xp.matmul(wA2, phi_i2_T_xp, out=I2v)
                I3b = I3v.reshape(TB, B, L)
                I4b = I4v.reshape(TB, B, L)
                I2b = I2v.reshape(TB, B, n_i2)
                jl_c = jl_xp[k0:k1, :][None]               # (1, B, L)
                jlp1_c = jlp1_xp[k0:k1, :][None]
                jderiv_c = j_deriv_xp[k0:k1, :][None]
                b_kth = _scheme1_batched_tile_epilogue(
                    xp, I3b, I4b, I2b, jl_c, jlp1_c, jderiv_c,
                    twoc_xp, twoic_xp, pref_l_xp,
                    Y_inner_blk, Y_upper_blk,
                    R_l, R_over_sqrt2pi, upper_count,
                )                                          # (TB, B)
                if b_direct_xp is not None:
                    b_direct_xp[k0:k1, th0:th1] = b_kth.T
                # a_lm[k, l'] += sum_theta q_theta b(k,theta) Y_{l',m}(theta)
                qb = q_blk[:, None] * b_kth                       # (TB, B)
                a_lm_xp[k0:k1, :] += xp.einsum("tb,tl->bl", qb, Y_inner_blk)

    if not _use_theta_batch:
        ws = Scheme1Workspace(
            xp, chunk_k=chunk_cap, N_t=N_t, L=L, n_i2=n_i2,
            gemm_dtype=gemm_dtype,
        )
    for j_th in range(n_theta):
        if _use_theta_batch:
            break
        q_th = q_th_np[j_th]
        # At theta=0/pi the quadrature weight is zero (sin(theta)=0), so the
        # a_lm projection contributes nothing there; but b(k, theta) is
        # still well-defined at those endpoints and return_b_direct=True
        # needs them. So only skip the loop body when b_direct is not being
        # collected.
        skip_projection = q_th == 0.0
        if skip_projection and b_direct_xp is None:
            continue
        cos_th = float(np.cos(theta_np[j_th]))
        Y_inner_xp = Y_full_xp[j_th, :L]  # device view — no H2D
        Y_upper_xp = Y_full_xp[j_th, 1 : L + 1]  # device view — no H2D

        for k0 in range(0, N_k, int(chunk_k)):
            k1 = min(k0 + int(chunk_k), N_k)
            B = k1 - k0
            (
                phase_v,
                w_v,
                wA_v,
                I3_v,
                I4_v,
                I2_v,
                kin_l_v,
                cross1_l_v,
                cross2_l_v,
                b_l_v,
            ) = ws.for_chunk(B)
            k_chunk_xp = k_xp[k0:k1]
            # phase = 0.5 k² t  +  (k cos θ) α(t).
            # On the CuPy path, fuse phase build + window + dipole into
            # a single device pass via scheme1_phase_window_apply — the
            # ``phase`` intermediate never materialises in DRAM. On the
            # numpy path, keep the original three-line broadcast since
            # the cost there is dominated by NumPy temp allocation, not
            # bandwidth.
            if xp is np:
                xp.multiply(
                    0.5 * (k_chunk_xp**2)[:, None],
                    t_xp[None, :],
                    out=phase_v,
                )
                phase_v += (k_chunk_xp * cos_th)[:, None] * alpha_xp[None, :]
                # w  = exp(i phase) * win_dt
                xp.multiply(xp.exp(1j * phase_v), win_dt_xp[None, :], out=w_v)
                # wA = w * A
                xp.multiply(w_v, A_xp[None, :], out=wA_v)
            else:
                from gpu_tdse.postpass._phase_kernel import (
                    scheme1_phase_window_apply,
                )

                # k_xp[k0:k1] is a contiguous 1-D slice; ``ascontiguousarray``
                # is a no-op safety guard.
                scheme1_phase_window_apply(
                    w_v,
                    wA_v,
                    xp.ascontiguousarray(k_chunk_xp),
                    t_xp,
                    alpha_xp,
                    win_dt_xp,
                    A_xp,
                    float(cos_th),
                )

            # Three GEMMs with persistent output. These dominate the cost
            # (~98% cuBLAS zgemm). For precision="c64" cast the c128 w / wA
            # phase factors into c64 scratch, run cgemm into c64 outputs,
            # then upcast the I2/I3/I4 results to complex128 so all
            # downstream assembly is unchanged.
            if _gemm_c64:
                (
                    w_c64_v,
                    wA_c64_v,
                    I3_c128_v,
                    I4_c128_v,
                    I2_c128_v,
                ) = ws.gemm_scratch_for_chunk(B)
                w_c64_v[...] = w_v
                wA_c64_v[...] = wA_v
                xp.matmul(w_c64_v, phi_T_xp, out=I3_v)
                xp.matmul(w_c64_v, dphi_T_xp, out=I4_v)
                xp.matmul(wA_c64_v, phi_i2_T_xp, out=I2_v)
                # Upcast c64 GEMM outputs back to complex128 for the
                # double-precision kinetic / cross assembly below.
                I3_c128_v[...] = I3_v
                I4_c128_v[...] = I4_v
                I2_c128_v[...] = I2_v
                I3_v, I4_v, I2_v = I3_c128_v, I4_c128_v, I2_c128_v
            else:
                xp.matmul(w_v, phi_T_xp, out=I3_v)
                xp.matmul(w_v, dphi_T_xp, out=I4_v)
                xp.matmul(wA_v, phi_i2_T_xp, out=I2_v)

            jl_c = jl_xp[k0:k1, :]
            jlp1_c = jlp1_xp[k0:k1, :]
            jderiv_c = j_deriv_xp[k0:k1, :]
            # Kinetic: shape (nk_c, L). Write into workspace view via [:].
            kin_l_v[...] = jl_c * (I4_v - I3_v / R_l) - jderiv_c * I3_v
            # cross1 (Y_{l+1,m}): 2 c_l j_{l+1} I_2[l], all l in [0, L)
            cross1_l_v[...] = twoc_xp[None, :] * jlp1_c * I2_v[:, :L]
            # cross2 (Y_{l,m}):   2i c_l j_l   I_2[l+1], zero at l = L-1
            if upper_count:
                cross2_l_v[:, :upper_count] = (
                    twoic_xp[:upper_count][None, :]
                    * jl_c[:, :upper_count]
                    * I2_v[:, 1 : upper_count + 1]
                )
                if upper_count < L:
                    cross2_l_v[:, upper_count:].fill(0)
            else:
                cross2_l_v.fill(0)
            # Partial-l contributions to b at theta_j: (nk_c, L)
            b_l_v[...] = pref_l_xp[None, :] * (
                (kin_l_v + cross2_l_v) * Y_inner_xp[None, :]
                + cross1_l_v * Y_upper_xp[None, :]
            )
            # b(k, theta_j) = R/sqrt(2pi) * sum_l b_l[k, l]
            b_kth = R_over_sqrt2pi * xp.sum(b_l_v, axis=1)  # (nk_c,)
            # Capture the un-projected directional amplitude for every
            # theta_j, including the q_th=0 endpoints.
            if b_direct_xp is not None:
                b_direct_xp[k0:k1, j_th] = b_kth
            # Projection: a_lprime(k) += b(k, theta_j) Y_{l',m}(theta_j) q_th
            # Skip at endpoints where the quadrature weight is zero.
            if not skip_projection:
                a_lm_xp[k0:k1, :] += q_th * b_kth[:, None] * Y_inner_xp[None, :]

    if xp is np:
        if return_b_direct:
            if return_theta_w:
                return a_lm_xp, b_direct_xp, theta_np, q_th_np
            return a_lm_xp, b_direct_xp, theta_np
        return a_lm_xp
    import cupy as cp

    if return_b_direct:
        if return_theta_w:
            return cp.asnumpy(a_lm_xp), cp.asnumpy(b_direct_xp), theta_np, q_th_np
        return cp.asnumpy(a_lm_xp), cp.asnumpy(b_direct_xp), theta_np
    return cp.asnumpy(a_lm_xp)


# ─── Scheme-1 elliptical (xy-plane) — directional b(k, theta, phi) ──────────
#
# Mosert-Bauer 2016 Eq. 29 generalised to an elliptical (xy-plane) field.
# The amplitude is DIRECTIONAL: the Volkov phase
#
#     Phi(t; k, theta, phi) = 1/2 k^2 t + k sin(theta) [cos(phi) alpha_x(t)
#                                                       + sin(phi) alpha_y(t)]
#
# keeps the exact (theta, phi) dependence INSIDE the time integral, so the
# routine returns b(k, theta, phi) of shape (N_k, N_theta, N_phi) directly —
# NOT a (N_k, NLM) partial-wave collapse.
#
# Per-channel directional amplitude (A_z = 0 for the xy-plane, so the
# F_2 / c-term Delta-m=0 group of the full Eq. 29 is dropped):
#
#   a_{lm}(k,theta,phi) = [R_I (-i)^{l+1} / sqrt(2 pi)] * {
#         j_l(kR_I) [ I_{4,lm} - ((l+1)/R_I) I_{3,lm} ] + k j_{l+1}(kR_I) I_{3,lm}
#       + i sqrt(2) j_l(kR_I) [ -( b_lm   I_{0,l-1,m-1} - d_{l,-m} I_{0,l+1,m-1} )
#                               +( b_{l,-m} I_{1,l-1,m+1} - d_lm    I_{1,l+1,m+1} ) ]
#   }
#   b(k,theta,phi) = sum_{lm} a_{lm}(k,theta,phi) Y_{lm}(theta,phi)
#
# Time integrals (F_0 = Atilde* = A_x - i A_y, F_1 = Atilde = A_x + i A_y,
# F_3 = 1; phi_lm = reduced surface value, dphi_lm = reduced radial derivative):
#
#   I_{i,lm}(k,theta,phi) = int_0^T e^{i Phi(t)} F_i(t) phi_lm(R_I, t) dt  (i=0,1,3)
#   I_{4,lm}(k,theta,phi) = int_0^T e^{i Phi(t)} dphi_lm|_{R_I} dt
#
# The t-SURFF coefficient namespace (Mosert-Bauer Eqs. 24-25) is defined
# LOCALLY below — numerically different from the propagator prop_*
# coefficients in hamiltonian_elliptical.py, so do NOT import basis.b_lm /
# basis.d_lm here.


