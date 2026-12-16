"""Elliptical (xy-plane) scheme-1 directional t-SURFF amplitude."""

from __future__ import annotations
import logging
import math
import os
import numpy as np
import h5py
from gpu_tdse.basis import y_lm_phi0
from gpu_tdse.postpass._postpass_common import spherical_bessel_ladder, trapezoid_time_weights

from gpu_tdse.postpass.tsurff.clebsch import _tsurff_b_lm_vec, _tsurff_d_lm_vec
from gpu_tdse.postpass.tsurff.linear import half_hanning

log = logging.getLogger(__name__)

# Per-tile element cap for the direction-batched GEMM — a memory/perf tuning
# knob only; every tile size gives a bit-identical result (see
# _resolve_dir_chunk below).
_DIR_CHUNK_ELEMS = 192_000_000
# Fraction of *currently free* VRAM the direction tile may claim, on top of
# the element cap.
_DIR_CHUNK_BUDGET = float(os.environ.get("GPU_TDSE_TSURFF_DIR_BUDGET", "0.25"))


def _resolve_dir_chunk(xp, chunk, nt_s, NLM, nlm_work, N_dir, *, log_once=False):
    """Directions per batched-GEMM tile.

    ``nd`` never changes the result -- the per-direction writes into
    ``b_flat`` are disjoint and no reduction crosses a tile boundary -- so
    this is purely a memory/perf knob and every tiling is bit-identical.

    Two bounds, both upper:

    * ``_DIR_CHUNK_ELEMS`` on the ``(nd, B, nt_s)`` phase tile and on the
      ``(nd, B, NLM)`` time-integral tensors. The I-tensors are NLM-sized
      (independent of slab length), so a short ragged last slab must not grow
      ``nd`` to all directions.
    * free VRAM: the tile's transient working set is
      ``~16 * nd * chunk * (nt_s + nlm_work*NLM)`` bytes.

    ``GPU_TDSE_TSURFF_DIR_CHUNK`` pins ``nd`` (benchmark hook);
    ``GPU_TDSE_TSURFF_DIR_BUDGET`` overrides the free-VRAM fraction.
    """
    pin = os.environ.get("GPU_TDSE_TSURFF_DIR_CHUNK")
    if pin:
        return max(1, min(int(pin), int(N_dir)))
    nd = min(
        _DIR_CHUNK_ELEMS // max(1, chunk * nt_s),
        _DIR_CHUNK_ELEMS // max(1, chunk * NLM),
        int(N_dir),
    )
    per_dir = 16.0 * max(1, chunk) * (nt_s + nlm_work * NLM)
    why = "element cap"
    if xp is not np:
        free_b, _ = xp.cuda.Device().mem_info
        nd_mem = int(_DIR_CHUNK_BUDGET * float(free_b) / per_dir)
        if nd_mem < nd:
            nd, why = nd_mem, f"{_DIR_CHUNK_BUDGET:.0%} of {free_b / 1e9:.2f} GB free"
        elif nd == int(N_dir):
            why = "all directions fit"
    nd = max(1, int(nd))
    if log_once:
        print(
            f"[tsurff-ell] dir-chunk {nd}/{N_dir} directions per GEMM tile "
            f"({(N_dir + nd - 1) // nd} tiles, {nd * per_dir / 1e9:.2f} GB "
            f"working set); bound by {why}",
            flush=True,
        )
    return nd


def tsurff_amplitude_elliptical_scheme1(
    buffer_path,
    pulse,
    k_grid,
    theta_grid,
    phi_grid,
    lmax: int,
    *,
    alpha_x_t,
    alpha_y_t,
    A_x_t=None,
    A_y_t=None,
    surface_t=None,
    R_l: float | None = None,
    xp=np,
    apply_half_hanning: bool = True,
    chunk_k: int = 256,
    time_count: int | None = None,
    l_min: int = 0,
    l_max: int | None = None,
    l_max_bands: list | None = None,
    chunk_t: int | None = None,
    precision: str = "c128",
    direction_batch: bool = True,
):
    """Directional t-SURFF amplitude ``b(k, theta, phi)`` for an xy-plane
    elliptical field (Mosert-Bauer Eq. 29).

    ``l_min`` (default 0) restricts the spherical-harmonic expansion to
    angular momenta ``l >= l_min``: the surface partial waves
    ``psi_l(R_l, t)`` / ``dpsi_l(R_l, t)`` with ``l < l_min`` are zeroed
    before the amplitude is assembled, so neither the diagonal kinetic term
    nor the helical ``Delta m = +/-1`` cross-coupling carries any low-``l``
    population. This reproduces the Maxwell et al. 2021 (Faraday Discuss.
    228, 394) Fig. 2 / RMT+Qprop convention of "limiting the spherical
    harmonic expansion to ``l > 3``" to suppress the low-``l`` population
    that arises from resonant intermediate excited states (absent in the
    bare SFA vortex model). Set ``l_min=4`` for the Maxwell ``l > 3`` cut.

    The returned object is the DIRECTIONAL amplitude on the
    ``(k, theta, phi)`` product grid — shape ``(N_k, N_theta, N_phi)``,
    complex128. PMD is ``|b|^2`` directly — this routine must NOT collapse to
    ``(N_k, NLM)`` Y_lm coefficients.

    Args:
        buffer_path: Path to the elliptical HDF5 surface buffer written by
            :class:`gpu_tdse.recorder_elliptical.EllipticalSurfaceRecorder`
            (datasets ``surface_psi`` / ``surface_dpsi`` of shape
            ``(NLM, N_t)``, ``lm_table`` of shape ``(NLM, 2)``).
        pulse: Unused placeholder for API symmetry with the linear path; the
            field is taken from the stored ``A_x_t`` / ``A_y_t`` /
            ``alpha_x_t`` / ``alpha_y_t``. May be ``None``.
        k_grid: Momentum grid, shape ``(N_k,)`` (a.u.).
        theta_grid: Polar angle grid, shape ``(N_theta,)`` (radians, [0, pi]).
        phi_grid: Azimuthal angle grid, shape ``(N_phi,)`` (radians, [0, 2pi)).
        lmax: Maximum angular momentum (channel triangle ``NLM=(lmax+1)**2``).
        alpha_x_t: Stored ``alpha_x(t)=int_0^t A_x dt'``, shape ``(N_t,)`` —
            use the stored cumulative integral, do NOT re-integrate ``A``.
        alpha_y_t: Stored ``alpha_y(t)``, shape ``(N_t,)``.
        A_x_t: ``A_x(t)`` samples, shape ``(N_t,)``. If ``None``, read from
            the buffer's ``A_x_t`` dataset.
        A_y_t: ``A_y(t)`` samples. If ``None``, read from the buffer.
        surface_t: Sample times, shape ``(N_t,)``. If ``None``, read from the
            buffer's ``surface_t`` dataset.
        R_l: Surface radius. If ``None``, read from the buffer attr ``R_l``.
        xp: Array module — ``cupy`` for GPU (production) or ``numpy``.
        apply_half_hanning: Apply the Mosert-Bauer half-Hanning tail window.
        chunk_k: GPU k-tiling chunk size.
        time_count: Optional cap on the number of leading time samples used.
        chunk_t: Optional N_t (time-axis) slab size for the assembler. When
            ``None`` or ``>= N_t``, the four ``(N_t, NLM)`` transposes are
            built in one pass (bit-identical to the original code). When
            ``chunk_t < N_t`` they are built and consumed one ``[t0:t1]``
            slab at a time, accumulating into the same ``b`` arrays (exact up
            to reduction order ~1e-13 rel), keeping peak VRAM at the slab
            footprint ``4 x NLM x chunk_t x 16 B`` instead of the full
            ``4 x NLM x N_t x 16 B`` transpose block — needed for large
            ``N_t`` runs that would OOM the single-pass build.
        precision: ``"c128"`` (default) or ``"c64"``. Like the linear
            :func:`tsurff_amplitude_scheme1`, the amplitude is dominated by the
            four cuBLAS ``zgemm`` calls on complex128 operands
            (``w @ {phi_T, dphi_T, phiA_T, phiAc_T}``). With ``precision="c64"``
            those GEMMs run in complex64 (``cgemm``): the four ``(N_t, NLM)``
            surface transposes and the per-tile Volkov weight ``w`` are cast to
            complex64 for the matmul, the four I0/I1/I3/I4 products are upcast
            back to complex128, and every downstream operation (the kinetic /
            helical assembly, the ``Y_{lm}`` contraction, the returned ``b``)
            is unchanged. The c64 cast also halves the transpose footprint (a
            bonus for the ``chunk_t`` / THz path). ``precision="c128"`` is
            byte-for-byte identical to the prior path; c64 only diverges on the
            GPU (the numpy path stays complex128 — no cgemm benefit there).

    Returns:
        b: ndarray, shape ``(N_k, N_theta, N_phi)``, complex128 (host numpy
        array; values computed on ``xp`` and copied back when ``xp=cupy``).
    """
    if precision not in ("c128", "c64"):
        raise ValueError(f"precision must be 'c128' or 'c64', got {precision!r}")
    # complex64 GEMM operands are only worthwhile on the GPU (cuBLAS cgemm); on
    # the numpy path the matmul stays complex128 (no cgemm benefit), matching
    # the linear scheme-1 path.
    _gemm_c64 = (precision == "c64") and (xp is not np)
    # ── Load surface buffer ─────────────────────────────────────────────
    # When chunk_t is set on the GPU path, stream surface_psi/dpsi from disk
    # straight into VRAM in time-slabs (below) instead of materialising the full
    # (NLM, N_t) host arrays — bounds host RAM to one slab. Byte-identical result.
    _stream_to_vram = (chunk_t is not None) and (xp is not np)
    with h5py.File(buffer_path, "r") as f:
        time_slice = slice(None) if time_count is None else slice(0, int(time_count))
        _psi_shape = f["surface_psi"].shape
        _N_t_buf = int(_psi_shape[1] if time_count is None
                       else min(int(time_count), _psi_shape[1]))
        if _stream_to_vram:
            surface_psi_np = None
            surface_dpsi_np = None
        else:
            surface_psi_np = f["surface_psi"][:, time_slice]  # (NLM, N_t), reduced
            surface_dpsi_np = f["surface_dpsi"][:, time_slice]  # (NLM, N_t)
        lm_table_buf = np.asarray(f["lm_table"][...], dtype=np.int64)  # (NLM, 2)
        lmax_buf = int(f.attrs.get("lmax", int(math.isqrt(_psi_shape[0])) - 1))
        wf_form = f.attrs.get("wavefunction_form", "reduced")
        if R_l is None:
            R_l = float(f.attrs.get("R_l", 100.0))
        if A_x_t is None:
            A_x_t = np.asarray(f["A_x_t"][time_slice], dtype=np.float64)
        if A_y_t is None:
            A_y_t = np.asarray(f["A_y_t"][time_slice], dtype=np.float64)
        if surface_t is None:
            surface_t = np.asarray(f["surface_t"][time_slice], dtype=np.float64)
    assert (
        wf_form == "reduced"
    ), f"Expected wavefunction_form='reduced', got '{wf_form}'."

    lmax = min(int(lmax), int(lmax_buf))
    L = lmax + 1
    from gpu_tdse.lm_index import lm_idx, nlm_total

    NLM = nlm_total(lmax)

    # ── Transfer to device, build window ───────────────────────────────
    N_t_loaded = _N_t_buf

    def _align_component(arr, name: str, *, default_zero: bool = False):
        if arr is None:
            if default_zero:
                return np.zeros(N_t_loaded, dtype=np.float64)
            raise ValueError(f"{name} is required")
        out = np.asarray(arr, dtype=np.float64)
        if out.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {out.shape}")
        if out.size != N_t_loaded:
            if time_count is not None and out.size >= N_t_loaded:
                out = out[:N_t_loaded]
            else:
                raise ValueError(
                    f"{name} length {out.size} incompatible with surface buffer "
                    f"time count {N_t_loaded}"
                )
        return out

    surface_t = _align_component(surface_t, "surface_t")
    alpha_x_t = _align_component(alpha_x_t, "alpha_x_t")
    alpha_y_t = _align_component(alpha_y_t, "alpha_y_t")
    A_x_t = _align_component(A_x_t, "A_x_t")
    A_y_t = _align_component(A_y_t, "A_y_t")

    if _stream_to_vram:
        # slab-fill VRAM from disk; host peak = one (NLM, chunk_t) slab, not full N_t
        phi_xp = xp.empty((NLM, N_t_loaded), dtype=xp.complex128)
        dphi_xp = xp.empty((NLM, N_t_loaded), dtype=xp.complex128)
        _ct = int(chunk_t)
        with h5py.File(buffer_path, "r") as _f:
            _pds, _dds = _f["surface_psi"], _f["surface_dpsi"]
            for _t0 in range(0, N_t_loaded, _ct):
                _t1 = min(_t0 + _ct, N_t_loaded)
                phi_xp[:, _t0:_t1] = xp.asarray(_pds[:NLM, _t0:_t1])
                dphi_xp[:, _t0:_t1] = xp.asarray(_dds[:NLM, _t0:_t1])
    else:
        phi_xp = xp.asarray(surface_psi_np[:NLM, :])  # (NLM, N_t)
        dphi_xp = xp.asarray(surface_dpsi_np[:NLM, :])  # (NLM, N_t)
    if (int(l_min) > 0 or l_max is not None) and l_max_bands is None:
        # Zero the surface partial waves outside [l_min, l_max] so the assembled
        # amplitude (kinetic + helical cross-coupling) carries only that band.
        # l_max=None means no upper bound (the pure l>=l_min high-pass);
        # setting l_min=l_max=l isolates a single angular-momentum channel.
        l_of_chan = np.array(
            [int(math.isqrt(idx)) for idx in range(NLM)], dtype=np.int64
        )
        band = l_of_chan >= int(l_min)
        if l_max is not None:
            band = band & (l_of_chan <= int(l_max))
        keep = xp.asarray(band.astype(np.float64))[:, None]
        phi_xp = phi_xp * keep
        dphi_xp = dphi_xp * keep
    t_xp = xp.asarray(surface_t)
    ax_xp = xp.asarray(alpha_x_t)
    ay_xp = xp.asarray(alpha_y_t)
    # Atilde = A_x + i A_y; F_1 = Atilde, F_0 = Atilde* = A_x - i A_y.
    Atilde_xp = xp.asarray(A_x_t.astype(np.complex128) + 1j * A_y_t.astype(np.complex128))

    T = float(surface_t[-1])
    win_xp = half_hanning(t_xp, T, xp=xp) if apply_half_hanning else xp.ones_like(t_xp)
    win_dt_xp = win_xp * trapezoid_time_weights(t_xp, xp=xp)

    k_np = np.asarray(k_grid, dtype=np.float64)
    th_np = np.asarray(theta_grid, dtype=np.float64)
    ph_np = np.asarray(phi_grid, dtype=np.float64)
    N_k = k_np.size
    N_th = th_np.size
    N_ph = ph_np.size
    N_t = surface_t.size
    k_xp = xp.asarray(k_np)

    # ── Spherical Bessel ladder and (-i)^{l+1} prefactor ───────────────
    jl_xp, jlp1_xp, dj_dz_xp = spherical_bessel_ladder(k_xp, R_l, L, xp=xp)
    j_deriv_xp = k_xp[:, None] * dj_dz_xp  # k * dj/d(kR); shape (N_k, L)
    ell_np = np.arange(L)
    pref_l_xp = xp.asarray((-1j) ** (ell_np + 1))  # (-i)^{l+1}, shape (L,)
    R_over_sqrt2pi = R_l / np.sqrt(2.0 * np.pi)

    # ── Spherical-harmonic basis Y_{lm}(theta, phi) per |m| strip ───────
    # y_lm_phi0(lmax, |m|, theta) -> P-bar_{l,|m|}(theta), shape (N_th, L).
    # Y_{lm}(theta, phi) = s_m * P-bar_{l,|m|}(theta) * e^{i m phi}, with
    # s_m = 1 (m>=0) or (-1)^|m| (m<0) [Condon-Shortley Y_{l,-|m|} =
    # (-1)^|m| Y_{l,|m|}^* at the angular part].
    Ybar_by_absm = {}
    for ma in range(0, lmax + 1):
        Ybar_by_absm[ma] = y_lm_phi0(lmax, ma, th_np, xp=xp)  # (N_th, L)
    th_dev = xp.asarray(th_np)
    ph_dev = xp.asarray(ph_np)
    sin_th = xp.sin(th_dev)  # (N_th,)
    cos_ph = xp.cos(ph_dev)  # (N_ph,)
    sin_ph = xp.sin(ph_dev)  # (N_ph,)

    # ── Channel coefficient tables (t-SURFF Eqs. 24-25, defined locally) ─
    # For each channel idx=(l,m): kinetic uses (l, m); the F_0/Atilde* group
    # pulls from (l-1, m-1) with +b_{l,m} and (l+1, m-1) with -d_{l,-m};
    # the F_1/Atilde group pulls from (l-1, m+1) with +b_{l,-m} and (l+1, m+1)
    # with -d_{l,m}:
    #   i sqrt(2) j_l [ -(b_lm I0[l-1,m-1] - d_{l,-m} I0[l+1,m-1])
    #                   +(b_{l,-m} I1[l-1,m+1] - d_lm I1[l+1,m+1]) ]
    isqrt2 = 1j * math.sqrt(2.0)

    # Hand the big surface-source arrays (phi_xp/dphi_xp/Atilde_xp, each
    # (NLM, N_t) complex128 — ~8.4 GB combined at lmax=140, N_t≈13k) to the
    # assembler via a mutable holder and drop the caller-frame references
    # immediately. The assembler builds the four C-contiguous (N_t, NLM)
    # transposes once and then frees the sources, so the (NLM,N_t) sources and
    # their (N_t,NLM) transposes do not both stay resident through the entire
    # direction/k loop. Pure allocation-lifetime reshaping — bit-identical.
    src_hold = {"phi_xp": phi_xp, "dphi_xp": dphi_xp, "Atilde_xp": Atilde_xp}
    del phi_xp, dphi_xp, Atilde_xp
    return _elliptical_scheme1_assemble(
        xp=xp,
        N_k=N_k, N_th=N_th, N_ph=N_ph, N_t=N_t, L=L, lmax=lmax, NLM=NLM,
        src_hold=src_hold,
        win_dt_xp=win_dt_xp, t_xp=t_xp, ax_xp=ax_xp, ay_xp=ay_xp,
        k_xp=k_xp,
        jl_xp=jl_xp, jlp1_xp=jlp1_xp, j_deriv_xp=j_deriv_xp,
        pref_l_xp=pref_l_xp, R_over_sqrt2pi=R_over_sqrt2pi, R_l=R_l,
        sin_th=sin_th, cos_ph=cos_ph, sin_ph=sin_ph,
        Ybar_by_absm=Ybar_by_absm, isqrt2=isqrt2,
        chunk_k=chunk_k, lm_idx=lm_idx,
        theta_grid_np=th_np, phi_grid_np=ph_np,
        l_max_bands=l_max_bands,
        chunk_t=chunk_t,
        _gemm_c64=_gemm_c64,
        direction_batch=direction_batch,
    )


def _elliptical_channel_maps(xp, NLM, lmax, lm_idx, pref_l_xp):
    """Build the per-channel (l,m) helical gather indices/weights and the
    (-i)^{l+1} prefactor, shared by the dense and low-rank assemblies.

    Fully vectorised over NLM (no Python per-channel loop): the (l,m) decode is
    ``l = isqrt(idx)``, ``m = idx - l(l+1)`` via array ops, and the four helical
    sources ``(l±1, m±1)`` and their Eq. 24/25 coefficients come from vectorised
    closed forms. At lmax=100 (NLM=10201) this replaces a ~10k-iteration Python
    loop with a handful of array kernels.

    Returns a dict with device arrays: l_idx (NLM,), pref_chan (NLM,),
    and the four safe-gather pairs (g0a,w0a),(g0b,w0b),(g1a,w1a),(g1b,w1b).
    """
    idx = np.arange(NLM, dtype=np.int64)
    l_of = np.sqrt(idx.astype(np.float64)).astype(np.int64)
    # Correct float-sqrt rounding (±1) so l*(l+1)+m packing is exact at large idx.
    l_of = np.where((l_of + 1) * (l_of + 1) <= idx, l_of + 1, l_of)
    l_of = np.where(l_of * l_of > idx, l_of - 1, l_of)
    m_of = idx - l_of * (l_of + 1)

    def _src(lp, mp):
        """Vectorised lm_idx(lp,mp) with the |mp|<=lp<=lmax validity mask; the
        gather index is 0 (safe) where invalid."""
        valid = (lp >= 0) & (lp <= lmax) & (np.abs(mp) <= lp)
        gi = np.where(valid, lp * lp + (lp + mp), 0).astype(np.int64)
        return gi, valid

    s0a, v0a = _src(l_of - 1, m_of - 1)   # F0 (l-1,m-1), coef +b_{l, m}
    s0b, v0b = _src(l_of + 1, m_of - 1)   # F0 (l+1,m-1), coef -d_{l,-m}
    s1a, v1a = _src(l_of - 1, m_of + 1)   # F1 (l-1,m+1), coef +b_{l,-m}
    s1b, v1b = _src(l_of + 1, m_of + 1)   # F1 (l+1,m+1), coef -d_{l, m}
    c0a = _tsurff_b_lm_vec(l_of, m_of)
    c0b = _tsurff_d_lm_vec(l_of, -m_of)
    c1a = _tsurff_b_lm_vec(l_of, -m_of)
    c1b = _tsurff_d_lm_vec(l_of, m_of)

    def _safe(gi, valid, coef):
        coef = np.where(valid, coef, 0.0)
        return xp.asarray(gi), xp.asarray(coef.astype(np.complex128))

    l_idx = xp.asarray(l_of)
    return {
        "l_of": l_of, "m_of": m_of, "l_idx": l_idx,
        "pref_chan": pref_l_xp[l_idx],
        "g0a": _safe(s0a, v0a, c0a), "g0b": _safe(s0b, v0b, c0b),
        "g1a": _safe(s1a, v1a, c1a), "g1b": _safe(s1b, v1b, c1b),
    }


def _elliptical_Y_full(xp, NLM, N_th, N_ph, l_of, m_of, Ybar_by_absm, phi_grid_np):
    """Y_{lm}(theta_j, phi_p) table, shape (N_th, N_ph, NLM) complex128.

    The P-bar columns are gathered in a SINGLE on-device advanced-index op from a
    stacked (|m|, theta, l) tensor — no per-channel ``.get()`` D2H sync (the
    former O(NLM) host-roundtrip hotspot: 10201 syncs at lmax=100). The whole
    table is assembled on-device.
    """
    n_strip = len(Ybar_by_absm)  # = lmax+1, keys 0..lmax, each (N_th, L)
    Ybar_stack = xp.stack([Ybar_by_absm[ma] for ma in range(n_strip)], axis=0)
    ma_of = xp.asarray(np.abs(m_of))         # (NLM,)
    l_idx = xp.asarray(l_of)                  # (NLM,)
    # Ybar_chan[theta, chan] = Ybar_stack[|m|(chan), theta, l(chan)]; the two
    # advanced index arrays put the broadcast (NLM,) axis first -> (NLM, N_th).
    Ybar_chan = Ybar_stack[ma_of, :, l_idx].T   # (N_th, NLM)
    s_m = xp.asarray(np.where(m_of >= 0, 1.0,
                              (-1.0) ** np.abs(m_of)).astype(np.float64))
    eimphi = xp.exp(1j * xp.asarray(phi_grid_np)[:, None]
                    * xp.asarray(m_of)[None, :])     # (N_ph, NLM)
    return (s_m[None, None, :] * Ybar_chan[:, None, :]
            * eimphi[None, :, :])                    # (N_th, N_ph, NLM)


class EllipticalYTiles:
    """Separated angular factors; materialize only the requested directions.

    Direction ordering is theta-major, phi-minor, exactly as Y_full.reshape.
    Keep the multiplication order of the dense reference, including negative m.
    """

    def __init__(self, xp, l_of, m_of, Ybar_by_absm, phi_grid):
        self.xp = xp
        self.n_phi = len(phi_grid)
        stack = xp.stack([Ybar_by_absm[m] for m in range(len(Ybar_by_absm))], axis=0)
        ybar = stack[xp.asarray(np.abs(m_of)), :, xp.asarray(l_of)].T
        signs = xp.asarray(np.where(m_of >= 0, 1.0, (-1.0) ** np.abs(m_of)))
        self.theta = signs[None, :] * ybar
        self.phi = xp.exp(1j * xp.asarray(phi_grid)[:, None]
                          * xp.asarray(m_of)[None, :])

    def tile(self, start, stop):
        d = self.xp.arange(start, stop, dtype=self.xp.int64)
        return self.theta[d // self.n_phi] * self.phi[d % self.n_phi]

    def chunk_size(self, n_directions, n_k, ceiling=16384):
        """Budget both harmonic gathers and projection/phase temporaries."""
        cap = min(int(n_directions), int(ceiling))
        if self.xp is not np:
            free, _ = self.xp.cuda.runtime.memGetInfo()
            per_dir = 48 * self.theta.shape[1] + 64 * int(n_k)
            cap = min(cap, max(1, int(0.1 * free) // max(1, per_dir)))
        return max(1, cap)


def _ell_batched_bands_epilogue(
    xp,
    I0,
    I1,
    I3,
    I4,
    band_keep,
    gather_maps,
    jl_c,
    jd_c,
    Yb,
    pref_chan,
    isqrt2,
    R_l,
    R_over_sqrt2pi,
):
    """Per-band ``(nd, B)`` directional contributions for one
    (direction-chunk, k-chunk) tile from the reshaped time-integral tensors.

    ``I0`` / ``I1`` / ``I3`` / ``I4`` are ``(nd, B, NLM)`` complex128;
    ``jl_c`` / ``jd_c`` are ``(B, NLM)``; ``Yb`` is ``(nd, NLM)``;
    ``gather_maps`` is the four ``(indices, weights)`` pairs from
    :func:`_elliptical_channel_maps`. Pure code motion from the inline band
    loop — byte-identical to the pre-extraction code.
    """
    (g0a, w0a), (g0b, w0b), (g1a, w1a), (g1b, w1b) = gather_maps
    contrs = []
    for km in band_keep:
        i0 = I0 * km; i1 = I1 * km; i3 = I3 * km; i4 = I4 * km
        kin = jl_c[None] * (i4 - i3 / R_l) - jd_c[None] * i3
        group = (-w0a * i0[..., g0a] + w0b * i0[..., g0b]
                 + w1a * i1[..., g1a] - w1b * i1[..., g1b])
        a_lm = pref_chan * (kin + isqrt2 * jl_c[None] * group)
        contrs.append(
            R_over_sqrt2pi * (a_lm * Yb[:, None, :]).sum(-1)   # (nd, B)
        )
    return contrs


def _elliptical_scheme1_assemble(
    *, xp, N_k, N_th, N_ph, N_t, L, lmax, NLM,
    src_hold, win_dt_xp, t_xp, ax_xp, ay_xp, k_xp,
    jl_xp, jlp1_xp, j_deriv_xp, pref_l_xp, R_over_sqrt2pi, R_l,
    sin_th, cos_ph, sin_ph, Ybar_by_absm, isqrt2, chunk_k, lm_idx,
    theta_grid_np, phi_grid_np, l_max_bands=None, chunk_t=None,
    _gemm_c64=False, direction_batch=True,
):
    """Inner assembly loop for :func:`tsurff_amplitude_elliptical_scheme1`.

    ``chunk_t`` (default ``None``) opts into N_t time-slab assembly: when
    ``chunk_t < N_t`` the four ``(N_t, NLM)`` transposes are NOT materialised in
    full — instead the outermost loop walks ``[t0:t1]`` slabs, building only the
    ``(t1-t0, NLM)`` slab transposes and accumulating their per-direction GEMM
    contributions into the same ``b`` arrays. The post-GEMM algebra (kin, group,
    ``a_lm``, the ``Y`` contraction) is LINEAR in the four time integrals, which
    REDUCE over the time axis, so ``b = sum_slabs b_slab`` exactly up to
    floating-point reduction order (~1e-13 rel). The t-independent setup (channel
    maps, band masks, ``Y_full``, the ``jl``/``j_deriv`` tables, ``pref_chan``)
    is built ONCE before the slab loop. When ``chunk_t`` is ``None`` or
    ``>= N_t`` the original single-pass build-once-then-free-sources path runs
    unchanged (bit-identical).

    When ``l_max_bands`` is a list of integers, the four per-direction time
    integrals (I0/I1/I3/I4) are computed ONCE and then contracted under one
    input-channel mask per band ``l <= l_max_b`` — returning a list of
    cumulative low-band amplitudes ``[b(l<=lb) for lb in l_max_bands]`` from a
    single direction loop (the loop, not the channel count, is the cost). Used
    by the export's l-cut sweep: ``b(l>=n) = b_full - b(l<=n-1)``.

    Loops over directions (theta_j, phi_p); per direction builds the Volkov
    weight ``w(k,t) = exp(i(1/2 k^2 t + k s_d(t))) win dt`` (where
    ``s_d(t) = sin(theta) (cos(phi) alpha_x + sin(phi) alpha_y)``), forms the
    time integrals I0/I1/I3/I4 by GEMM, then accumulates
    ``b(k, theta_j, phi_p) = sum_{lm} a_{lm}(k) Y_{lm}(theta_j, phi_p)`` with
    a single vectorised channel contraction (NLM-wide, GPU-resident).
    """
    do_chunk = chunk_t is not None and int(chunk_t) < int(N_t)

    # C-contiguous transposes for the per-direction GEMMs (N_t, NLM). The big
    # (NLM, N_t) source arrays arrive via ``src_hold`` (the only live
    # references) so they can be freed the instant the four transposes are
    # materialised — they are never read again in the direction/k loop below.
    #
    # In the slab (do_chunk) path the full transposes are NOT built here; the
    # sources are kept resident in ``src_hold`` and sliced per time slab inside
    # the loop below. The default (non-chunked) path is unchanged below.
    if not do_chunk:
        phi_xp = src_hold.pop("phi_xp")
        dphi_xp = src_hold.pop("dphi_xp")
        Atilde_xp = src_hold.pop("Atilde_xp")
        phi_T = xp.ascontiguousarray(phi_xp.T)  # (N_t, NLM)
        dphi_T = xp.ascontiguousarray(dphi_xp.T)  # (N_t, NLM)
        phiA_T = xp.ascontiguousarray((phi_xp * Atilde_xp[None, :]).T)  # F_1=Atilde
        phiAc_T = xp.ascontiguousarray((phi_xp * xp.conj(Atilde_xp)[None, :]).T)  # F_0
        if _gemm_c64:
            # complex64 GEMM operands (cgemm): the transposes are read only by
            # the four matmuls below, so cast once and halve their footprint.
            phi_T = phi_T.astype(xp.complex64)
            dphi_T = dphi_T.astype(xp.complex64)
            phiA_T = phiA_T.astype(xp.complex64)
            phiAc_T = phiAc_T.astype(xp.complex64)
        # Drop the (NLM, N_t) sources now: only the (N_t, NLM) transposes are
        # used from here on. On CuPy this returns the source blocks to the
        # memory pool; ``free_all_blocks`` makes the headroom available to the
        # cube/GEMM allocations that follow (bit-exact — no operand changes).
        del phi_xp, dphi_xp, Atilde_xp
    if xp is not np and not do_chunk:
        xp.get_default_memory_pool().free_all_blocks()

    # On GPU the default (l_max_bands is None) routes through the
    # direction-batched band machinery with a single implicit full band (mask
    # keeps all l <= lmax), collapsing the per-direction Python loop over
    # N_th*N_ph directions into batched GEMMs. numpy keeps the per-direction
    # loop as the reference; explicit ``l_max_bands`` is unchanged.
    _nlm_work = 11
    _implicit_full = l_max_bands is None and xp is not np and direction_batch
    if _implicit_full:
        # Free-VRAM gate for the default flip: the batched tile's transient
        # working set is ~16*nd*B*(nt_s + ~11*NLM) bytes (w + four I-tensors +
        # per-band masked copies/kin/group/a_lm). The per-direction dchunk cap
        # below shrinks nd to fit, but if even nd=1 at the configured k-chunk
        # busts the budget, keep the legacy per-direction path (MB-scale
        # (B, NLM) tiles) instead of OOMing.
        _nt_worst = (
            min(int(chunk_t), int(N_t)) if do_chunk else int(N_t)
        )
        _kchunk0 = min(int(chunk_k), N_k) or 1
        _free_b, _ = xp.cuda.Device().mem_info
        _budget_b = 0.25 * float(_free_b)
        _need_nd1 = 16.0 * _kchunk0 * (_nt_worst + _nlm_work * NLM)
        if _need_nd1 > _budget_b:
            print(
                "[tsurff-ell] direction batching disabled: one-direction tile "
                f"needs {_need_nd1 / 1e9:.2f} GB > budget "
                f"{_budget_b / 1e9:.2f} GB (25% of free VRAM); using the "
                "per-direction path",
                flush=True,
            )
            _implicit_full = False
    if _implicit_full:
        l_max_bands = [int(lmax)]
    n_bands = 0 if l_max_bands is None else len(l_max_bands)
    if n_bands:
        b_out_list = [xp.zeros((N_k, N_th, N_ph), dtype=xp.complex128)
                      for _ in range(n_bands)]
    else:
        b_out = xp.zeros((N_k, N_th, N_ph), dtype=xp.complex128)

    # ── Fused phase+window RawKernel (GPU only) ─────────────────────────
    # Builds w = exp(i(1/2 k^2 t + k s_d(t))) * win dt in ONE device pass
    # instead of the four-to-five elementwise CuPy passes (sd, phase, exp,
    # *=win_dt, and on the c64 path the astype). Bit-identical: the kernel
    # compiles with --fmad=false so the phase sums round exactly as the
    # broadcast multiply-then-add does. Falls back to the elementwise path
    # when cupy/NVRTC cannot build it. ``GPU_TDSE_ELL_FUSED_PHASE=0`` forces
    # the elementwise path (A/B benchmarking and fallback verification).
    _fused_phase = False
    if xp is not np and os.environ.get("GPU_TDSE_ELL_FUSED_PHASE", "1") != "0":
        try:
            from gpu_tdse.postpass._ell_phase_kernel import (
                ell_phase_kernel_available,
                ell_phase_window_apply,
            )

            _fused_phase = bool(ell_phase_kernel_available())
        except Exception:
            _fused_phase = False
    # The complex64 GEMM path can take ``w`` straight in complex64 (the
    # ``astype`` inside ``_time_gemms`` then becomes a no-op).
    _w_dtype = xp.complex64 if _gemm_c64 else xp.complex128
    # (N_k,) float64: the kernel takes 0.5*k**2 rather than recomputing it, so
    # the phase rounds exactly like the fallback (CuPy's ``**2`` routes through
    # ``pow`` and lands up to 1 ULP away from ``k*k``).
    half_k2_k = 0.5 * (k_xp**2) if _fused_phase else None
    # (N_k, N_t) float64 helper; only the fallback path reads it, and it grows
    # to O(100 MB) on THz grids, so skip it when the kernel is live.
    half_k2_t = (
        None if _fused_phase
        else 0.5 * (k_xp[:, None] ** 2) * t_xp[None, :]  # (N_k, N_t)
    )

    # ── Per-channel maps + Y table (shared, fully vectorised on-device) ──
    # idx -> (l, m), helical gather indices/coeffs, and the (N_th,N_ph,NLM)
    # Y_{lm} table — no Python per-channel loop, no per-channel D2H sync.
    maps = _elliptical_channel_maps(xp, NLM, lmax, lm_idx, pref_l_xp)
    l_of = maps["l_of"]; m_of = maps["m_of"]
    l_idx_xp = maps["l_idx"]; pref_chan = maps["pref_chan"]
    (g0a, w0a) = maps["g0a"]; (g0b, w0b) = maps["g0b"]
    (g1a, w1a) = maps["g1a"]; (g1b, w1b) = maps["g1b"]
    if n_bands:
        # input-channel keep masks (NLM,) for each cumulative band l <= lb.
        band_keep = [xp.asarray((l_of <= int(lb)).astype(np.complex128))
                     for lb in l_max_bands]

    y_tiles = EllipticalYTiles(xp, l_of, m_of, Ybar_by_absm, phi_grid_np)

    chunk = min(int(chunk_k), N_k) or 1

    def _time_gemms(w2d):
        """Time-integral GEMMs returning complex128 ``I3, I4, I1, I0``.

        Late-binds ``phi_T``/… so it reads whichever transposes are current
        (rebuilt per slab in the chunk_t path). With ``_gemm_c64`` the weight
        is cast to complex64 (the transposes are already complex64), the four
        ``cgemm``s run in single precision, and the products are upcast to
        complex128 so all downstream algebra is unchanged. The c128 branch is
        the original code verbatim (byte-identical)."""
        if _gemm_c64:
            wc = w2d.astype(xp.complex64, copy=False)
            return (
                (wc @ phi_T).astype(xp.complex128),
                (wc @ dphi_T).astype(xp.complex128),
                (wc @ phiA_T).astype(xp.complex128),
                (wc @ phiAc_T).astype(xp.complex128),
            )
        return w2d @ phi_T, w2d @ dphi_T, w2d @ phiA_T, w2d @ phiAc_T

    # ── N_t time-slab loop ──────────────────────────────────────────────
    # Non-chunked: a single slab spanning the whole time axis; the four full
    # transposes were already built above and the t-arrays are used whole, so
    # the per-direction body below is byte-for-byte the original code. Chunked:
    # walk [t0:t1] slabs, build the (t1-t0, NLM) slab transposes from the
    # resident sources, slice the t-dependent arrays, and ACCUMULATE each slab's
    # GEMM contribution into the same b accumulators (b = sum_slabs b_slab — the
    # post-GEMM algebra is linear in the time integrals, which reduce over t).
    if do_chunk:
        ct = int(chunk_t)
        t_bounds = [(t0, min(t0 + ct, N_t)) for t0 in range(0, N_t, ct)]
        phi_src = src_hold["phi_xp"]
        dphi_src = src_hold["dphi_xp"]
        Atil_src = src_hold["Atilde_xp"]
    else:
        t_bounds = [(0, N_t)]

    # Direction-batched band-path constants (t-independent), built once.
    if n_bands:
        sth_all = xp.sin(xp.asarray(theta_grid_np))       # (N_th,)
        cph_all = xp.cos(xp.asarray(phi_grid_np))         # (N_ph,)
        sph_all = xp.sin(xp.asarray(phi_grid_np))
        u_dir = (sth_all[:, None] * cph_all[None, :]).reshape(-1)  # (N_dir,)
        v_dir = (sth_all[:, None] * sph_all[None, :]).reshape(-1)
        N_dir = N_th * N_ph
        jl_full = jl_xp[:, l_idx_xp]                      # (N_k, NLM)
        jderiv_full = j_deriv_xp[:, l_idx_xp]
        b_flat = [xp.zeros((N_k, N_dir), dtype=xp.complex128)
                  for _ in range(n_bands)]

    _nslab = len(t_bounds)
    for _is, (ts0, ts1) in enumerate(t_bounds):
        nt_s = ts1 - ts0
        if do_chunk:
            if _is % max(1, _nslab // 20 or 1) == 0:
                print(f"[tsurff-ell] t-slab {_is+1}/{_nslab} "
                      f"(t {ts0}/{N_t})", flush=True)
            # Slab transposes (nt_s, NLM) sliced on the time axis. Atilde is
            # per-TIME (N_t,), so it is sliced [ts0:ts1] and broadcast over NLM.
            phi_s = phi_src[:, ts0:ts1]
            phi_T = xp.ascontiguousarray(phi_s.T)
            dphi_T = xp.ascontiguousarray(dphi_src[:, ts0:ts1].T)
            phiA_T = xp.ascontiguousarray(
                (phi_s * Atil_src[None, ts0:ts1]).T)            # F_1=Atilde
            phiAc_T = xp.ascontiguousarray(
                (phi_s * xp.conj(Atil_src[None, ts0:ts1])).T)   # F_0=Atilde*
            if _gemm_c64:
                phi_T = phi_T.astype(xp.complex64)
                dphi_T = dphi_T.astype(xp.complex64)
                phiA_T = phiA_T.astype(xp.complex64)
                phiAc_T = phiAc_T.astype(xp.complex64)
            del phi_s
            # Slab views of the t-dependent arrays.
            ax_s = ax_xp[ts0:ts1]
            ay_s = ay_xp[ts0:ts1]
            win_dt_s = win_dt_xp[ts0:ts1]
            t_s = t_xp[ts0:ts1]
            half_k2_s = None if _fused_phase else half_k2_t[:, ts0:ts1]
        else:
            ax_s = ax_xp
            ay_s = ay_xp
            win_dt_s = win_dt_xp
            t_s = t_xp
            half_k2_s = half_k2_t

        if n_bands:
            # Direction-batched band path: the (theta,phi) directions are
            # batched into one GEMM instead of a Python loop over N_th*N_ph
            # directions (GPU-bound, not dispatch-bound). sd_t[d,t]=u_d ax +
            # v_d ay, so phase[d,b,t]=½k_b² t + k_b sd[d,t]. One set of GEMMs
            # per (dir,k) tile; per-band input-channel mask gives b(l<=lb).
            # Direction count per tile is sized to free VRAM every slab (a
            # short ragged last slab must NOT grow nd to all directions --
            # the I-tensors are NLM-sized, independent of slab length).
            # See :func:`_resolve_dir_chunk`.
            dchunk = _resolve_dir_chunk(
                xp, chunk, nt_s, NLM, _nlm_work, N_dir, log_once=(_is == 0)
            )
            _ndc = (N_dir + dchunk - 1) // dchunk
            for _ic, d0 in enumerate(range(0, N_dir, dchunk)):
                if not do_chunk and _ic % max(1, _ndc // 20) == 0:
                    print(f"[tsurff-ell] dir-chunk {_ic+1}/{_ndc} "
                          f"(dir {d0}/{N_dir})", flush=True)
                d1 = min(d0 + dchunk, N_dir)
                nd = d1 - d0
                if _fused_phase:
                    u_c = xp.ascontiguousarray(u_dir[d0:d1])
                    v_c = xp.ascontiguousarray(v_dir[d0:d1])
                else:
                    sd = (u_dir[d0:d1, None] * ax_s[None, :]
                          + v_dir[d0:d1, None] * ay_s[None, :])  # (nd, nt_s)
                Yb = y_tiles.tile(d0, d1)                     # (nd, NLM)
                for k0 in range(0, N_k, chunk):
                    k1 = min(k0 + chunk, N_k)
                    B = k1 - k0
                    kc = k_xp[k0:k1]                          # (B,)
                    if _fused_phase:
                        # One device pass -> (nd*B, nt_s); no phase temp, and
                        # at c64 no separate complex128 stage.
                        w = xp.empty((nd * B, nt_s), dtype=_w_dtype)
                        ell_phase_window_apply(
                            w, xp.ascontiguousarray(kc),
                            xp.ascontiguousarray(half_k2_k[k0:k1]), t_s,
                            ax_s, ay_s, win_dt_s,
                            u_c, v_c,
                        )
                    else:
                        phase = (half_k2_s[k0:k1][None, :, :]
                                 + kc[None, :, None] * sd[:, None, :])  # (nd,B,nt_s)
                        w = xp.exp(1j * phase)  # reuse; avoid extra full temps
                        w *= win_dt_s[None, None, :]
                        del phase
                        w = w.reshape(nd * B, nt_s)
                    I3, I4, I1, I0 = _time_gemms(w)
                    I3 = I3.reshape(nd, B, NLM)
                    I4 = I4.reshape(nd, B, NLM)
                    I1 = I1.reshape(nd, B, NLM)
                    I0 = I0.reshape(nd, B, NLM)
                    jl_c = jl_full[k0:k1]                     # (B, NLM)
                    jd_c = jderiv_full[k0:k1]
                    contrs = _ell_batched_bands_epilogue(
                        xp, I0, I1, I3, I4, band_keep,
                        ((g0a, w0a), (g0b, w0b), (g1a, w1a), (g1b, w1b)),
                        jl_c, jd_c, Yb, pref_chan, isqrt2,
                        R_l, R_over_sqrt2pi,
                    )
                    for bi in range(n_bands):
                        b_flat[bi][k0:k1, d0:d1] += contrs[bi].T
        else:
            for j_th in range(N_th):
                if not do_chunk and j_th % max(1, N_th // 20) == 0:
                    print(f"[tsurff-ell] theta {j_th+1}/{N_th}", flush=True)
                sth = float(theta_grid_np[j_th])
                sth = math.sin(sth)
                for p_ph in range(N_ph):
                    cph = math.cos(float(phi_grid_np[p_ph]))
                    sph = math.sin(float(phi_grid_np[p_ph]))
                    # s_d(t) = sin(theta)(cos(phi) alpha_x + sin(phi) alpha_y)
                    if _fused_phase:
                        # nd=1 slice of the same fused kernel.
                        u1 = xp.asarray([sth * cph], dtype=xp.float64)
                        v1 = xp.asarray([sth * sph], dtype=xp.float64)
                    else:
                        sd_t = sth * (cph * ax_s + sph * ay_s)  # (nt_s,)
                    direction = j_th * N_ph + p_ph
                    Ydir = y_tiles.tile(direction, direction + 1)[0]

                    for k0 in range(0, N_k, chunk):
                        k1 = min(k0 + chunk, N_k)
                        B = k1 - k0
                        kc = k_xp[k0:k1]  # (B,)
                        if _fused_phase:
                            w = xp.empty((B, nt_s), dtype=_w_dtype)
                            ell_phase_window_apply(
                                w, xp.ascontiguousarray(kc),
                                xp.ascontiguousarray(half_k2_k[k0:k1]), t_s,
                                ax_s, ay_s, win_dt_s,
                                u1, v1,
                            )
                        else:
                            phase = (half_k2_s[k0:k1, :]
                                     + kc[:, None] * sd_t[None, :])
                            w = xp.exp(1j * phase) * win_dt_s[None, :]  # (B, nt_s)
                        # Four time integrals: GEMM over t -> (B, NLM)
                        # (I3, I4, I1=F_1=Atilde, I0=F_0=Atilde*)
                        I3, I4, I1, I0 = _time_gemms(w)

                        jl_chan = jl_xp[k0:k1, :][:, l_idx_xp]      # (B, NLM)
                        jderiv_chan = j_deriv_xp[k0:k1, :][:, l_idx_xp]
                        kin = jl_chan * (I4 - I3 / R_l) - jderiv_chan * I3
                        group = (
                            -w0a[None, :] * I0[:, g0a]
                            + w0b[None, :] * I0[:, g0b]
                            + w1a[None, :] * I1[:, g1a]
                            - w1b[None, :] * I1[:, g1b]
                        )
                        a_lm = pref_chan[None, :] * (
                            kin + isqrt2 * jl_chan * group)
                        # b(k, theta_j, phi_p) = R/sqrt(2pi) sum_lm a_lm Y_lm
                        b_out[k0:k1, j_th, p_ph] += R_over_sqrt2pi * (
                            a_lm * Ydir[None, :]
                        ).sum(axis=1)

        if do_chunk:
            # Free the slab transposes before building the next slab's.
            del phi_T, dphi_T, phiA_T, phiAc_T
            if xp is not np:
                xp.get_default_memory_pool().free_all_blocks()

    if do_chunk:
        # Release the resident sources now the slab loop is done.
        src_hold.pop("phi_xp", None)
        src_hold.pop("dphi_xp", None)
        src_hold.pop("Atilde_xp", None)
        if xp is not np:
            xp.get_default_memory_pool().free_all_blocks()

    if n_bands:
        b_out_list = [bf.reshape(N_k, N_th, N_ph) for bf in b_flat]

    if n_bands:
        # Import cupy only on the GPU paths — the numpy explicit-band
        # reference must keep working on CPU-only machines (no cupy).
        if _implicit_full:
            # Default full amplitude: unwrap the single implicit band to the
            # original single-array contract.
            b = b_out_list[0]
            if xp is np:
                return np.asarray(b)
            import cupy as cp

            return cp.asnumpy(b)
        if xp is np:
            return [np.asarray(b) for b in b_out_list]
        import cupy as cp

        return [cp.asnumpy(b) for b in b_out_list]
    if xp is np:
        return np.asarray(b_out)
    import cupy as cp

    return cp.asnumpy(b_out)
