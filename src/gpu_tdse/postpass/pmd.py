"""PMD (photoelectron momentum distribution) angular reconstruction.

Reconstructs the angle-resolved differential probability dP/(dE dOmega)
from the partial-wave amplitudes a_l(k) produced by the t-SURFF post-pass
(and optionally corrected by i-SURFV).

For linear z-polarisation with m=0:
    chi(k, theta) = sum_l a_l(k) * sqrt((2l+1)/(4pi)) * P_l(cos theta)
    pmd(k, theta) = sqrt(2*E) * |chi(k, theta)|^2

Round-trip consistency (mandatory):
    dP/dE(k) = 2*pi * integral_0^pi pmd(k, theta) * sin(theta) d_theta

Reference: Mosert-Bauer 2016 §3; Bauer 2017 Ch. 1 §2.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import cupy as cp

from gpu_tdse.basis import y_lm_phi0


def legendre_basis(theta_arr: cp.ndarray, lmax: int) -> cp.ndarray:
    """Precompute the Y_{l,0}(theta) basis matrix using 3-term Legendre recurrence.

    Y_{l,0}(theta) = sqrt((2l+1)/(4pi)) * P_l(cos theta)

    The 3-term Legendre recurrence (Abramowitz-Stegun §22.7):
        P_0(x) = 1
        P_1(x) = x
        P_l(x) = ((2l-1) x P_{l-1}(x) - (l-1) P_{l-2}(x)) / l

    Args:
        theta_arr: 1-D array of theta values in [0, pi], shape (N_theta,).
        lmax: Maximum l (inclusive).

    Returns:
        Y matrix of shape (N_theta, lmax+1) where Y[theta, l] = Y_{l,0}(theta).
    """
    x = cp.cos(theta_arr)  # shape (N_theta,)
    N_theta = len(x)

    # Build P_l(x) for l = 0..lmax using recurrence
    P = cp.zeros((lmax + 1, N_theta), dtype=cp.float64)
    P[0, :] = 1.0
    if lmax >= 1:
        P[1, :] = x
    for l in range(2, lmax + 1):
        P[l, :] = ((2 * l - 1) * x * P[l - 1, :] - (l - 1) * P[l - 2, :]) / l

    # Y_{l,0} = sqrt((2l+1)/(4pi)) * P_l
    l_arr = cp.arange(lmax + 1, dtype=cp.float64)
    norm = cp.sqrt((2 * l_arr + 1) / (4 * np.pi))  # shape (lmax+1,)
    Y = (norm[:, None] * P).T  # shape (N_theta, lmax+1)
    return Y


def spherical_harmonic_basis(
    theta_arr: cp.ndarray, lmax: int, m: int = 0
) -> cp.ndarray:
    """Precompute ``Y_lm(theta, phi=0)`` for a fixed m.

    For m=0 this exactly reuses :func:`legendre_basis`.  For |m|>0 the basis
    uses SciPy's associated Legendre implementation on the host and returns a
    CuPy array.  The omitted ``exp(i m phi)`` phase has unit magnitude, so the
    cylindrically symmetric PMD and PES round-trip are unaffected.
    """
    if m == 0:
        # m=0 uses the closed-form Legendre recurrence (perf-critical path).
        return legendre_basis(theta_arr, lmax)
    return y_lm_phi0(lmax, m, theta_arr, xp=cp)


def pmd_from_amplitudes(
    a_lm: cp.ndarray,
    k_arr: cp.ndarray,
    theta_arr: Optional[cp.ndarray] = None,
    delta_a_lm: Optional[cp.ndarray] = None,
    m: int = 0,
    precision: str = "c128",
    alpha_p: float = 0.0,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Reconstruct the PMD from partial-wave amplitudes.

    Args:
        a_lm: Complex amplitudes, shape (N_k, lmax+1).
        k_arr: Momentum grid, shape (N_k,).
        theta_arr: Angle grid in [0, pi], shape (N_theta,). Default: 181 points.
        delta_a_lm: Optional i-SURFV correction, shape (N_k, lmax+1).
        m: Fixed magnetic quantum number.
        precision: ``"c128"`` (default) or ``"c64"`` for the angular
            reconstruction GEMM; the product is upcast to complex128 before
            the magnitude, so the returned PMD dtype is unchanged.
        alpha_p: Frozen net displacement ``alpha_z(tau_p)`` for the i-SURFV
            correction. When nonzero, the correction carries the directional
            frozen Volkov phase ``exp(i k alpha_p cos theta)`` (Mosert-Bauer
            2016 Eq. 18/26), applied in directional space since it mixes
            partial waves. ``alpha_p=0`` (symmetric pulse) reduces to a plain
            l-basis sum.

    Returns:
        (pmd, theta_arr): pmd has shape (N_k, N_theta); theta_arr shape (N_theta,).
    """
    if precision not in ("c128", "c64"):
        raise ValueError(f"precision must be 'c128' or 'c64', got {precision!r}")
    if theta_arr is None:
        theta_arr = cp.linspace(0.0, np.pi, 181)

    lmax = a_lm.shape[1] - 1
    Y = spherical_harmonic_basis(theta_arr, lmax, m=m)  # shape (N_theta, lmax+1)

    xp = cp if type(k_arr).__module__.split(".")[0] == "cupy" else np

    _apply_frozen_phase = (
        delta_a_lm is not None and float(alpha_p) != 0.0
    )

    def _gemm(a):
        # chi[k, theta] = a @ Y.T (optionally in complex64).
        if precision == "c64" and xp is cp:
            return (a.astype(cp.complex64, copy=False) @ Y.astype(cp.complex64, copy=False).T).astype(cp.complex128)
        return a @ Y.T

    if not _apply_frozen_phase:
        # l-basis add (exact when there is no net excursion).
        a_total = a_lm if delta_a_lm is None else a_lm + delta_a_lm
        chi = _gemm(a_total)
    else:
        # Volkov phase mixes partial waves: reconstruct t-SURFF and i-SURFV
        # parts separately, then phase the correction before summing.
        chi_main = _gemm(a_lm)
        chi_corr = _gemm(delta_a_lm)
        cos_th = xp.cos(theta_arr)  # (N_theta,)
        volkov = xp.exp(1j * k_arr[:, None] * float(alpha_p) * cos_th[None, :])
        chi = chi_main + volkov * chi_corr

    # dP/dE dOmega = sqrt(2E) * |chi|^2
    E_arr = k_arr**2 / 2.0  # (N_k,)
    prefactor = cp.sqrt(2.0 * E_arr)  # (N_k,)
    pmd = prefactor[:, None] * cp.abs(chi) ** 2  # (N_k, N_theta)

    return pmd, theta_arr


def pmd_from_b_direct(
    b_direct: cp.ndarray,
    k_arr: cp.ndarray,
) -> cp.ndarray:
    """Build the PMD directly from the scheme-1 directional amplitude.

    This is the cone-free path: :func:`pmd_from_amplitudes` projects
    ``b(k, theta)`` onto ``Y_{l,m}`` and reconstructs from ``a_l(k)``, which
    truncates angular content at ``lmax`` (wide-angle electrons with
    ``k >~ (lmax+1)/R_l`` vanish). Since ``PMD = sqrt(2E) |b(k, theta)|^2``,
    carrying scheme-1's ``b(k, theta)`` straight through avoids that
    truncation and matches Qprop, which stores ``b`` directly.

    Args:
        b_direct: Directional amplitude ``b(k, theta)``, shape ``(N_k,
            N_theta)``, complex, as returned by ``tsurff_amplitude_scheme1(...,
            return_b_direct=True)``.
        k_arr: Momentum grid, shape ``(N_k,)``.

    Returns:
        pmd: ``sqrt(2E) |b|^2``, shape ``(N_k, N_theta)``, real. Array module
        matches ``k_arr`` (numpy in, numpy out; cupy in, cupy out).
    """
    # Backend-agnostic: numpy in -> numpy out, cupy in -> cupy out.
    xp = cp if type(k_arr).__module__.split(".")[0] == "cupy" else np
    E_arr = k_arr**2 / 2.0  # (N_k,)
    prefactor = xp.sqrt(2.0 * E_arr)  # (N_k,)
    return prefactor[:, None] * xp.abs(b_direct) ** 2  # (N_k, N_theta)


def pmd_elliptical(
    b_direct: cp.ndarray,
    k_arr: cp.ndarray,
) -> cp.ndarray:
    """Build the elliptical (xy-plane) PMD directly from the directional amplitude.

    For an xy-plane elliptical field the t-SURFF post-pass produces the
    directional amplitude ``b(k, theta, phi)`` directly, so
    ``PMD(k, theta, phi) = sqrt(2E) * |b(k, theta, phi)|^2`` — cone-free, with
    no ``sum_{lm} a_{lm} Y_{lm}`` Legendre reconstruction (which would
    truncate angular content at ``lmax``).

    Args:
        b_direct: Directional amplitude ``b(k, theta, phi)``, shape
            ``(N_k, N_theta, N_phi)``, complex, as returned/saved by
            ``tsurff_amplitude_elliptical_scheme1``.
        k_arr: Momentum grid, shape ``(N_k,)``.

    Returns:
        pmd: ``sqrt(2E) |b|^2``, shape ``(N_k, N_theta, N_phi)``, real,
        non-negative. Array module matches ``k_arr``.
    """
    if b_direct.ndim != 3:
        raise ValueError(
            "pmd_elliptical expects a directional amplitude of shape "
            f"(N_k, N_theta, N_phi); got ndim={b_direct.ndim}, "
            f"shape={tuple(b_direct.shape)}"
        )
    # Backend-agnostic: numpy host / cupy GPU.
    xp = cp if type(k_arr).__module__.split(".")[0] == "cupy" else np
    E_arr = k_arr**2 / 2.0  # (N_k,)
    prefactor = xp.sqrt(2.0 * E_arr)  # (N_k,)
    # broadcast (N_k, 1, 1) * (N_k, N_theta, N_phi)
    return prefactor[:, None, None] * xp.abs(b_direct) ** 2


def combine_pmd_probabilities(
    components: list[tuple[cp.ndarray, float]] | tuple[tuple[cp.ndarray, float], ...],
) -> cp.ndarray:
    """Incoherently combine PMDs with occupancy weights.

    All components must share an identical shape. Broadcasting is rejected: two
    components with broadcast-compatible-but-unequal shapes (e.g. ``(N_k, 1)`` and
    ``(N_k, N_theta)``) would silently fabricate a full angular distribution.
    """
    if not components:
        raise ValueError("At least one PMD component is required")
    ref_shape = tuple(components[0][0].shape)
    out = None
    for i, (pmd, weight) in enumerate(components):
        if tuple(pmd.shape) != ref_shape:
            raise ValueError(
                "PMD components must all have the same shape; component "
                f"{i} has shape {tuple(pmd.shape)} but component 0 has "
                f"{ref_shape}. Refusing to broadcast-combine unrelated grids."
            )
        term = float(weight) * pmd
        out = term if out is None else out + term
    return out


def pes_from_pmd(
    pmd: cp.ndarray,
    theta_arr: cp.ndarray,
    theta_w: Optional[cp.ndarray] = None,
) -> cp.ndarray:
    """Integrate PMD over solid angle to recover energy spectrum.

    dP/dE(k) = 2*pi * integral_0^pi pmd(k, theta) * sin(theta) d_theta

    Args:
        pmd: PMD array, shape (N_k, N_theta).
        theta_arr: Angle grid, shape (N_theta,).
        theta_w: Optional exact quadrature weights over theta, shape
            (N_theta,) (e.g. Gauss-Legendre weights with the 2*pi and
            sin(theta) factors folded in). When given, ``sum(pmd * theta_w,
            axis=1)`` is dP/dE(k) exactly. Falls back to the trapezoid rule
            (2nd-order on a non-uniform grid) when omitted.

    Returns:
        dP/dE array, shape (N_k,).
    """
    if theta_w is not None:
        return cp.sum(pmd * cp.asarray(theta_w)[None, :], axis=1)
    sin_theta = cp.sin(theta_arr)
    # Trapezoid rule on the explicit node array, correct for non-uniform theta.
    integrand = pmd * sin_theta[None, :]
    integral = cp.trapezoid(integrand, x=theta_arr, axis=1)
    return 2.0 * np.pi * integral


def pmd_cartesian(
    pmd: cp.ndarray,
    k_arr: cp.ndarray,
    theta_arr: cp.ndarray,
    k_perp_max: float,
    k_z_max: float,
    N_perp: int = 200,
    N_z: int = 400,
    signed_perp: bool = False,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Map PMD to a Cartesian transverse/longitudinal grid.

    Args:
        pmd: PMD array, shape (N_k, N_theta).
        k_arr: Momentum grid, shape (N_k,).
        theta_arr: Angle grid, shape (N_theta,).
        k_perp_max: Maximum transverse momentum.
        k_z_max: Maximum longitudinal momentum.
        N_perp: Grid points in k_perp direction.
        N_z: Grid points in k_z direction (symmetric, -k_z_max to k_z_max).
        signed_perp: If true, use a signed transverse axis
            ``[-k_perp_max, k_perp_max]`` with ``2*N_perp - 1`` points.
            The angular reconstruction for a single fixed ``m`` is azimuthally
            symmetric, so interpolation uses ``abs(k_perp)`` for theta.

    Returns:
        (pmd_cart, transverse_grid, k_z_grid).
    """
    if signed_perp:
        if N_perp < 1:
            raise ValueError("N_perp must be positive")
        k_perp = cp.linspace(-k_perp_max, k_perp_max, 2 * N_perp - 1)
    else:
        k_perp = cp.linspace(0.0, k_perp_max, N_perp)
    k_z = cp.linspace(-k_z_max, k_z_max, N_z)
    kp_2d, kz_2d = cp.meshgrid(k_perp, k_z, indexing="ij")

    k_cart = cp.sqrt(kp_2d**2 + kz_2d**2)
    theta_cart = cp.arctan2(cp.abs(kp_2d), kz_2d)  # 0 = forward z

    # Clamp to valid ranges for interpolation
    k_min, k_max = float(k_arr[0]), float(k_arr[-1])
    th_min, th_max = float(theta_arr[0]), float(theta_arr[-1])

    # Bilinear interpolation indices
    k_np = cp.asnumpy(k_arr)
    th_np = cp.asnumpy(theta_arr)
    pmd_np = cp.asnumpy(pmd)
    k_cart_np = cp.asnumpy(k_cart)
    th_cart_np = cp.asnumpy(theta_cart)

    from scipy.interpolate import RegularGridInterpolator

    interp = RegularGridInterpolator(
        (k_np, th_np),
        pmd_np,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )
    pts = np.stack(
        [k_cart_np.ravel(), np.clip(th_cart_np.ravel(), th_min, th_max)], axis=1
    )
    pmd_cart_np = interp(pts).reshape(int(k_perp.size), int(k_z.size))
    return cp.asarray(pmd_cart_np), k_perp, k_z


def _augment_phi_periodic(
    pmd: np.ndarray, phi_arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Append a wrapped ``phi = phi[0] + 2*pi`` slab so linear interpolation is
    continuous across the azimuthal seam.

    The elliptical t-SURFF post-pass stores ``phi`` on
    ``linspace(0, 2*pi, N_phi, endpoint=False)``, so a bare
    :class:`RegularGridInterpolator` would return ``fill_value`` for points in
    the final bin ``[phi[-1], 2*pi)``. If ``phi`` is instead
    endpoint-inclusive (the Qprop 1:1 comparison convention), the ring is
    already closed and no slab is appended.

    Args:
        pmd: spherical PMD, shape ``(N_k, N_theta, N_phi)``.
        phi_arr: azimuthal grid, shape ``(N_phi,)`` in ``[0, 2*pi)`` or
            ``[0, 2*pi]``.

    Returns:
        ``(pmd_aug, phi_aug)``. For an endpoint-excluded grid ``phi_aug`` has
        length ``N_phi+1`` with the ``phi[0]`` slab wrapped to
        ``phi[0]+2*pi``; otherwise the inputs are returned unchanged.
    """
    if abs(float(phi_arr[-1]) - 2.0 * np.pi) < 1e-9:
        return pmd, phi_arr  # endpoint-inclusive: ring already closed at 2*pi
    phi_aug = np.concatenate([phi_arr, [phi_arr[0] + 2.0 * np.pi]])
    pmd_aug = np.concatenate([pmd, pmd[:, :, :1]], axis=2)
    return pmd_aug, phi_aug


def pmd_cartesian_cube(
    pmd: cp.ndarray,
    k_arr: cp.ndarray,
    theta_arr: cp.ndarray,
    phi_arr: cp.ndarray,
    k_xy_max: float,
    k_z_max: float,
    N_xy: int = 201,
    N_z: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample the spherical elliptical PMD onto a Cartesian ``(k_x,k_y,k_z)`` cube.

    The elliptical (xy-plane) t-SURFF post-pass stores the directional PMD on
    a spherical product grid ``(k, theta, phi)`` (see :func:`pmd_elliptical`),
    with axis convention:

        ``k_x = k sin(theta) cos(phi)``,
        ``k_y = k sin(theta) sin(phi)``,
        ``k_z = k cos(theta)``.

    Builds a regular, origin-centred Cartesian cube and trilinearly
    interpolates the spherical PMD at each voxel. The azimuthal seam is
    wrapped (:func:`_augment_phi_periodic`); voxels at ``k=0`` or outside the
    spherical grid are filled with ``0``.

    Requires ``N_theta >= 2``; the single-slice ``theta = pi/2`` attoclock
    deck (``N_theta == 1``) is not resolvable into a cube — use
    :func:`pmd_polarization_plane` instead.

    Args:
        pmd: spherical PMD ``sqrt(2E)|b|^2``, shape ``(N_k, N_theta, N_phi)``.
        k_arr: momentum grid, shape ``(N_k,)``.
        theta_arr: polar grid in ``[0, pi]``, shape ``(N_theta,)``, ``>= 2``.
        phi_arr: azimuthal grid in ``[0, 2*pi)``, shape ``(N_phi,)``.
        k_xy_max: half-width of the (symmetric) ``k_x`` and ``k_y`` axes.
        k_z_max: half-width of the (symmetric) ``k_z`` axis.
        N_xy: points on each of ``k_x`` and ``k_y`` (origin-centred).
        N_z: points on ``k_z`` (origin-centred).

    Returns:
        ``(cube, k_x, k_y, k_z)``. ``cube`` has shape ``(N_xy, N_xy, N_z)``
        with axis order ``(k_x, k_y, k_z)``; all four are host ``numpy``
        arrays.
    """
    from scipy.interpolate import RegularGridInterpolator

    k_np = cp.asnumpy(k_arr).astype(np.float64)
    th_np = cp.asnumpy(theta_arr).astype(np.float64)
    ph_np = cp.asnumpy(phi_arr).astype(np.float64)
    pmd_np = cp.asnumpy(pmd).astype(np.float64)

    if th_np.size < 2:
        raise ValueError(
            "pmd_cartesian_cube needs a theta-resolved grid (N_theta >= 2); got "
            f"N_theta={th_np.size}. The single-slice theta=pi/2 attoclock deck "
            "only supports pmd_polarization_plane()."
        )

    pmd_aug, ph_aug = _augment_phi_periodic(pmd_np, ph_np)
    interp = RegularGridInterpolator(
        (k_np, th_np, ph_aug),
        pmd_aug,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )

    k_x = np.linspace(-k_xy_max, k_xy_max, int(N_xy))
    k_y = np.linspace(-k_xy_max, k_xy_max, int(N_xy))
    k_z = np.linspace(-k_z_max, k_z_max, int(N_z))
    KX, KY, KZ = np.meshgrid(k_x, k_y, k_z, indexing="ij")

    k_cart = np.sqrt(KX**2 + KY**2 + KZ**2)
    # theta = arccos(k_z/k); at k=0 theta is undefined, set to 0 (pmd -> 0 there).
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_th = np.where(k_cart > 0.0, KZ / k_cart, 1.0)
    theta_cart = np.arccos(np.clip(cos_th, -1.0, 1.0))
    phi_cart = np.mod(np.arctan2(KY, KX), 2.0 * np.pi)

    # Clamp theta into the stored grid (k and phi handled by bounds/wrap).
    th_lo, th_hi = float(th_np[0]), float(th_np[-1])
    pts = np.stack(
        [
            k_cart.ravel(),
            np.clip(theta_cart.ravel(), th_lo, th_hi),
            phi_cart.ravel(),
        ],
        axis=1,
    )
    cube = interp(pts).reshape(int(N_xy), int(N_xy), int(N_z))
    return cube, k_x, k_y, k_z


def pmd_polarization_plane(
    pmd: cp.ndarray,
    k_arr: cp.ndarray,
    phi_arr: cp.ndarray,
    theta_arr: Optional[cp.ndarray] = None,
    k_xy_max: Optional[float] = None,
    N_xy: int = 301,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map the ``theta = pi/2`` polarization-plane PMD onto a Cartesian ``(k_x,k_y)``.

    This is the ``k_z = 0`` slice of the cube (the attoclock plane). Unlike
    :func:`pmd_cartesian_cube` it works with the single-slice attoclock deck
    (``N_theta == 1``), interpolating ``P(k, phi)`` at ``theta = pi/2``
    bilinearly (with the azimuthal seam wrapped) onto
    ``k = sqrt(k_x^2 + k_y^2)``, ``phi = atan2(k_y, k_x) mod 2*pi``.

    Args:
        pmd: spherical PMD, shape ``(N_k, N_theta, N_phi)``.
        k_arr: momentum grid, shape ``(N_k,)``.
        phi_arr: azimuthal grid in ``[0, 2*pi)``, shape ``(N_phi,)``.
        theta_arr: polar grid, shape ``(N_theta,)``. If ``N_theta > 1`` the
            slice nearest ``pi/2`` is used; ``None`` assumes the single stored
            slice is the polarization plane.
        k_xy_max: half-width of the symmetric ``k_x``/``k_y`` axes
            (default: ``k_arr[-1]``).
        N_xy: points on each axis.

    Returns:
        ``(plane, k_x, k_y)`` with ``plane`` of shape ``(N_xy, N_xy)`` in axis
        order ``(k_x, k_y)``; all host ``numpy`` arrays.
    """
    from scipy.interpolate import RegularGridInterpolator

    k_np = cp.asnumpy(k_arr).astype(np.float64)
    ph_np = cp.asnumpy(phi_arr).astype(np.float64)
    pmd_np = cp.asnumpy(pmd).astype(np.float64)

    if theta_arr is None or cp.asnumpy(theta_arr).size == 1:
        it = 0
    else:
        th_np = cp.asnumpy(theta_arr).astype(np.float64)
        it = int(np.argmin(np.abs(th_np - 0.5 * np.pi)))
    ring = pmd_np[:, it, :]  # (N_k, N_phi) at theta = pi/2

    # Wrap the azimuthal seam (2-D analogue of _augment_phi_periodic); skip
    # when the grid is already endpoint-inclusive (ring already closed).
    if abs(float(ph_np[-1]) - 2.0 * np.pi) < 1e-9:
        ph_aug, ring_aug = ph_np, ring
    else:
        ph_aug = np.concatenate([ph_np, [ph_np[0] + 2.0 * np.pi]])
        ring_aug = np.concatenate([ring, ring[:, :1]], axis=1)

    interp = RegularGridInterpolator(
        (k_np, ph_aug), ring_aug, method="linear",
        bounds_error=False, fill_value=0.0,
    )

    kmax = float(k_np[-1]) if k_xy_max is None else float(k_xy_max)
    k_x = np.linspace(-kmax, kmax, int(N_xy))
    k_y = np.linspace(-kmax, kmax, int(N_xy))
    KX, KY = np.meshgrid(k_x, k_y, indexing="ij")
    k_cart = np.sqrt(KX**2 + KY**2)
    phi_cart = np.mod(np.arctan2(KY, KX), 2.0 * np.pi)
    pts = np.stack([k_cart.ravel(), phi_cart.ravel()], axis=1)
    plane = interp(pts).reshape(int(N_xy), int(N_xy))
    return plane, k_x, k_y


def _elliptical_axis(axes, *names, default=None):
    """First present key among ``names`` in an ``npz`` axes file.

    The elliptical axes are written under two key conventions: the t-SURFF CLI
    uses ``k_arr``/``theta_arr``/``phi_arr`` while the attoclock MWE writes
    ``k``/``theta``/``phi``. This resolves either.
    """
    for n in names:
        if n in axes.files:
            return np.asarray(axes[n])
    if default is not None:
        return default
    raise KeyError(f"none of {names} present in axes ({list(axes.files)})")


def _run_pmd_elliptical(
    b_direct_np: np.ndarray,
    amplitude_path: Path,
    out_dir: Path,
    isurfv_correction_np: Optional[np.ndarray] = None,
    cartesian_cube: Optional[str] = None,
    polarization_plane: Optional[str] = None,
) -> None:
    """Elliptical PMD branch of :func:`run_pmd`.

    Consumes the directional ``b(k, theta, phi)`` (3-D) written by the
    elliptical t-SURFF post-pass and writes ``pmd.npy`` (shape
    ``(N_k, N_theta, N_phi)``), reusing the sibling ``pmd_axes.npz``.

    ``isurfv_correction_np`` (same shape, complex) is the i-SURFV resolvent
    term delta_b, added coherently before the magnitude.

    Optionally also resamples onto Cartesian targets:

    * ``cartesian_cube="k_xy_max:N_xy:k_z_max:N_z"`` -> the full
      ``(k_x,k_y,k_z)`` cube (``pmd_cube.npy`` + ``pmd_cube_axes.npz``); needs
      a theta-resolved grid (``N_theta >= 2``).
    * ``polarization_plane="k_xy_max:N_xy"`` -> the ``k_z=0`` (theta=pi/2)
      ``(k_x,k_y)`` map (``pmd_plane_kxky.npy`` + ``pmd_plane_axes.npz``);
      works for the single-slice attoclock deck.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if isurfv_correction_np is not None:
        if isurfv_correction_np.shape != b_direct_np.shape:
            raise ValueError(
                "i-SURFV correction shape "
                f"{isurfv_correction_np.shape} != directional amplitude "
                f"shape {b_direct_np.shape}"
            )
        b_direct_np = b_direct_np + isurfv_correction_np

    N_k = b_direct_np.shape[0]
    # k_arr is load-bearing (PMD weight sqrt(2E)=|k|); never invent it. The
    # sibling pmd_axes.npz is required; a missing file is a hard error, but
    # theta/phi fall back to single-slice/uniform defaults if merely omitted.
    axes_path = amplitude_path.parent / "pmd_axes.npz"
    if not axes_path.exists():
        raise FileNotFoundError(
            f"pmd_axes.npz not found next to the amplitude {amplitude_path}. "
            "The momentum grid (k_arr) cannot be recovered and must not be "
            "guessed. Re-run t-SURFF to regenerate it, or keep the amplitude "
            "and its sibling pmd_axes.npz together."
        )
    axes = np.load(axes_path)
    k_arr_np = _elliptical_axis(axes, "k_arr", "k")
    theta_np = _elliptical_axis(
        axes, "theta_arr", "theta", default=np.array([np.pi / 2.0])
    )
    phi_np = _elliptical_axis(
        axes,
        "phi_arr",
        "phi",
        default=np.linspace(
            0.0, 2.0 * np.pi, b_direct_np.shape[2], endpoint=False
        ),
    )

    b_direct = cp.asarray(b_direct_np)
    k_arr = cp.asarray(k_arr_np)
    pmd = pmd_elliptical(b_direct, k_arr)
    pmd_np = cp.asnumpy(pmd)

    np.save(out_dir / "pmd.npy", pmd_np)
    # Carry forward the (k, theta, phi) axes so downstream consumers see the
    # same grid the amplitude was built on.
    if axes_path.exists():
        axes = np.load(axes_path)
        np.savez(out_dir / "pmd_axes.npz", **{k: axes[k] for k in axes.files})
    else:
        np.savez(
            out_dir / "pmd_axes.npz",
            k_arr=k_arr_np,
            theta_arr=theta_np,
            phi_arr=phi_np,
            E_arr=k_arr_np**2 / 2.0,
        )

    if polarization_plane is not None:
        kxy_max, N_xy = polarization_plane.split(":")
        plane, k_x, k_y = pmd_polarization_plane(
            pmd_np, k_arr_np, phi_np, theta_arr=theta_np,
            k_xy_max=float(kxy_max), N_xy=int(N_xy),
        )
        np.save(out_dir / "pmd_plane_kxky.npy", plane)
        np.savez(out_dir / "pmd_plane_axes.npz", k_x=k_x, k_y=k_y)

    if cartesian_cube is not None:
        kxy_max, N_xy, kz_max, N_z = cartesian_cube.split(":")
        cube, k_x, k_y, k_z = pmd_cartesian_cube(
            pmd_np, k_arr_np, theta_np, phi_np,
            float(kxy_max), float(kz_max), int(N_xy), int(N_z),
        )
        np.save(out_dir / "pmd_cube.npy", cube)
        np.savez(out_dir / "pmd_cube_axes.npz", k_x=k_x, k_y=k_y, k_z=k_z)


def run_pmd(
    amplitude_path: Path,
    out_dir: Path,
    isurfv_correction_path: Optional[Path] = None,
    theta_N: int = 181,
    cartesian_grid: Optional[str] = None,
    cartesian_cube: Optional[str] = None,
    polarization_plane: Optional[str] = None,
    m: int = 0,
    precision: str = "c128",
    isurfv_alpha_p: Optional[float] = None,
) -> None:
    """Entry-point for the gpu-tdse-pmd CLI.

    Args:
        amplitude_path: Path to tsurff_amplitude.npy (complex, shape (N_k, lmax+1)).
        out_dir: Output directory.
        isurfv_correction_path: Optional path to isurfv_amplitude_correction.npy.
        theta_N: Number of theta grid points (default 181).
        cartesian_grid: Optional "kperp_max:N_perp:kz_max:N_z" string (linear /
            azimuthally-symmetric (k_perp,k_z) map).
        cartesian_cube: Elliptical only — optional
            "k_xy_max:N_xy:k_z_max:N_z" string for the full (k_x,k_y,k_z) cube
            (needs theta-resolved b(k,theta,phi)).
        polarization_plane: Elliptical only — optional "k_xy_max:N_xy" string
            for the k_z=0 (theta=pi/2) (k_x,k_y) map.
        precision: ``"c128"`` (default) or ``"c64"`` for the angular
            reconstruction GEMM (see :func:`pmd_from_amplitudes`).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    a_lm_np = np.load(amplitude_path)

    # Dispatch on shape: elliptical runs store the directional
    # b(k, theta, phi), 3-D (N_k, N_theta, N_phi); the linear path stores
    # 2-D a_l(k) or b(k, theta). Route 3-D inputs to pmd_elliptical().
    if a_lm_np.ndim == 3:
        delta_b_np = None
        if isurfv_correction_path is not None:
            # Missing correction file must fail loudly rather than silently
            # building an uncorrected PMD.
            delta_b_np = np.load(isurfv_correction_path)
        _run_pmd_elliptical(
            a_lm_np, amplitude_path, out_dir,
            isurfv_correction_np=delta_b_np,
            cartesian_cube=cartesian_cube,
            polarization_plane=polarization_plane,
        )
        return

    a_lm = cp.asarray(a_lm_np)
    N_k = a_lm.shape[0]

    delta_a = None
    alpha_p = 0.0
    if isurfv_correction_path is not None and Path(isurfv_correction_path).exists():
        delta_a = cp.asarray(np.load(isurfv_correction_path))
        # alpha_p (Volkov phase, Mosert-Bauer 2016 Eq. 18/26) prefers an
        # explicit override, else the value isurfv_meta.npz recorded.
        if isurfv_alpha_p is not None:
            alpha_p = float(isurfv_alpha_p)
        else:
            _meta = Path(isurfv_correction_path).parent / "isurfv_meta.npz"
            if _meta.exists():
                _m = np.load(_meta)
                if "alpha_p" in _m.files:
                    alpha_p = float(_m["alpha_p"])

    # k_arr is load-bearing (PMD weight sqrt(2E)=|k|); require the sibling
    # pmd_axes.npz rather than fabricating a grid.
    axes_path = amplitude_path.parent / "pmd_axes.npz"
    if not axes_path.exists():
        raise FileNotFoundError(
            f"pmd_axes.npz not found next to the amplitude {amplitude_path}. "
            "The momentum grid (k_arr) cannot be recovered and must not be "
            "guessed. Re-run t-SURFF to regenerate it, or keep the amplitude "
            "and its sibling pmd_axes.npz together."
        )
    axes = np.load(axes_path)
    k_arr = cp.asarray(axes["k_arr"])

    theta_arr = cp.linspace(0.0, np.pi, theta_N)
    pmd, theta_arr = pmd_from_amplitudes(
        a_lm, k_arr, theta_arr, delta_a, m=m, precision=precision, alpha_p=alpha_p
    )

    np.save(out_dir / "pmd.npy", cp.asnumpy(pmd))
    np.savez(
        out_dir / "pmd_axes.npz",
        k_arr=cp.asnumpy(k_arr),
        theta_arr=cp.asnumpy(theta_arr),
        E_arr=cp.asnumpy(k_arr**2 / 2.0),
    )

    if cartesian_grid is not None:
        kp_max, N_perp, kz_max, N_z = [
            float(x) if i % 2 == 0 else int(x)
            for i, x in enumerate(cartesian_grid.split(":"))
        ]
        pmd_kperp_kz, k_perp, k_z = pmd_cartesian(
            pmd,
            k_arr,
            theta_arr,
            float(kp_max),
            float(kz_max),
            int(N_perp),
            int(N_z),
        )
        pmd_kxkz, k_x, _ = pmd_cartesian(
            pmd,
            k_arr,
            theta_arr,
            float(kp_max),
            float(kz_max),
            int(N_perp),
            int(N_z),
            signed_perp=True,
        )
        np.save(out_dir / "pmd_kxkz.npy", cp.asnumpy(pmd_kxkz))
        np.save(out_dir / "pmd_kperp_kz.npy", cp.asnumpy(pmd_kperp_kz))
        np.savez(
            out_dir / "pmd_cart_axes.npz",
            k_perp=cp.asnumpy(k_perp),
            k_x=cp.asnumpy(k_x),
            k_z=cp.asnumpy(k_z),
        )


def run_pmd_combine(
    pmd_paths: list[Path],
    weights: list[float],
    out_dir: Path,
    *,
    normalise_by_weight_sum: bool = False,
) -> None:
    """Combine already reconstructed PMD probability arrays incoherently."""
    if len(pmd_paths) != len(weights):
        raise ValueError("--pmd and --weight counts must match")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = [cp.asarray(np.load(path)) for path in pmd_paths]

    # Guard against summing unrelated momentum bins: every component must
    # share the same (k, theta) grid as component 0.
    def _load_axes(p: Path):
        ax = Path(p).parent / "pmd_axes.npz"
        return np.load(ax) if ax.exists() else None

    ref_axes = _load_axes(pmd_paths[0])
    if ref_axes is not None:
        for i, p in enumerate(pmd_paths[1:], start=1):
            ax = _load_axes(p)
            if ax is None:
                raise FileNotFoundError(
                    f"component {i} ({p}) has no sibling pmd_axes.npz but "
                    "component 0 does; cannot verify the momentum grid matches."
                )
            for key in ("k_arr", "theta_arr"):
                if key in ref_axes.files and key in ax.files:
                    if not np.array_equal(ref_axes[key], ax[key]):
                        raise ValueError(
                            f"PMD component {i} ({p}) has a different {key} grid "
                            "than component 0; refusing to combine PMDs on "
                            "mismatched momentum/angle grids."
                        )

    combined = combine_pmd_probabilities(list(zip(arrays, weights)))
    weight_sum = float(sum(weights))
    if normalise_by_weight_sum:
        combined = combined / weight_sum
    np.save(out_dir / "pmd.npy", cp.asnumpy(combined))
    axes_src = Path(pmd_paths[0]).parent / "pmd_axes.npz"
    if axes_src.exists():
        axes = np.load(axes_src)
        np.savez(
            out_dir / "pmd_axes.npz",
            **{k: axes[k] for k in axes.files},
            weights=np.asarray(weights, dtype=float),
            normalise_by_weight_sum=np.asarray(bool(normalise_by_weight_sum)),
        )
