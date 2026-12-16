"""GPU (cupy RawKernel) builder for the real spherical-harmonic basis Y_{l,|m|}(theta, phi=0).

Companion to :func:`gpu_tdse.basis.y_lm_phi0`. Keeps the basis build on-device
when ``xp=cp`` (no host scipy/numpy round-trip): one thread per theta marches the
fully-normalised associated-Legendre upward l-recurrence in registers, writing a
contiguous (n_theta, lmax+1) row. Same recurrence/convention as the numpy path
(Condon-Shortley included), so the two agree to ~1e-11.

Why a fused kernel and not a cupy per-l loop: the recurrence is sequential in l,
so a Python loop of cupy vector ops fires ~lmax kernels and is launch-bound
(measured slower than numpy at lmax=2500). Doing the whole l-march inside one
kernel is a single launch, fully parallel over theta.
"""

from __future__ import annotations

import math

import cupy as cp

# One thread per theta node. Each thread:
#   x = cos(theta_j); somx2 = sqrt(max(1-x^2,0)) = sin(theta_j) on [0, pi]
#   seed  bar P_m^m   = pmm_norm * somx2^m        (CS phase folded into pmm_norm)
#   seed  bar P_{m+1}^m = sqrt(2m+3) * x * bar P_m^m
#   recur bar P_l^m   = a_l (x bar P_{l-1}^m - b_l bar P_{l-2}^m)
# Output Y is (n_theta, lmax+1) row-major, pre-zeroed (columns l<|m| stay 0).
_YLM_SRC = r"""
extern "C" __global__
void ylm_phi0_recurrence(
        const double* __restrict__ x,   // (n_theta,) = cos(theta)
        double* __restrict__ Y,         // (n_theta, lmax+1) row-major, pre-zeroed
        const int n_theta,
        const int lmax,                 // inclusive
        const int m_abs,
        const double pmm_norm)          // (-1)^m sqrt((2m+1)/4pi) sqrt((2m-1)!!/(2m)!!)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_theta) return;
    const long long L = (long long)lmax + 1;
    double xj = x[j];
    double s2 = 1.0 - xj * xj;
    double somx2 = s2 > 0.0 ? sqrt(s2) : 0.0;

    double pmm = pmm_norm;
    for (int i = 0; i < m_abs; ++i) pmm *= somx2;   // pmm_norm * somx2^m

    double* Yj = Y + (long long)j * L;
    Yj[m_abs] = pmm;
    if (m_abs + 1 <= lmax) {
        double pmmp1 = sqrt((double)(2 * m_abs + 3)) * xj * pmm;
        Yj[m_abs + 1] = pmmp1;
        double yl2 = pmm;    // bar P_{l-2}
        double yl1 = pmmp1;  // bar P_{l-1}
        for (int l = m_abs + 2; l <= lmax; ++l) {
            double dl = (double)l;
            double dlm1 = (double)(l - 1);
            double mm = (double)m_abs * (double)m_abs;
            double a = sqrt((4.0 * dl * dl - 1.0) / (dl * dl - mm));
            double b = sqrt((dlm1 * dlm1 - mm) / (4.0 * dlm1 * dlm1 - 1.0));
            double yl = a * (xj * yl1 - b * yl2);
            Yj[l] = yl;
            yl2 = yl1;
            yl1 = yl;
        }
    }
}
"""

_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = cp.RawKernel(_YLM_SRC, "ylm_phi0_recurrence")
    return _KERNEL


def _pmm_norm(m_abs: int) -> float:
    """Host-side seed normalisation: (-1)^m sqrt((2m+1)/4pi) sqrt((2m-1)!!/(2m)!!)."""
    dfact_ratio = 1.0  # prod_{k=1..m} (2k-1)/(2k)
    for k in range(1, m_abs + 1):
        dfact_ratio *= (2.0 * k - 1.0) / (2.0 * k)
    return ((-1.0) ** m_abs) * math.sqrt((2.0 * m_abs + 1.0) / (4.0 * math.pi)) * math.sqrt(dfact_ratio)


def y_lm_phi0_gpu(lmax: int, m: int, theta_cp: cp.ndarray) -> cp.ndarray:
    """Y_{l,|m|}(theta, phi=0) on the GPU; shape (theta.size, lmax+1), float64.

    Args:
        lmax: Maximum l (inclusive). Output has ``lmax + 1`` columns.
        m: Magnetic quantum number; ``|m|`` is used.
        theta_cp: 1-D cupy array of theta in [0, pi].

    Returns:
        cupy.ndarray (n_theta, lmax+1) matching ``basis.y_lm_phi0`` to ~1e-11.
    """
    theta_cp = cp.ascontiguousarray(theta_cp, dtype=cp.float64)
    n_theta = int(theta_cp.size)
    m_abs = abs(int(m))
    Y = cp.zeros((n_theta, lmax + 1), dtype=cp.float64)
    if m_abs > lmax or n_theta == 0:
        return Y
    x = cp.cos(theta_cp)
    block = 128
    grid = (n_theta + block - 1) // block
    _kernel()(
        (grid,),
        (block,),
        (x, Y, cp.int32(n_theta), cp.int32(lmax), cp.int32(m_abs), cp.float64(_pmm_norm(m_abs))),
    )
    return Y
