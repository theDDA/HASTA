"""Banded compact derivative D1=M1⁻¹Δ1 (Bauer–Koval, Eq. 34).

The endpoint corners give the Toeplitz inverse √3(√3−2)^|i−j|. A shared-memory
stencil applies its truncated profile; construction checks truncation error.
"""

from __future__ import annotations

import numpy as np
import cupy as cp

from gpu_tdse.propagator._tri_kernels import channel_grid

TILE = 256
# Production half-widths: exact to 1e-16 in c128, 1e-7 in c64 (measured at
# construction against TRUNC_TOL).
K_C128 = 28
K_C64 = 12
# Relative 1-norm truncation error ``||B - B_K||_1 / ||B||_1`` allowed per
# output dtype (measured from the computed inverse at construction).
TRUNC_TOL = {"c128": 1e-16, "c64": 1e-7}
_SMEM_LIMIT = 48 * 1024  # static/default dynamic shared-memory ceiling


def build_banded_inverse(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    K: int,
    *,
    block: int = 256,
) -> tuple[np.ndarray, float]:
    """Toeplitz profile ``(2K+1,)`` of ``M1^{-1}`` and its truncation error.

    Orientation (the one the kernel consumes): tap ``k`` of row ``i`` is
    ``B[i, i + k - K]``, i.e. ``out_i = sum_k profile[k] * du[i + k - K]``.

    Solves ``M1 X = I`` in column blocks (band storage as in
    :func:`gpu_tdse.numerov.build_qprop_m1_bands`: ``lower[0] == upper[-1] == 0``);
    column ``j`` of ``X`` is row ``j`` of ``B`` because M1 is symmetric, so
    tap ``k`` of row ``j`` is read off as ``X[j - k + K, j]``. Measures
    ``max_j sum_{|i-j|>K} |X[i,j]| / max_j sum_i |X[i,j]|`` (relative 1-norm
    error of the truncated operator; equals the inf-norm by symmetry) and
    checks every row's taps against one profile (Toeplitz check).
    """
    from scipy.linalg import solve_banded

    lower = np.asarray(lower, dtype=np.float64)
    diag = np.asarray(diag, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    N = diag.shape[0]
    K = int(K)
    ab = np.zeros((3, N), dtype=np.float64)
    ab[0, 1:] = upper[:-1]
    ab[1] = diag
    ab[2, :-1] = lower[1:]

    rows = np.arange(N)
    k_idx = np.arange(2 * K + 1)[:, None]
    profile = np.zeros(2 * K + 1, dtype=np.float64)
    filled = np.zeros(2 * K + 1, dtype=bool)
    max_colsum = 0.0
    max_tail = 0.0
    max_dev = 0.0
    # Columns actually solved. Every functional below (column sum, out-of-band
    # tail, Toeplitz deviation) is translation invariant away from the ends, so
    # a head / middle / tail window carries every distinct column -- and the
    # ends, where a non-Eq.34 corner would show up, are exactly what the head
    # and tail windows are. Solving all N columns is O(N^2): 55 s at Nr=40000,
    # minutes at the Nr=80000 THz shapes, for no extra information.
    starts = (
        list(range(0, N, block))
        if N <= 3 * block
        else [0, ((N // 2) // block) * block, N - block]
    )
    for j0 in starts:
        j1 = min(N, j0 + block)
        cols = np.arange(j0, j1)
        E = np.zeros((N, j1 - j0), dtype=np.float64)
        E[cols, cols - j0] = 1.0
        X = solve_banded((1, 1), ab, E)
        absX = np.abs(X)
        off = rows[:, None] - cols[None, :]  # i - j
        inband = np.abs(off) <= K
        max_colsum = max(max_colsum, float(absX.sum(axis=0).max()))
        max_tail = max(max_tail, float((absX * ~inband).sum(axis=0).max()))
        # Row-oriented band: tap k of row j is B[j, j + k - K] = X[j - k + K, j]
        # (symmetry). Taps outside [0, N) stay zero; the kernel zero-pads the
        # same way.
        band = np.zeros((2 * K + 1, j1 - j0), dtype=np.float64)
        ii, jj = np.nonzero(inband)
        band[cols[jj] - ii + K, jj] = X[ii, jj]
        i_of = cols[None, :] - k_idx + K
        inrange = (i_of >= 0) & (i_of < N)
        # Profile tap k from the first row that has it in range; every row's
        # in-range taps must then agree with it (Toeplitz check).
        avail = inrange.any(axis=1) & ~filled
        first = inrange.argmax(axis=1)
        profile[avail] = band[avail, first[avail]]
        filled |= avail
        max_dev = max(max_dev, float((np.abs(band - profile[:, None]) * inrange).max()))
    scale = np.abs(profile).max()
    if max_dev > 64.0 * np.finfo(np.float64).eps * scale:
        # ponytail: Toeplitz profile only. A non-Eq.34 corner needs a
        # (2K+1, Nr) band read from global memory in the kernel, indexed
        # [k, i] with tap k of ROW i = B[i, i + k - K] (this row orientation,
        # not the column solve's) -- transposing it would apply B^T.
        raise ValueError(
            f"M1^-1 band is not Toeplitz (max deviation {max_dev:.3e}, "
            f"scale {scale:.3e}); the banded D1 kernel assumes the Eq. 34 corner"
        )
    trunc_err = max_tail / max_colsum
    return profile, float(trunc_err)


# One template, two instantiations (complex128 / complex64 in-out). The c64
# kernel upcasts on load, forms Delta1 and accumulates the (2K+1)-tap dot in
# double, and rounds once on store.
_SRC_TEMPLATE = r"""
#include <cuComplex.h>

#define TILE 256

extern "C" __global__ void __launch_bounds__(TILE)
@NAME@(const @IN_T@* __restrict__ u,
       @OUT_T@* __restrict__ out,
       const double* __restrict__ band,
       double lower_const, double diag_const, double upper_const,
       double corner_diag_lo, double corner_diag_hi,
       int K, long long N, int nb)
{
    extern __shared__ double2 smem[];
    const int W = TILE + 2 * K;             /* du window [i0-K, i0+TILE+K) */
    double2* us  = smem;                    /* u window  [i0-K-1, i0+TILE+K] : W+2 */
    double2* dus = us + (W + 2);            /* Delta1 u on the du window     : W   */
    double*  bs  = (double*)(dus + W);      /* M1^-1 Toeplitz profile        : 2K+1 */

    /* Channel index spills into blockIdx.z past the 65535 gridDim.y limit
       (elliptical NLM = (lmax+1)^2 passes it at lmax >= 255); the last
       z-slab is padded, hence the block-uniform early return. */
    const long long c  = (long long)blockIdx.y
                       + (long long)blockIdx.z * gridDim.y;
    if (c >= nb) return;
    const long long i0 = (long long)blockIdx.x * TILE;
    const int tid = threadIdx.x;
    const @IN_T@* uc = u + c * N;

    for (int s = tid; s < W + 2; s += TILE) {
        long long j = i0 - K - 1 + s;
        double2 v = make_double2(0.0, 0.0);
        if (j >= 0 && j < N) {
            @IN_T@ x = uc[j];
            v = make_double2((double)x.x, (double)x.y);
        }
        us[s] = v;
    }
    for (int s = tid; s < 2 * K + 1; s += TILE) {
        bs[s] = band[s];
    }
    __syncthreads();

    for (int s = tid; s < W; s += TILE) {
        long long j = i0 - K + s;
        double2 acc = make_double2(0.0, 0.0);
        if (j >= 0 && j < N) {
            double dg = diag_const;
            if (j == N - 1) {
                dg = corner_diag_hi;
            } else if (j == 0) {
                dg = corner_diag_lo;
            }
            double2 x = us[s + 1];
            acc.x = dg * x.x;
            acc.y = dg * x.y;
            if (j > 0) {
                double2 a = us[s];
                acc.x += lower_const * a.x;
                acc.y += lower_const * a.y;
            }
            if (j + 1 < N) {
                double2 b = us[s + 2];
                acc.x += upper_const * b.x;
                acc.y += upper_const * b.y;
            }
        }
        dus[s] = acc;
    }
    __syncthreads();

    const long long i = i0 + tid;
    if (i >= N) return;
    double re = 0.0, im = 0.0;
    #pragma unroll 4
    for (int k = 0; k <= 2 * K; ++k) {
        double b = bs[k];
        double2 d = dus[tid + k];
        re += b * d.x;
        im += b * d.y;
    }
    out[c * N + i] = @STORE@;
}
"""

_VARIANTS = {
    "c128": ("d1_banded_apply_c128", "cuDoubleComplex", "cuDoubleComplex",
             "make_cuDoubleComplex(re, im)"),
    "c64": ("d1_banded_apply_c64", "cuFloatComplex", "cuFloatComplex",
            "make_cuFloatComplex((float)re, (float)im)"),
}

KERNEL_SOURCES = {
    key: (
        _SRC_TEMPLATE.replace("@NAME@", name)
        .replace("@IN_T@", in_t)
        .replace("@OUT_T@", out_t)
        .replace("@STORE@", store)
    )
    for key, (name, in_t, out_t, store) in _VARIANTS.items()
}
_kernels: dict[str, cp.RawKernel] = {}


def _kernel(key: str) -> cp.RawKernel:
    kern = _kernels.get(key)
    if kern is None:
        kern = cp.RawKernel(KERNEL_SOURCES[key], _VARIANTS[key][0])
        kern.compile()
        _kernels[key] = kern
    return kern


def smem_bytes(K: int) -> int:
    W = TILE + 2 * int(K)
    return (W + 2) * 16 + W * 16 + (2 * int(K) + 1) * 8


class BandedD1Solver:
    """``out = M1^{-1} Delta1 u`` via the truncated Toeplitz band of ``M1^{-1}``.

    ``m1_*_row`` are the ``(Nr,)`` M1 bands (l/m-independent), ``d1_consts``
    the Delta1 stencil ``(lower, diag, upper, corner_lo, corner_hi)``. ``K``
    is the c128 half-width, ``K_c64`` (``<= K``) the c64 one: the c64 band is
    the centred ``2 K_c64 + 1`` slice of the same Toeplitz profile, so one
    host solve serves both. ``solve_c128`` / ``solve_c64`` launch one
    RawKernel and allocate nothing; each raises on first use if its width is
    too small for that dtype.
    """

    def __init__(
        self,
        m1_lower_row,
        m1_diag_row,
        m1_upper_row,
        d1_consts: tuple[float, float, float, float, float],
        *,
        K: int = K_C128,
        K_c64: int | None = None,
        Nr: int,
    ) -> None:
        self.K = int(K)
        self.K_c64 = self.K if K_c64 is None else int(K_c64)
        self.Nr = int(Nr)
        if self.K < 1 or not 1 <= self.K_c64 <= self.K:
            raise ValueError(
                f"banded D1 half-widths must satisfy 1 <= K_c64 <= K, got "
                f"K={K}, K_c64={K_c64}"
            )
        self.smem = smem_bytes(self.K)
        if self.smem > _SMEM_LIMIT:
            raise ValueError(
                f"banded D1 K={self.K} needs {self.smem} B shared memory "
                f"(> {_SMEM_LIMIT} B); K <= 60 fits"
            )
        profile, err = build_banded_inverse(
            cp.asnumpy(m1_lower_row), cp.asnumpy(m1_diag_row),
            cp.asnumpy(m1_upper_row), self.K,
        )
        if profile.shape[0] != 2 * self.K + 1:
            raise ValueError("band profile length mismatch")
        # The c64 slice drops the taps K_c64 < |k| <= K on both sides; their
        # weight adds to the measured tail (interior columns carry every tap,
        # so the column-sum normalisation of ``err`` is the same one).
        dropped = 2.0 * float(np.abs(profile[self.K + self.K_c64 + 1:]).sum())
        self.trunc_err = {
            "c128": float(err),
            "c64": float(err) + dropped / float(np.abs(profile).sum()),
        }
        if self.trunc_err["c64"] > TRUNC_TOL["c64"]:
            raise ValueError(
                f"banded D1 K_c64={self.K_c64}: truncation error "
                f"{self.trunc_err['c64']:.3e} exceeds the c64 floor "
                f"{TRUNC_TOL['c64']:.0e} (K >= 12 for c64, K >= 28 for c128)"
            )
        band = cp.ascontiguousarray(cp.asarray(profile, dtype=cp.float64))
        lo, hi = self.K - self.K_c64, self.K + self.K_c64 + 1
        self._band = {"c128": band, "c64": cp.ascontiguousarray(band[lo:hi])}
        self._K = {"c128": self.K, "c64": self.K_c64}
        self._smem = {"c128": self.smem, "c64": smem_bytes(self.K_c64)}
        self._consts = tuple(cp.float64(float(v)) for v in d1_consts)
        self._checked = {"c128": False, "c64": False}
        for key in ("c128", "c64"):
            _kernel(key)

    @property
    def band(self) -> cp.ndarray:
        """The full ``(2K+1,)`` c128 profile."""
        return self._band["c128"]

    def _check(self, key: str) -> None:
        if not self._checked[key]:
            if self.trunc_err[key] > TRUNC_TOL[key]:
                raise ValueError(
                    f"banded D1 K={self._K[key]}: truncation error "
                    f"{self.trunc_err[key]:.3e} exceeds the {key} tolerance "
                    f"{TRUNC_TOL[key]:.0e}"
                )
            self._checked[key] = True

    def _launch(self, key: str, u: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        self._check(key)
        nb, N = u.shape
        if N != self.Nr:
            raise ValueError(f"expected Nr={self.Nr}, got {N}")
        if out.shape != u.shape:
            raise ValueError(f"out shape mismatch: expected {u.shape}, got {out.shape}")
        if not (u.flags.c_contiguous and out.flags.c_contiguous):
            raise ValueError("u and out must be C-contiguous")
        lo, di, up, clo, chi = self._consts
        _kernel(key)(
            channel_grid(max(1, (N + TILE - 1) // TILE), nb),
            (TILE,),
            (u, out, self._band[key], lo, di, up, clo, chi,
             cp.int32(self._K[key]), cp.int64(N), cp.int32(nb)),
            shared_mem=self._smem[key],
        )
        return out

    def solve_c128(self, u: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        if u.dtype != cp.complex128 or out.dtype != cp.complex128:
            raise TypeError("solve_c128 needs complex128 u and out")
        return self._launch("c128", u, out)

    def solve_c64(self, u: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        if u.dtype != cp.complex64 or out.dtype != cp.complex64:
            raise TypeError("solve_c64 needs complex64 u and out")
        return self._launch("c64", u, out)
