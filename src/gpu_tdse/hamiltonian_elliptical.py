"""Planar velocity-gauge Hamiltonian (Bauer 2017, §1.5.6, Eqs. 138–142).

Channels use l²+l+m packing and Δl=±1, Δm=±1 coupling. The compact radial
derivative is D1=M1⁻¹Δ1. Propagator angular coefficients are distinct from
the t-SURFF coefficients of Mosert–Bauer, Eqs. 24–25.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import cupy as cp

from gpu_tdse.basis import c_lm
from gpu_tdse.grid import GridRadialArrays
from gpu_tdse.numerov_elliptical import QpropNumerovOperatorMultiM
from gpu_tdse.lm_index import lm_idx


# ---------------------------------------------------------------------------
# PROPAGATOR coefficient namespace (Bauer 2017 §1.5.6; == qprop do_muller_ellm
# blm/btildelm/dlm/dtildelm at wavefunction.cc:856,954,885,984).
# These are NOT the t-SURFF basis.b_lm/basis.d_lm coefficients.
# ---------------------------------------------------------------------------

def prop_blm(l: int, m: int) -> float:
    """Bauer §1.5.6 propagator b_lm (qprop ``blm``, wavefunction.cc:856).

    b_lm = sqrt((l-m+1)/((2l+1)(2l+3)))
           * [ m*sqrt(l-m+2) - sqrt((l+m+1)*((l+1)(l+2)-m(m-1))) ].

    Couples (l, m) -> (l+1, m-1) in the angular part. Returns 0 for l < |m|.
    """
    if l < abs(m):
        return 0.0
    pre = math.sqrt((l - m + 1.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0)))
    bracket = m * math.sqrt(l - m + 2.0) - math.sqrt(
        (l + m + 1.0) * ((l + 1.0) * (l + 2.0) - m * (m - 1.0))
    )
    return pre * bracket


def prop_btildelm(l: int, m: int) -> float:
    """Bauer §1.5.6 propagator b~_lm (qprop ``btildelm``, wavefunction.cc:954).

    b~_lm = sqrt((l+m+1)/((2l+1)(2l+3)))
            * [ m*sqrt(l+m+2) + sqrt((l-m+1)*((l+1)(l+2)-m(m+1))) ].

    Couples (l, m) -> (l+1, m+1) in the angular part. Returns 0 for l < |m|.
    """
    if l < abs(m):
        return 0.0
    pre = math.sqrt((l + m + 1.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0)))
    bracket = m * math.sqrt(l + m + 2.0) + math.sqrt(
        (l - m + 1.0) * ((l + 1.0) * (l + 2.0) - m * (m + 1.0))
    )
    return pre * bracket


def prop_dlm(l: int, m: int) -> float:
    """Bauer §1.5.6 propagator d_lm (qprop ``dlm``, wavefunction.cc:885).

    d_lm = sqrt((l-m+1)(l-m+2)/((2l+1)(2l+3))).

    Couples (l, m) -> (l+1, m-1) in the mixing (∂_r) part. Returns 0 for l < |m|.
    """
    if l < abs(m):
        return 0.0
    return math.sqrt(
        (l - m + 1.0) * (l - m + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0))
    )


def prop_dtildelm(l: int, m: int) -> float:
    """Bauer §1.5.6 propagator d~_lm (qprop ``dtildelm``, wavefunction.cc:984).

    d~_lm = sqrt((l+m+1)(l+m+2)/((2l+1)(2l+3))).

    Couples (l, m) -> (l+1, m+1) in the mixing (∂_r) part. Returns 0 for l < |m|.
    """
    if l < abs(m):
        return 0.0
    return math.sqrt(
        (l + m + 1.0) * (l + m + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0))
    )


def prop_blm_vec(lvals: np.ndarray, mvals: np.ndarray) -> np.ndarray:
    """Vectorised :func:`prop_blm` over equal-length ``l``/``m`` arrays."""
    l = np.asarray(lvals, dtype=np.float64)
    m = np.asarray(mvals, dtype=np.float64)
    valid = l >= np.abs(m)
    with np.errstate(invalid="ignore"):
        pre = np.sqrt((l - m + 1.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0)))
        bracket = m * np.sqrt(l - m + 2.0) - np.sqrt(
            (l + m + 1.0) * ((l + 1.0) * (l + 2.0) - m * (m - 1.0))
        )
    out = pre * bracket
    return np.where(valid, out, 0.0)


def prop_btildelm_vec(lvals: np.ndarray, mvals: np.ndarray) -> np.ndarray:
    """Vectorised :func:`prop_btildelm`."""
    l = np.asarray(lvals, dtype=np.float64)
    m = np.asarray(mvals, dtype=np.float64)
    valid = l >= np.abs(m)
    with np.errstate(invalid="ignore"):
        pre = np.sqrt((l + m + 1.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0)))
        bracket = m * np.sqrt(l + m + 2.0) + np.sqrt(
            (l - m + 1.0) * ((l + 1.0) * (l + 2.0) - m * (m + 1.0))
        )
    out = pre * bracket
    return np.where(valid, out, 0.0)


def prop_dlm_vec(lvals: np.ndarray, mvals: np.ndarray) -> np.ndarray:
    """Vectorised :func:`prop_dlm`."""
    l = np.asarray(lvals, dtype=np.float64)
    m = np.asarray(mvals, dtype=np.float64)
    valid = l >= np.abs(m)
    with np.errstate(invalid="ignore"):
        out = np.sqrt(
            (l - m + 1.0) * (l - m + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0))
        )
    return np.where(valid, out, 0.0)


def prop_dtildelm_vec(lvals: np.ndarray, mvals: np.ndarray) -> np.ndarray:
    """Vectorised :func:`prop_dtildelm`."""
    l = np.asarray(lvals, dtype=np.float64)
    m = np.asarray(mvals, dtype=np.float64)
    valid = l >= np.abs(m)
    with np.errstate(invalid="ignore"):
        out = np.sqrt(
            (l + m + 1.0) * (l + m + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0))
        )
    return np.where(valid, out, 0.0)


# ---------------------------------------------------------------------------
# 2×2 sub-block constructors (Bauer Eq. 142). Rows ordered (l,m), (l+1, m∓1).
# These are the matrices the B/B~ transforms diagonalise to diag(-1, +1).
# ---------------------------------------------------------------------------

def prop_L_matrix(l: int, m: int, eta: float) -> np.ndarray:
    """Untilded mixing 2×2 ``L^{lm} = d_lm [[0, e^{-iη}], [e^{iη}, 0]]`` (Eq. 142).

    Rows/cols: channel (l, m) (index 0), channel (l+1, m-1) (index 1).
    Satisfies ``B L^{lm} B† = d_lm·diag(-1, +1)`` with
    ``B = (1/√2)[[-e^{iη}, 1], [e^{iη}, 1]]``.
    """
    expp = np.exp(1j * eta)
    expm = np.exp(-1j * eta)
    return prop_dlm(l, m) * np.array([[0.0, expm], [expp, 0.0]], dtype=complex)


def prop_Ltilde_matrix(l: int, m: int, eta: float) -> np.ndarray:
    """Tilded mixing 2×2 ``L~^{lm} = d~_lm [[0, e^{iη}], [e^{-iη}, 0]]`` (Eq. 142).

    Rows/cols: channel (l, m) (index 0), channel (l+1, m+1) (index 1).
    Satisfies ``B~ L~^{lm} B~† = d~_lm·diag(-1, +1)`` with
    ``B~ = (1/√2)[[-e^{-iη}, 1], [e^{-iη}, 1]]``.
    """
    expp = np.exp(1j * eta)
    expm = np.exp(-1j * eta)
    return prop_dtildelm(l, m) * np.array(
        [[0.0, expp], [expm, 0.0]], dtype=complex
    )


def prop_P_matrix(l: int, m: int, eta: float) -> np.ndarray:
    """Untilded angular 2×2 ``P^{lm} = b_lm [[0, e^{-iη}], [-e^{iη}, 0]]`` (Eq. 142)."""
    expp = np.exp(1j * eta)
    expm = np.exp(-1j * eta)
    return prop_blm(l, m) * np.array([[0.0, expm], [-expp, 0.0]], dtype=complex)


def prop_Ptilde_matrix(l: int, m: int, eta: float) -> np.ndarray:
    """Tilded angular 2×2 ``P~^{lm} = b~_lm [[0, e^{iη}], [-e^{-iη}, 0]]`` (Eq. 142)."""
    expp = np.exp(1j * eta)
    expm = np.exp(-1j * eta)
    return prop_btildelm(l, m) * np.array(
        [[0.0, expp], [-expm, 0.0]], dtype=complex
    )


def B_matrix(eta: float) -> np.ndarray:
    """Untilded transform ``B = (1/√2)[[-e^{iη}, 1], [e^{iη}, 1]]`` (Bauer p. 35)."""
    expp = np.exp(1j * eta)
    return (1.0 / math.sqrt(2.0)) * np.array(
        [[-expp, 1.0], [expp, 1.0]], dtype=complex
    )


def Btilde_matrix(eta: float) -> np.ndarray:
    """Tilded transform ``B~ = (1/√2)[[-e^{-iη}, 1], [e^{-iη}, 1]]`` (Bauer p. 35)."""
    expm = np.exp(-1j * eta)
    return (1.0 / math.sqrt(2.0)) * np.array(
        [[-expm, 1.0], [expm, 1.0]], dtype=complex
    )


class EllipticalRadialHamiltonian:
    """Elliptical xy-plane velocity-gauge Hamiltonian over ``(NLM, Nr)``.

    Sibling of (not subclass of) :class:`RadialHamiltonian`. The field-free
    radial part ``H0`` is delegated to a :class:`QpropNumerovOperatorMultiM`
    (m-independent); the dipole coupling is the Δm=±1 elliptical generator
    (Bauer §1.5.6 Eq. 142), driven by the two real fields ``A_x``, ``A_y``.
    """

    def __init__(
        self,
        ga: GridRadialArrays,
        V_radial: cp.ndarray,
        *,
        V_im: Optional[cp.ndarray] = None,
        radial_operator: QpropNumerovOperatorMultiM,
    ) -> None:
        if not getattr(ga, "is_multi_m", False):
            raise ValueError(
                "EllipticalRadialHamiltonian requires a multi_m GridRadialArrays"
            )
        if radial_operator is None:
            raise ValueError(
                "EllipticalRadialHamiltonian requires a "
                "QpropNumerovOperatorMultiM radial_operator"
            )
        if getattr(radial_operator, "V_im", None) is not V_im:
            raise ValueError(
                "radial_operator.V_im must match EllipticalRadialHamiltonian.V_im"
            )

        self.ga = ga
        self.V_radial = V_radial
        self.V_im = V_im
        self.radial_operator = radial_operator

        self.lmax = int(ga.grid.lmax)
        self.nlm = int(ga.nlm_total)
        table = np.asarray(ga.lm_table)
        self._l_table = table[:, 0].astype(np.int64)
        self._m_table = table[:, 1].astype(np.int64)

        # Precompute the up-coupling block list (l, m) -> (l+1, m∓1) with the
        # prop_* coefficients. Only l in [0, lmax-1] (need l+1 <= lmax).
        self._untilded: list[tuple[int, int, float, float]] = []
        self._tilded: list[tuple[int, int, float, float]] = []
        for l in range(self.lmax):
            for m in range(-l, l + 1):
                # untilded couples (l, m) <-> (l+1, m-1); m-1 in [-(l+1), l+1]
                self._untilded.append(
                    (
                        lm_idx(l, m),
                        lm_idx(l + 1, m - 1),
                        prop_blm(l, m),
                        prop_dlm(l, m),
                    )
                )
                # tilded couples (l, m) <-> (l+1, m+1)
                self._tilded.append(
                    (
                        lm_idx(l, m),
                        lm_idx(l + 1, m + 1),
                        prop_btildelm(l, m),
                        prop_dtildelm(l, m),
                    )
                )

    # -- field-free radial part (m-independent) ----------------------------

    def apply_H0_physical(self, u: cp.ndarray) -> cp.ndarray:
        """Field-free Hermitian H0 over (NLM, Nr) (no IAP)."""
        return self.radial_operator.apply_h0_physical(u)

    def apply_H0_absorbing(self, u: cp.ndarray) -> cp.ndarray:
        """Field-free H0 with IAP over (NLM, Nr)."""
        return self.radial_operator.apply_h0_absorbing(u)

    # -- elliptical dipole coupling (Δm=±1) -----------------------------------

    def apply_H_dip_only_cpu(
        self, u: cp.ndarray, A_x: float, A_y: float
    ) -> cp.ndarray:
        """Elliptical velocity-gauge dipole coupling ``H_dip u`` (Eq. 142).

        ``H_dip = -i(A_x p_x + A_y p_y)``. The xy-plane terms couple
        ``(l, m)`` to ``(l±1, m±1)`` via the Bauer §1.5.6 prop_* coefficients.

        Despite the ``_cpu`` name (the elliptical pipeline's reference contract),
        the computation runs on whatever device ``u`` lives on (cupy here) — it
        is a dense, non-fused reference matvec, not a fused production kernel.

        Args:
            u: Wavefunction ``(NLM, Nr)`` complex.
            A_x, A_y: Real vector-potential components at the evaluation time.

        Returns:
            ``H_dip @ u``, shape ``(NLM, Nr)``, complex128.
        """
        u_c = u.astype(cp.complex128, copy=False)
        out = cp.zeros_like(u_c)

        Atil = complex(A_x) + 1j * complex(A_y)
        Amag = abs(Atil)
        if Amag == 0.0:
            return out

        # ∂_r u for every channel via the compact Numerov first derivative.
        du = self.radial_operator.apply_d1(u_c)  # (NLM, Nr) complex128

        eta = math.atan2(float(A_y), float(A_x))
        expp = cp.asarray(np.exp(1j * eta))
        expm = cp.asarray(np.exp(-1j * eta))
        r_inv = self.ga.r_inv  # (Nr,)

        half_i_Amag = 0.5j * Amag

        # Untilded up-coupling blocks: (l,m) [top] <-> (l+1, m-1) [bot].
        #   H_ang^{lm} = (i|A|/2r) b [[0, e^{-iη}], [-e^{iη}, 0]]
        #   H_mix^{lm} = -(i|A|/2) d [[0, e^{-iη}], [e^{iη}, 0]] ∂_r
        for top, bot, b, d in self._untilded:
            # off-diagonal (top <- bot): ang (i|A|/2r) b e^{-iη} ; mix -(i|A|/2) d e^{-iη} ∂_r
            ang_tb = (half_i_Amag * b) * expm * r_inv  # (Nr,)
            mix_tb = (-half_i_Amag * d) * expm
            out[top] += ang_tb * u_c[bot] + mix_tb * du[bot]
            # off-diagonal (bot <- top): ang -(i|A|/2r) b e^{iη} ; mix -(i|A|/2) d e^{iη} ∂_r
            ang_bt = (-half_i_Amag * b) * expp * r_inv
            mix_bt = (-half_i_Amag * d) * expp
            out[bot] += ang_bt * u_c[top] + mix_bt * du[top]

        # Tilded up-coupling blocks: (l,m) [top] <-> (l+1, m+1) [bot].
        #   H~_ang^{lm} = (i|A|/2r) b~ [[0, e^{iη}], [-e^{-iη}, 0]]
        #   H~_mix^{lm} = +(i|A|/2) d~ [[0, e^{iη}], [e^{-iη}, 0]] ∂_r
        for top, bot, bt, dt in self._tilded:
            ang_tb = (half_i_Amag * bt) * expp * r_inv
            mix_tb = (half_i_Amag * dt) * expp
            out[top] += ang_tb * u_c[bot] + mix_tb * du[bot]
            ang_bt = (-half_i_Amag * bt) * expm * r_inv
            mix_bt = (half_i_Amag * dt) * expm
            out[bot] += ang_bt * u_c[top] + mix_bt * du[top]

        return out


    # -- diagonal-dominance diagnostic --------------------------------------

    def tridiag_diagonal_dominance(
        self,
        *,
        l: int,
        m: int,
        dt: float,
        A_x: float,
        A_y: float,
    ) -> float:
        """Diagonal-dominance ratio of the elliptical mixing tridiagonal solve.

        For the Bauer Eq. 143/144 mixing solve ``(Y_+)^{-1} Y_-`` with
        ``Y_± = M1 ± ζ d L diag(-1,1) D1`` and ``ζ = Δt|A~|/8``, the tridiagonal
        system inverted (per qprop ``solve_toep`` / ``zgtsv2StridedBatch``) has
        constant bands ``OOS ∓ ζ d`` (off-diagonal) and ``TOT`` (diagonal), where
        ``OOS = 1/6``, ``TOT = 2/3``. The diagonal-dominance ratio is
        ``|diag| / (|lower| + |upper|)``.

        At typical parameters ``|ζ d| ~ 1e-4 << OOS = 1/6``, so the bands are
        essentially the constant Numerov ``M1`` band ``[1/6, 2/3, 1/6]`` and
        the ratio is ~2.0 — i.e. strict diagonal dominance (``2/3 > 1/3``),
        well-conditioned for the no-pivot Thomas / ``zgtsv2StridedBatch`` solve.
        The physical criterion is ``ratio > 1``; a ratio ``< 1`` would lose
        diagonal dominance and warrant a pivoting fallback (qprop's own
        no-pivot ``solve_toep`` works at ratio 2.0, so this is a check, not
        a blocker).

        Args:
            l, m: worst-case channel (largest ``d_lm`` typically at the boundary
                of the triangle, but the bands themselves are radius- and
                m-independent given ``d``; pass the channel of interest).
            dt: timestep.
            A_x, A_y: vector potential at peak (worst case is peak ``|A~|``).

        Returns:
            ``|diag| / (|lower| + |upper|)`` for the worst of the four mixing
            blocks (untilded/tilded × Y_+/Y_-).
        """
        OOS = 1.0 / 6.0
        TOT = 2.0 / 3.0
        Amag = math.hypot(float(A_x), float(A_y))
        zeta = float(dt) * Amag / 8.0
        d = prop_dlm(l, m)
        dt_ = prop_dtildelm(l, m)
        worst = 1.0e30
        for dval in (d, dt_):
            for sign in (+1.0, -1.0):
                lower = abs(OOS - sign * zeta * dval)
                upper = abs(OOS + sign * zeta * dval)
                off = lower + upper
                ratio = abs(TOT) / off if off > 0.0 else float("inf")
                worst = min(worst, ratio)
        return worst
