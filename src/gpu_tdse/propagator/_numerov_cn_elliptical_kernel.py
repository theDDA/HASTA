"""Planar velocity-gauge Numerov CN operator (Bauer 2017, §1.5.6, Eq. 142).

Computes M2·u + sign·pref·(A_abs·u + M2·H_dip(u)), with four-neighbour
angular gathering and a separately evaluated compact radial derivative.
"""

from __future__ import annotations

import os

import numpy as np
import cupy as cp

from gpu_tdse.lm_index import lm_idx
from gpu_tdse.hamiltonian_elliptical import (
    prop_blm,
    prop_btildelm,
    prop_dlm,
    prop_dtildelm,
)
from gpu_tdse.propagator._numerov_cn_kernel import (
    _make_inline_h0_src,
    inline_h0_args,
)
from gpu_tdse.propagator._tri_kernels import channel_grid


_CN_NUMEROV_ELL_SRC = r"""
#include <cuComplex.h>

static __device__ __forceinline__
cuDoubleComplex cscale(double a, cuDoubleComplex z)
{
    return make_cuDoubleComplex(a * cuCreal(z), a * cuCimag(z));
}

// Elliptical dipole gather at radial point (l,m)=channel c, radial index i.
// Returns sum over the four (l+-1, m-+1)/(l+-1, m+-1) neighbours of
//   phase_slot * ( ang_b * r_inv[i] * u[nbr,i] + mix_d * du[nbr,i] ).
// The overall 1/2 * i * |A| prefactor is applied by the caller.
static __device__ __forceinline__
cuDoubleComplex elliptical_dipole_at(
    const cuDoubleComplex* __restrict__ u,
    const cuDoubleComplex* __restrict__ du,
    const double* __restrict__ r_inv,
    const int* __restrict__ nbr,        // (NLM,4) neighbour channel idx (-1 absent)
    const double* __restrict__ ang_b,   // (NLM,4) angular real coeff
    const double* __restrict__ mix_d,   // (NLM,4) mixing real coeff
    cuDoubleComplex expp,               // e^{+ieta}
    cuDoubleComplex expm,               // e^{-ieta}
    int c,
    int i,
    int N)
{
    cuDoubleComplex acc = make_cuDoubleComplex(0.0, 0.0);
    double rinv = r_inv[i];
    int base = c * 4;
    // Per-slot phase: slots 0,3 -> expm; slots 1,2 -> expp.
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int nb_c = nbr[base + s];
        if (nb_c < 0) continue;
        int off = nb_c * N + i;
        // ang_b * r_inv * u[nbr] + mix_d * du[nbr]
        cuDoubleComplex term = cuCadd(
            cscale(ang_b[base + s] * rinv, u[off]),
            cscale(mix_d[base + s], du[off])
        );
        cuDoubleComplex phase = (s == 1 || s == 2) ? expp : expm;
        acc = cuCadd(acc, cuCmul(phase, term));
    }
    return acc;
}


extern "C" __global__
void cn_numerov_elliptical_rt(
    const cuDoubleComplex* __restrict__ h0_phys_lower,
    const cuDoubleComplex* __restrict__ h0_phys_diag,
    const cuDoubleComplex* __restrict__ h0_phys_upper,
    const double* __restrict__ V_im,
    const cuDoubleComplex* __restrict__ u,
    const cuDoubleComplex* __restrict__ du,
    const double* __restrict__ r_inv,
    const int* __restrict__ nbr,
    const double* __restrict__ ang_b,
    const double* __restrict__ mix_d,
    const int* __restrict__ l_of_c,     // (NLM,) l value per channel (for corner)
    cuDoubleComplex* __restrict__ out,
    double pref_re,
    double pref_im,
    double m_diag_const,
    double m_off_const,
    double m_corner_value,
    double Amag,
    double eta,
    int sign,
    int has_iap,
    int first_nonzero_V_im,
    int has_dipole,
    int has_coulomb_corner,
    int N,
    int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y + blockIdx.z * gridDim.y;
    if (i >= N || c >= nb) return;

    int off = c * N + i;
    // Coulomb-cusp corner applies to the l==0 channel only, at i==0.
    int corner = has_coulomb_corner && (l_of_c[c] == 0) && i == 0;
    double m_diag_v = corner ? m_corner_value : m_diag_const;
    double m_lower_v = i == 0 ? 0.0 : m_off_const;
    double m_upper_v = i + 1 == N ? 0.0 : m_off_const;

    int iap_reaches_row = has_iap && first_nonzero_V_im < N
        && i + 1 >= first_nonzero_V_im;
    // Per-l bands (lmax+1, Nr): row l_of_c[c], column i.
    int boff = l_of_c[c] * N + i;
    cuDoubleComplex a_diag_v = h0_phys_diag[boff];
    cuDoubleComplex a_lower_v = h0_phys_lower[boff];
    cuDoubleComplex a_upper_v = h0_phys_upper[boff];
    if (iap_reaches_row) {
        double V_im_self = V_im[i];
        double V_im_left = (i > 0) ? V_im[i - 1] : 0.0;
        double V_im_right = (i + 1 < N) ? V_im[i + 1] : 0.0;
        a_diag_v = cuCadd(
            a_diag_v,
            make_cuDoubleComplex(0.0, -V_im_self * m_diag_v)
        );
        a_lower_v = cuCadd(
            a_lower_v,
            make_cuDoubleComplex(0.0, -V_im_left * m_lower_v)
        );
        a_upper_v = cuCadd(
            a_upper_v,
            make_cuDoubleComplex(0.0, -V_im_right * m_upper_v)
        );
    }

    cuDoubleComplex mass_u = cuCmul(make_cuDoubleComplex(m_diag_v, 0.0), u[off]);
    cuDoubleComplex a_u = cuCmul(a_diag_v, u[off]);
    cuDoubleComplex mass_dip = make_cuDoubleComplex(0.0, 0.0);

    if (i > 0) {
        mass_u = cuCadd(
            mass_u,
            cuCmul(make_cuDoubleComplex(m_lower_v, 0.0), u[off - 1])
        );
        a_u = cuCadd(a_u, cuCmul(a_lower_v, u[off - 1]));
    }
    if (i + 1 < N) {
        mass_u = cuCadd(
            mass_u,
            cuCmul(make_cuDoubleComplex(m_upper_v, 0.0), u[off + 1])
        );
        a_u = cuCadd(a_u, cuCmul(a_upper_v, u[off + 1]));
    }

    if (has_dipole) {
        double cos_eta = cos(eta);
        double sin_eta = sin(eta);
        cuDoubleComplex expp = make_cuDoubleComplex(cos_eta, sin_eta);
        cuDoubleComplex expm = make_cuDoubleComplex(cos_eta, -sin_eta);
        // prefactor 0.5 * i * |A| applied after the mass-premultiply.
        cuDoubleComplex dip_i = elliptical_dipole_at(
            u, du, r_inv, nbr, ang_b, mix_d, expp, expm, c, i, N
        );
        mass_dip = cuCmul(make_cuDoubleComplex(m_diag_v, 0.0), dip_i);
        if (i > 0) {
            cuDoubleComplex dip_l = elliptical_dipole_at(
                u, du, r_inv, nbr, ang_b, mix_d, expp, expm, c, i - 1, N
            );
            mass_dip = cuCadd(
                mass_dip,
                cuCmul(make_cuDoubleComplex(m_lower_v, 0.0), dip_l)
            );
        }
        if (i + 1 < N) {
            cuDoubleComplex dip_r = elliptical_dipole_at(
                u, du, r_inv, nbr, ang_b, mix_d, expp, expm, c, i + 1, N
            );
            mass_dip = cuCadd(
                mass_dip,
                cuCmul(make_cuDoubleComplex(m_upper_v, 0.0), dip_r)
            );
        }
        // multiply the mass-premultiplied gather by 0.5 * i * |A|:
        //   (0.5*|A|*i) * (re + i*im) = 0.5*|A|*(-im + i*re)
        double ha = 0.5 * Amag;
        mass_dip = make_cuDoubleComplex(
            -ha * cuCimag(mass_dip), ha * cuCreal(mass_dip)
        );
    }


    cuDoubleComplex field_part = cuCadd(a_u, mass_dip);
    cuDoubleComplex pref = make_cuDoubleComplex(pref_re * (double)sign,
                                                pref_im * (double)sign);
    out[off] = cuCadd(mass_u, cuCmul(pref, field_part));
}
"""

_cn_ell_rt_kernel = None


# complex64 state uses double-precision accumulation for the angular gather.
_CN_NUMEROV_ELL_SRC_C64 = r"""
#include <cuComplex.h>

static __device__ __forceinline__
cuFloatComplex cscalef(float a, cuFloatComplex z)
{
    return make_cuFloatComplex(a * cuCrealf(z), a * cuCimagf(z));
}

static __device__ __forceinline__
cuDoubleComplex cscale(double a, cuDoubleComplex z)
{
    return make_cuDoubleComplex(a * cuCreal(z), a * cuCimag(z));
}

// Dipole gather (double accumulation) reading complex64 u/du and float coeffs.
static __device__ __forceinline__
cuDoubleComplex elliptical_dipole_at_c64(
    const cuFloatComplex* __restrict__ u,
    const cuFloatComplex* __restrict__ du,
    const float* __restrict__ r_inv,
    const int* __restrict__ nbr,
    const float* __restrict__ ang_b,
    const float* __restrict__ mix_d,
    cuDoubleComplex expp,
    cuDoubleComplex expm,
    int c,
    int i,
    int N)
{
    cuDoubleComplex acc = make_cuDoubleComplex(0.0, 0.0);
    double rinv = (double)r_inv[i];
    int base = c * 4;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int nb_c = nbr[base + s];
        if (nb_c < 0) continue;
        int off = nb_c * N + i;
        cuDoubleComplex ud = cuComplexFloatToDouble(u[off]);
        cuDoubleComplex dud = cuComplexFloatToDouble(du[off]);
        cuDoubleComplex term = cuCadd(
            cscale((double)ang_b[base + s] * rinv, ud),
            cscale((double)mix_d[base + s], dud)
        );
        cuDoubleComplex phase = (s == 1 || s == 2) ? expp : expm;
        acc = cuCadd(acc, cuCmul(phase, term));
    }
    return acc;
}


extern "C" __global__
void cn_numerov_elliptical_rt_c64(
    const cuFloatComplex* __restrict__ h0_phys_lower,
    const cuFloatComplex* __restrict__ h0_phys_diag,
    const cuFloatComplex* __restrict__ h0_phys_upper,
    const float* __restrict__ V_im,
    const cuFloatComplex* __restrict__ u,
    const cuFloatComplex* __restrict__ du,
    const float* __restrict__ r_inv,
    const int* __restrict__ nbr,
    const float* __restrict__ ang_b,
    const float* __restrict__ mix_d,
    const int* __restrict__ l_of_c,
    cuFloatComplex* __restrict__ out,
    float pref_re,
    float pref_im,
    float m_diag_const,
    float m_off_const,
    float m_corner_value,
    float Amag,
    float eta,
    int sign,
    int has_iap,
    int first_nonzero_V_im,
    int has_dipole,
    int has_coulomb_corner,
    int N,
    int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y + blockIdx.z * gridDim.y;
    if (i >= N || c >= nb) return;

    int off = c * N + i;
    int corner = has_coulomb_corner && (l_of_c[c] == 0) && i == 0;
    float m_diag_v = corner ? m_corner_value : m_diag_const;
    float m_lower_v = i == 0 ? 0.0f : m_off_const;
    float m_upper_v = i + 1 == N ? 0.0f : m_off_const;

    int iap_reaches_row = has_iap && first_nonzero_V_im < N
        && i + 1 >= first_nonzero_V_im;
    // Per-l bands (lmax+1, Nr): row l_of_c[c], column i.
    int boff = l_of_c[c] * N + i;
    cuFloatComplex a_diag_v = h0_phys_diag[boff];
    cuFloatComplex a_lower_v = h0_phys_lower[boff];
    cuFloatComplex a_upper_v = h0_phys_upper[boff];
    if (iap_reaches_row) {
        float V_im_self = V_im[i];
        float V_im_left = (i > 0) ? V_im[i - 1] : 0.0f;
        float V_im_right = (i + 1 < N) ? V_im[i + 1] : 0.0f;
        a_diag_v = cuCaddf(
            a_diag_v, make_cuFloatComplex(0.0f, -V_im_self * m_diag_v));
        a_lower_v = cuCaddf(
            a_lower_v, make_cuFloatComplex(0.0f, -V_im_left * m_lower_v));
        a_upper_v = cuCaddf(
            a_upper_v, make_cuFloatComplex(0.0f, -V_im_right * m_upper_v));
    }

    cuFloatComplex mass_u = cuCmulf(make_cuFloatComplex(m_diag_v, 0.0f), u[off]);
    cuFloatComplex a_u = cuCmulf(a_diag_v, u[off]);
    cuFloatComplex mass_dip = make_cuFloatComplex(0.0f, 0.0f);

    if (i > 0) {
        mass_u = cuCaddf(
            mass_u, cuCmulf(make_cuFloatComplex(m_lower_v, 0.0f), u[off - 1]));
        a_u = cuCaddf(a_u, cuCmulf(a_lower_v, u[off - 1]));
    }
    if (i + 1 < N) {
        mass_u = cuCaddf(
            mass_u, cuCmulf(make_cuFloatComplex(m_upper_v, 0.0f), u[off + 1]));
        a_u = cuCaddf(a_u, cuCmulf(a_upper_v, u[off + 1]));
    }

    if (has_dipole) {
        double cos_eta = cos((double)eta);
        double sin_eta = sin((double)eta);
        cuDoubleComplex expp = make_cuDoubleComplex(cos_eta, sin_eta);
        cuDoubleComplex expm = make_cuDoubleComplex(cos_eta, -sin_eta);
        // dipole gather + mass-premultiply + 0.5 i |A| scaling in DOUBLE.
        cuDoubleComplex dip_i = elliptical_dipole_at_c64(
            u, du, r_inv, nbr, ang_b, mix_d, expp, expm, c, i, N);
        cuDoubleComplex mass_dip_d =
            cuCmul(make_cuDoubleComplex((double)m_diag_v, 0.0), dip_i);
        if (i > 0) {
            cuDoubleComplex dip_l = elliptical_dipole_at_c64(
                u, du, r_inv, nbr, ang_b, mix_d, expp, expm, c, i - 1, N);
            mass_dip_d = cuCadd(
                mass_dip_d,
                cuCmul(make_cuDoubleComplex((double)m_lower_v, 0.0), dip_l));
        }
        if (i + 1 < N) {
            cuDoubleComplex dip_r = elliptical_dipole_at_c64(
                u, du, r_inv, nbr, ang_b, mix_d, expp, expm, c, i + 1, N);
            mass_dip_d = cuCadd(
                mass_dip_d,
                cuCmul(make_cuDoubleComplex((double)m_upper_v, 0.0), dip_r));
        }
        double ha = 0.5 * (double)Amag;
        mass_dip_d = make_cuDoubleComplex(
            -ha * cuCimag(mass_dip_d), ha * cuCreal(mass_dip_d));
        mass_dip = cuComplexDoubleToFloat(mass_dip_d);  // cast at the end
    }


    cuFloatComplex field_part = cuCaddf(a_u, mass_dip);
    cuFloatComplex pref = make_cuFloatComplex(pref_re * (float)sign,
                                              pref_im * (float)sign);
    out[off] = cuCaddf(mass_u, cuCmulf(pref, field_part));
}
"""


_cn_ell_rt_kernel_c64 = None


def _ensure_kernel() -> "cp.RawKernel":
    global _cn_ell_rt_kernel
    if _cn_ell_rt_kernel is None:
        _cn_ell_rt_kernel = cp.RawKernel(
            _CN_NUMEROV_ELL_SRC, "cn_numerov_elliptical_rt"
        )
    return _cn_ell_rt_kernel


def _ensure_kernel_c64() -> "cp.RawKernel":
    global _cn_ell_rt_kernel_c64
    if _cn_ell_rt_kernel_c64 is None:
        _cn_ell_rt_kernel_c64 = cp.RawKernel(
            _CN_NUMEROV_ELL_SRC_C64, "cn_numerov_elliptical_rt_c64"
        )
    return _cn_ell_rt_kernel_c64


# Captured graphs read (|A|, eta) from a two-element device register.


def _make_devF_src(src: str) -> str:
    """Return the device-field variant of the c128 elliptical CN kernel source."""
    base_name = "cn_numerov_elliptical_rt"
    devF_name = "cn_numerov_elliptical_rt_devF"
    params_old = "    double Amag,\n    double eta,"
    field_load = (
        "    double Amag = field_ptr[0];\n"
        "    double eta = field_ptr[1];\n"
    )
    params_new = "    const double* __restrict__ field_ptr,"
    if params_old not in src:
        raise RuntimeError("devF transform: xy scalar params not found")
    out = src.replace(f"void {base_name}(", f"void {devF_name}(", 1)
    out = out.replace(params_old, params_new, 1)
    # Load the active xy representation from the device buffer as the first
    # statements of the body, anchored on the unique thread-index line.
    anchor = "    int i = blockIdx.x * blockDim.x + threadIdx.x;"
    if anchor not in out:
        raise RuntimeError("devF transform: kernel-body anchor not found")
    load = field_load + anchor
    out = out.replace(anchor, load, 1)
    return out


_CN_NUMEROV_ELL_SRC_DEVF = _make_devF_src(_CN_NUMEROV_ELL_SRC)


def _make_devF_c64_src(src: str) -> str:
    """Return the device-field variant of the c64 elliptical CN kernel source.

    Same textual transform as :func:`_make_devF_src`, on the c64 source: the
    two adjacent float scalar params become one ``const float*`` register and
    are loaded as the first statements of the body. The float32 values match
    the eager path bit-for-bit — the f32 field-load kernel narrows the same
    float64 table entry the eager caller narrows via ``cp.float32(...)``.
    """
    base_name = "cn_numerov_elliptical_rt_c64"
    devF_name = "cn_numerov_elliptical_rt_devF_c64"
    params_old = "    float Amag,\n    float eta,"
    field_load = (
        "    float Amag = field_ptr[0];\n"
        "    float eta = field_ptr[1];\n"
    )
    params_new = "    const float* __restrict__ field_ptr,"
    if params_old not in src:
        raise RuntimeError("devF c64 transform: xy scalar params not found")
    out = src.replace(f"void {base_name}(", f"void {devF_name}(", 1)
    out = out.replace(params_old, params_new, 1)
    anchor = "    int i = blockIdx.x * blockDim.x + threadIdx.x;"
    # The c64 source holds two __device__ helpers + the kernel; the anchor is
    # unique to the kernel body (helpers use explicit (c, i) params).
    if out.count(anchor) != 1:
        raise RuntimeError("devF c64 transform: kernel-body anchor not unique")
    load = field_load + anchor
    out = out.replace(anchor, load, 1)
    return out


_CN_NUMEROV_ELL_SRC_DEVF_C64 = _make_devF_c64_src(_CN_NUMEROV_ELL_SRC_C64)


def _make_r0_src_ell(src: str, *, c64: bool) -> str:
    """Return the dual-output (out + r0_out) variant of a devF kernel source.

    Same algebraic identity as the linear ``_make_r0_src``: with warm start
    ``x0 == u``, ``r0 = b - A*u = 2*(sign*pref)*field_part``, emitted in the
    same pass as the RHS.
    """

    cplx_t = "cuFloatComplex" if c64 else "cuDoubleComplex"
    add = "cuCaddf" if c64 else "cuCadd"
    mul = "cuCmulf" if c64 else "cuCmul"
    base_name = (
        "cn_numerov_elliptical_rt_devF_c64"
        if c64
        else "cn_numerov_elliptical_rt_devF"
    )
    r0_name = base_name.replace("devF", "devF_r0", 1)
    if f"void {base_name}(" not in src:
        raise RuntimeError("ell r0 transform: base kernel name not found")
    out = src.replace(f"void {base_name}(", f"void {r0_name}(", 1)
    param_old = f"    {cplx_t}* __restrict__ out,"
    if param_old not in out:
        raise RuntimeError("ell r0 transform: out param not found")
    out = out.replace(
        param_old,
        param_old + f"\n    {cplx_t}* __restrict__ r0_out,",
        1,
    )
    store_old = f"    out[off] = {add}(mass_u, {mul}(pref, field_part));"
    if store_old not in out:
        raise RuntimeError("ell r0 transform: output store not found")
    store_new = (
        f"    {cplx_t} pf = {mul}(pref, field_part);\n"
        f"    out[off] = {add}(mass_u, pf);\n"
        f"    r0_out[off] = {add}(pf, pf);"
    )
    out = out.replace(store_old, store_new, 1)
    return out


_CN_NUMEROV_ELL_SRC_DEVF_R0 = _make_r0_src_ell(
    _CN_NUMEROV_ELL_SRC_DEVF, c64=False
)
_CN_NUMEROV_ELL_SRC_DEVF_R0_C64 = _make_r0_src_ell(
    _CN_NUMEROV_ELL_SRC_DEVF_C64, c64=True
)

# Inline radial bands are indexed by l_of_c[c].

_ELL_BAND_PRELUDE = (
    "    // Per-l bands (lmax+1, Nr): row l_of_c[c], column i.\n"
    "    int boff = l_of_c[c] * N + i;\n"
)

_CN_NUMEROV_ELL_SRC_DEVF_IH0 = _make_inline_h0_src(
    _CN_NUMEROV_ELL_SRC_DEVF, "cn_numerov_elliptical_rt_devF",
    c64=False, band_index="boff", lvar="l_ih0", band_prelude=_ELL_BAND_PRELUDE,
)
_CN_NUMEROV_ELL_SRC_DEVF_IH0_C64 = _make_inline_h0_src(
    _CN_NUMEROV_ELL_SRC_DEVF_C64, "cn_numerov_elliptical_rt_devF_c64",
    c64=True, band_index="boff", lvar="l_ih0", band_prelude=_ELL_BAND_PRELUDE,
)
_CN_NUMEROV_ELL_SRC_DEVF_R0_IH0 = _make_inline_h0_src(
    _CN_NUMEROV_ELL_SRC_DEVF_R0, "cn_numerov_elliptical_rt_devF_r0",
    c64=False, band_index="boff", lvar="l_ih0", band_prelude=_ELL_BAND_PRELUDE,
)
_CN_NUMEROV_ELL_SRC_DEVF_R0_IH0_C64 = _make_inline_h0_src(
    _CN_NUMEROV_ELL_SRC_DEVF_R0_C64, "cn_numerov_elliptical_rt_devF_r0_c64",
    c64=True, band_index="boff", lvar="l_ih0", band_prelude=_ELL_BAND_PRELUDE,
)

_ell_ih0_kernels: dict = {}

_ELL_IH0_SOURCES = {
    "cn_numerov_elliptical_rt_devF_ih0": (
        lambda: _CN_NUMEROV_ELL_SRC_DEVF_IH0,
        False,
    ),
    "cn_numerov_elliptical_rt_devF_c64_ih0": (
        lambda: _CN_NUMEROV_ELL_SRC_DEVF_IH0_C64,
        True,
    ),
    "cn_numerov_elliptical_rt_devF_r0_ih0": (
        lambda: _CN_NUMEROV_ELL_SRC_DEVF_R0_IH0,
        False,
    ),
    "cn_numerov_elliptical_rt_devF_r0_c64_ih0": (
        lambda: _CN_NUMEROV_ELL_SRC_DEVF_R0_IH0_C64,
        True,
    ),
}


def _ensure_ell_kernel_ih0(name: str):
    src_fn, _c64 = _ELL_IH0_SOURCES[name]
    kern = _ell_ih0_kernels.get(name)
    if kern is None:
        kern = cp.RawKernel(src_fn(), name)
        _ell_ih0_kernels[name] = kern
    return kern


def _c64_static_args_ell_ih0(rad, tables, apply_iap: bool):
    """Non-band float32 args for the c64 elliptical inline-h0 kernels."""

    nbr, ang_b, mix_d, l_of_c = tables
    has_iap = bool(apply_iap) and (rad.V_im is not None)
    key = (id(tables), has_iap)
    cached = getattr(rad, "_cn_ell_c64_geom_ih0", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    if has_iap:
        V_im_arg = cp.ascontiguousarray(rad.V_im.astype(cp.float32, copy=False))
    else:
        V_im_arg = cp.empty((0,), dtype=cp.float32)
    geom = {
        "V_im": V_im_arg,
        "r_inv": cp.ascontiguousarray(rad.ga.r_inv.astype(cp.float32, copy=False)),
        "ang_b": cp.ascontiguousarray(ang_b.astype(cp.float32, copy=False)),
        "mix_d": cp.ascontiguousarray(mix_d.astype(cp.float32, copy=False)),
    }
    rad._cn_ell_c64_geom_ih0 = (key, geom)
    return geom


# Persistent empty float64 placeholder for the devF kernel's V_im arg when no
# IAP is present (fixed address; safe to reuse inside a captured launch).
_EMPTY_F64 = cp.empty((0,), dtype=cp.float64)


def _launch_grid(Nr: int, nb: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    threads = 256
    blocks_i = max(1, (int(Nr) + threads - 1) // threads)
    return channel_grid(blocks_i, nb), (threads,)


def build_elliptical_dipole_tables(lmax: int):
    """Build the static (NLM,4) gather tables for the elliptical dipole.

    Returns ``(nbr, ang_b, mix_d, l_of_c)`` as device arrays:

    * ``nbr``    : int32 (NLM,4) neighbour channel index per slot (-1 = absent).
    * ``ang_b``  : float64 (NLM,4) signed angular ``b``-type coefficient.
    * ``mix_d``  : float64 (NLM,4) signed mixing ``d``-type coefficient.
    * ``l_of_c`` : int32 (NLM,) l value per channel (Coulomb-corner scope).

    The slot layout / signs / phase pattern match the docstring derivation; the
    per-step ``0.5 i |A|`` prefactor and the ``e^{±iη}`` phase are applied in the
    kernel, NOT folded into these tables.
    """
    nlm = (int(lmax) + 1) ** 2
    nbr = np.full((nlm, 4), -1, dtype=np.int32)
    ang_b = np.zeros((nlm, 4), dtype=np.float64)
    mix_d = np.zeros((nlm, 4), dtype=np.float64)
    l_of_c = np.empty((nlm,), dtype=np.int32)

    for c in range(nlm):
        l = int(np.floor(np.sqrt(c)))
        m = c - l * (l + 1)
        l_of_c[c] = l

        # slot 0: nbr (l+1, m-1); ang +b(l,m); mix -d(l,m); phase e^{-iη}
        if l + 1 <= lmax and abs(m - 1) <= l + 1:
            nbr[c, 0] = lm_idx(l + 1, m - 1)
            ang_b[c, 0] = +prop_blm(l, m)
            mix_d[c, 0] = -prop_dlm(l, m)

        # slot 1: nbr (l-1, m+1); ang -b(l-1,m+1); mix -d(l-1,m+1); phase e^{+iη}
        if l - 1 >= 0 and abs(m + 1) <= l - 1:
            nbr[c, 1] = lm_idx(l - 1, m + 1)
            ang_b[c, 1] = -prop_blm(l - 1, m + 1)
            mix_d[c, 1] = -prop_dlm(l - 1, m + 1)

        # slot 2: nbr (l+1, m+1); ang +b~(l,m); mix +d~(l,m); phase e^{+iη}
        if l + 1 <= lmax and abs(m + 1) <= l + 1:
            nbr[c, 2] = lm_idx(l + 1, m + 1)
            ang_b[c, 2] = +prop_btildelm(l, m)
            mix_d[c, 2] = +prop_dtildelm(l, m)

        # slot 3: nbr (l-1, m-1); ang -b~(l-1,m-1); mix +d~(l-1,m-1); phase e^{-iη}
        if l - 1 >= 0 and abs(m - 1) <= l - 1:
            nbr[c, 3] = lm_idx(l - 1, m - 1)
            ang_b[c, 3] = -prop_btildelm(l - 1, m - 1)
            mix_d[c, 3] = +prop_dtildelm(l - 1, m - 1)

    return (
        cp.asarray(nbr),
        cp.asarray(ang_b),
        cp.asarray(mix_d),
        cp.asarray(l_of_c),
    )






def cn_numerov_elliptical_rt_apply(
    rad,
    tables,
    u: cp.ndarray,
    pref: complex,
    A_x: float,
    A_y: float,
    sign: int,
    *,
    apply_iap: bool = True,
):
    """Apply fused real-time elliptical Numerov CN LHS/RHS (allocating).

    ``tables`` is the tuple from :func:`build_elliptical_dipole_tables`.
    ``sign`` is ``+1`` for LHS and ``-1`` for RHS, preserving the Form-A
    composition ``M2·u + sign·pref·(A_abs·u + M2·H_dip(u))``. When
    ``apply_iap`` is False the ``-i V_im`` IAP folding is skipped (matching the
    operator-wise ``apply_h0_physical`` reference), even if ``rad.V_im`` exists.
    """
    u_c = cp.ascontiguousarray(u.astype(cp.complex128, copy=False))
    has_dipole = (float(A_x) != 0.0) or (float(A_y) != 0.0)
    out = cp.empty_like(u_c)
    du_scratch = cp.empty_like(u_c) if has_dipole else None
    return cn_numerov_elliptical_rt_apply_into(
        rad, tables, u_c, pref, A_x, A_y, sign, out, du_scratch,
        apply_iap=apply_iap,
    )


def cn_numerov_elliptical_rt_apply_into(
    rad,
    tables,
    u: cp.ndarray,
    pref: complex,
    A_x: float,
    A_y: float,
    sign: int,
    out: cp.ndarray,
    du_scratch: cp.ndarray | None = None,
    *,
    apply_iap: bool = True,
) -> cp.ndarray:
    """Apply fused real-time elliptical Numerov CN LHS/RHS into ``out``."""

    kern = _ensure_kernel()
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")

    nbr, ang_b, mix_d, l_of_c = tables

    u_c = cp.ascontiguousarray(u.astype(cp.complex128, copy=False))
    nb, Nr = u_c.shape
    if out.shape != u_c.shape:
        raise ValueError(f"out shape mismatch: expected {u_c.shape}, got {out.shape}")
    if out.dtype != cp.complex128:
        raise TypeError(f"out must be complex128, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")

    xy0 = float(np.hypot(A_x, A_y))
    xy1 = float(np.arctan2(A_y, A_x))
    has_dipole = xy0 != 0.0
    if has_dipole:
        if du_scratch is None:
            raise ValueError(
                "du_scratch is required when |A| != 0"
            )
        du = rad.apply_d1_into(u_c, du_scratch)
    else:
        du = u_c
    du = cp.ascontiguousarray(du.astype(cp.complex128, copy=False))


    h0_phys = rad.h0_phys
    V_im = rad.V_im
    has_iap = bool(apply_iap) and (V_im is not None)
    if has_iap:
        V_im_arg = cp.ascontiguousarray(V_im.astype(cp.float64, copy=False))
    else:
        V_im_arg = cp.empty((0,), dtype=cp.float64)
    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    kern(
        grid,
        block,
        (
            h0_phys.lower,
            h0_phys.diag,
            h0_phys.upper,
            V_im_arg,
            u_c,
            du,
            rad.ga.r_inv,
            nbr,
            ang_b,
            mix_d,
            l_of_c,
            out,
            cp.float64(pref_c.real),
            cp.float64(pref_c.imag),
            cp.float64(rad.m_diag_const),
            cp.float64(rad.m_off_const),
            cp.float64(rad.m_corner_value),
            cp.float64(xy0),
            cp.float64(xy1),
            cp.int32(int(sign)),
            cp.int32(1 if has_iap else 0),
            cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
            cp.int32(1 if has_dipole else 0),
            cp.int32(1 if rad.has_coulomb_corner else 0),
            cp.int32(Nr),
            cp.int32(nb),
        ),
    )
    return out


def cn_numerov_elliptical_rt_apply_into_devF(
    rad,
    tables,
    u: cp.ndarray,
    field_dev: cp.ndarray,
    pref: complex,
    sign: int,
    out: cp.ndarray,
    du_scratch: cp.ndarray,
    *,
    apply_iap: bool = True,
    field_free: bool = False,
) -> cp.ndarray:
    """Capture-safe CN apply using a persistent (|A|, eta) field register.

    field_free skips the derivative solve; valid only for an exactly zero field.
    """
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if field_dev.dtype != cp.float64 or field_dev.size != 2:
        raise TypeError("field_dev must be a 2-element float64 device array")
    if du_scratch is None:
        raise ValueError("du_scratch is required for devF")

    nbr, ang_b, mix_d, l_of_c = tables
    u_c = cp.ascontiguousarray(u.astype(cp.complex128, copy=False))
    nb, Nr = u_c.shape
    if out.shape != u_c.shape:
        raise ValueError(f"out shape mismatch: expected {u_c.shape}, got {out.shape}")
    if out.dtype != cp.complex128:
        raise TypeError(f"out must be complex128, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")

    # has_dipole is unconditionally on: always run the D1 M1-solve. When |A|=0
    # the kernel's 0.5 i |A| dipole term is an exact zero, so the result is
    # bit-identical to the eager has_dipole=False skip (du then unused).
    # field_free skips both (the eager |A|=0 path, made graph-capturable).
    if field_free:
        du = u_c
    else:
        du = rad.apply_d1_into(u_c, du_scratch)
        du = cp.ascontiguousarray(du.astype(cp.complex128, copy=False))

    V_im = rad.V_im
    has_iap = bool(apply_iap) and (V_im is not None)
    if has_iap:
        # Cache a stable contiguous float64 V_im address across capture replays.
        cached = getattr(rad, "_cn_devF_V_im", None)
        if cached is None or cached[0] != V_im.data.ptr:
            V_im_arg = cp.ascontiguousarray(V_im.astype(cp.float64, copy=False))
            rad._cn_devF_V_im = (V_im.data.ptr, V_im_arg)
        else:
            V_im_arg = cached[1]
    else:
        V_im_arg = _EMPTY_F64
    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    common = (
        V_im_arg, u_c, du, rad.ga.r_inv, nbr, ang_b, mix_d, l_of_c,
        out,
        cp.float64(pref_c.real),
        cp.float64(pref_c.imag),
        cp.float64(rad.m_diag_const),
        cp.float64(rad.m_off_const),
        cp.float64(rad.m_corner_value),
    )
    tail = (
        field_dev,
        cp.int32(int(sign)),
        cp.int32(1 if has_iap else 0),
        cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
        cp.int32(0 if field_free else 1),  # has_dipole graph-constant per variant
        cp.int32(1 if rad.has_coulomb_corner else 0),
        cp.int32(Nr),
        cp.int32(nb),
    )
    V64, rinv2, inv_dr2, delta_corner = inline_h0_args(rad)
    _ensure_ell_kernel_ih0("cn_numerov_elliptical_rt_devF_ih0")(
        grid,
        block,
        (V64, rinv2) + common
        + (cp.float64(inv_dr2), cp.float64(delta_corner))
        + tail,
    )
    return out


# ---------------------------------------------------------------------------
# complex64 variant
# ---------------------------------------------------------------------------

def _c64_static_args(rad, tables, apply_iap: bool):
    """Cached float32/complex64 geometry args for the c64 elliptical kernel.

    Mirrors :func:`gpu_tdse.propagator._numerov_cn_kernel._c64_static_args`:
    the static bands + radial/angular tables are cast once and cached on the
    radial operator, keyed by band pointers + table identity + IAP flag. Only
    the per-step state ``u``/``du`` are cast per call.
    """
    nbr, ang_b, mix_d, l_of_c = tables
    h0 = rad.h0_phys
    has_iap = bool(apply_iap) and (rad.V_im is not None)
    key = (
        h0.lower.data.ptr, h0.diag.data.ptr, h0.upper.data.ptr,
        id(tables), has_iap,
    )
    cached = getattr(rad, "_cn_ell_c64_geom", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    if has_iap:
        V_im_arg = cp.ascontiguousarray(rad.V_im.astype(cp.float32, copy=False))
    else:
        V_im_arg = cp.empty((0,), dtype=cp.float32)
    geom = {
        "lower": cp.ascontiguousarray(h0.lower.astype(cp.complex64, copy=False)),
        "diag": cp.ascontiguousarray(h0.diag.astype(cp.complex64, copy=False)),
        "upper": cp.ascontiguousarray(h0.upper.astype(cp.complex64, copy=False)),
        "V_im": V_im_arg,
        "r_inv": cp.ascontiguousarray(rad.ga.r_inv.astype(cp.float32, copy=False)),
        "ang_b": cp.ascontiguousarray(ang_b.astype(cp.float32, copy=False)),
        "mix_d": cp.ascontiguousarray(mix_d.astype(cp.float32, copy=False)),
    }
    rad._cn_ell_c64_geom = (key, geom)
    return geom




def cn_numerov_elliptical_rt_apply_c64(
    rad, tables, u, pref, A_x, A_y, sign, *, apply_iap: bool = True,
):
    """complex64 analogue of :func:`cn_numerov_elliptical_rt_apply` (allocating)."""
    u_c = cp.ascontiguousarray(u.astype(cp.complex64, copy=False))
    has_dipole = (float(A_x) != 0.0) or (float(A_y) != 0.0)
    out = cp.empty_like(u_c)
    du_scratch = cp.empty_like(u_c) if has_dipole else None
    return cn_numerov_elliptical_rt_apply_into_c64(
        rad, tables, u_c, pref, A_x, A_y, sign, out, du_scratch,
        apply_iap=apply_iap,
    )


def cn_numerov_elliptical_rt_apply_into_c64(
    rad, tables, u, pref, A_x, A_y, sign, out,
    du_scratch=None, *, apply_iap: bool = True,
):
    """Apply fused real-time elliptical Numerov CN LHS/RHS into ``out`` (c64)."""
    kern = _ensure_kernel_c64()
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")

    nbr, ang_b, mix_d, l_of_c = tables
    u_c = cp.ascontiguousarray(u.astype(cp.complex64, copy=False))
    nb, Nr = u_c.shape
    if out.shape != u_c.shape:
        raise ValueError(f"out shape mismatch: expected {u_c.shape}, got {out.shape}")
    if out.dtype != cp.complex64:
        raise TypeError(f"out must be complex64, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")

    xy0 = float(np.hypot(A_x, A_y))
    xy1 = float(np.arctan2(A_y, A_x))
    has_dipole = xy0 != 0.0
    if has_dipole:
        if du_scratch is None:
            raise ValueError(
                "du_scratch is required when |A| != 0"
            )
        du = rad.apply_d1_into_c64(u_c, du_scratch)
    else:
        du = u_c
    du = cp.ascontiguousarray(du.astype(cp.complex64, copy=False))


    geom = _c64_static_args(rad, tables, apply_iap)
    has_iap = bool(apply_iap) and (rad.V_im is not None)
    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    kern(
        grid,
        block,
        (
            geom["lower"],
            geom["diag"],
            geom["upper"],
            geom["V_im"],
            u_c,
            du,
            geom["r_inv"],
            nbr,
            geom["ang_b"],
            geom["mix_d"],
            l_of_c,
            out,
            cp.float32(pref_c.real),
            cp.float32(pref_c.imag),
            cp.float32(rad.m_diag_const),
            cp.float32(rad.m_off_const),
            cp.float32(rad.m_corner_value),
            cp.float32(xy0),
            cp.float32(xy1),
            cp.int32(int(sign)),
            cp.int32(1 if has_iap else 0),
            cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
            cp.int32(1 if has_dipole else 0),
            cp.int32(1 if rad.has_coulomb_corner else 0),
            cp.int32(Nr),
            cp.int32(nb),
        ),
    )
    return out


def cn_numerov_elliptical_rt_apply_into_devF_c64(
    rad,
    tables,
    u: cp.ndarray,
    field_dev: cp.ndarray,
    pref: complex,
    sign: int,
    out: cp.ndarray,
    du_scratch: cp.ndarray,
    *,
    apply_iap: bool = True,
    field_free: bool = False,
) -> cp.ndarray:
    """complex64 capture-safe CN apply with a two-element field register."""
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if field_dev.dtype != cp.float32 or field_dev.size != 2:
        raise TypeError("field_dev must be a 2-element float32 device array")
    if du_scratch is None:
        raise ValueError("du_scratch is required for devF")

    nbr, ang_b, mix_d, l_of_c = tables
    u_c = cp.ascontiguousarray(u.astype(cp.complex64, copy=False))
    nb, Nr = u_c.shape
    if out.shape != u_c.shape:
        raise ValueError(f"out shape mismatch: expected {u_c.shape}, got {out.shape}")
    if out.dtype != cp.complex64:
        raise TypeError(f"out must be complex64, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")

    if field_free:
        du = u_c
    else:
        du = rad.apply_d1_into_c64(u_c, du_scratch)
        du = cp.ascontiguousarray(du.astype(cp.complex64, copy=False))

    has_iap = bool(apply_iap) and (rad.V_im is not None)
    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    tail = (
        field_dev,
        cp.int32(int(sign)),
        cp.int32(1 if has_iap else 0),
        cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
        cp.int32(0 if field_free else 1),  # has_dipole graph-constant per variant
        cp.int32(1 if rad.has_coulomb_corner else 0),
        cp.int32(Nr),
        cp.int32(nb),
    )
    geom = _c64_static_args_ell_ih0(rad, tables, apply_iap)
    V64, rinv2, inv_dr2, delta_corner = inline_h0_args(rad)
    _ensure_ell_kernel_ih0("cn_numerov_elliptical_rt_devF_c64_ih0")(
        grid,
        block,
        (
            V64,
            rinv2,
            geom["V_im"],
            u_c,
            du,
            geom["r_inv"],
            nbr,
            geom["ang_b"],
            geom["mix_d"],
            l_of_c,
            out,
            cp.float32(pref_c.real),
            cp.float32(pref_c.imag),
            cp.float32(rad.m_diag_const),
            cp.float32(rad.m_off_const),
            cp.float32(rad.m_corner_value),
            cp.float64(inv_dr2),
            cp.float64(delta_corner),
            cp.float64(rad.m_diag_const),
            cp.float64(rad.m_off_const),
            cp.float64(rad.m_corner_value),
        )
        + tail,
    )
    return out


def cn_numerov_elliptical_rt_apply_into_devF_r0(
    rad,
    tables,
    u: cp.ndarray,
    field_dev: cp.ndarray,
    pref: complex,
    sign: int,
    out: cp.ndarray,
    r0_out: cp.ndarray,
    du_scratch: cp.ndarray,
    *,
    apply_iap: bool = True,
    field_free: bool = False,
) -> cp.ndarray:
    """Dual-output devF apply: CN apply into ``out`` AND the warm-start
    initial residual ``r0 = 2*(sign*pref)*field_part`` into ``r0_out`` in the
    same pass. Call with ``sign=-1`` (RHS) so ``out`` is ``b`` and ``r0_out``
    is ``b - A*u`` (exact for warm start ``x0 == u``). ``field_free=True``
    skips the D1 solve and bakes ``has_dipole=0`` (exact-zero-field steps only).
    """
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if field_dev.dtype != cp.float64 or field_dev.size != 2:
        raise TypeError("field_dev must be a 2-element float64 device array")
    if du_scratch is None:
        raise ValueError("du_scratch is required for devF")
    if r0_out.dtype != cp.complex128 or r0_out.shape != u.shape:
        raise TypeError("r0_out must be complex128 with the state shape")
    if r0_out.data.ptr in (u.data.ptr, out.data.ptr):
        raise ValueError("r0_out must not alias u or out")

    nbr, ang_b, mix_d, l_of_c = tables
    u_c = cp.ascontiguousarray(u.astype(cp.complex128, copy=False))
    nb, Nr = u_c.shape
    if out.dtype != cp.complex128:
        raise TypeError(f"out must be complex128, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")

    if field_free:
        du = u_c
    else:
        du = rad.apply_d1_into(u_c, du_scratch)
        du = cp.ascontiguousarray(du.astype(cp.complex128, copy=False))

    V_im = rad.V_im
    has_iap = bool(apply_iap) and (V_im is not None)
    if has_iap:
        cached = getattr(rad, "_cn_devF_V_im", None)
        if cached is None or cached[0] != V_im.data.ptr:
            V_im_arg = cp.ascontiguousarray(V_im.astype(cp.float64, copy=False))
            rad._cn_devF_V_im = (V_im.data.ptr, V_im_arg)
        else:
            V_im_arg = cached[1]
    else:
        V_im_arg = _EMPTY_F64
    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    common = (
        V_im_arg, u_c, du, rad.ga.r_inv, nbr, ang_b, mix_d, l_of_c,
        out, r0_out,
        cp.float64(pref_c.real),
        cp.float64(pref_c.imag),
        cp.float64(rad.m_diag_const),
        cp.float64(rad.m_off_const),
        cp.float64(rad.m_corner_value),
    )
    tail = (
        field_dev,
        cp.int32(int(sign)),
        cp.int32(1 if has_iap else 0),
        cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
        cp.int32(0 if field_free else 1),  # has_dipole graph-constant per variant
        cp.int32(1 if rad.has_coulomb_corner else 0),
        cp.int32(Nr),
        cp.int32(nb),
    )
    V64, rinv2, inv_dr2, delta_corner = inline_h0_args(rad)
    _ensure_ell_kernel_ih0("cn_numerov_elliptical_rt_devF_r0_ih0")(
        grid,
        block,
        (V64, rinv2) + common
        + (cp.float64(inv_dr2), cp.float64(delta_corner))
        + tail,
    )
    return out


def cn_numerov_elliptical_rt_apply_into_devF_r0_c64(
    rad,
    tables,
    u: cp.ndarray,
    field_dev: cp.ndarray,
    pref: complex,
    sign: int,
    out: cp.ndarray,
    r0_out: cp.ndarray,
    du_scratch: cp.ndarray,
    *,
    apply_iap: bool = True,
    field_free: bool = False,
) -> cp.ndarray:
    """complex64 twin of :func:`cn_numerov_elliptical_rt_apply_into_devF_r0`."""
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if field_dev.dtype != cp.float32 or field_dev.size != 2:
        raise TypeError("field_dev must be a 2-element float32 device array")
    if du_scratch is None:
        raise ValueError("du_scratch is required for devF")
    if r0_out.dtype != cp.complex64 or r0_out.shape != u.shape:
        raise TypeError("r0_out must be complex64 with the state shape")
    if r0_out.data.ptr in (u.data.ptr, out.data.ptr):
        raise ValueError("r0_out must not alias u or out")

    nbr, ang_b, mix_d, l_of_c = tables
    u_c = cp.ascontiguousarray(u.astype(cp.complex64, copy=False))
    nb, Nr = u_c.shape
    if out.dtype != cp.complex64:
        raise TypeError(f"out must be complex64, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")

    if field_free:
        du = u_c
    else:
        du = rad.apply_d1_into_c64(u_c, du_scratch)
        du = cp.ascontiguousarray(du.astype(cp.complex64, copy=False))

    has_iap = bool(apply_iap) and (rad.V_im is not None)
    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    tail = (
        field_dev,
        cp.int32(int(sign)),
        cp.int32(1 if has_iap else 0),
        cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
        cp.int32(0 if field_free else 1),  # has_dipole graph-constant per variant
        cp.int32(1 if rad.has_coulomb_corner else 0),
        cp.int32(Nr),
        cp.int32(nb),
    )
    geom = _c64_static_args_ell_ih0(rad, tables, apply_iap)
    V64, rinv2, inv_dr2, delta_corner = inline_h0_args(rad)
    _ensure_ell_kernel_ih0("cn_numerov_elliptical_rt_devF_r0_c64_ih0")(
        grid,
        block,
        (
            V64,
            rinv2,
            geom["V_im"],
            u_c,
            du,
            geom["r_inv"],
            nbr,
            geom["ang_b"],
            geom["mix_d"],
            l_of_c,
            out,
            r0_out,
            cp.float32(pref_c.real),
            cp.float32(pref_c.imag),
            cp.float32(rad.m_diag_const),
            cp.float32(rad.m_off_const),
            cp.float32(rad.m_corner_value),
            cp.float64(inv_dr2),
            cp.float64(delta_corner),
            cp.float64(rad.m_diag_const),
            cp.float64(rad.m_off_const),
            cp.float64(rad.m_corner_value),
        )
        + tail,
    )
    return out
