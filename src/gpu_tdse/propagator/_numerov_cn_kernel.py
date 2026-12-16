"""Fused Qprop-Numerov Crank-Nicolson real-time operator kernels."""

from __future__ import annotations

import cupy as cp

from gpu_tdse.propagator._tri_kernels import channel_grid

_CN_NUMEROV_SRC = r"""
#include <cuComplex.h>

static __device__ __forceinline__
cuDoubleComplex cscale(double a, cuDoubleComplex z)
{
    return make_cuDoubleComplex(a * cuCreal(z), a * cuCimag(z));
}

static __device__ __forceinline__
cuDoubleComplex cadd3(cuDoubleComplex a, cuDoubleComplex b, cuDoubleComplex c)
{
    return cuCadd(cuCadd(a, b), c);
}

static __device__ __forceinline__
cuDoubleComplex angular_dipole_at(
    const cuDoubleComplex* __restrict__ u,
    const cuDoubleComplex* __restrict__ du,
    const double* __restrict__ r_inv,
    const double* __restrict__ c_lm1,
    const double* __restrict__ c_lp1,
    int l,
    int i,
    int N,
    int nb,
    double A_mid)
{
    cuDoubleComplex acc = make_cuDoubleComplex(0.0, 0.0);
    double rinv = r_inv[i];

    if (l > 0) {
        int lm1 = (l - 1) * N + i;
        cuDoubleComplex term = cuCsub(
            du[lm1],
            cscale((double)l * rinv, u[lm1])
        );
        acc = cuCadd(acc, cscale(c_lm1[l], term));
    }

    if (l + 1 < nb) {
        int lp1 = (l + 1) * N + i;
        cuDoubleComplex term = cuCadd(
            du[lp1],
            cscale((double)(l + 1) * rinv, u[lp1])
        );
        acc = cuCadd(acc, cscale(c_lp1[l], term));
    }

    // (-i*A_mid) * acc, simplified.
    // cuCmul with the pure-imaginary scalar (0, -A_mid) was 4 real muls + 2
    // adds; the closed form is 2 muls (the zero-real arm drops out).
    //   (-i*A_mid)*(re + i*im) = A_mid*im + i*(-A_mid*re)
    return make_cuDoubleComplex(A_mid * cuCimag(acc), -A_mid * cuCreal(acc));
}

extern "C" __global__
void cn_numerov_rt(
    const cuDoubleComplex* __restrict__ h0_phys_lower,
    const cuDoubleComplex* __restrict__ h0_phys_diag,
    const cuDoubleComplex* __restrict__ h0_phys_upper,
    const double* __restrict__ V_im,
    const cuDoubleComplex* __restrict__ u,
    const cuDoubleComplex* __restrict__ du,
    const double* __restrict__ r_inv,
    const double* __restrict__ c_lm1,
    const double* __restrict__ c_lp1,
    cuDoubleComplex* __restrict__ out,
    double pref_re,
    double pref_im,
    double m_diag_const,
    double m_off_const,
    double m_corner_value,
    double A_mid,
    int sign,
    int has_iap,
    int first_nonzero_V_im,
    int has_dipole,
    int has_coulomb_corner,
    int N,
    int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int l = blockIdx.y + blockIdx.z * gridDim.y;
    if (i >= N || l >= nb) return;

    int off = l * N + i;
    int corner = has_coulomb_corner && l == 0 && i == 0;
    double m_diag_v = corner ? m_corner_value : m_diag_const;
    double m_lower_v = i == 0 ? 0.0 : m_off_const;
    double m_upper_v = i + 1 == N ? 0.0 : m_off_const;

    int iap_reaches_row = has_iap && first_nonzero_V_im < N
        && i + 1 >= first_nonzero_V_im;
    cuDoubleComplex a_diag_v = h0_phys_diag[off];
    cuDoubleComplex a_lower_v = h0_phys_lower[off];
    cuDoubleComplex a_upper_v = h0_phys_upper[off];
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
        cuDoubleComplex dip_i = angular_dipole_at(
            u, du, r_inv, c_lm1, c_lp1, l, i, N, nb, A_mid
        );
        mass_dip = cuCmul(make_cuDoubleComplex(m_diag_v, 0.0), dip_i);
        if (i > 0) {
            cuDoubleComplex dip_l = angular_dipole_at(
                u, du, r_inv, c_lm1, c_lp1, l, i - 1, N, nb, A_mid
            );
            mass_dip = cuCadd(
                mass_dip,
                cuCmul(make_cuDoubleComplex(m_lower_v, 0.0), dip_l)
            );
        }
        if (i + 1 < N) {
            cuDoubleComplex dip_r = angular_dipole_at(
                u, du, r_inv, c_lm1, c_lp1, l, i + 1, N, nb, A_mid
            );
            mass_dip = cuCadd(
                mass_dip,
                cuCmul(make_cuDoubleComplex(m_upper_v, 0.0), dip_r)
            );
        }
    }

    cuDoubleComplex field_part = cuCadd(a_u, mass_dip);
    cuDoubleComplex pref = make_cuDoubleComplex(pref_re * (double)sign,
                                                pref_im * (double)sign);
    out[off] = cuCadd(mass_u, cuCmul(pref, field_part));
}
"""

# Single-precision form of the same Numerov CN operator.
_CN_NUMEROV_SRC_C64 = r"""
#include <cuComplex.h>

static __device__ __forceinline__
cuFloatComplex cscalef(float a, cuFloatComplex z)
{
    return make_cuFloatComplex(a * cuCrealf(z), a * cuCimagf(z));
}

static __device__ __forceinline__
cuFloatComplex angular_dipole_at_f(
    const cuFloatComplex* __restrict__ u,
    const cuFloatComplex* __restrict__ du,
    const float* __restrict__ r_inv,
    const float* __restrict__ c_lm1,
    const float* __restrict__ c_lp1,
    int l,
    int i,
    int N,
    int nb,
    float A_mid)
{
    cuFloatComplex acc = make_cuFloatComplex(0.0f, 0.0f);
    float rinv = r_inv[i];

    if (l > 0) {
        int lm1 = (l - 1) * N + i;
        cuFloatComplex term = cuCsubf(
            du[lm1],
            cscalef((float)l * rinv, u[lm1])
        );
        acc = cuCaddf(acc, cscalef(c_lm1[l], term));
    }

    if (l + 1 < nb) {
        int lp1 = (l + 1) * N + i;
        cuFloatComplex term = cuCaddf(
            du[lp1],
            cscalef((float)(l + 1) * rinv, u[lp1])
        );
        acc = cuCaddf(acc, cscalef(c_lp1[l], term));
    }

    // (-i*A_mid) * acc, closed form (matches the c128 kernel).
    return make_cuFloatComplex(A_mid * cuCimagf(acc), -A_mid * cuCrealf(acc));
}

extern "C" __global__
void cn_numerov_rt_c64(
    const cuFloatComplex* __restrict__ h0_phys_lower,
    const cuFloatComplex* __restrict__ h0_phys_diag,
    const cuFloatComplex* __restrict__ h0_phys_upper,
    const float* __restrict__ V_im,
    const cuFloatComplex* __restrict__ u,
    const cuFloatComplex* __restrict__ du,
    const float* __restrict__ r_inv,
    const float* __restrict__ c_lm1,
    const float* __restrict__ c_lp1,
    cuFloatComplex* __restrict__ out,
    float pref_re,
    float pref_im,
    float m_diag_const,
    float m_off_const,
    float m_corner_value,
    float A_mid,
    int sign,
    int has_iap,
    int first_nonzero_V_im,
    int has_dipole,
    int has_coulomb_corner,
    int N,
    int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int l = blockIdx.y + blockIdx.z * gridDim.y;
    if (i >= N || l >= nb) return;

    int off = l * N + i;
    int corner = has_coulomb_corner && l == 0 && i == 0;
    float m_diag_v = corner ? m_corner_value : m_diag_const;
    float m_lower_v = i == 0 ? 0.0f : m_off_const;
    float m_upper_v = i + 1 == N ? 0.0f : m_off_const;

    int iap_reaches_row = has_iap && first_nonzero_V_im < N
        && i + 1 >= first_nonzero_V_im;
    cuFloatComplex a_diag_v = h0_phys_diag[off];
    cuFloatComplex a_lower_v = h0_phys_lower[off];
    cuFloatComplex a_upper_v = h0_phys_upper[off];
    if (iap_reaches_row) {
        float V_im_self = V_im[i];
        float V_im_left = (i > 0) ? V_im[i - 1] : 0.0f;
        float V_im_right = (i + 1 < N) ? V_im[i + 1] : 0.0f;
        a_diag_v = cuCaddf(
            a_diag_v,
            make_cuFloatComplex(0.0f, -V_im_self * m_diag_v)
        );
        a_lower_v = cuCaddf(
            a_lower_v,
            make_cuFloatComplex(0.0f, -V_im_left * m_lower_v)
        );
        a_upper_v = cuCaddf(
            a_upper_v,
            make_cuFloatComplex(0.0f, -V_im_right * m_upper_v)
        );
    }

    cuFloatComplex mass_u = cuCmulf(make_cuFloatComplex(m_diag_v, 0.0f), u[off]);
    cuFloatComplex a_u = cuCmulf(a_diag_v, u[off]);
    cuFloatComplex mass_dip = make_cuFloatComplex(0.0f, 0.0f);

    if (i > 0) {
        mass_u = cuCaddf(
            mass_u,
            cuCmulf(make_cuFloatComplex(m_lower_v, 0.0f), u[off - 1])
        );
        a_u = cuCaddf(a_u, cuCmulf(a_lower_v, u[off - 1]));
    }
    if (i + 1 < N) {
        mass_u = cuCaddf(
            mass_u,
            cuCmulf(make_cuFloatComplex(m_upper_v, 0.0f), u[off + 1])
        );
        a_u = cuCaddf(a_u, cuCmulf(a_upper_v, u[off + 1]));
    }

    if (has_dipole) {
        cuFloatComplex dip_i = angular_dipole_at_f(
            u, du, r_inv, c_lm1, c_lp1, l, i, N, nb, A_mid
        );
        mass_dip = cuCmulf(make_cuFloatComplex(m_diag_v, 0.0f), dip_i);
        if (i > 0) {
            cuFloatComplex dip_l = angular_dipole_at_f(
                u, du, r_inv, c_lm1, c_lp1, l, i - 1, N, nb, A_mid
            );
            mass_dip = cuCaddf(
                mass_dip,
                cuCmulf(make_cuFloatComplex(m_lower_v, 0.0f), dip_l)
            );
        }
        if (i + 1 < N) {
            cuFloatComplex dip_r = angular_dipole_at_f(
                u, du, r_inv, c_lm1, c_lp1, l, i + 1, N, nb, A_mid
            );
            mass_dip = cuCaddf(
                mass_dip,
                cuCmulf(make_cuFloatComplex(m_upper_v, 0.0f), dip_r)
            );
        }
    }

    cuFloatComplex field_part = cuCaddf(a_u, mass_dip);
    cuFloatComplex pref = make_cuFloatComplex(pref_re * (float)sign,
                                              pref_im * (float)sign);
    out[off] = cuCaddf(mass_u, cuCmulf(pref, field_part));
}
"""

_cn_rt_kernel = None
_cn_rt_kernel_c64 = None


# ---------------------------------------------------------------------------
# Device-scalar-A kernel variants (for CUDA-graph capture).
#
# A captured graph bakes every *host* scalar kernel arg into the graph node at
# capture time, so the host-scalar ``A_mid`` of ``cn_numerov_rt`` cannot vary
# per replay. The devA variants read ``A_mid`` from a 1-element ``const double*``
# (``const float*`` for c64) device buffer instead, so the field is read fresh
# on every replay. They are derived from the host-scalar sources by a literal
# textual transform: rename the kernel, swap the ``A_mid`` parameter for a
# pointer, and load ``A_mid`` from it as the first statement. The dipole branch
# is left guarded by ``has_dipole`` exactly as in the host-scalar kernel; the
# capture caller passes ``has_dipole=1`` unconditionally so the branch is graph-
# constant (A=0 makes the (-i*A)*acc dipole term an exact zero, matching the
# host-scalar path's skip). Nothing else changes, so the devA kernel is
# numerically identical to the host-scalar kernel for the same A value.
# ---------------------------------------------------------------------------


def _make_devA_src(src: str, *, c64: bool) -> str:
    """Return the device-scalar-A variant of a host-scalar CN kernel source."""

    real_t = "float" if c64 else "double"
    base_name = "cn_numerov_rt_c64" if c64 else "cn_numerov_rt"
    devA_name = f"{base_name.replace('cn_numerov_rt', 'cn_numerov_rt_devA', 1)}"
    # Swap the scalar param for a const-pointer param.
    param_old = f"    {real_t} A_mid,"
    param_new = f"    const {real_t}* __restrict__ A_mid_ptr,"
    if param_old not in src:
        raise RuntimeError("devA transform: A_mid scalar param not found")
    out = src.replace(f'void {base_name}(', f'void {devA_name}(', 1)
    out = out.replace(param_old, param_new, 1)
    # Load A_mid from the device buffer as the first statement of the kernel
    # body. Anchor on the first thread-index computation line, which is unique.
    anchor = "    int i = blockIdx.x * blockDim.x + threadIdx.x;"
    if anchor not in out:
        raise RuntimeError("devA transform: kernel-body anchor not found")
    load = f"    {real_t} A_mid = A_mid_ptr[0];\n" + anchor
    out = out.replace(anchor, load, 1)
    return out


_CN_NUMEROV_SRC_DEVA = _make_devA_src(_CN_NUMEROV_SRC, c64=False)
_CN_NUMEROV_SRC_DEVA_C64 = _make_devA_src(_CN_NUMEROV_SRC_C64, c64=True)


# ---------------------------------------------------------------------------
# Dual-output (RHS + r0) kernel variants.
#
# The CN RHS/LHS pair share every register: out(sign) = mass_u + sign*pref*
# field_part. With warm start x0 == u (always true in the step-graph runners,
# where the RHS is built from ws.x and the solve warm-starts at ws.x), the
# BiCGSTAB initial residual collapses algebraically:
#
#   r0 = b - A*x0 = (mass - pref*f) - (mass + pref*f) = 2*(sign*pref)*f
#
# so the RHS kernel can emit b AND r0 in one pass, killing the preamble
# matvec (a full fused-stencil pass incl. the D1 gtsv2 solve) per step.
# r0 here is the exactly-rounded 2*pref*f, ~1 ULP from the subtract path.
# Derived from the devA sources by a literal textual transform.
# ---------------------------------------------------------------------------


def _make_r0_src(src: str, *, c64: bool) -> str:
    """Return the dual-output (out + r0_out) variant of a devA kernel source."""

    cplx_t = "cuFloatComplex" if c64 else "cuDoubleComplex"
    add = "cuCaddf" if c64 else "cuCadd"
    mul = "cuCmulf" if c64 else "cuCmul"
    base_name = "cn_numerov_rt_devA_c64" if c64 else "cn_numerov_rt_devA"
    r0_name = base_name.replace("devA", "devA_r0", 1)
    if f"void {base_name}(" not in src:
        raise RuntimeError("r0 transform: base kernel name not found")
    out = src.replace(f"void {base_name}(", f"void {r0_name}(", 1)
    param_old = f"    {cplx_t}* __restrict__ out,"
    if param_old not in out:
        raise RuntimeError("r0 transform: out param not found")
    out = out.replace(
        param_old,
        param_old + f"\n    {cplx_t}* __restrict__ r0_out,",
        1,
    )
    store_old = f"    out[off] = {add}(mass_u, {mul}(pref, field_part));"
    if store_old not in out:
        raise RuntimeError("r0 transform: output store not found")
    store_new = (
        f"    {cplx_t} pf = {mul}(pref, field_part);\n"
        f"    out[off] = {add}(mass_u, pf);\n"
        f"    r0_out[off] = {add}(pf, pf);"
    )
    out = out.replace(store_old, store_new, 1)
    return out


_CN_NUMEROV_SRC_DEVA_R0 = _make_r0_src(_CN_NUMEROV_SRC_DEVA, c64=False)
_CN_NUMEROV_SRC_DEVA_R0_C64 = _make_r0_src(_CN_NUMEROV_SRC_DEVA_C64, c64=True)


# ---------------------------------------------------------------------------
# Inline-h0 kernel variants (``_ih0`` suffix).
#
# The h0_phys Numerov bands are pure functions of V_radial, the centrifugal
# term 0.5*l*(l+1)*r_inv2 and four constants:
#
#   lower(l,i) = -0.5*dl_i + m_lower(i) * Veff(l, i-1)
#   diag(l,i)  = -0.5*dd_i + m_diag(l,i) * Veff(l, i)
#   upper(l,i) = -0.5*du_i + m_upper(i) * Veff(l, i+1)
#
# with dl/du = 1/dr^2 (0 at the boundary rows), dd = -2/dr^2 (Eq. 36 corner
# at l=0, i=0), and Veff = 0.5*l*(l+1)*r_inv2 + V_radial (bands built with
# V_im=None, so they are real). Recomputing them in-kernel trades three full
# (lmax+1, Nr) complex128 DRAM band reads per apply for a few FP64 ops per
# element — a win on 1:2-FP64 hardware, a loss on consumer GPUs.
#
# The c64 variant computes the band values in double from the same f64
# inputs and narrows at the end — matching the stored-band path's
# ``band(f64).astype(complex64)`` exactly, so the extra params carry the f64
# mass constants alongside the kernel's f32 ones.
# ---------------------------------------------------------------------------

_IH0_BODY_C128 = """\
    double cf_l = 0.5 * (double){lvar} * (double)({lvar} + 1);
    double veff_c = cf_l * r_inv2[i] + V_radial[i];
    double veff_l = (i > 0) ? (cf_l * r_inv2[i - 1] + V_radial[i - 1]) : 0.0;
    double veff_r = (i + 1 < N) ? (cf_l * r_inv2[i + 1] + V_radial[i + 1]) : 0.0;
    double dd_i = corner ? delta_corner : (-2.0 * inv_dr2);
    cuDoubleComplex a_diag_v = make_cuDoubleComplex(
        -0.5 * dd_i + m_diag_v * veff_c, 0.0);
    cuDoubleComplex a_lower_v = make_cuDoubleComplex(
        (i == 0) ? 0.0 : (-0.5 * inv_dr2 + m_lower_v * veff_l), 0.0);
    cuDoubleComplex a_upper_v = make_cuDoubleComplex(
        (i + 1 == N) ? 0.0 : (-0.5 * inv_dr2 + m_upper_v * veff_r), 0.0);"""

_IH0_BODY_C64 = """\
    double cf_l = 0.5 * (double){lvar} * (double)({lvar} + 1);
    double veff_c = cf_l * r_inv2[i] + V_radial[i];
    double veff_l = (i > 0) ? (cf_l * r_inv2[i - 1] + V_radial[i - 1]) : 0.0;
    double veff_r = (i + 1 < N) ? (cf_l * r_inv2[i + 1] + V_radial[i + 1]) : 0.0;
    double dd_i = corner ? delta_corner : (-2.0 * inv_dr2);
    double m_diag_v64 = corner ? m_corner_value64 : m_diag_const64;
    cuFloatComplex a_diag_v = make_cuFloatComplex(
        (float)(-0.5 * dd_i + m_diag_v64 * veff_c), 0.0f);
    cuFloatComplex a_lower_v = make_cuFloatComplex(
        (i == 0) ? 0.0f : (float)(-0.5 * inv_dr2 + m_off_const64 * veff_l),
        0.0f);
    cuFloatComplex a_upper_v = make_cuFloatComplex(
        (i + 1 == N) ? 0.0f : (float)(-0.5 * inv_dr2 + m_off_const64 * veff_r),
        0.0f);"""

_IH0_PARAMS_C128 = "    double inv_dr2,\n    double delta_corner,\n"
_IH0_PARAMS_C64 = (
    "    double inv_dr2,\n    double delta_corner,\n"
    "    double m_diag_const64,\n    double m_off_const64,\n"
    "    double m_corner_value64,\n"
)


def _make_inline_h0_src(
    src: str,
    kernel_name: str,
    *,
    c64: bool,
    band_index: str = "off",
    lvar: str = "l",
    band_prelude: str = "",
) -> str:
    """Return the inline-h0 (``_ih0``) variant of a CN kernel source."""

    cplx_t = "cuFloatComplex" if c64 else "cuDoubleComplex"
    real_t = "float" if c64 else "double"
    new_name = kernel_name + "_ih0"
    if f"void {kernel_name}(" not in src:
        raise RuntimeError(f"ih0 transform: kernel {kernel_name} not found")
    out = src.replace(f"void {kernel_name}(", f"void {new_name}(", 1)

    params_old = (
        f"    const {cplx_t}* __restrict__ h0_phys_lower,\n"
        f"    const {cplx_t}* __restrict__ h0_phys_diag,\n"
        f"    const {cplx_t}* __restrict__ h0_phys_upper,"
    )
    if params_old not in out:
        raise RuntimeError("ih0 transform: band params not found")
    params_new = (
        "    const double* __restrict__ V_radial,\n"
        "    const double* __restrict__ r_inv2,"
    )
    out = out.replace(params_old, params_new, 1)

    scalar_anchor = f"    {real_t} m_corner_value,\n"
    if scalar_anchor not in out:
        raise RuntimeError("ih0 transform: m_corner_value param not found")
    extra = _IH0_PARAMS_C64 if c64 else _IH0_PARAMS_C128
    out = out.replace(scalar_anchor, scalar_anchor + extra, 1)

    body_old = (
        f"    {cplx_t} a_diag_v = h0_phys_diag[{band_index}];\n"
        f"    {cplx_t} a_lower_v = h0_phys_lower[{band_index}];\n"
        f"    {cplx_t} a_upper_v = h0_phys_upper[{band_index}];"
    )
    if band_prelude:
        body_old = band_prelude + body_old
    if body_old not in out:
        raise RuntimeError("ih0 transform: band-load block not found")
    body_tpl = _IH0_BODY_C64 if c64 else _IH0_BODY_C128
    body_new = body_tpl.format(lvar=lvar)
    if band_prelude and lvar != "l":
        body_new = f"    int {lvar} = l_of_c[c];\n" + body_new
    out = out.replace(body_old, body_new, 1)
    return out


_CN_NUMEROV_SRC_DEVA_IH0 = _make_inline_h0_src(
    _CN_NUMEROV_SRC_DEVA, "cn_numerov_rt_devA", c64=False
)
_CN_NUMEROV_SRC_DEVA_IH0_C64 = _make_inline_h0_src(
    _CN_NUMEROV_SRC_DEVA_C64, "cn_numerov_rt_devA_c64", c64=True
)
_CN_NUMEROV_SRC_DEVA_R0_IH0 = _make_inline_h0_src(
    _CN_NUMEROV_SRC_DEVA_R0, "cn_numerov_rt_devA_r0", c64=False
)
_CN_NUMEROV_SRC_DEVA_R0_IH0_C64 = _make_inline_h0_src(
    _CN_NUMEROV_SRC_DEVA_R0_C64, "cn_numerov_rt_devA_r0_c64", c64=True
)

_ih0_kernels: dict = {}

_IH0_SOURCES = {
    "cn_numerov_rt_devA_ih0": (lambda: _CN_NUMEROV_SRC_DEVA_IH0, False),
    "cn_numerov_rt_devA_c64_ih0": (lambda: _CN_NUMEROV_SRC_DEVA_IH0_C64, True),
    "cn_numerov_rt_devA_r0_ih0": (lambda: _CN_NUMEROV_SRC_DEVA_R0_IH0, False),
    "cn_numerov_rt_devA_r0_c64_ih0": (
        lambda: _CN_NUMEROV_SRC_DEVA_R0_IH0_C64,
        True,
    ),
}


def _ensure_kernel_ih0(name: str) -> "cp.RawKernel":
    src_fn, _c64 = _IH0_SOURCES[name]
    kern = _ih0_kernels.get(name)
    if kern is None:
        kern = cp.RawKernel(src_fn(), name)
        _ih0_kernels[name] = kern
    return kern


def inline_h0_args(rad):
    """Cached (V_radial_f64, r_inv2_f64, inv_dr2, delta_corner) for _ih0."""

    key = (rad.V_radial.data.ptr,)
    cached = getattr(rad, "_cn_inline_h0_args", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    ga = rad.ga
    V64 = cp.ascontiguousarray(rad.V_radial.astype(cp.float64, copy=False))
    r_inv2 = cp.ascontiguousarray(ga.r_inv2.astype(cp.float64, copy=False))
    inv_dr2 = 1.0 / (ga.dr * ga.dr)
    if rad.has_coulomb_corner:
        from gpu_tdse.numerov import qprop_eq36_corner

        delta_corner = float(
            qprop_eq36_corner(ga.dr, rad.coulomb_Z).delta2_00
        )
    else:
        delta_corner = -2.0 * inv_dr2
    args = (V64, r_inv2, float(inv_dr2), delta_corner)
    rad._cn_inline_h0_args = (key, args)
    return args


def _ensure_kernel() -> "cp.RawKernel":
    global _cn_rt_kernel
    if _cn_rt_kernel is None:
        _cn_rt_kernel = cp.RawKernel(_CN_NUMEROV_SRC, "cn_numerov_rt")
    return _cn_rt_kernel


def _ensure_kernel_c64() -> "cp.RawKernel":
    global _cn_rt_kernel_c64
    if _cn_rt_kernel_c64 is None:
        _cn_rt_kernel_c64 = cp.RawKernel(_CN_NUMEROV_SRC_C64, "cn_numerov_rt_c64")
    return _cn_rt_kernel_c64


def _launch_grid(Nr: int, nb: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    threads = 256
    blocks_i = max(1, (int(Nr) + threads - 1) // threads)
    return channel_grid(blocks_i, nb), (threads,)


# Persistent empty float64 placeholder for the devA kernel's V_im arg when no
# IAP is present (fixed address; safe to reuse inside a captured launch).
_EMPTY_F64 = cp.empty((0,), dtype=cp.float64)


def cn_numerov_rt_apply(rad, H, u: cp.ndarray, pref: complex, A_mid: float, sign: int):
    """Apply fused real-time Numerov CN LHS/RHS.

    ``sign`` is ``+1`` for LHS and ``-1`` for RHS. The operation preserves the
    legacy composition:
    ``M2p u + sign * pref * (A_abs u + M2p H_dip(u, A_mid))``.
    """

    u_c = cp.ascontiguousarray(u.astype(cp.complex128, copy=False))
    has_dipole = float(A_mid) != 0.0
    out = cp.empty_like(u_c)
    du_scratch = cp.empty_like(u_c) if has_dipole else None
    return cn_numerov_rt_apply_into(
        rad, H, u_c, pref, A_mid, sign, out, du_scratch
    )


def cn_numerov_rt_apply_into(
    rad,
    H,
    u: cp.ndarray,
    pref: complex,
    A_mid: float,
    sign: int,
    out: cp.ndarray,
    du_scratch: cp.ndarray | None = None,

) -> cp.ndarray:
    """Apply fused real-time Numerov CN LHS/RHS into ``out``."""

    kern = _ensure_kernel()
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")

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

    has_dipole = float(A_mid) != 0.0
    if has_dipole:
        if du_scratch is None:
            raise ValueError("du_scratch is required when A_mid != 0")
        du = rad.apply_d1_into(u_c, du_scratch)
    else:
        du = u_c
    du = cp.ascontiguousarray(du.astype(cp.complex128, copy=False))

    h0_phys = rad.h0_phys
    V_im = rad.V_im
    has_iap = V_im is not None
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
            H.ga.r_inv,
            H._c_lm1,
            H._c_lp1,
            out,
            cp.float64(pref_c.real),
            cp.float64(pref_c.imag),
            cp.float64(rad.m_diag_const),
            cp.float64(rad.m_off_const),
            cp.float64(rad.m_corner_value),
            cp.float64(float(A_mid)),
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


# ---------------------------------------------------------------------------
# complex64 apply path.
#
# These mirror ``cn_numerov_rt_apply`` / ``cn_numerov_rt_apply_into`` but emit
# the ``cn_numerov_rt_c64`` kernel and operate in single precision. The static
# geometry arrays (the complex Numerov bands ``h0_phys`` and the real
# ``r_inv``/``c_lm1``/``c_lp1``/``V_im``) are constant for the lifetime of the
# radial operator, so their float32 / complex64 casts are cached on the
# operator object under ``_cn_c64_*`` attributes — avoiding a per-step recast
# of (lmax+1)*Nr complex bands.
# ---------------------------------------------------------------------------


def _c64_static_args(rad, H):
    """Return cached float32/complex64 geometry args for the c64 kernel."""

    cached = getattr(rad, "_cn_c64_geom", None)
    h0_phys = rad.h0_phys
    V_im = rad.V_im
    # Key on the band buffer pointer so a re-built operator invalidates.
    key = (
        h0_phys.lower.data.ptr,
        h0_phys.diag.data.ptr,
        h0_phys.upper.data.ptr,
        None if V_im is None else V_im.data.ptr,
        id(H),
    )
    if cached is not None and cached[0] == key:
        return cached[1]

    has_iap = V_im is not None
    if has_iap:
        V_im_arg = cp.ascontiguousarray(V_im.astype(cp.float32, copy=False))
    else:
        V_im_arg = cp.empty((0,), dtype=cp.float32)
    geom = {
        "lower": cp.ascontiguousarray(h0_phys.lower.astype(cp.complex64, copy=False)),
        "diag": cp.ascontiguousarray(h0_phys.diag.astype(cp.complex64, copy=False)),
        "upper": cp.ascontiguousarray(h0_phys.upper.astype(cp.complex64, copy=False)),
        "V_im": V_im_arg,
        "r_inv": cp.ascontiguousarray(H.ga.r_inv.astype(cp.float32, copy=False)),
        "c_lm1": cp.ascontiguousarray(H._c_lm1.astype(cp.float32, copy=False)),
        "c_lp1": cp.ascontiguousarray(H._c_lp1.astype(cp.float32, copy=False)),
        "has_iap": has_iap,
    }
    rad._cn_c64_geom = (key, geom)
    return geom


def _c64_static_args_ih0(rad, H):
    """Non-band float32 geometry args for the c64 inline-h0 kernel.

    Same content as :func:`_c64_static_args` minus the h0 band casts, so it
    never touches ``rad.h0_phys`` (which may have been released).
    """

    cached = getattr(rad, "_cn_c64_geom_ih0", None)
    V_im = rad.V_im
    key = (None if V_im is None else V_im.data.ptr, id(H))
    if cached is not None and cached[0] == key:
        return cached[1]
    has_iap = V_im is not None
    if has_iap:
        V_im_arg = cp.ascontiguousarray(V_im.astype(cp.float32, copy=False))
    else:
        V_im_arg = cp.empty((0,), dtype=cp.float32)
    geom = {
        "V_im": V_im_arg,
        "r_inv": cp.ascontiguousarray(H.ga.r_inv.astype(cp.float32, copy=False)),
        "c_lm1": cp.ascontiguousarray(H._c_lm1.astype(cp.float32, copy=False)),
        "c_lp1": cp.ascontiguousarray(H._c_lp1.astype(cp.float32, copy=False)),
        "has_iap": has_iap,
    }
    rad._cn_c64_geom_ih0 = (key, geom)
    return geom


def cn_numerov_rt_apply_c64(
    rad, H, u: cp.ndarray, pref: complex, A_mid: float, sign: int
):
    """complex64 analogue of :func:`cn_numerov_rt_apply`."""

    u_c = cp.ascontiguousarray(u.astype(cp.complex64, copy=False))
    has_dipole = float(A_mid) != 0.0
    out = cp.empty_like(u_c)
    du_scratch = cp.empty_like(u_c) if has_dipole else None
    return cn_numerov_rt_apply_into_c64(
        rad, H, u_c, pref, A_mid, sign, out, du_scratch
    )


def cn_numerov_rt_apply_into_c64(
    rad,
    H,
    u: cp.ndarray,
    pref: complex,
    A_mid: float,
    sign: int,
    out: cp.ndarray,
    du_scratch: cp.ndarray | None = None,

) -> cp.ndarray:
    """complex64 analogue of :func:`cn_numerov_rt_apply_into`."""

    kern = _ensure_kernel_c64()
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")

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

    has_dipole = float(A_mid) != 0.0
    if has_dipole:
        if du_scratch is None:
            raise ValueError("du_scratch is required when A_mid != 0")
        # Fully-complex64 dipole derivative: c64 Delta1 SpMV + c64 cgtsv2 M1
        # solve. No <double2> cuSPARSE fires (the old path laundered du through
        # the c128 M1 solver and downcast).
        if du_scratch.dtype != cp.complex64:
            raise TypeError(f"du_scratch must be complex64, got {du_scratch.dtype}")
        du = rad.apply_d1_into_c64(u_c, du_scratch)
    else:
        du = u_c
    du = cp.ascontiguousarray(du.astype(cp.complex64, copy=False))

    geom = _c64_static_args(rad, H)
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
            geom["c_lm1"],
            geom["c_lp1"],
            out,
            cp.float32(pref_c.real),
            cp.float32(pref_c.imag),
            cp.float32(rad.m_diag_const),
            cp.float32(rad.m_off_const),
            cp.float32(rad.m_corner_value),
            cp.float32(float(A_mid)),
            cp.int32(int(sign)),
            cp.int32(1 if geom["has_iap"] else 0),
            cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
            cp.int32(1 if has_dipole else 0),
            cp.int32(1 if rad.has_coulomb_corner else 0),
            cp.int32(Nr),
            cp.int32(nb),
        ),
    )
    return out


# ---------------------------------------------------------------------------
# Device-scalar-A apply paths (for CUDA-graph capture).
#
# Same algebra as ``cn_numerov_rt_apply_into`` but ``A_mid`` is read from a
# persistent 1-element device buffer (``A_dev``) instead of a host scalar, and
# the dipole branch is unconditionally active (``has_dipole=1``). This makes the
# launch graph-constant: only the *contents* of ``A_dev`` change between
# replays, never the kernel arguments. These are called inside the captured
# BiCGSTAB iteration; all array operands must be persistent workspace buffers.
# ---------------------------------------------------------------------------


def cn_numerov_rt_apply_into_devA(
    rad,
    H,
    u: cp.ndarray,
    pref: complex,
    A_dev: cp.ndarray,
    sign: int,
    out: cp.ndarray,
    du_scratch: cp.ndarray,
    *,
    field_free: bool = False,
) -> cp.ndarray:
    """complex128 device-A analogue of :func:`cn_numerov_rt_apply_into`.

    ``A_dev`` is a 1-element ``float64`` device buffer holding ``A_mid``. The
    dipole derivative ``du`` is always computed (graph-constant control flow);
    when ``A_dev`` holds 0 the dipole term is an exact zero.
    """

    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if A_dev.dtype != cp.float64 or A_dev.size != 1:
        raise TypeError("A_dev must be a 1-element float64 device buffer")

    u_c = u  # capture path passes a contiguous complex128 workspace buffer
    nb, Nr = u_c.shape
    if out.dtype != cp.complex128:
        raise TypeError(f"out must be complex128, got {out.dtype}")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")

    du = u_c if field_free else rad.apply_d1_into(u_c, du_scratch)

    V_im = rad.V_im
    has_iap = V_im is not None
    if has_iap:
        # Cache a contiguous float64 V_im once so the captured launch reuses a
        # fixed-address buffer (no per-call allocation inside the graph body).
        cached = getattr(rad, "_cn_devA_V_im", None)
        if cached is None or cached[0] != V_im.data.ptr:
            v_arg = cp.ascontiguousarray(V_im.astype(cp.float64, copy=False))
            rad._cn_devA_V_im = (V_im.data.ptr, v_arg)
            cached = rad._cn_devA_V_im
        V_im_arg = cached[1]
    else:
        V_im_arg = _EMPTY_F64
    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    tail = (
        A_dev,
        cp.int32(int(sign)),
        cp.int32(1 if has_iap else 0),
        cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
        cp.int32(0 if field_free else 1),  # has_dipole graph-constant per variant
        cp.int32(1 if rad.has_coulomb_corner else 0),
        cp.int32(Nr),
        cp.int32(nb),
    )
    V64, rinv2, inv_dr2, delta_corner = inline_h0_args(rad)
    _ensure_kernel_ih0("cn_numerov_rt_devA_ih0")(
        grid,
        block,
        (
            V64,
            rinv2,
            V_im_arg,
            u_c,
            du,
            H.ga.r_inv,
            H._c_lm1,
            H._c_lp1,
            out,
            cp.float64(pref_c.real),
            cp.float64(pref_c.imag),
            cp.float64(rad.m_diag_const),
            cp.float64(rad.m_off_const),
            cp.float64(rad.m_corner_value),
            cp.float64(inv_dr2),
            cp.float64(delta_corner),
        )
        + tail,
    )
    return out


def cn_numerov_rt_apply_into_devA_r0(
    rad,
    H,
    u: cp.ndarray,
    pref: complex,
    A_dev: cp.ndarray,
    sign: int,
    out: cp.ndarray,
    r0_out: cp.ndarray,
    du_scratch: cp.ndarray,
    *,
    field_free: bool = False,
) -> cp.ndarray:
    """Dual-output devA apply: writes the CN apply into ``out`` AND the
    warm-start initial residual ``r0 = 2*(sign*pref)*field_part`` into
    ``r0_out`` in the same pass. Call with ``sign=-1`` (RHS) so ``out`` is
    ``b`` and ``r0_out`` is ``b - A*u`` (exact for warm start ``x0 == u``).
    """

    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if A_dev.dtype != cp.float64 or A_dev.size != 1:
        raise TypeError("A_dev must be a 1-element float64 device buffer")
    if r0_out.dtype != cp.complex128 or r0_out.shape != u.shape:
        raise TypeError("r0_out must be complex128 with the state shape")
    if r0_out.data.ptr in (u.data.ptr, out.data.ptr):
        raise ValueError("r0_out must not alias u or out")

    u_c = u
    nb, Nr = u_c.shape
    if out.dtype != cp.complex128:
        raise TypeError(f"out must be complex128, got {out.dtype}")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")

    du = u_c if field_free else rad.apply_d1_into(u_c, du_scratch)

    V_im = rad.V_im
    has_iap = V_im is not None
    if has_iap:
        cached = getattr(rad, "_cn_devA_V_im", None)
        if cached is None or cached[0] != V_im.data.ptr:
            v_arg = cp.ascontiguousarray(V_im.astype(cp.float64, copy=False))
            rad._cn_devA_V_im = (V_im.data.ptr, v_arg)
            cached = rad._cn_devA_V_im
        V_im_arg = cached[1]
    else:
        V_im_arg = _EMPTY_F64
    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    mid = (
        out,
        r0_out,
        cp.float64(pref_c.real),
        cp.float64(pref_c.imag),
        cp.float64(rad.m_diag_const),
        cp.float64(rad.m_off_const),
        cp.float64(rad.m_corner_value),
    )
    tail = (
        A_dev,
        cp.int32(int(sign)),
        cp.int32(1 if has_iap else 0),
        cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
        cp.int32(0 if field_free else 1),  # has_dipole graph-constant per variant
        cp.int32(1 if rad.has_coulomb_corner else 0),
        cp.int32(Nr),
        cp.int32(nb),
    )
    common = (V_im_arg, u_c, du, H.ga.r_inv, H._c_lm1, H._c_lp1)
    V64, rinv2, inv_dr2, delta_corner = inline_h0_args(rad)
    _ensure_kernel_ih0("cn_numerov_rt_devA_r0_ih0")(
        grid,
        block,
        (V64, rinv2) + common + mid
        + (cp.float64(inv_dr2), cp.float64(delta_corner))
        + tail,
    )
    return out


def cn_numerov_rt_apply_into_devA_r0_c64(
    rad,
    H,
    u: cp.ndarray,
    pref: complex,
    A_dev: cp.ndarray,
    sign: int,
    out: cp.ndarray,
    r0_out: cp.ndarray,
    du_scratch: cp.ndarray,
    *,
    field_free: bool = False,
) -> cp.ndarray:
    """complex64 twin of :func:`cn_numerov_rt_apply_into_devA_r0`."""

    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if A_dev.dtype != cp.float32 or A_dev.size != 1:
        raise TypeError("A_dev must be a 1-element float32 device buffer")
    if r0_out.dtype != cp.complex64 or r0_out.shape != u.shape:
        raise TypeError("r0_out must be complex64 with the state shape")
    if r0_out.data.ptr in (u.data.ptr, out.data.ptr):
        raise ValueError("r0_out must not alias u or out")

    u_c = u
    nb, Nr = u_c.shape
    if out.dtype != cp.complex64:
        raise TypeError(f"out must be complex64, got {out.dtype}")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")
    if du_scratch.dtype != cp.complex64:
        raise TypeError("du_scratch must be complex64")

    du = u_c if field_free else rad.apply_d1_into_c64(u_c, du_scratch)

    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    geom = _c64_static_args_ih0(rad, H)
    V64, rinv2, inv_dr2, delta_corner = inline_h0_args(rad)
    _ensure_kernel_ih0("cn_numerov_rt_devA_r0_c64_ih0")(
        grid,
        block,
        (
            V64,
            rinv2,
            geom["V_im"],
            u_c,
            du,
            geom["r_inv"],
            geom["c_lm1"],
            geom["c_lp1"],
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
            A_dev,
            cp.int32(int(sign)),
            cp.int32(1 if geom["has_iap"] else 0),
            cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
            cp.int32(0 if field_free else 1),  # has_dipole graph-constant per variant
            cp.int32(1 if rad.has_coulomb_corner else 0),
            cp.int32(Nr),
            cp.int32(nb),
        ),
    )
    return out


def cn_numerov_rt_apply_into_devA_c64(
    rad,
    H,
    u: cp.ndarray,
    pref: complex,
    A_dev: cp.ndarray,
    sign: int,
    out: cp.ndarray,
    du_scratch: cp.ndarray,
    *,
    field_free: bool = False,
) -> cp.ndarray:
    """complex64 device-A analogue of :func:`cn_numerov_rt_apply_into_c64`.

    ``A_dev`` is a 1-element ``float32`` device buffer holding ``A_mid``.
    """

    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if A_dev.dtype != cp.float32 or A_dev.size != 1:
        raise TypeError("A_dev must be a 1-element float32 device buffer")

    u_c = u  # capture path passes a contiguous complex64 workspace buffer
    nb, Nr = u_c.shape
    if out.dtype != cp.complex64:
        raise TypeError(f"out must be complex64, got {out.dtype}")
    if out.data.ptr == u_c.data.ptr:
        raise ValueError("out must not alias u")
    if du_scratch.dtype != cp.complex64:
        raise TypeError("du_scratch must be complex64")

    du = u_c if field_free else rad.apply_d1_into_c64(u_c, du_scratch)

    pref_c = complex(pref)
    grid, block = _launch_grid(Nr, nb)
    geom = _c64_static_args_ih0(rad, H)
    V64, rinv2, inv_dr2, delta_corner = inline_h0_args(rad)
    _ensure_kernel_ih0("cn_numerov_rt_devA_c64_ih0")(
        grid,
        block,
        (
            V64,
            rinv2,
            geom["V_im"],
            u_c,
            du,
            geom["r_inv"],
            geom["c_lm1"],
            geom["c_lp1"],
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
            A_dev,
            cp.int32(int(sign)),
            cp.int32(1 if geom["has_iap"] else 0),
            cp.int32(int(getattr(rad, "first_nonzero_V_im", Nr))),
            cp.int32(0 if field_free else 1),  # has_dipole graph-constant per variant
            cp.int32(1 if rad.has_coulomb_corner else 0),
            cp.int32(Nr),
            cp.int32(nb),
        ),
    )
    return out
