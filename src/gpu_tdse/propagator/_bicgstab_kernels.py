"""CUDA RawKernel sources for the BiCGSTAB inner loop.

The kernel C source lives apart from the Python orchestration; the compiled
``cp.RawKernel`` handles are constructed here at import and re-exported.
Single-thread kernels implement safe division, omega, beta, and the
conditional solve's threshold initialization. Eager and conditional execution
share the same arithmetic kernels.

Note: ``cuCdiv``/``cuCabs`` are inlined in the CUDA headers as straight-line
complex arithmetic; ``atomicAdd`` on ``int*`` is single-thread here but is the
form NVCC accepts for pointer-incremented counters.
"""

from __future__ import annotations

import cupy as cp

_SAFE_DIV_KERNEL_SRC = r"""
#include <cuComplex.h>

extern "C" __global__ void safe_div_with_breakdown_count(
    const cuDoubleComplex* __restrict__ num,
    const cuDoubleComplex* __restrict__ den,
    cuDoubleComplex* __restrict__ out,
    int* __restrict__ counter
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const double FLOOR = 1e-30;

    cuDoubleComplex d = *den;
    cuDoubleComplex n = *num;
    double dr = cuCreal(d);
    double di = cuCimag(d);
    double dabs = sqrt(dr * dr + di * di);

    cuDoubleComplex safe_d;
    if (dabs > FLOOR) {
        safe_d = d;
    } else {
        atomicAdd(counter, 1);
        if (dabs > 0.0) {
            double inv = FLOOR / dabs;
            safe_d = make_cuDoubleComplex(dr * inv, di * inv);
        } else {
            safe_d = make_cuDoubleComplex(FLOOR, 0.0);
        }
    }
    *out = cuCdiv(n, safe_d);
}
"""

_OMEGA_KERNEL_SRC = r"""
#include <cuComplex.h>

extern "C" __global__ void omega_zero_on_breakdown(
    const cuDoubleComplex* __restrict__ ts,
    const double* __restrict__ tt,
    cuDoubleComplex* __restrict__ omega_out,
    int* __restrict__ counter
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const double FLOOR = 1e-30;

    double tt_val = *tt;
    if (tt_val <= FLOOR) {
        atomicAdd(counter, 1);
        *omega_out = make_cuDoubleComplex(0.0, 0.0);
    } else {
        cuDoubleComplex ts_val = *ts;
        double inv = 1.0 / tt_val;
        *omega_out = make_cuDoubleComplex(
            cuCreal(ts_val) * inv,
            cuCimag(ts_val) * inv
        );
    }
}
"""

# Fused beta-calc: combines the 2 per-iter safe-divides (rho/rho_prev,
# alpha/omega) and the subsequent multiply into ONE <<<1,1>>> kernel launch,
# replacing 3 sequential single-thread launches per BiCGSTAB iteration.
_FUSED_BETA_KERNEL_SRC = r"""
#include <cuComplex.h>

extern "C" __global__ void fused_beta_calc(
    const cuDoubleComplex* __restrict__ rho,
    const cuDoubleComplex* __restrict__ rho_prev,
    const cuDoubleComplex* __restrict__ alpha,
    const cuDoubleComplex* __restrict__ omega,
    cuDoubleComplex* __restrict__ beta_q1_out,
    cuDoubleComplex* __restrict__ beta_q2_out,
    cuDoubleComplex* __restrict__ beta_out,
    int* __restrict__ rho_bd_counter,
    int* __restrict__ aux_bd_counter
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const double FLOOR = 1e-30;

    // beta_q1 = safe_div(rho, rho_prev); rho_bd counter on breakdown
    cuDoubleComplex rp = *rho_prev;
    cuDoubleComplex rh = *rho;
    double rp_abs = sqrt(cuCreal(rp) * cuCreal(rp) + cuCimag(rp) * cuCimag(rp));
    cuDoubleComplex safe_rp;
    if (rp_abs > FLOOR) {
        safe_rp = rp;
    } else {
        atomicAdd(rho_bd_counter, 1);
        if (rp_abs > 0.0) {
            double inv = FLOOR / rp_abs;
            safe_rp = make_cuDoubleComplex(
                cuCreal(rp) * inv, cuCimag(rp) * inv);
        } else {
            safe_rp = make_cuDoubleComplex(FLOOR, 0.0);
        }
    }
    cuDoubleComplex bq1 = cuCdiv(rh, safe_rp);
    *beta_q1_out = bq1;

    // beta_q2 = safe_div(alpha, omega); aux_bd counter on breakdown
    cuDoubleComplex om = *omega;
    cuDoubleComplex al = *alpha;
    double om_abs = sqrt(cuCreal(om) * cuCreal(om) + cuCimag(om) * cuCimag(om));
    cuDoubleComplex safe_om;
    if (om_abs > FLOOR) {
        safe_om = om;
    } else {
        atomicAdd(aux_bd_counter, 1);
        if (om_abs > 0.0) {
            double inv = FLOOR / om_abs;
            safe_om = make_cuDoubleComplex(
                cuCreal(om) * inv, cuCimag(om) * inv);
        } else {
            safe_om = make_cuDoubleComplex(FLOOR, 0.0);
        }
    }
    cuDoubleComplex bq2 = cuCdiv(al, safe_om);
    *beta_q2_out = bq2;

    // beta = beta_q1 * beta_q2
    *beta_out = cuCmul(bq1, bq2);
}
"""

safe_div_rawkernel = cp.RawKernel(
    _SAFE_DIV_KERNEL_SRC, "safe_div_with_breakdown_count"
)
omega_rawkernel = cp.RawKernel(_OMEGA_KERNEL_SRC, "omega_zero_on_breakdown")
fused_beta_rawkernel = cp.RawKernel(_FUSED_BETA_KERNEL_SRC, "fused_beta_calc")


# ----------------------------------------------------------------------------
# threshold_init: device-side replacement of the eager preamble's two host
# syncs. ``threshold_sq = tol^2 * ||b||^2`` computed in double exactly like the
# host expression ``(float(tol) ** 2) * b_sqnorm`` (tol_sq is baked). Resets
# all breakdown counters for the new solve.
_THRESHOLD_INIT_SRC = r"""
extern "C" __global__ void bicgstab_threshold_init(
    const double* __restrict__ b_sqnorm,
    double* __restrict__ threshold_sq,
    int* __restrict__ rho_bd,
    int* __restrict__ omega_bd,
    int* __restrict__ aux_bd,
    double tol_sq
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double bs = *b_sqnorm;
    *threshold_sq = tol_sq * bs;
    *rho_bd = 0;
    *omega_bd = 0;
    *aux_bd = 0;
}
"""

threshold_init_rawkernel = cp.RawKernel(
    _THRESHOLD_INIT_SRC, "bicgstab_threshold_init"
)
