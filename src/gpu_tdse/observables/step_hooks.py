"""Graph hooks: device-resident observable recording for the whole-step
CUDA-graph runner.

Each hook owns preallocated device ring buffers indexed by the runner's
device step counter and enqueues a fixed kernel sequence inside the captured
step graph — replacing the eager callbacks' per-step Python launch clouds
and host syncs (NormEnergy's two ``float()`` syncs every 10 steps, HHG's
~15-launch CuPy chain, the recorder's per-step slice writes).

Sample indexing convention: sample ``s`` is the state at ``t0 + s*dt``;
``s=0`` is the initial state (written by ``on_run_start``), the step-``n``
graph writes sample ``n+1`` (the counter still holds ``n`` at hook time —
the counter increment is the graph's final node).

Hook protocol consumed by the conditional graph runners:

- ``wants_capture(j) -> bool``: does step ``j`` include this hook's kernels
  (selects the graph variant)?
- ``capture(runner)``: enqueue kernels (called inside stream capture).
- ``on_run_start(runner)``: write sample 0 (eager, before the loop).
- ``eager_write(j, x)``: record sample ``j+1`` during an eager-fallback
  suffix (same kernels, explicit index).
- ``on_batch_end(runner, n, m)`` / ``on_fallback_rewind(runner, n)``:
  host-side bookkeeping (tile flush / slot rewind); no-ops by default.
- ``finalise(out_dir)``: write the same artifact files as the eager
  observables (``hhg_record.npz``, ``norm_energy.npy``, the recorder HDF5).
"""

from __future__ import annotations

from pathlib import Path

import cupy as cp
import numpy as np

from gpu_tdse.propagator._reduction_kernels import (
    STAGE1_MAX_BLOCKS,
    fused_dot_sqnorm_into,
)
from gpu_tdse.propagator._tri_kernels import tri_spmv_into

_HHG_KERNELS_SRC = r"""
#include <cuComplex.h>

extern "C" __global__ void hhg_acc_zero(double* __restrict__ acc)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    acc[0] = 0.0;
    acc[1] = 0.0;
}

// Fused HHG channel-cross reduction:
//   acc[0] = sum_l c_l sum_i Re[conj(u_l) u_{l+1}]_i * dV_dr_i
//   acc[1] = sum_l c_l sum_i Re[conj(u_l) u_{l+1}]_i * r_i
extern "C" __global__ void hhg_cross_reduce(
    const cuDoubleComplex* __restrict__ u,
    const double* __restrict__ c_arr,
    const double* __restrict__ dV_dr,
    const double* __restrict__ r_arr,
    double* __restrict__ acc,
    int Nr,
    int nl
) {
    __shared__ double s1[256];
    __shared__ double s2[256];
    long long total = (long long)nl * Nr;
    double a1 = 0.0, a2 = 0.0;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        int l = (int)(idx / Nr);
        int i = (int)(idx % Nr);
        cuDoubleComplex ul = u[(long long)l * Nr + i];
        cuDoubleComplex up = u[(long long)(l + 1) * Nr + i];
        double v = (cuCreal(ul) * cuCreal(up) + cuCimag(ul) * cuCimag(up))
                   * c_arr[l];
        a1 += v * dV_dr[i];
        a2 += v * r_arr[i];
    }
    s1[threadIdx.x] = a1;
    s2[threadIdx.x] = a2;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s1[threadIdx.x] += s1[threadIdx.x + s];
            s2[threadIdx.x] += s2[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&acc[0], s1[0]);
        atomicAdd(&acc[1], s2[0]);
    }
}

extern "C" __global__ void hhg_scatter(
    const double* __restrict__ acc,
    const double* __restrict__ Ez_tab,
    const long long* __restrict__ idx_ptr,
    int offset,
    double dr,
    double* __restrict__ accel_ring,
    double* __restrict__ dipole_ring
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    long long s = *idx_ptr + offset;
    accel_ring[s] = -Ez_tab[s] - 2.0 * dr * acc[0];
    dipole_ring[s] = 2.0 * dr * acc[1];
}
"""

_NE_SCATTER_SRC = r"""
#include <cuComplex.h>

extern "C" __global__ void norm_energy_scatter(
    const cuDoubleComplex* __restrict__ ts,
    const double* __restrict__ tt,
    const long long* __restrict__ idx_ptr,
    int offset,
    double dr,
    double* __restrict__ norm_ring,
    double* __restrict__ energy_ring
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    long long s = *idx_ptr + offset;
    norm_ring[s] = *tt * dr;
    energy_ring[s] = cuCreal(*ts) * dr;
}
"""

_TILE_SRC = r"""
#include <cuComplex.h>

// One block per angular channel: surface value + compact-D1 row-dot
// derivative into the recorder tiles at slot *slot_ctr.
extern "C" __global__ void surface_tile_row(
    const cuDoubleComplex* __restrict__ u,
    const double* __restrict__ d1_row,
    const long long* __restrict__ slot_ctr,
    cuDoubleComplex* __restrict__ tile_psi,
    cuDoubleComplex* __restrict__ tile_dpsi,
    int j_l,
    int Nr,
    int nb
) {
    __shared__ double sr[256];
    __shared__ double si[256];
    int l = blockIdx.x;
    if (l >= nb) return;
    double ar = 0.0, ai = 0.0;
    for (int i = threadIdx.x; i < Nr; i += blockDim.x) {
        double w = d1_row[i];
        cuDoubleComplex uu = u[(long long)l * Nr + i];
        ar += w * cuCreal(uu);
        ai += w * cuCimag(uu);
    }
    sr[threadIdx.x] = ar;
    si[threadIdx.x] = ai;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sr[threadIdx.x] += sr[threadIdx.x + s];
            si[threadIdx.x] += si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        long long slot = *slot_ctr;
        tile_dpsi[slot * nb + l] = make_cuDoubleComplex(sr[0], si[0]);
        tile_psi[slot * nb + l] = u[(long long)l * Nr + j_l];
    }
}

extern "C" __global__ void slot_increment(long long* __restrict__ slot_ctr)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    *slot_ctr += 1;
}
"""

_HHG_ELL_KERNELS_SRC = r"""
#include <cuComplex.h>

extern "C" __global__ void hhg_ell_acc_zero(double* __restrict__ acc)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    acc[0] = 0.0; acc[1] = 0.0; acc[2] = 0.0; acc[3] = 0.0;
    acc[4] = 0.0; acc[5] = 0.0;
}

// Fused Delta-m=+1 (xy) + Delta-m=0 (z) dipole gather — mirror of
// HHGAccelerationElliptical._grad_plus and ._grad_z (dr factored out to the
// scatter):
//   G_w   = sum_idx [ A_plus[idx]  * sum_r w_r conj(u[t_plus[idx],r])  u[idx,r]
//                   + A_minus[idx] * sum_r w_r conj(u[t_minus[idx],r]) u[idx,r] ]
//   G_w_z = Re sum_idx [ A_up[idx] * sum_r w_r conj(u[t_up[idx],r]) u[idx,r]
//                      + A_dn[idx] * sum_r w_r conj(u[t_dn[idx],r]) u[idx,r] ]
// acc[0],acc[1] = Re,Im of G   with w = dV_dr (xy acceleration);
// acc[2],acc[3] = Re,Im of G   with w = r      (xy dipole);
// acc[4]        = Re    of G_z with w = dV_dr (z acceleration <dV/dz>);
// acc[5]        = Re    of G_z with w = r      (z dipole <z>).
// cos(theta) is Hermitian so only the real part of the z gather is kept
// (matches the eager cp.real() drop of the tiny imaginary residue).
// A_plus/A_minus/A_up/A_dn are real (eager coeffs are real).
extern "C" __global__ void hhg_ell_cross_reduce(
    const cuDoubleComplex* __restrict__ u,
    const long long* __restrict__ t_plus,
    const long long* __restrict__ t_minus,
    const double* __restrict__ A_plus,
    const double* __restrict__ A_minus,
    const long long* __restrict__ t_up,
    const long long* __restrict__ t_dn,
    const double* __restrict__ A_up,
    const double* __restrict__ A_dn,
    const double* __restrict__ dV_dr,
    const double* __restrict__ r_arr,
    double* __restrict__ acc,
    int Nr,
    int NLM
) {
    __shared__ double s0r[256]; __shared__ double s0i[256];
    __shared__ double s1r[256]; __shared__ double s1i[256];
    __shared__ double s2r[256]; __shared__ double s3r[256];
    long long total = (long long)NLM * Nr;
    double a0r = 0.0, a0i = 0.0, a1r = 0.0, a1i = 0.0;
    double a2r = 0.0, a3r = 0.0;
    for (long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         k < total;
         k += (long long)gridDim.x * blockDim.x) {
        int idx = (int)(k / Nr);
        int i = (int)(k % Nr);
        cuDoubleComplex us = u[(long long)idx * Nr + i];
        double wa = dV_dr[i];
        double wd = r_arr[i];
        double ap = A_plus[idx];
        if (ap != 0.0) {
            cuDoubleComplex ut = u[t_plus[idx] * (long long)Nr + i];
            double cr = cuCreal(ut) * cuCreal(us) + cuCimag(ut) * cuCimag(us);
            double ci = cuCreal(ut) * cuCimag(us) - cuCimag(ut) * cuCreal(us);
            a0r += ap * wa * cr; a0i += ap * wa * ci;
            a1r += ap * wd * cr; a1i += ap * wd * ci;
        }
        double am = A_minus[idx];
        if (am != 0.0) {
            cuDoubleComplex ut = u[t_minus[idx] * (long long)Nr + i];
            double cr = cuCreal(ut) * cuCreal(us) + cuCimag(ut) * cuCimag(us);
            double ci = cuCreal(ut) * cuCimag(us) - cuCimag(ut) * cuCreal(us);
            a0r += am * wa * cr; a0i += am * wa * ci;
            a1r += am * wd * cr; a1i += am * wd * ci;
        }
        double au = A_up[idx];
        if (au != 0.0) {
            cuDoubleComplex ut = u[t_up[idx] * (long long)Nr + i];
            double cr = cuCreal(ut) * cuCreal(us) + cuCimag(ut) * cuCimag(us);
            a2r += au * wa * cr; a3r += au * wd * cr;
        }
        double ad = A_dn[idx];
        if (ad != 0.0) {
            cuDoubleComplex ut = u[t_dn[idx] * (long long)Nr + i];
            double cr = cuCreal(ut) * cuCreal(us) + cuCimag(ut) * cuCimag(us);
            a2r += ad * wa * cr; a3r += ad * wd * cr;
        }
    }
    s0r[threadIdx.x] = a0r; s0i[threadIdx.x] = a0i;
    s1r[threadIdx.x] = a1r; s1i[threadIdx.x] = a1i;
    s2r[threadIdx.x] = a2r; s3r[threadIdx.x] = a3r;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s0r[threadIdx.x] += s0r[threadIdx.x + s];
            s0i[threadIdx.x] += s0i[threadIdx.x + s];
            s1r[threadIdx.x] += s1r[threadIdx.x + s];
            s1i[threadIdx.x] += s1i[threadIdx.x + s];
            s2r[threadIdx.x] += s2r[threadIdx.x + s];
            s3r[threadIdx.x] += s3r[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&acc[0], s0r[0]); atomicAdd(&acc[1], s0i[0]);
        atomicAdd(&acc[2], s1r[0]); atomicAdd(&acc[3], s1i[0]);
        atomicAdd(&acc[4], s2r[0]); atomicAdd(&acc[5], s3r[0]);
    }
}

extern "C" __global__ void hhg_ell_scatter(
    const double* __restrict__ acc,
    const double* __restrict__ Ez_x_tab,
    const double* __restrict__ Ez_y_tab,
    const double* __restrict__ Ez_z_tab,
    const long long* __restrict__ idx_ptr,
    int offset,
    double dr,
    double* __restrict__ accel_x_ring,
    double* __restrict__ accel_y_ring,
    double* __restrict__ accel_z_ring,
    double* __restrict__ dipole_x_ring,
    double* __restrict__ dipole_y_ring,
    double* __restrict__ dipole_z_ring
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    long long s = *idx_ptr + offset;
    accel_x_ring[s] = -Ez_x_tab[s] - dr * acc[0];
    accel_y_ring[s] = -Ez_y_tab[s] - dr * acc[1];
    accel_z_ring[s] = -Ez_z_tab[s] - dr * acc[4];
    dipole_x_ring[s] = dr * acc[2];
    dipole_y_ring[s] = dr * acc[3];
    dipole_z_ring[s] = dr * acc[5];
}
"""

_hhg_zero = cp.RawKernel(_HHG_KERNELS_SRC, "hhg_acc_zero")
_hhg_reduce = cp.RawKernel(_HHG_KERNELS_SRC, "hhg_cross_reduce")
_hhg_scatter = cp.RawKernel(_HHG_KERNELS_SRC, "hhg_scatter")
_hhg_ell_zero = cp.RawKernel(_HHG_ELL_KERNELS_SRC, "hhg_ell_acc_zero")
_hhg_ell_reduce = cp.RawKernel(_HHG_ELL_KERNELS_SRC, "hhg_ell_cross_reduce")
_hhg_ell_scatter = cp.RawKernel(_HHG_ELL_KERNELS_SRC, "hhg_ell_scatter")
_ne_scatter = cp.RawKernel(_NE_SCATTER_SRC, "norm_energy_scatter")
_tile_row = cp.RawKernel(_TILE_SRC, "surface_tile_row")
_slot_inc = cp.RawKernel(_TILE_SRC, "slot_increment")

_THREADS = 256


class HHGStepHook:
    """Device-ring HHG ⟨z̈⟩/⟨z⟩ recording (every step).

    ``Ez_tab`` must be the host float64 table ``E_z(t0 + s*dt)`` for
    ``s = 0..n_steps`` built from the SAME (post-pulse-wrapped) ``E_z_func``
    the eager observable would call.
    """

    def __init__(self, obs, Ez_tab, n_steps: int, t0: float, dt: float):
        self.obs = obs  # eager HHGAcceleration: source of weights + metadata
        self.n_samples = int(n_steps) + 1
        self.t0 = float(t0)
        self.dt = float(dt)
        Ez = np.asarray(Ez_tab, dtype=np.float64)
        if Ez.shape != (self.n_samples,):
            raise ValueError(
                f"Ez_tab must have shape ({self.n_samples},), got {Ez.shape}"
            )
        self.Ez_tab = cp.asarray(Ez)
        self.accel_ring = cp.zeros((self.n_samples,), dtype=cp.float64)
        self.dipole_ring = cp.zeros((self.n_samples,), dtype=cp.float64)
        self._acc = cp.zeros((2,), dtype=cp.float64)
        self._idx = cp.zeros((), dtype=cp.int64)
        self._c_arr = cp.ascontiguousarray(
            obs._c_arr.astype(cp.float64, copy=False)
        )
        self._dV_dr = cp.ascontiguousarray(
            obs._dV_dr.astype(cp.float64, copy=False)
        )
        self._r = cp.ascontiguousarray(obs.ga.r.astype(cp.float64, copy=False))
        self._dr = float(obs.ga.dr)
        self._Nr = int(obs.ga.grid.Nr)
        self._nl = int(obs.lmax)

    def _issue(self, idx_ptr: cp.ndarray, offset: int, u: cp.ndarray) -> None:
        _hhg_zero((1,), (1,), (self._acc,))
        total = self._nl * self._Nr
        blocks = min(1024, max(1, (total + _THREADS - 1) // _THREADS))
        _hhg_reduce(
            (blocks,), (_THREADS,),
            (u, self._c_arr, self._dV_dr, self._r, self._acc,
             np.int32(self._Nr), np.int32(self._nl)),
        )
        _hhg_scatter(
            (1,), (1,),
            (self._acc, self.Ez_tab, idx_ptr, np.int32(offset),
             np.float64(self._dr), self.accel_ring, self.dipole_ring),
        )

    # -- hook protocol -----------------------------------------------------
    def wants_capture(self, j: int) -> bool:
        return True

    def capture(self, runner) -> None:
        self._issue(runner.counter, 1, runner.hook_x)

    def on_run_start(self, runner) -> None:
        self._idx[...] = 0
        self._issue(self._idx, 0, runner.hook_x0)

    def eager_write(self, j: int, x: cp.ndarray) -> None:
        self._idx[...] = j + 1
        self._issue(self._idx, 0, x)

    def on_batch_end(self, runner, n: int, m: int) -> None:
        pass

    def on_fallback_rewind(self, runner, n: int) -> None:
        pass

    def finalise(self, out_dir: Path) -> None:
        """Write hhg_record.npz — same keys as HHGAcceleration.finalise."""
        n = self.n_samples
        t_au = self.t0 + self.dt * np.arange(n, dtype=np.float64)
        accel = cp.asnumpy(self.accel_ring)
        dt_au = self.dt
        obs = self.obs
        omega0_au = float(obs._omega0_au) if obs._omega0_au is not None else np.nan
        Ip_au = float(obs._Ip_au) if obs._Ip_au is not None else np.nan
        Up_au = float(obs._Up_au) if obs._Up_au is not None else np.nan
        cutoff = (
            Ip_au + 3.17 * Up_au
            if np.isfinite(Ip_au) and np.isfinite(Up_au)
            else np.nan
        )
        if obs._record_dipole:
            dipole = cp.asnumpy(self.dipole_ring)
            velocity_fd = np.gradient(dipole, t_au)
        else:
            dipole = np.array([], dtype=np.float64)
            velocity_fd = np.array([], dtype=np.float64)
        np.savez(
            Path(out_dir) / "hhg_record.npz",
            t_au=t_au,
            accel=accel,
            dipole=dipole,
            velocity_fd=velocity_fd,
            dt_au=np.array(dt_au),
            omega0_au=np.array(omega0_au),
            Ip_au=np.array(Ip_au),
            Up_au=np.array(Up_au),
            cutoff_omega_au=np.array(cutoff),
        )


class NormEnergyStepHook:
    """Device-ring norm² + physical-energy recording every ``record_every``
    steps (plus sample 0), matching the eager NormEnergy cadence."""

    def __init__(self, H, record_every: int, n_steps: int, t0: float, dt: float):
        self.H = H
        rad = H.radial_operator
        # Physical-H0 bands + M2-inverse solver, matching apply_h0_physical.
        # Linear QpropNumerovOperator: per-l (lmax+1, Nr) h0_phys + eager
        # _mass_solver. Multi-m QpropNumerovOperatorMultiM: the per-channel
        # (NLM, Nr) _full_h0() expansion + the lazily-built _mass_solver_lazy()
        # (its eager _mass_solver is None). getattr keeps the linear path
        # byte-identical while serving the elliptical (NLM, Nr) layout.
        full_h0 = getattr(rad, "_full_h0", None)
        self._h0 = full_h0() if callable(full_h0) else rad.h0_phys
        mass_lazy = getattr(rad, "_mass_solver_lazy", None)
        self._mass_solver = mass_lazy() if callable(mass_lazy) else rad._mass_solver
        self._dr = float(rad.ga.dr)
        self.record_every = int(record_every)
        self.n_samples = int(n_steps) + 1
        self.t0 = float(t0)
        self.dt = float(dt)
        self.norm_ring = cp.full((self.n_samples,), np.nan, dtype=cp.float64)
        self.energy_ring = cp.full((self.n_samples,), np.nan, dtype=cp.float64)
        self._rhs_scratch: cp.ndarray | None = None
        self._partials = cp.empty((STAGE1_MAX_BLOCKS, 3), dtype=cp.float64)
        self._ts = cp.empty((), dtype=cp.complex128)
        self._tt = cp.empty((), dtype=cp.float64)
        self._idx = cp.zeros((), dtype=cp.int64)

    def _issue(self, idx_ptr: cp.ndarray, offset: int, u: cp.ndarray) -> None:
        if self._rhs_scratch is None or self._rhs_scratch.shape != u.shape:
            self._rhs_scratch = cp.empty(u.shape, dtype=cp.complex128)
        # H0_phys u = M^{-1} A u (physical bands, no IAP) into scratch —
        # allocation-free version of radial_operator.apply_h0_physical.
        tri_spmv_into(
            self._h0.lower, self._h0.diag, self._h0.upper, u, self._rhs_scratch
        )
        self._mass_solver.solve_inplace(self._rhs_scratch)
        # <u, H0 u> and ||u||^2 in one fused pass.
        fused_dot_sqnorm_into(
            u, self._rhs_scratch, self._partials, self._ts, self._tt
        )
        _ne_scatter(
            (1,), (1,),
            (self._ts, self._tt, idx_ptr, np.int32(offset),
             np.float64(self._dr), self.norm_ring, self.energy_ring),
        )

    # -- hook protocol -----------------------------------------------------
    def wants_capture(self, j: int) -> bool:
        return (j + 1) % self.record_every == 0

    def capture(self, runner) -> None:
        self._issue(runner.counter, 1, runner.hook_x)

    def on_run_start(self, runner) -> None:
        self._idx[...] = 0
        self._issue(self._idx, 0, runner.hook_x)

    def eager_write(self, j: int, x: cp.ndarray) -> None:
        if not self.wants_capture(j):
            return
        self._idx[...] = j + 1
        self._issue(self._idx, 0, x)

    def on_batch_end(self, runner, n: int, m: int) -> None:
        pass

    def on_fallback_rewind(self, runner, n: int) -> None:
        pass

    def finalise(self, out_dir: Path) -> None:
        """Write norm_energy.npy [t, norm², energy] at the recorded cadence."""
        s = np.arange(0, self.n_samples, self.record_every, dtype=np.int64)
        norm = cp.asnumpy(self.norm_ring)[s]
        energy = cp.asnumpy(self.energy_ring)[s]
        t = self.t0 + self.dt * s.astype(np.float64)
        np.save(
            Path(out_dir) / "norm_energy.npy",
            np.column_stack((t, norm, energy)),
        )


class SurfaceStepHook:
    """Drives the eager SurfaceRecorder's device tiles from inside the graph.

    The recorder keeps HDF5 ownership and its ``_flush`` machinery; this
    hook replaces its per-step ``_write_slot`` with an in-graph kernel
    indexed by a device slot counter, flushing at batch boundaries whenever
    the next batch could overflow the tile.
    """

    def __init__(self, recorder, n_steps: int, t0: float, dt: float):
        self.rec = recorder
        self.n_steps = int(n_steps)
        self.t0 = float(t0)
        self.dt = float(dt)
        if recorder.complex_dtype != cp.complex128:
            raise NotImplementedError("SurfaceStepHook is complex128-only")
        self._slot_ctr = cp.zeros((), dtype=cp.int64)
        self._d1_row = cp.ascontiguousarray(
            recorder._d1_rows_numerov.astype(cp.float64, copy=False)
        )
        self._nb = int(recorder.lmax) + 1
        self._Nr = int(recorder.ga.grid.Nr)
        self._flushed = 0   # samples committed to HDF5
        self._samples = 0   # samples written into tiles (incl. flushed)

    def _issue(self, u: cp.ndarray) -> None:
        rec = self.rec
        _tile_row(
            (self._nb,), (_THREADS,),
            (u, self._d1_row, self._slot_ctr,
             rec._tile_psi, rec._tile_dpsi,
             np.int32(rec.j_l), np.int32(self._Nr), np.int32(self._nb)),
        )
        _slot_inc((1,), (1,), (self._slot_ctr,))

    def _flush_tiles(self) -> None:
        rec = self.rec
        in_tile = self._samples - self._flushed
        if in_tile <= 0:
            return
        s0 = self._flushed
        rec._tile_t[:in_tile] = self.t0 + self.dt * np.arange(
            s0, s0 + in_tile, dtype=np.float64
        )
        rec._flush(in_tile)
        self._flushed = self._samples
        self._slot_ctr[...] = 0

    # -- hook protocol -----------------------------------------------------
    def wants_capture(self, j: int) -> bool:
        return True

    def capture(self, runner) -> None:
        self._issue(runner.hook_x)

    def on_run_start(self, runner) -> None:
        # Flushes happen only at batch boundaries, so one full batch of
        # check_every samples must fit in the tile — otherwise the in-graph
        # tile write runs past tile_size into whatever follows _tile_psi
        # (silent device corruption).
        if runner.check_every >= self.rec.tile_size:
            raise ValueError(
                f"runner.check_every ({runner.check_every}) must be < the "
                f"recorder tile_size ({self.rec.tile_size}) — a batch of "
                "samples must fit in one tile"
            )
        self._slot_ctr[...] = 0
        self._flushed = 0
        self._issue(runner.hook_x0)
        self._samples = 1

    def eager_write(self, j: int, x: cp.ndarray) -> None:
        self._issue(x)

    def on_batch_end(self, runner, n: int, m: int) -> None:
        self._samples = 1 + n + m
        if (self._samples - self._flushed) + runner.check_every > (
            self.rec.tile_size
        ):
            self._flush_tiles()

    def on_fallback_rewind(self, runner, n: int) -> None:
        # Rewind the device slot to the batch-entry position (samples up to
        # and including step n's entry state are already accounted).
        self._slot_ctr[...] = 1 + n - self._flushed

    def finalise(self, out_dir: Path) -> None:
        self._flush_tiles()
        self.rec.finalise(out_dir)


class HHGEllipticalStepHook:
    """Device-ring vector HHG ``<x..>``/``<y..>`` (+ dipole) recording — the
    elliptical twin of :class:`HHGStepHook`, driving
    :class:`gpu_tdse.observables.hhg_elliptical.HHGAccelerationElliptical`.

    ``Ez_x_tab`` / ``Ez_y_tab`` / ``Ez_z_tab`` are the host float64 tables
    ``E_{x,y,z}(t0+s*dt)`` for ``s = 0..n_steps`` built from the SAME analytic
    field callables the eager observable's ``_Exy`` / ``_Ez`` would call. The
    out-of-plane ``z`` channel (``accel_z`` = ``-E_z - <dV/dz>``, ``dipole_z``
    = ``<z>``) is recorded alongside x/y so the graph-hook artifact carries the
    SAME keys as :meth:`HHGAccelerationElliptical.finalise`. Records every step.
    """

    def __init__(
        self, obs, Ez_x_tab, Ez_y_tab, Ez_z_tab, n_steps: int,
        t0: float, dt: float,
    ):
        self.obs = obs  # eager HHGAccelerationElliptical: weights + metadata
        self.n_samples = int(n_steps) + 1
        self.t0 = float(t0)
        self.dt = float(dt)
        Ex = np.asarray(Ez_x_tab, dtype=np.float64)
        Ey = np.asarray(Ez_y_tab, dtype=np.float64)
        Ez = np.asarray(Ez_z_tab, dtype=np.float64)
        if (Ex.shape != (self.n_samples,) or Ey.shape != (self.n_samples,)
                or Ez.shape != (self.n_samples,)):
            raise ValueError(
                f"Ez_x_tab/Ez_y_tab/Ez_z_tab must have shape "
                f"({self.n_samples},), got {Ex.shape} / {Ey.shape} / {Ez.shape}"
            )
        self.Ez_x_tab = cp.asarray(Ex)
        self.Ez_y_tab = cp.asarray(Ey)
        self.Ez_z_tab = cp.asarray(Ez)
        self.accel_x_ring = cp.zeros((self.n_samples,), dtype=cp.float64)
        self.accel_y_ring = cp.zeros((self.n_samples,), dtype=cp.float64)
        self.accel_z_ring = cp.zeros((self.n_samples,), dtype=cp.float64)
        self.dipole_x_ring = cp.zeros((self.n_samples,), dtype=cp.float64)
        self.dipole_y_ring = cp.zeros((self.n_samples,), dtype=cp.float64)
        self.dipole_z_ring = cp.zeros((self.n_samples,), dtype=cp.float64)
        self._acc = cp.zeros((6,), dtype=cp.float64)
        self._idx = cp.zeros((), dtype=cp.int64)
        self._t_plus = cp.ascontiguousarray(obs._t_plus.astype(cp.int64, copy=False))
        self._t_minus = cp.ascontiguousarray(obs._t_minus.astype(cp.int64, copy=False))
        # eager coeffs are real values stored complex128 -> real float64 here.
        self._A_plus = cp.ascontiguousarray(cp.real(obs._A_plus).astype(cp.float64, copy=False))
        self._A_minus = cp.ascontiguousarray(cp.real(obs._A_minus).astype(cp.float64, copy=False))
        # Delta m = 0 cos(theta) z-dipole tables (already real float64 on obs).
        self._t_up = cp.ascontiguousarray(obs._t_up.astype(cp.int64, copy=False))
        self._t_dn = cp.ascontiguousarray(obs._t_dn.astype(cp.int64, copy=False))
        self._A_up = cp.ascontiguousarray(obs._A_up.astype(cp.float64, copy=False))
        self._A_dn = cp.ascontiguousarray(obs._A_dn.astype(cp.float64, copy=False))
        self._dV_dr = cp.ascontiguousarray(obs._dV_dr.astype(cp.float64, copy=False))
        self._r = cp.ascontiguousarray(obs.ga.r.astype(cp.float64, copy=False))
        self._dr = float(obs.ga.dr)
        self._Nr = int(obs.ga.grid.Nr)
        self._NLM = int(self._t_plus.size)

    def _issue(self, idx_ptr: cp.ndarray, offset: int, u: cp.ndarray) -> None:
        _hhg_ell_zero((1,), (1,), (self._acc,))
        total = self._NLM * self._Nr
        blocks = min(1024, max(1, (total + _THREADS - 1) // _THREADS))
        _hhg_ell_reduce(
            (blocks,), (_THREADS,),
            (u, self._t_plus, self._t_minus, self._A_plus, self._A_minus,
             self._t_up, self._t_dn, self._A_up, self._A_dn,
             self._dV_dr, self._r, self._acc,
             np.int32(self._Nr), np.int32(self._NLM)),
        )
        _hhg_ell_scatter(
            (1,), (1,),
            (self._acc, self.Ez_x_tab, self.Ez_y_tab, self.Ez_z_tab,
             idx_ptr, np.int32(offset), np.float64(self._dr),
             self.accel_x_ring, self.accel_y_ring, self.accel_z_ring,
             self.dipole_x_ring, self.dipole_y_ring, self.dipole_z_ring),
        )

    # -- hook protocol -----------------------------------------------------
    def wants_capture(self, j: int) -> bool:
        return True

    def capture(self, runner) -> None:
        self._issue(runner.counter, 1, runner.hook_x)

    def on_run_start(self, runner) -> None:
        self._idx[...] = 0
        self._issue(self._idx, 0, runner.hook_x0)

    def eager_write(self, j: int, x: cp.ndarray) -> None:
        self._idx[...] = j + 1
        self._issue(self._idx, 0, x)

    def on_batch_end(self, runner, n: int, m: int) -> None:
        pass

    def on_fallback_rewind(self, runner, n: int) -> None:
        pass

    def finalise(self, out_dir: Path) -> None:
        """Write hhg_record_elliptical.npz — same keys as
        HHGAccelerationElliptical.finalise."""
        n = self.n_samples
        t_au = self.t0 + self.dt * np.arange(n, dtype=np.float64)
        ax = cp.asnumpy(self.accel_x_ring)
        ay = cp.asnumpy(self.accel_y_ring)
        az = cp.asnumpy(self.accel_z_ring)
        dt_au = self.dt
        obs = self.obs
        omega0_au = float(obs._omega0_au) if obs._omega0_au is not None else np.nan
        Ip_au = float(obs._Ip_au) if obs._Ip_au is not None else np.nan
        Up_au = float(obs._Up_au) if obs._Up_au is not None else np.nan
        cutoff = (
            Ip_au + 3.17 * Up_au
            if np.isfinite(Ip_au) and np.isfinite(Up_au)
            else np.nan
        )
        if obs._record_dipole:
            dx = cp.asnumpy(self.dipole_x_ring)
            dy = cp.asnumpy(self.dipole_y_ring)
            dz = cp.asnumpy(self.dipole_z_ring)
        else:
            dx = np.array([], dtype=np.float64)
            dy = np.array([], dtype=np.float64)
            dz = np.array([], dtype=np.float64)
        np.savez(
            Path(out_dir) / "hhg_record_elliptical.npz",
            t_au=t_au,
            accel_x=ax, accel_y=ay, accel_z=az,
            dipole_x=dx, dipole_y=dy, dipole_z=dz,
            dt_au=np.array(dt_au),
            omega0_au=np.array(omega0_au),
            Ip_au=np.array(Ip_au),
            Up_au=np.array(Up_au),
            cutoff_omega_au=np.array(cutoff),
        )


class EllipticalSurfaceStepHook:
    """Multi-m twin of :class:`SurfaceStepHook` for the elliptical step graph.

    Drives :class:`gpu_tdse.recorder_elliptical.EllipticalSurfaceRecorder`'s
    ``(tile_size, NLM)`` device tiles via the same ``surface_tile_row`` kernel
    (``nb = NLM``; the compact-D1 row is l-independent, reused verbatim).  In
    addition to the linear hook it must fill the recorder's host scalar tiles
    ``_tile_ax`` / ``_tile_ay`` (and ``_tile_t``) so ``finalise`` can compute
    ``alpha_x_t`` / ``alpha_y_t`` bit-identically to an eager
    ``EllipticalSurfaceRecorder.record`` loop.

    ``A_x_samp`` / ``A_y_samp`` are the SAMPLE-indexed host field tables of
    length ``n_steps + 1``: ``A_i_samp[s]`` is the value the eager recorder
    stores at sample ``s`` (the endpoint convention — sample ``s`` is the state
    at ``t0 + s*dt``; sample 0 uses ``A_{x,y}(t0)``, and the step-``n`` graph
    writes sample ``n+1`` with ``A_{x,y}((n+1)*dt)``).
    """

    def __init__(
        self,
        recorder,
        n_steps: int,
        t0: float,
        dt: float,
        A_x_samp,
        A_y_samp,
    ):
        self.rec = recorder
        self.n_steps = int(n_steps)
        self.t0 = float(t0)
        self.dt = float(dt)
        if recorder.complex_dtype != cp.complex128:
            raise NotImplementedError(
                "EllipticalSurfaceStepHook is complex128-only"
            )
        n_samp = self.n_steps + 1
        A_x_samp = np.asarray(A_x_samp, dtype=np.float64)
        A_y_samp = np.asarray(A_y_samp, dtype=np.float64)
        if A_x_samp.shape != (n_samp,) or A_y_samp.shape != (n_samp,):
            raise ValueError(
                f"A_x_samp/A_y_samp must be 1-D of length {n_samp} "
                f"(n_steps+1), got {A_x_samp.shape} / {A_y_samp.shape}"
            )
        self._A_x_samp = A_x_samp
        self._A_y_samp = A_y_samp
        self._slot_ctr = cp.zeros((), dtype=cp.int64)
        self._d1_row = cp.ascontiguousarray(
            recorder._d1_rows_numerov.astype(cp.float64, copy=False)
        )
        self._nb = int(recorder.NLM)
        self._Nr = int(recorder.ga.grid.Nr)
        self._flushed = 0
        self._samples = 0

    def _issue(self, u: cp.ndarray) -> None:
        rec = self.rec
        _tile_row(
            (self._nb,), (_THREADS,),
            (u, self._d1_row, self._slot_ctr,
             rec._tile_psi, rec._tile_dpsi,
             np.int32(rec.j_l), np.int32(self._Nr), np.int32(self._nb)),
        )
        _slot_inc((1,), (1,), (self._slot_ctr,))

    def _flush_tiles(self) -> None:
        rec = self.rec
        in_tile = self._samples - self._flushed
        if in_tile <= 0:
            return
        s0 = self._flushed
        idx = np.arange(s0, s0 + in_tile, dtype=np.int64)
        rec._tile_t[:in_tile] = self.t0 + self.dt * idx.astype(np.float64)
        rec._tile_ax[:in_tile] = self._A_x_samp[s0 : s0 + in_tile]
        rec._tile_ay[:in_tile] = self._A_y_samp[s0 : s0 + in_tile]
        rec._flush(in_tile)
        self._flushed = self._samples
        self._slot_ctr[...] = 0

    # -- hook protocol -----------------------------------------------------
    def wants_capture(self, j: int) -> bool:
        return True

    def capture(self, runner) -> None:
        self._issue(runner.hook_x)

    def on_run_start(self, runner) -> None:
        # Same tile-overrun guard as the linear SurfaceStepHook: a batch of
        # check_every samples must fit in one tile (flushes only happen at
        # batch boundaries).
        if runner.check_every >= self.rec.tile_size:
            raise ValueError(
                f"runner.check_every ({runner.check_every}) must be < the "
                f"recorder tile_size ({self.rec.tile_size}) — a batch of "
                "samples must fit in one tile"
            )
        self._slot_ctr[...] = 0
        self._flushed = 0
        self._issue(runner.hook_x0)
        self._samples = 1

    def eager_write(self, j: int, x: cp.ndarray) -> None:
        self._issue(x)

    def on_batch_end(self, runner, n: int, m: int) -> None:
        self._samples = 1 + n + m
        if (self._samples - self._flushed) + runner.check_every > (
            self.rec.tile_size
        ):
            self._flush_tiles()

    def on_fallback_rewind(self, runner, n: int) -> None:
        self._slot_ctr[...] = 1 + n - self._flushed

    def finalise(self, out_dir: Path) -> None:
        self._flush_tiles()
        self.rec.finalise(out_dir)


class SnapshotStepHook:
    """Captures ``psi`` at step ``n_snap`` for ``--snapshot-at``.

    Purely host-side: no in-graph kernels (``wants_capture`` is always False),
    just a device copy of the batch-final state. The runner clamps one batch
    boundary to ``n_snap`` so ``on_batch_end`` sees exactly that state, and it
    fires AFTER the attention/fallback repair, so the snapshot is the repaired
    state — identical to what a run stopped at ``n_snap`` would have produced.
    """

    def __init__(self, n_snap: int, out_dtype=cp.complex128):
        self.n_snap = int(n_snap)
        self.out_dtype = out_dtype
        self.psi = None

    def wants_capture(self, j: int) -> bool:
        return False

    def capture(self, runner) -> None:
        pass

    def on_run_start(self, runner) -> None:
        # Fail here rather than in finalise(), after the whole propagation.
        if not 0 <= self.n_snap <= runner.n_steps:
            raise ValueError(
                f"--snapshot-at step {self.n_snap} outside [0, {runner.n_steps}]"
            )
        self.psi = None
        if self.n_snap == 0:
            self.psi = cp.asarray(runner.hook_x0).astype(self.out_dtype)

    def eager_write(self, j: int, x: cp.ndarray) -> None:
        pass

    def on_batch_end(self, runner, n: int, m: int) -> None:
        if n + m == self.n_snap:
            self.psi = runner.ws.x.astype(self.out_dtype)

    def on_fallback_rewind(self, runner, n: int) -> None:
        pass

    def finalise(self, out_dir: Path) -> None:
        if self.psi is None:
            raise RuntimeError(
                f"--snapshot-at: step {self.n_snap} was never a batch boundary; "
                "the snapshot was not captured (runner clamp missing?)"
            )
        np.save(Path(out_dir) / "phi_taup_snapshot.npy", cp.asnumpy(self.psi))
