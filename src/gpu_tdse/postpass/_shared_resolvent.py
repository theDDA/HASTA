"""Per-(energy,l) factors with independent per-m right sides.

The field-free radial operator must be m-independent. Factors are rebuilt at
each energy, never across energies. No pivoting: this is the existing raw
Thomas arithmetic with an indirect factor index.
"""
import cupy as cp
import numpy as np

from gpu_tdse.propagator._tri_kernels import tri_lu_factor_inplace, channel_grid

_rhs_kernel = cp.RawKernel(r'''
#include <cuComplex.h>
extern "C" __global__ void rhs_per_l(
    const cuDoubleComplex* dl, const cuDoubleComplex* d,
    const cuDoubleComplex* du, const cuDoubleComplex* phi,
    const long long* ls, cuDoubleComplex* rhs, int N, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    long long c = blockIdx.y + (long long)blockIdx.z * gridDim.y;
    if (i >= N || c >= C) return;
    long long f = ls[c] * N + i, p = c * N + i;
    cuDoubleComplex v = cuCmul(d[f], phi[p]);
    if (i) v = cuCadd(v, cuCmul(dl[f], phi[p-1]));
    if (i+1 < N) v = cuCadd(v, cuCmul(du[f], phi[p+1]));
    rhs[p] = v;
}
''', 'rhs_per_l')

_apply_kernel = cp.RawKernel(r'''
#include <cuComplex.h>
extern "C" __global__ void apply_shared_l(
    const cuDoubleComplex* dl, const cuDoubleComplex* d,
    const cuDoubleComplex* du, const cuDoubleComplex* rhs,
    const long long* ls, cuDoubleComplex* x, int N, int C, int L, int B) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)B*C) return;
    long long c = t % C, e = t / C;
    long long f = (e*L + ls[c])*N, p = t*N, r = c*N;
    x[p] = rhs[r];
    for (int i=1; i<N; ++i)
        x[p+i] = cuCsub(rhs[r+i], cuCmul(dl[f+i], x[p+i-1]));
    x[p+N-1] = cuCdiv(x[p+N-1], d[f+N-1]);
    for (int i=N-2; i>=0; --i)
        x[p+i] = cuCdiv(cuCsub(x[p+i], cuCmul(du[f+i], x[p+i+1])), d[f+i]);
}
''', 'apply_shared_l')


class SharedLResolvent:
    """Persistent scratch; solve() returns a borrowed full-solution view."""

    def __init__(self, h0, phi, l_of, capacity):
        self.h0 = h0
        self.L, self.N = h0.diag.shape
        self.C = phi.shape[0]
        self.capacity = int(capacity)
        self.ls = cp.ascontiguousarray(l_of, dtype=cp.int64)
        self.rhs = cp.empty((self.C, self.N), dtype=cp.complex128)
        self.bands = [cp.empty((capacity, self.L, self.N), dtype=cp.complex128)
                      for _ in range(3)]
        self.x = cp.empty((capacity, self.C, self.N), dtype=cp.complex128)
        phi = cp.ascontiguousarray(phi, dtype=cp.complex128)
        _rhs_kernel(channel_grid((self.N+255)//256, self.C), (256,),
                    (*[cp.ascontiguousarray(v, dtype=cp.complex128) for v in
                       (h0.mass.lower, h0.mass.diag, h0.mass.upper)],
                     phi, self.ls, self.rhs, np.int32(self.N), np.int32(self.C)))

    def solve(self, energies):
        B = len(energies)
        if not 0 < B <= self.capacity:
            raise ValueError("energy batch exceeds shared-factor capacity")
        for dst, mass, h in zip(self.bands,
                               (self.h0.mass.lower, self.h0.mass.diag, self.h0.mass.upper),
                               (self.h0.lower, self.h0.diag, self.h0.upper)):
            cp.multiply(energies[:, None, None], mass[None], out=dst[:B])
            dst[:B] -= h[None]
        flat = [v[:B].reshape(B*self.L, self.N) for v in self.bands]
        tri_lu_factor_inplace(*flat)
        _apply_kernel(((B*self.C+127)//128,), (128,),
                      (*flat, self.rhs, self.ls, self.x,
                       np.int32(self.N), np.int32(self.C), np.int32(self.L), np.int32(B)))
        return self.x[:B]
