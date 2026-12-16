"""Tridiagonal preconditioners and helpers for Qprop-Numerov CN."""

from __future__ import annotations

import os
import threading

import cupy as cp
import cupyx.scipy.sparse as cpsp

from gpu_tdse.propagator._tri_kernels import tri_spmv

_cusparse = None
_cusparse_checked = False

# When set, every ``_CusparseGtsv2StridedBatch.solve_inplace`` routes through
# the raw-ctypes ``gtsv2StridedBatch`` path (``_cusparse_raw``) instead of the
# CuPy wrapper, which CuPy 14.1 refuses to run during stream capture. Toggled
# only inside the BiCGSTAB CUDA-graph capture region (see
# ``capture_safe_cusparse``); thread-local so it never leaks across threads.
_CAPTURE_SAFE = threading.local()


def _capture_safe_active() -> bool:
    return getattr(_CAPTURE_SAFE, "active", False)


class capture_safe_cusparse:
    """Route ``_CusparseGtsv2StridedBatch`` solves through the raw ctypes path.

    Inside this context every batched tridiagonal solve issued by a
    :class:`TriDiagonalPreconditioner` (CN preconditioner apply AND the
    ``apply_d1`` M1 solve) calls ``_cusparse_raw.solver_solve_inplace_raw``
    rather than the capture-blocked CuPy wrapper. Caller is responsible for
    binding the cuSPARSE handle stream (via
    ``_cusparse_raw.CusparseStreamGuard``); this only flips the dispatch flag.
    """

    def __enter__(self) -> "capture_safe_cusparse":
        self._prev = getattr(_CAPTURE_SAFE, "active", False)
        _CAPTURE_SAFE.active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _CAPTURE_SAFE.active = self._prev


def _get_cusparse_module():
    global _cusparse, _cusparse_checked
    if not _cusparse_checked:
        _cusparse_checked = True
        try:
            from cupy_backends.cuda.libs import cusparse as _cs
        except Exception:
            _cs = None
        if (
            _cs is not None
            and getattr(_cs, "zgtsv2StridedBatch", None) is not None
            and getattr(_cs, "zgtsv2StridedBatch_bufferSizeExt", None) is not None
        ):
            _cusparse = _cs
    return _cusparse


def _get_cusparse_module_c64():
    """Return the cuSPARSE module iff the complex64 ``cgtsv2`` batch exists."""

    cs = _get_cusparse_module()
    if (
        cs is not None
        and getattr(cs, "cgtsv2StridedBatch", None) is not None
        and getattr(cs, "cgtsv2StridedBatch_bufferSizeExt", None) is not None
    ):
        return cs
    return None


def _gtsv2_funcs(dtype):
    """Return ``(solve, bufferSizeExt)`` cuSPARSE callables for ``dtype``.

    ``complex128`` -> ``zgtsv2StridedBatch`` (the original / unchanged path);
    ``complex64`` -> ``cgtsv2StridedBatch``.
    """
    if dtype == cp.complex128:
        cs = _get_cusparse_module()
        if cs is None:
            raise RuntimeError("cuSPARSE zgtsv2StridedBatch is unavailable")
        return cs.zgtsv2StridedBatch, cs.zgtsv2StridedBatch_bufferSizeExt
    if dtype == cp.complex64:
        cs = _get_cusparse_module_c64()
        if cs is None:
            raise RuntimeError("cuSPARSE cgtsv2StridedBatch is unavailable")
        return cs.cgtsv2StridedBatch, cs.cgtsv2StridedBatch_bufferSizeExt
    raise TypeError(f"unsupported gtsv2 dtype {dtype}")


# Guard large cuSPARSE batches against excessive or overflowed scratch sizes.
# The raw Doolittle backend does not require this scratch allocation.
_GTSV_MAX_PLAUSIBLE_BYTES_PER_ELEMENT = 256  # measured max 151; 256 = wrapped


def gtsv_buffer_bytes(n_systems: int, Nr: int, dtype=None) -> int:
    """Scratch bytes cuSPARSE reports for a ``(n_systems, Nr)`` gtsv2 batch.

    Queried rather than modelled: the bytes-per-element coefficient is
    non-monotonic in ``Nr``. ``bufferSizeExt`` derives the size from
    ``(m, batchCount, batchStride)`` alone and never dereferences the band
    pointers, so a one-element dummy is a valid argument -- the real constructor
    likewise passes a band array where the RHS is expected.

    The returned value is raw: past the overflow threshold it is garbage. Use
    :func:`gtsv_workspace_ok` to decide anything.
    """
    dt = cp.dtype(dtype or cp.complex128)
    _solve_fn, bufsize_fn = _gtsv2_funcs(dt)
    dummy = cp.zeros(1, dtype=dt)
    ptr = dummy.data.ptr
    return int(
        bufsize_fn(
            cp.cuda.device.get_cusparse_handle(),
            int(Nr), ptr, ptr, ptr, ptr, int(n_systems), int(Nr)
        )
    )


def gtsv_workspace_ok(n_systems: int, Nr: int, dtype=None, margin: float = 0.8):
    """``(ok, nbytes, reason)`` for running this batch through cuSPARSE.

    ``ok`` is False when the batch is at or past the deterministic
    ``cells * 128 >= 2**35`` overflow ceiling (checked first, without the
    query), when the size query has wrapped, or when the scratch will not fit
    in ``margin`` of free device memory. ``reason`` is None when ok; ``nbytes``
    is the modelled 128 B/element size for the deterministic rejection and the
    queried size otherwise.
    """
    n_systems, Nr = int(n_systems), int(Nr)
    cells = max(n_systems * Nr, 1)
    # Deterministic ceiling, checked BEFORE the query: the query is exactly
    # what is untrustworthy up here (it wraps, non-monotonically, so a small
    # plausible-looking answer is not evidence). gtsv2 asks for >= 128 B per
    # complex128 element and counts its workspace in 16 B elements, so
    # cells * 128 >= 2**35 bytes is cells * 8 >= 2**31 elements -- the measured
    # boundary (Nr=1024: n=262,143 good, n=262,144 wraps). Independent of free
    # memory, so a large-memory card cannot slip past it. complex64 halves both
    # the coefficient and the element size, so the ceiling in cells is the same.
    if cells * 128 >= 2**35:
        return False, cells * 128, (
            f"cuSPARSE gtsv2 workspace for a {n_systems} x {Nr} batch is "
            f"{cells * 128} bytes = {cells * 8} elements, at or past the "
            f"2**31-element size-query overflow point; refusing without "
            f"consulting the (wrapped) query"
        )
    nbytes = gtsv_buffer_bytes(n_systems, Nr, dtype)
    if nbytes > _GTSV_MAX_PLAUSIBLE_BYTES_PER_ELEMENT * cells:
        return False, nbytes, (
            f"cuSPARSE gtsv2 buffer query overflowed for a {n_systems} x {Nr} "
            f"batch (reported {nbytes} bytes = {nbytes / cells:.3g} B/element; "
            f"the real coefficient is <= 151). It wraps once the workspace "
            f"reaches 2**31 elements"
        )
    free, _total = cp.cuda.runtime.memGetInfo()
    if nbytes > margin * free:
        return False, nbytes, (
            f"cuSPARSE gtsv2 wants {nbytes / 2**30:.1f} GiB of scratch for a "
            f"{n_systems} x {Nr} batch ({nbytes / cells:.0f} B/element) and only "
            f"{free / 2**30:.1f} GiB is free"
        )
    return True, nbytes, None


def _copy_bands(
    lower: cp.ndarray,
    diag: cp.ndarray,
    upper: cp.ndarray,
    dtype=cp.complex128,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    return (
        cp.ascontiguousarray(lower.astype(dtype, copy=True)),
        cp.ascontiguousarray(diag.astype(dtype, copy=True)),
        cp.ascontiguousarray(upper.astype(dtype, copy=True)),
    )


def _check_shape(name: str, arr: cp.ndarray, shape: tuple[int, int]) -> None:
    if arr.shape != shape:
        raise ValueError(f"{name} shape mismatch: expected {shape}, got {arr.shape}")


def _check_cusparse_gtsv2_inputs(
    lower: cp.ndarray,
    diag: cp.ndarray,
    upper: cp.ndarray,
    rhs: cp.ndarray,
    dtype=cp.complex128,
) -> tuple[int, int]:
    nb, Nr = diag.shape
    for name, arr in (("lower", lower), ("upper", upper), ("rhs", rhs)):
        _check_shape(name, arr, (nb, Nr))
    for name, arr in (
        ("lower", lower),
        ("diag", diag),
        ("upper", upper),
        ("rhs", rhs),
    ):
        if arr.dtype != dtype:
            raise TypeError(f"{name} must be {cp.dtype(dtype)}, got {arr.dtype}")
        if not arr.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
    return int(nb), int(Nr)


def _cusparse_buffer(size_bytes: int) -> cp.ndarray:
    """Allocate a 128-byte aligned cuSPARSE workspace."""

    buf = cp.empty(int(size_bytes) + 127, dtype=cp.uint8)
    offset = (-buf.data.ptr) % 128
    if offset:
        return buf[offset : offset + int(size_bytes)]
    return buf[: int(size_bytes)]


def cusparse_gtsv2_strided_batch_buffer_size(
    lower: cp.ndarray,
    diag: cp.ndarray,
    upper: cp.ndarray,
    rhs: cp.ndarray,
) -> int:
    """Return cuSPARSE workspace bytes for a ``zgtsv2StridedBatch`` solve."""

    cs = _get_cusparse_module()
    if cs is None:
        raise RuntimeError("cuSPARSE zgtsv2StridedBatch is unavailable")
    nb, Nr = _check_cusparse_gtsv2_inputs(lower, diag, upper, rhs)
    handle = cp.cuda.device.get_cusparse_handle()
    return int(
        cs.zgtsv2StridedBatch_bufferSizeExt(
            handle,
            Nr,
            lower.data.ptr,
            diag.data.ptr,
            upper.data.ptr,
            rhs.data.ptr,
            nb,
            Nr,
        )
    )


def cusparse_gtsv2_strided_batch_buffer(
    lower: cp.ndarray,
    diag: cp.ndarray,
    upper: cp.ndarray,
    rhs: cp.ndarray,
) -> cp.ndarray:
    """Allocate an aligned cuSPARSE workspace for ``zgtsv2StridedBatch``."""

    return _cusparse_buffer(
        cusparse_gtsv2_strided_batch_buffer_size(lower, diag, upper, rhs)
    )


def cusparse_gtsv2_strided_batch_solve_inplace(
    lower: cp.ndarray,
    diag: cp.ndarray,
    upper: cp.ndarray,
    rhs: cp.ndarray,
    buffer: cp.ndarray,
) -> cp.ndarray:
    """Overwrite ``rhs`` with a cuSPARSE batched tridiagonal solution."""

    cs = _get_cusparse_module()
    if cs is None:
        raise RuntimeError("cuSPARSE zgtsv2StridedBatch is unavailable")
    nb, Nr = _check_cusparse_gtsv2_inputs(lower, diag, upper, rhs)
    if buffer.dtype != cp.uint8:
        raise TypeError(f"buffer must be uint8, got {buffer.dtype}")
    if not buffer.flags.c_contiguous:
        raise ValueError("buffer must be C-contiguous")
    handle = cp.cuda.device.get_cusparse_handle()
    cs.zgtsv2StridedBatch(
        handle,
        Nr,
        lower.data.ptr,
        diag.data.ptr,
        upper.data.ptr,
        rhs.data.ptr,
        nb,
        Nr,
        buffer.data.ptr,
    )
    return rhs


class _CusparseGtsv2StridedBatch:
    """Thin wrapper around cuSPARSE batched tridiagonal solve.

    ``dtype`` selects the cuSPARSE routine: ``complex128`` -> ``zgtsv2`` (the
    original, unchanged path) and ``complex64`` -> ``cgtsv2``. The band
    buffers are stored in ``dtype``.
    """

    def __init__(
        self,
        lower: cp.ndarray,
        diag: cp.ndarray,
        upper: cp.ndarray,
        dtype=cp.complex128,
        adopt_bands: bool = False,
    ):
        self._dtype = cp.dtype(dtype)
        self._solve_fn, self._bufsize_fn = _gtsv2_funcs(self._dtype)
        self._nb, self._Nr = diag.shape
        if adopt_bands:
            # Zero-copy: the caller's buffers become the band store (caller
            # assembles into them via bands_unfactored; gtsv2 reads them as
            # const). Saves the 3x (nb, Nr) duplicate for large batched
            # resolvent solves.
            for name, arr in (("lower", lower), ("diag", diag), ("upper", upper)):
                if arr.dtype != self._dtype or not arr.flags.c_contiguous:
                    raise ValueError(
                        f"adopt_bands requires C-contiguous {self._dtype} "
                        f"arrays; {name} is {arr.dtype}"
                    )
            self._dl, self._d, self._du = lower, diag, upper
        else:
            self._dl, self._d, self._du = _copy_bands(
                lower, diag, upper, self._dtype
            )
        handle = cp.cuda.device.get_cusparse_handle()
        # The bufferSizeExt query needs a valid (nb, Nr) pointer for the RHS
        # argument but never reads from it — reuse self._d to avoid a dedicated
        # `_dummy_x` per preconditioner instance.
        nbytes = self._bufsize_fn(
            handle,
            self._Nr,
            self._dl.data.ptr,
            self._d.data.ptr,
            self._du.data.ptr,
            self._d.data.ptr,
            self._nb,
            self._Nr,
        )
        ok, _n, reason = gtsv_workspace_ok(self._nb, self._Nr, self._dtype)
        if not ok:
            # Without this the wrapped size becomes a ~2**64-byte allocation and
            # the traceback blames the allocator, not the batch shape.
            raise MemoryError(
                f"{reason}. Use the raw tridiagonal backend (no scratch, no "
                "ceiling) or reduce the energy chunk size."
            )
        self._buffer = _cusparse_buffer(int(nbytes))

    def apply(self, v: cp.ndarray) -> cp.ndarray:
        x = cp.ascontiguousarray(v.astype(self._dtype, copy=True))
        self.solve_inplace(x)
        return x

    def solve_inplace(self, v: cp.ndarray) -> None:
        if _capture_safe_active():
            # Capture-safe: bypass the CuPy wrapper (blocked during capture).
            from gpu_tdse.propagator._cusparse_raw import (
                solver_solve_inplace_raw,
            )

            solver_solve_inplace_raw(self, v)
            return
        handle = cp.cuda.device.get_cusparse_handle()
        self._solve_fn(
            handle,
            self._Nr,
            self._dl.data.ptr,
            self._d.data.ptr,
            self._du.data.ptr,
            v.data.ptr,
            self._nb,
            self._Nr,
            self._buffer.data.ptr,
        )


def tri_spmv_interleaved(
    lower: cp.ndarray,
    diag: cp.ndarray,
    upper: cp.ndarray,
    x: cp.ndarray,
) -> cp.ndarray:
    """Apply legacy interleaved ``(Nr, nb)`` bands to interleaved ``x``."""

    dl = cp.ascontiguousarray(lower.astype(cp.complex128, copy=False).T)
    d = cp.ascontiguousarray(diag.astype(cp.complex128, copy=False).T)
    du = cp.ascontiguousarray(upper.astype(cp.complex128, copy=False).T)
    xc = cp.ascontiguousarray(x.astype(cp.complex128, copy=False).T)
    return cp.ascontiguousarray(tri_spmv(dl, d, du, xc).T)


def tridiag_to_csr(
    lower: cp.ndarray, diag: cp.ndarray, upper: cp.ndarray
) -> cpsp.csr_matrix:
    """Build a CSR matrix from row-aligned tridiagonal bands.

    Accepts 1-D bands for one channel.
    """

    lower = cp.ravel(lower)
    diag = cp.ravel(diag)
    upper = cp.ravel(upper)
    Nr = int(diag.shape[0])
    rows = []
    cols = []
    data = []
    for i in range(Nr):
        if i > 0:
            rows.append(i)
            cols.append(i - 1)
            data.append(lower[i])
        rows.append(i)
        cols.append(i)
        data.append(diag[i])
        if i + 1 < Nr:
            rows.append(i)
            cols.append(i + 1)
            data.append(upper[i])
    r = cp.asarray(rows, dtype=cp.int32)
    c = cp.asarray(cols, dtype=cp.int32)
    d = cp.asarray(data, dtype=cp.complex128)
    return cpsp.coo_matrix((d, (r, c)), shape=(Nr, Nr)).tocsr()


class TriDiagonalPreconditioner:
    """Factor-once / apply-many batched tridiagonal solver (cuSPARSE).

    The working dtype follows the band dtype: ``complex128`` bands use the
    ``zgtsv2`` cuSPARSE routine (the original / unchanged path), ``complex64``
    bands use ``cgtsv2``. Real or mixed band dtypes are promoted to
    ``complex128`` (preserving the legacy behaviour for callers that pass real
    Numerov mass bands).
    """

    def __init__(
        self,
        lower: cp.ndarray,
        diag: cp.ndarray,
        upper: cp.ndarray,
        adopt_bands: bool = False,
    ):
        if diag.dtype == cp.complex64:
            self._dtype = cp.dtype(cp.complex64)
            if _get_cusparse_module_c64() is None:
                raise RuntimeError("cuSPARSE cgtsv2StridedBatch is unavailable")
        else:
            self._dtype = cp.dtype(cp.complex128)
            if _get_cusparse_module() is None:
                raise RuntimeError("cuSPARSE zgtsv2StridedBatch is unavailable")
        self._nb, self._Nr = diag.shape
        # gtsv2StridedBatch leaves the band buffers unmodified across solves,
        # so the solver's internal copy IS the canonical unfactored band store.
        # adopt_bands=True skips that copy and uses the caller's buffers
        # directly (must be C-contiguous, matching dtype).
        self._cusparse_solver = _CusparseGtsv2StridedBatch(
            lower, diag, upper, dtype=self._dtype, adopt_bands=adopt_bands
        )

    @property
    def bands_unfactored(self) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        cs = self._cusparse_solver
        return cs._dl, cs._d, cs._du

    def apply_interleaved(self, b_interleaved: cp.ndarray) -> cp.ndarray:
        b = cp.ascontiguousarray(b_interleaved.astype(cp.complex128, copy=False).T)
        out = self.apply(b)
        return cp.ascontiguousarray(out.T)

    @property
    def dtype(self) -> cp.dtype:
        """Working complex dtype of the cuSPARSE solve (c128 or c64)."""
        return self._dtype

    def apply(self, v: cp.ndarray) -> cp.ndarray:
        """Solve in wavefunction layout ``(lmax+1, Nr)``."""

        out_dtype = v.dtype
        x = cp.empty_like(v, dtype=self._dtype)
        self.apply_into(v, x)
        return x if out_dtype == self._dtype else x.astype(out_dtype)

    def apply_into(self, v: cp.ndarray, out: cp.ndarray) -> cp.ndarray:
        """Solve into ``out`` without allocating a full-vector result."""

        _check_shape("v", v, (self._nb, self._Nr))
        _check_shape("out", out, (self._nb, self._Nr))
        if out.dtype != self._dtype:
            raise TypeError(f"out must be {self._dtype}, got {out.dtype}")
        if not out.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
        if out.data.ptr == v.data.ptr:
            raise ValueError("out must not alias v")
        out[...] = v.astype(self._dtype, copy=False)
        return self.solve_inplace(out)

    def solve_inplace(self, v: cp.ndarray) -> cp.ndarray:
        """Overwrite a contiguous RHS of the solver dtype with the solution."""

        _check_shape("v", v, (self._nb, self._Nr))
        if v.dtype != self._dtype:
            raise TypeError(
                f"v must be {self._dtype} for in-place solve, got {v.dtype}"
            )
        if not v.flags.c_contiguous:
            raise ValueError("v must be C-contiguous for in-place solve")
        self._cusparse_solver.solve_inplace(v)
        return v

    def per_l_residual_interleaved(self, b_interleaved: cp.ndarray) -> cp.ndarray:
        dl, d, du = self.bands_unfactored
        x = self.apply_interleaved(b_interleaved)
        Ax = tri_spmv_interleaved(dl.T, d.T, du.T, x)
        diff = Ax - b_interleaved.astype(cp.complex128)
        num = cp.linalg.norm(diff, axis=0)
        den = cp.linalg.norm(b_interleaved.astype(cp.complex128), axis=0) + 1e-300
        return num / den


def build_numerov_cn_bands(
    radial_operator, pref, *, absorbing: bool = True, dtype=cp.complex128
):
    """Return bands for ``M2p + pref * A`` in the requested complex dtype.

    For the elliptical multi-m operator the bands come back per-l
    ``(lmax+1, Nr)`` (m-independent); expand them to per-channel ``(NLM, Nr)`` so
    the batched cuSPARSE / Thomas preconditioner solves all NLM channels. The
    expansion (``band[l_of_channel]``) reproduces the legacy bands bit-for-bit.
    The linear operator has no ``l_of_channel`` → bands pass through unchanged.
    """

    h0 = radial_operator.h0_absorbing_bands() if absorbing else radial_operator.h0_phys
    lower = h0.mass.lower.astype(dtype) + pref * h0.lower
    diag = h0.mass.diag.astype(dtype) + pref * h0.diag
    upper = h0.mass.upper.astype(dtype) + pref * h0.upper
    l_of_c = getattr(radial_operator, "l_of_channel", None)
    nlm = int(getattr(radial_operator, "nlm_total", diag.shape[0]))
    if l_of_c is not None and diag.shape[0] != nlm:
        lower = cp.ascontiguousarray(lower[l_of_c])
        diag = cp.ascontiguousarray(diag[l_of_c])
        upper = cp.ascontiguousarray(upper[l_of_c])
    return (
        lower.astype(dtype, copy=False),
        diag.astype(dtype, copy=False),
        upper.astype(dtype, copy=False),
    )


class NumerovCNPreconditioner(TriDiagonalPreconditioner):
    """Exact H0 block preconditioner for the mass-multiplied Numerov CN system.

    ``dtype`` selects the cuSPARSE batched solve precision: ``complex128``
    (default, ``zgtsv2``) or ``complex64`` (``cgtsv2``). The CN bands are built
    in the matching dtype so the whole factor-once/apply-many path stays in one
    precision.
    """

    def __init__(
        self,
        radial_operator,
        pref,
        *,
        absorbing: bool = True,
        dtype=cp.complex128,
    ):
        lower, diag, upper = build_numerov_cn_bands(
            radial_operator, pref, absorbing=absorbing, dtype=dtype
        )
        super().__init__(lower, diag, upper)


def precond_c64_enabled(knob: bool = True) -> bool:
    """Effective c64-preconditioner switch for a c128 solve: the env
    ``GPU_TDSE_PRECOND_C64`` (``1``/``0``) when set, else the
    ``--precond-c64`` CLI/deck knob (default on)."""
    raw = os.environ.get("GPU_TDSE_PRECOND_C64", "").strip()
    if raw == "":
        return bool(knob)
    if raw not in ("0", "1"):
        raise ValueError(f"GPU_TDSE_PRECOND_C64 must be 0 or 1, got {raw!r}")
    return raw == "1"


#: (device, nb, Nr, dtype) -> winning backend label of ``_pick_faster`` in this
#: process. Every construction of the same shape in a process (eager + graph
#: runner, rt + c64 solver) must land on the same backend, otherwise the
#: bit-equality gates between them break at the 1e-16 level the two exact
#: solvers differ by.
_AUTO_CACHE: dict[tuple, tuple[str, list]] = {}


def _pick_faster(candidates, nb: int, Nr: int, dtype, reps: int = 5):
    """Build each ``(label, factory)``, time ``solve_inplace`` on this device,
    keep the fastest; prints the table once (stderr).  The decision is cached
    in ``_AUTO_CACHE`` and in the PTA tune file on disk (same key style:
    device | shape | dtype | source hash), so a repeat shape builds only the
    winner and a later process on the same machine makes the same choice."""
    import sys

    from gpu_tdse.propagator import _tri_pta as _pta
    from gpu_tdse.propagator._tri_pta import PTAUnsupported, time_solver_us

    dev = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    dev = dev.decode() if isinstance(dev, bytes) else str(dev)
    dt = cp.dtype(dtype).name
    key = (dev, int(nb), int(Nr), dt)
    dkey = f"backend|{dev}|{Nr}|{nb}|{dt}|{_pta._src_hash()}"
    label, table = _AUTO_CACHE.get(key, (None, None))
    if label is None:
        hit = _pta._disk_get(dkey)
        if hit and hit.get("best") in dict(candidates):
            label = hit["best"]
            table = [(k, float("nan") if v is None else float(v))
                     for k, v in (hit.get("table") or {}).items()]
    if label is not None:
        try:
            obj = dict(candidates)[label]()
        except (PTAUnsupported, MemoryError, RuntimeError):
            obj = None
        if obj is not None:
            table = table or [(label, float("nan"))]
            _AUTO_CACHE[key] = (label, table)
            obj.backend_choice = (label, table)
            obj.backend_choice_cached = True
            return obj

    buf = cp.ones((int(nb), int(Nr)), dtype=dtype)
    best = None
    table = []
    for label, mk in candidates:
        try:
            obj = mk()
        except (PTAUnsupported, MemoryError, RuntimeError) as e:
            table.append((label, float("nan")))
            continue
        us = time_solver_us(lambda s, d, o=obj: o.solve_inplace(s), buf, buf, reps=reps)
        table.append((label, us))
        if best is None or us < best[1]:
            best = (label, us, obj)
        else:
            del obj
        cp.get_default_memory_pool().free_all_blocks()
    del buf
    if best is None:
        raise RuntimeError("no preconditioner backend could be built")
    row = ", ".join(f"{k} {v:.1f}" for k, v in table)
    print(f"[precond] auto {cp.dtype(dtype).name} Nr={Nr} nb={nb}: {row} us -> {best[0]}",
          file=sys.stderr, flush=True)
    obj = best[2]
    obj.backend_choice = (best[0], table)
    obj.backend_choice_cached = False
    _AUTO_CACHE[key] = (best[0], table)
    _pta._disk_put(dkey, best[0], dict(table))
    return obj


def _backend_solver(radial_operator, pref, *, absorbing: bool, dtype):
    """One solver of the requested dtype: the on-device measured faster of
    cuSPARSE and the tuned PTA (``_pick_faster``)."""
    from gpu_tdse.propagator._tri_pta import PTACNPreconditioner

    lo, di, up = build_numerov_cn_bands(radial_operator, pref, absorbing=absorbing, dtype=dtype)
    nb, Nr = di.shape
    del lo, di, up
    return _pick_faster(
        [("cusparse", lambda: NumerovCNPreconditioner(
            radial_operator, pref, absorbing=absorbing, dtype=dtype)),
         ("pta", lambda: PTACNPreconditioner(
            radial_operator, pref, absorbing=absorbing, dtype=dtype))],
        nb, Nr, dtype)


def describe_preconditioner(obj) -> dict | None:
    """Provenance record of a CN preconditioner object for ``run_config.json``
    / ``bicgstab_iters.json``: which backend actually solved (``cusparse`` /
    ``pta`` + variant + block shape) and the on-device timing table the
    choice was made from.  ``None`` for an unbuilt (lazy) preconditioner."""
    if obj is None:
        return None
    from gpu_tdse.propagator._tri_pta import MixedPrecisionSolverPair, PTACNPreconditioner

    def one(x):
        if x is None:
            return None
        if isinstance(x, PTACNPreconditioner):
            rec = {"kind": "pta", "dtype": cp.dtype(x.dtype).name, "variant": x.variant,
                   "R": int(x.R), "P_pad": int(x.P_pad), "stream": bool(x.stream)}
            if x.tuning:
                rec["tuning_us"] = {k: (None if v != v else round(float(v), 2)) for k, v in x.tuning}
        elif isinstance(x, NumerovCNPreconditioner):
            rec = {"kind": "cusparse", "dtype": cp.dtype(x.dtype).name}
        else:
            rec = {"kind": type(x).__name__}
        choice = getattr(x, "backend_choice", None)
        if choice is not None:
            rec["auto_choice"] = choice[0]
            rec["auto_table_us"] = {k: (None if v != v else round(float(v), 2)) for k, v in choice[1]}
            rec["auto_cached"] = bool(getattr(x, "backend_choice_cached", False))
        return rec

    if isinstance(obj, MixedPrecisionSolverPair):
        return {"backend": "auto", "exact": one(obj.exact), "inexact": one(obj.inexact)}
    return {"backend": "auto", "solver": one(obj)}


def make_cn_preconditioner(
    radial_operator, pref, *, absorbing: bool = True, c64: bool = True
):
    """The complex128 CN preconditioner: an exact complex128 solve plus (by
    default) an inexact complex64 one behind ``solve_inplace`` /
    ``exact_solve_inplace``; ``c64=False`` / ``--no-precond-c64`` drops the
    inexact one, ``GPU_TDSE_PRECOND_C64`` overrides ``c64`` when set.  Each
    solve is the on-device measured faster of cuSPARSE and the tuned
    Parallel-Thomas solver (``MixedPrecisionSolverPair``), cached per
    process/device/shape (see ``_pick_faster``)."""

    from gpu_tdse.propagator._tri_pta import MixedPrecisionSolverPair

    exact = _backend_solver(radial_operator, pref, absorbing=absorbing, dtype=cp.complex128)
    if not precond_c64_enabled(c64):
        return exact
    inexact = _backend_solver(radial_operator, pref, absorbing=absorbing, dtype=cp.complex64)
    return MixedPrecisionSolverPair(exact, inexact)


def make_cn_preconditioner_c64(radial_operator, pref, *, absorbing: bool = True):
    """The plain complex64 CN preconditioner of the c64 propagation path: the
    on-device measured faster of ``cgtsv2`` and the c64 Parallel-Thomas
    solver (see ``_pick_faster``)."""

    return _backend_solver(radial_operator, pref, absorbing=absorbing, dtype=cp.complex64)


def make_d1_solver(
    lower: cp.ndarray,
    diag: cp.ndarray,
    upper: cp.ndarray,
):
    """Build the d1 ``M1`` solver (cuSPARSE ``gtsv2StridedBatch``).

    (Every factor-once Thomas alternative has been removed as measurably
    slower than cuSPARSE at production shapes.)
    """
    return TriDiagonalPreconditioner(lower, diag, upper)
