"""Raw-ctypes cuSPARSE ``gtsv2StridedBatch`` bindings for CUDA-graph capture.

CuPy 14.1's cuSPARSE wrappers refuse to run during stream capture: the
``_setStream`` guard inside the binding raises "cuSPARSE during capture is
unsupported". That guard is purely a CuPy-side defensive check — the underlying
``cusparseZgtsv2StridedBatch`` / ``cusparseCgtsv2StridedBatch`` *are* capturable
once the cuSPARSE handle is bound to the capture stream up front. This module
binds those library entry points directly via ``ctypes`` on
``libcusparse.so.12`` so the CN preconditioner apply and the ``apply_d1`` M1
solve can be issued *inside* a captured iteration.

Probe: single-solve bit-exact vs the CuPy wrapper, and a full BiCGSTAB
iteration mix captured as one graph replays with zero diff.

Usage contract
--------------
* The cuSPARSE handle is the *device-global* handle
  (``cp.cuda.device.get_cusparse_handle()``) — the same handle the CuPy
  wrappers use. Binding/unbinding its stream therefore affects every
  subsequent cuSPARSE call on the device, so callers MUST restore the prior
  stream after capture (see :class:`CusparseStreamGuard`).
* ``solve_inplace_raw`` takes raw device pointers (``int``) + the band/buffer
  pointers harvested from an existing
  :class:`gpu_tdse.propagator.precond_tridiag._CusparseGtsv2StridedBatch`.
  Nothing here allocates; it is safe to call during capture.
"""

from __future__ import annotations

import ctypes
import threading

import cupy as cp

_LIB = None
_LIB_LOCK = threading.Lock()
_SOLVE_Z = None  # cusparseZgtsv2StridedBatch (complex128)
_SOLVE_C = None  # cusparseCgtsv2StridedBatch (complex64)
_SET_STREAM = None  # cusparseSetStream

_CUSPARSE_STATUS_SUCCESS = 0


def _load_lib():
    """Lazily dlopen libcusparse.so.12 and resolve the three entry points."""

    global _LIB, _SOLVE_Z, _SOLVE_C, _SET_STREAM
    if _LIB is not None:
        return
    with _LIB_LOCK:
        if _LIB is not None:
            return
        lib = ctypes.CDLL("libcusparse.so.12")

        set_stream = lib.cusparseSetStream
        set_stream.restype = ctypes.c_int
        set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        # cusparseStatus_t gtsv2StridedBatch(
        #   handle, m, dl, d, du, x, batchCount, batchStride, pBuffer)
        gtsv2_argtypes = [
            ctypes.c_void_p,  # handle
            ctypes.c_int,  # m
            ctypes.c_void_p,  # dl
            ctypes.c_void_p,  # d
            ctypes.c_void_p,  # du
            ctypes.c_void_p,  # x
            ctypes.c_int,  # batchCount
            ctypes.c_int,  # batchStride
            ctypes.c_void_p,  # pBuffer
        ]
        solve_z = lib.cusparseZgtsv2StridedBatch
        solve_z.restype = ctypes.c_int
        solve_z.argtypes = gtsv2_argtypes
        solve_c = lib.cusparseCgtsv2StridedBatch
        solve_c.restype = ctypes.c_int
        solve_c.argtypes = gtsv2_argtypes

        _SOLVE_Z, _SOLVE_C, _SET_STREAM, _LIB = solve_z, solve_c, set_stream, lib


def cusparse_handle() -> int:
    """The device-global cuSPARSE handle (shared with the CuPy wrappers)."""

    return int(cp.cuda.device.get_cusparse_handle())


def set_cusparse_stream(stream_ptr: int) -> None:
    """Bind the device cuSPARSE handle to ``stream_ptr`` (0 == default/null)."""

    _load_lib()
    handle = cusparse_handle()
    st = _SET_STREAM(ctypes.c_void_p(handle), ctypes.c_void_p(int(stream_ptr)))
    if st != _CUSPARSE_STATUS_SUCCESS:
        raise RuntimeError(f"cusparseSetStream failed: status={st}")


class CusparseStreamGuard:
    """Bind the cuSPARSE handle to a capture stream, restore on exit.

    The device cuSPARSE handle is global state. To capture cuSPARSE work into a
    graph the handle must point at the capture stream *before* ``begin_capture``
    and be restored to its prior stream after ``end_capture`` so eager cuSPARSE
    calls keep landing on the right stream. CuPy's default handle stream is the
    null/default stream (ptr 0), which is what we restore to.
    """

    def __init__(self, capture_stream_ptr: int, restore_stream_ptr: int = 0):
        self._capture_ptr = int(capture_stream_ptr)
        self._restore_ptr = int(restore_stream_ptr)

    def __enter__(self) -> "CusparseStreamGuard":
        set_cusparse_stream(self._capture_ptr)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        set_cusparse_stream(self._restore_ptr)


def solve_inplace_raw(
    dtype,
    m: int,
    dl_ptr: int,
    d_ptr: int,
    du_ptr: int,
    x_ptr: int,
    batch_count: int,
    batch_stride: int,
    buffer_ptr: int,
) -> None:
    """Capture-safe in-place batched tridiagonal solve via raw ctypes.

    ``dtype`` selects the routine: ``complex128`` -> ``zgtsv2StridedBatch``,
    ``complex64`` -> ``cgtsv2StridedBatch``. All pointer args are raw device
    addresses (``int``); the handle stream is whatever the active
    :class:`CusparseStreamGuard` last bound. Does not allocate, so it is legal
    inside ``begin_capture``/``end_capture``.
    """

    _load_lib()
    if dtype == cp.complex128:
        fn = _SOLVE_Z
    elif dtype == cp.complex64:
        fn = _SOLVE_C
    else:
        raise TypeError(f"unsupported gtsv2 dtype {dtype}")
    handle = cusparse_handle()
    st = fn(
        ctypes.c_void_p(handle),
        ctypes.c_int(int(m)),
        ctypes.c_void_p(int(dl_ptr)),
        ctypes.c_void_p(int(d_ptr)),
        ctypes.c_void_p(int(du_ptr)),
        ctypes.c_void_p(int(x_ptr)),
        ctypes.c_int(int(batch_count)),
        ctypes.c_int(int(batch_stride)),
        ctypes.c_void_p(int(buffer_ptr)),
    )
    if st != _CUSPARSE_STATUS_SUCCESS:
        raise RuntimeError(
            f"cusparse {dtype} gtsv2StridedBatch failed: status={st}"
        )


def solver_solve_inplace_raw(cusparse_solver, x: cp.ndarray) -> None:
    """Run ``_CusparseGtsv2StridedBatch.solve_inplace`` via the raw path.

    ``cusparse_solver`` is the ``_CusparseGtsv2StridedBatch`` instance that owns
    the (factored-once) band buffers + workspace; ``x`` is the contiguous RHS
    overwritten in place. This is the drop-in capture-safe replacement for
    ``_CusparseGtsv2StridedBatch.solve_inplace`` (which goes through the
    capture-blocked CuPy wrapper).
    """

    cs = cusparse_solver
    solve_inplace_raw(
        cs._dtype,
        cs._Nr,
        cs._dl.data.ptr,
        cs._d.data.ptr,
        cs._du.data.ptr,
        x.data.ptr,
        cs._nb,
        cs._Nr,
        cs._buffer.data.ptr,
    )
