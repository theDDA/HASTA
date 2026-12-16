"""ctypes bridge to the CUDA conditional WHILE-node shim.

CuPy exposes no conditional-node API, and the ``cudaGraphSetConditional`` setter
is a device-runtime call needing relocatable device code + cudadevrt, which
NVRTC/RawKernel cannot build. So the parts CuPy can't provide live in an
nvcc-built ``.so`` (``cuda/cond_graph.cu``); this module builds it on first use
and wraps its C API. CuPy keeps owning device memory, the iteration-body
RawKernels, the cuSPARSE handle and the stream — only raw pointers cross here.

Capability is probed lazily and cached. The conditional path is *optional*: if
nvcc is missing / too old (<12.4), the driver is too old, or ``GPU_TDSE_CN_COND=0``
is set, :func:`available` returns False, ``make_step_graph_runner`` returns
``None`` and the Driver runs the EAGER loop (the fixed-N family runner is no
longer a fallback). ``gpu-tdse-propagate`` probes this up front and refuses a
``--cn-cuda-graph step`` run rather than propagating with its in-graph
observables dark. Nothing here imports CuPy at module load, so it is
import-safe on CPU-only machines.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Minimum CUDA toolkit that has conditional WHILE nodes + cudaGraphSetConditional.
_MIN_NVCC = (12, 4)

_SRC = Path(__file__).with_name("cuda") / "cond_graph.cu"

_lib: ctypes.CDLL | None = None
_avail: bool | None = None
_probe_reason: str = ""


# --------------------------------------------------------------------------- #
# nvcc discovery + build
# --------------------------------------------------------------------------- #
def _nvcc_candidates() -> list[str]:
    """All nvcc >= 12.4 candidates, priority-ordered, deduped."""
    import glob

    candidates = []
    env = os.environ.get("GPU_TDSE_NVCC")
    if env:
        candidates.append(env)
    which = shutil.which("nvcc")
    if which:
        candidates.append(which)
    if os.environ.get("CONDA_PREFIX"):
        candidates.append(
            os.path.join(os.environ["CONDA_PREFIX"], "bin", "nvcc")
        )
    # Environment toolkits precede system toolkits to prefer matched host compilers.
    for root in ("~/miniforge3/envs", "~/miniconda3/envs", "~/mambaforge/envs"):
        candidates.extend(
            sorted(
                glob.glob(os.path.expanduser(root) + "/*/bin/nvcc"),
                reverse=True,
            )
        )
    candidates.append("/usr/local/cuda/bin/nvcc")
    # apt-installed versioned toolkits (/usr/local/cuda-12.9/bin/nvcc, ...),
    # highest version first.
    for path in sorted(glob.glob("/usr/local/cuda-*/bin/nvcc"), reverse=True):
        candidates.append(path)
    out: list[str] = []
    for cand in candidates:
        if (
            cand
            and cand not in out
            and os.path.exists(cand)
            and _nvcc_version(cand) >= _MIN_NVCC
        ):
            out.append(cand)
    return out


def _find_nvcc() -> str | None:
    """First nvcc >= 12.4 candidate (display/bootstrap use; ``available()``
    walks the full candidate list because a version-passing nvcc can still
    fail to BUILD — e.g. a conda env with nvcc but no bundled host gcc)."""
    cands = _nvcc_candidates()
    return cands[0] if cands else None


def _nvcc_version(nvcc: str) -> tuple[int, int]:
    try:
        out = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, check=True
        ).stdout
    except Exception:
        return (0, 0)
    # ".. release 12.9, V12.9.86 .."
    for tok in out.replace(",", " ").split():
        if tok.startswith("V") and tok[1:2].isdigit():
            parts = tok[1:].split(".")
            try:
                return (int(parts[0]), int(parts[1]))
            except (ValueError, IndexError):
                pass
    import re

    m = re.search(r"release (\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _device_arch() -> str:
    """Compute-capability of the current device, e.g. '86' or '90'."""
    import cupy as cp

    # compute_capability is already a 'MMm' string, e.g. '86' / '90'.
    return cp.cuda.Device().compute_capability


def _cache_dir() -> Path:
    base = os.environ.get("GPU_TDSE_CACHE") or os.path.expanduser(
        "~/.cache/gpu_tdse"
    )
    d = Path(base) / "cond_graph"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _build(nvcc: str, arch: str) -> Path:
    """Compile cond_graph.cu -> cached libcondgraph_smXX_<hash>.so."""
    src = _SRC.read_bytes()
    h = hashlib.sha256(src + arch.encode() + nvcc.encode()).hexdigest()[:12]
    out = _cache_dir() / f"libcondgraph_sm{arch}_{h}.so"
    if out.exists():
        return out
    # Locate the toolkit lib dir(s) robustly across layouts: conda ships
    # ``lib/``, an apt/system toolkit ships ``lib64/`` and
    # ``targets/x86_64-linux/lib``. nvcc finds cudadevrt/headers itself; we add
    # -L + rpath so libcudart.so.12 resolves at runtime (same major as CuPy's
    # bundled runtime; CUDA graph/stream objects are driver-level handles shared
    # across runtime instances).
    root = Path(nvcc).resolve().parent.parent
    lib_dirs = [
        str(d) for d in (
            root / "lib64",
            root / "targets" / "x86_64-linux" / "lib",
            root / "lib",
        ) if d.exists()
    ]
    rpath_dirs = [d for d in lib_dirs if list(Path(d).glob("libcudart.so*"))]
    rpath_dirs = rpath_dirs or lib_dirs
    # Per-PID temp name: two processes racing the first build must not
    # interleave nvcc output into the same file; rename stays atomic.
    tmp = out.parent / f"{out.name}.tmp.{os.getpid()}"
    cmd = [
        nvcc, "-O2", "-std=c++17", f"-arch=sm_{arch}", "-rdc=true",
        "--compiler-options", "-fPIC", "--shared", str(_SRC), "-lcudadevrt",
    ]
    for d in lib_dirs:
        cmd.append(f"-L{d}")
    for d in rpath_dirs:
        cmd += ["-Xlinker", f"-rpath,{d}"]
    cmd += ["-o", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        # Surface the compiler's actual stderr — a bare CalledProcessError
        # makes probe_reason() useless for build failures.
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"nvcc build failed (rc={exc.returncode}): "
            f"{(exc.stderr or '').strip()[-2000:]}"
        ) from exc
    tmp.replace(out)
    return out


# --------------------------------------------------------------------------- #
# probe + load
# --------------------------------------------------------------------------- #
def available() -> bool:
    """True iff the conditional-node path can be used on this box."""
    global _avail, _probe_reason
    if _avail is not None:
        return _avail
    _avail = False
    if os.environ.get("GPU_TDSE_CN_COND", "1") == "0":
        _probe_reason = "disabled via GPU_TDSE_CN_COND=0"
        return False
    try:
        import cupy as cp

        drv = cp.cuda.runtime.driverGetVersion()
        if drv < 12040:
            _probe_reason = f"driver CUDA {drv} < 12040"
            return False
        cands = _nvcc_candidates()
        if not cands:
            _probe_reason = f"no nvcc >= {_MIN_NVCC[0]}.{_MIN_NVCC[1]} found"
            return False
        # Walk candidates until one BUILDS — a version-passing nvcc can still
        # fail against the host gcc (conda env without a bundled compiler,
        # system toolkit vs too-new distro gcc).
        lib_ = None
        errs: list[str] = []
        for nvcc in cands:
            try:
                lib_ = _load(nvcc)
                break
            except Exception as exc:
                errs.append(f"{nvcc}: {type(exc).__name__}: {str(exc)[:300]}")
        if lib_ is None:
            _probe_reason = (
                "all nvcc candidates failed to build: " + " | ".join(errs)
            )
            return False
        # Live-fire: a .so that compiles + dlopens can still fail at launch
        # (cudadevrt/driver entry-point mismatch). Prove one WHILE-node round
        # trip HERE, so failure means "unavailable" (eager, or a refused CLI
        # run) rather than a crash mid-propagation.
        _live_fire(lib_)
        _avail = True
        _probe_reason = "ok"
    except Exception as exc:  # pragma: no cover - environment dependent
        _probe_reason = f"{type(exc).__name__}: {exc}"
        _avail = False
    return _avail


def probe_reason() -> str:
    if _avail is None:
        available()
    return _probe_reason


def _live_fire(lib_: ctypes.CDLL) -> None:
    """One-shot standalone WHILE-graph launch (self-test probe).

    Uses raw lib calls (not the module wrappers — those route through
    ``lib()``/``available()`` and would recurse while the probe is running).
    Raises on any failure; ``available()`` converts that into False + reason.
    """
    import cupy as cp

    g = ctypes.c_void_p()
    h = ctypes.c_ulonglong()
    b = ctypes.c_void_p()
    _check(
        lib_,
        lib_.condgraph_build_while(
            ctypes.byref(g), ctypes.byref(h), ctypes.byref(b), 1
        ),
        "condgraph_build_while (probe)",
    )
    try:
        stream = cp.cuda.Stream(non_blocking=True)
        count = cp.asarray(3, dtype=cp.int32)
        sp = ctypes.c_void_p(int(stream.ptr))
        _check(
            lib_,
            lib_.condgraph_begin_capture(sp, b, CAPTURE_RELAXED),
            "condgraph_begin_capture (probe)",
        )
        _check(
            lib_,
            lib_.condgraph_launch_demo(
                h, sp, ctypes.c_void_p(int(count.data.ptr))
            ),
            "condgraph_launch_demo (probe)",
        )
        g2 = ctypes.c_void_p()
        _check(
            lib_,
            lib_.condgraph_end_capture(sp, ctypes.byref(g2)),
            "condgraph_end_capture (probe)",
        )
        e = ctypes.c_void_p()
        _check(
            lib_,
            lib_.condgraph_instantiate(ctypes.byref(e), g),
            "condgraph_instantiate (probe)",
        )
        try:
            _check(lib_, lib_.condgraph_launch(e, sp), "condgraph_launch (probe)")
            stream.synchronize()
        finally:
            lib_.condgraph_exec_destroy(e)
        n = int(count.get())
        if n != 0:
            raise RuntimeError(
                f"conditional WHILE probe did not run to completion "
                f"(count={n}, expected 0)"
            )
    finally:
        lib_.condgraph_graph_destroy(g)


def _load(nvcc: str) -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    arch = _device_arch()
    so = _build(nvcc, arch)
    lib = ctypes.CDLL(str(so))
    _decl(lib)
    _lib = lib
    return lib


def _decl(lib: ctypes.CDLL) -> None:
    P = ctypes.c_void_p
    U64 = ctypes.c_ulonglong
    I = ctypes.c_int
    lib.condgraph_last_error.restype = ctypes.c_char_p
    lib.condgraph_last_error.argtypes = []

    lib.condgraph_launch_demo.restype = I
    lib.condgraph_launch_demo.argtypes = [U64, P, P]

    lib.condgraph_launch_set_cond.restype = I
    lib.condgraph_launch_set_cond.argtypes = [
        U64, P, P, P, P, P, P, P, I, P, P, P, P, ctypes.c_double, I
    ]

    lib.condgraph_build_while.restype = I
    lib.condgraph_build_while.argtypes = [
        ctypes.POINTER(P), ctypes.POINTER(U64), ctypes.POINTER(P), ctypes.c_uint
    ]

    lib.condgraph_add_while_capturing.restype = I
    lib.condgraph_add_while_capturing.argtypes = [
        P, ctypes.POINTER(U64), ctypes.POINTER(P), ctypes.c_uint
    ]

    lib.condgraph_create_handle.restype = I
    lib.condgraph_create_handle.argtypes = [
        P, ctypes.POINTER(U64), ctypes.c_uint
    ]
    lib.condgraph_add_while_node.restype = I
    lib.condgraph_add_while_node.argtypes = [P, U64, ctypes.POINTER(P)]

    lib.condgraph_begin_capture.restype = I
    lib.condgraph_begin_capture.argtypes = [P, P, I]
    lib.condgraph_begin_capture_plain.restype = I
    lib.condgraph_begin_capture_plain.argtypes = [P, I]
    lib.condgraph_end_capture.restype = I
    lib.condgraph_end_capture.argtypes = [P, ctypes.POINTER(P)]
    lib.condgraph_instantiate.restype = I
    lib.condgraph_instantiate.argtypes = [ctypes.POINTER(P), P]
    lib.condgraph_launch.restype = I
    lib.condgraph_launch.argtypes = [P, P]
    lib.condgraph_upload.restype = I
    lib.condgraph_upload.argtypes = [P, P]
    lib.condgraph_exec_destroy.restype = I
    lib.condgraph_exec_destroy.argtypes = [P]
    lib.condgraph_graph_destroy.restype = I
    lib.condgraph_graph_destroy.argtypes = [P]
    lib.condgraph_graph_num_nodes.restype = I
    lib.condgraph_graph_num_nodes.argtypes = [P, ctypes.POINTER(U64)]


def lib() -> ctypes.CDLL:
    if not available():
        raise RuntimeError(f"conditional-node path unavailable: {probe_reason()}")
    assert _lib is not None
    return _lib


def _check(lib_: ctypes.CDLL, rc: int, what: str) -> None:
    if rc != 0:
        msg = lib_.condgraph_last_error().decode()
        raise RuntimeError(f"{what} failed (rc={rc}): {msg}")


# --------------------------------------------------------------------------- #
# Pythonic surface (mode constants + thin helpers)
# --------------------------------------------------------------------------- #
CAPTURE_GLOBAL = 0
CAPTURE_THREAD_LOCAL = 1
CAPTURE_RELAXED = 2

# Capture-mode enum values for cudaGraphConditionalHandleCreate default flag are
# baked into the .so; here we only pass the default_value (0/1).


def build_while(default_value: int = 1):
    """Create a standalone WHILE graph with an empty body.

    Returns ``(graph_ptr, handle, body_ptr)`` as ints. Fill ``body_ptr`` by
    capturing into it, then instantiate ``graph_ptr``.
    """
    L = lib()
    g = ctypes.c_void_p()
    h = ctypes.c_ulonglong()
    b = ctypes.c_void_p()
    _check(L, L.condgraph_build_while(ctypes.byref(g), ctypes.byref(h),
                                      ctypes.byref(b), default_value),
           "condgraph_build_while")
    return g.value, h.value, b.value


def add_while_capturing(stream_ptr: int, default_value: int = 1):
    """Insert a WHILE node into the graph currently captured on ``stream_ptr``.

    Returns ``(handle, body_ptr)``. Subsequent captured work on the stream
    depends on the conditional node.
    """
    L = lib()
    h = ctypes.c_ulonglong()
    b = ctypes.c_void_p()
    _check(L, L.condgraph_add_while_capturing(
        ctypes.c_void_p(stream_ptr), ctypes.byref(h), ctypes.byref(b),
        default_value), "condgraph_add_while_capturing")
    return h.value, b.value


def create_handle(stream_ptr: int, default_value: int = 1) -> int:
    """Create a conditional handle on the graph currently captured on the stream."""
    L = lib()
    h = ctypes.c_ulonglong()
    _check(L, L.condgraph_create_handle(ctypes.c_void_p(stream_ptr),
                                        ctypes.byref(h), default_value),
           "condgraph_create_handle")
    return h.value


def add_while_node(stream_ptr: int, handle: int) -> int:
    """Insert a WHILE node (using an existing handle) into the captured graph.

    Returns the body graph pointer. Subsequent captured work depends on the node.
    """
    L = lib()
    b = ctypes.c_void_p()
    _check(L, L.condgraph_add_while_node(ctypes.c_void_p(stream_ptr), handle,
                                         ctypes.byref(b)),
           "condgraph_add_while_node")
    return b.value


def begin_capture(stream_ptr: int, graph_ptr: int, mode: int = CAPTURE_THREAD_LOCAL):
    L = lib()
    _check(L, L.condgraph_begin_capture(ctypes.c_void_p(stream_ptr),
                                        ctypes.c_void_p(graph_ptr), mode),
           "condgraph_begin_capture")


def begin_capture_plain(stream_ptr: int, mode: int = CAPTURE_THREAD_LOCAL):
    L = lib()
    _check(L, L.condgraph_begin_capture_plain(ctypes.c_void_p(stream_ptr), mode),
           "condgraph_begin_capture_plain")


def end_capture(stream_ptr: int) -> int:
    L = lib()
    g = ctypes.c_void_p()
    _check(L, L.condgraph_end_capture(ctypes.c_void_p(stream_ptr),
                                      ctypes.byref(g)), "condgraph_end_capture")
    return g.value


def instantiate(graph_ptr: int) -> int:
    L = lib()
    e = ctypes.c_void_p()
    _check(L, L.condgraph_instantiate(ctypes.byref(e),
                                      ctypes.c_void_p(graph_ptr)),
           "condgraph_instantiate")
    return e.value


def launch(exec_ptr: int, stream_ptr: int):
    L = lib()
    _check(L, L.condgraph_launch(ctypes.c_void_p(exec_ptr),
                                 ctypes.c_void_p(stream_ptr)),
           "condgraph_launch")


def upload(exec_ptr: int, stream_ptr: int):
    L = lib()
    _check(L, L.condgraph_upload(ctypes.c_void_p(exec_ptr),
                                 ctypes.c_void_p(stream_ptr)),
           "condgraph_upload")


def exec_destroy(exec_ptr: int):
    L = lib()
    _check(L, L.condgraph_exec_destroy(ctypes.c_void_p(exec_ptr)),
           "condgraph_exec_destroy")


def graph_destroy(graph_ptr: int):
    L = lib()
    _check(L, L.condgraph_graph_destroy(ctypes.c_void_p(graph_ptr)),
           "condgraph_graph_destroy")


def graph_num_nodes(graph_ptr: int) -> int:
    L = lib()
    n = ctypes.c_ulonglong()
    _check(L, L.condgraph_graph_num_nodes(ctypes.c_void_p(graph_ptr),
                                          ctypes.byref(n)),
           "condgraph_graph_num_nodes")
    return int(n.value)


def launch_demo(handle: int, stream_ptr: int, count_ptr: int):
    L = lib()
    _check(L, L.condgraph_launch_demo(handle, ctypes.c_void_p(stream_ptr),
                                      ctypes.c_void_p(count_ptr)),
           "condgraph_launch_demo")


def launch_set_cond(handle: int, stream_ptr: int, *, r_sqnorm: int,
                    threshold_sq: int, bd_thresh_sq: int, rho_prev: int,
                    rho_bd: int, k: int, maxiter: int, iters_ring: int,
                    counter: int, attention: int, status_ring: int,
                    eps_breakdown: float, pre: int):
    L = lib()
    _check(L, L.condgraph_launch_set_cond(
        handle, ctypes.c_void_p(stream_ptr), ctypes.c_void_p(r_sqnorm),
        ctypes.c_void_p(threshold_sq), ctypes.c_void_p(bd_thresh_sq),
        ctypes.c_void_p(rho_prev), ctypes.c_void_p(rho_bd),
        ctypes.c_void_p(k), maxiter,
        ctypes.c_void_p(iters_ring), ctypes.c_void_p(counter),
        ctypes.c_void_p(attention), ctypes.c_void_p(status_ring),
        ctypes.c_double(eps_breakdown), pre),
        "condgraph_launch_set_cond")


if __name__ == "__main__":  # quick manual probe
    ok = available()
    print(f"conditional-node path available: {ok} ({probe_reason()})")
    if ok:
        print(f"nvcc: {_find_nvcc()}")
        import cupy as cp

        print(f"device arch: sm_{_device_arch()}  driver {cp.cuda.runtime.driverGetVersion()}")
    sys.exit(0 if ok else 1)
