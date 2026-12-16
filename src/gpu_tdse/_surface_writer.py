"""Bounded asynchronous surface output with a synchronous opt-out.

The active recorder tiles NEVER move: CUDA graphs capture their addresses.
At a committed batch boundary we copy to one of two device staging slots on
the producer stream, then download on a nonblocking transfer stream. A single
worker waits for the copy and appends HDF5 data in submission order. A slot
cannot be reused until its write completes; at most two tiles are pending.
Only committed samples are submitted, so graph fallback cannot reach disk.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import json
import time
from functools import lru_cache

import cupy as cp
import numpy as np


@lru_cache(maxsize=2)
def _pack_kernel(dtype):
    value_type = {"complex64": "float2", "complex128": "double2"}[dtype]
    # Bitwise transpose: no complex arithmetic, including NaN payloads. Pad
    # shared rows and use 32x8 threads to coalesce both global load and store.
    return cp.RawKernel(r'''
    extern "C" __global__ void pack_surface(
        const VALUE* psi, const VALUE* dpsi, VALUE* out, int n, int channels) {
        __shared__ VALUE a[32][33];
        __shared__ VALUE b[32][33];
        int x = blockIdx.x*32 + threadIdx.x;
        int y = blockIdx.y*32 + threadIdx.y;
        for (int j=0; j<32; j+=8) {
            if (x < channels && y+j < n) {
                a[threadIdx.y+j][threadIdx.x] = psi[(long long)(y+j)*channels+x];
                b[threadIdx.y+j][threadIdx.x] = dpsi[(long long)(y+j)*channels+x];
            }
        }
        __syncthreads();
        x = blockIdx.y*32 + threadIdx.x;
        y = blockIdx.x*32 + threadIdx.y;
        for (int j=0; j<32; j+=8) {
            if (x < n && y+j < channels) {
                long long k = (long long)(y+j)*n+x;
                out[k] = a[threadIdx.x][threadIdx.y+j];
                out[(long long)n*channels+k] = b[threadIdx.x][threadIdx.y+j];
            }
        }
    }
    '''.replace("VALUE", value_type), "pack_surface")


class AsyncSurfaceWriter:
    def __init__(self, recorder):
        self.rec = recorder
        self.device = cp.cuda.Device().id
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.pack = _pack_kernel(str(recorder._tile_psi.dtype))
        self.profile = os.environ.get("GPU_TDSE_SURFACE_PROFILE", "0") == "1"
        self.stats = {"mode": "async-packed-v2", "tiles": 0, "bytes": 0,
                      "submit_ms": 0., "slot_wait_ms": 0., "pack_gpu_ms": 0.,
                      "d2h_gpu_ms": 0., "worker_copy_wait_ms": 0.,
                      "hdf5_write_ms": 0., "final_drain_ms": 0.}
        self.slots = []
        self.events = []
        for _ in range(2):
            # Flat storage allows a tightly packed (2, channels, n) view for
            # EVERY n, including partial graph batches and ragged final tiles.
            dev = cp.empty(2*recorder._tile_psi.size, dtype=recorder._tile_psi.dtype)
            memory = cp.cuda.alloc_pinned_memory(dev.nbytes)
            host = np.frombuffer(memory, dtype=dev.dtype, count=dev.size)
            self.slots.append((dev, host))
            ready = cp.cuda.Event(disable_timing=not self.profile)
            copied = cp.cuda.Event(disable_timing=not self.profile)
            start = cp.cuda.Event() if self.profile else None
            transfer_start = cp.cuda.Event() if self.profile else None
            self.events.append((ready, copied, start, transfer_start))
        self.futures = [None, None]
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="surface-hdf5")
        # Start the worker during recorder setup, not at the first tile flush.
        self.executor.submit(lambda: None).result()
        self.next_slot = 0
        self.closed = False

    def submit(self, n, scalars):
        if self.closed:
            raise RuntimeError("surface writer is closed")
        if not 0 < n <= self.rec.tile_size:
            raise ValueError("invalid surface tile length")
        started = time.perf_counter() if self.profile else 0.
        # Surface errors promptly even if their slot is not yet being reused.
        for future in self.futures:
            if future is not None and future.done():
                future.result()
        slot = self.next_slot
        if self.futures[slot] is not None:
            wait_start = time.perf_counter() if self.profile else 0.
            self.futures[slot].result()
            if self.profile:
                self.stats["slot_wait_ms"] += 1000*(time.perf_counter()-wait_start)
        dev, host = self.slots[slot]
        ready, copied, start, transfer_start = self.events[slot]
        channels = self.rec._tile_psi.shape[1]
        count = 2*channels*n
        if self.profile:
            start.record(cp.cuda.get_current_stream())
        self.pack(((channels+31)//32, (n+31)//32), (32, 8),
                  (self.rec._tile_psi, self.rec._tile_dpsi, dev,
                   np.int32(n), np.int32(channels)))
        ready.record(cp.cuda.get_current_stream())
        with self.stream:
            self.stream.wait_event(ready)
            if self.profile:
                transfer_start.record(self.stream)
            dev[:count].get(out=host[:count], stream=self.stream, blocking=False)
            copied.record(self.stream)
        scalar_copies = {key: np.array(value[:n], copy=True) for key, value in scalars.items()}
        self.futures[slot] = self.executor.submit(
            self._write, slot, host[:count].reshape(2, channels, n), scalar_copies)
        self.next_slot = 1 - slot
        if self.profile:
            self.stats["tiles"] += 1
            self.stats["bytes"] += count*dev.itemsize
            self.stats["submit_ms"] += 1000*(time.perf_counter()-started)

    def _write(self, slot, host, scalars):
        ready, copied, start, transfer_start = self.events[slot]
        waiting = time.perf_counter() if self.profile else 0.
        with cp.cuda.Device(self.device):
            copied.synchronize()
            if self.profile:
                self.stats["worker_copy_wait_ms"] += 1000*(time.perf_counter()-waiting)
                self.stats["pack_gpu_ms"] += cp.cuda.get_elapsed_time(start, ready)
                self.stats["d2h_gpu_ms"] += cp.cuda.get_elapsed_time(transfer_start, copied)
        writing = time.perf_counter() if self.profile else 0.
        self.rec._write_host_tile(host[0], host[1], scalars)
        if self.profile:
            self.stats["hdf5_write_ms"] += 1000*(time.perf_counter()-writing)

    def close(self):
        if self.closed:
            return
        self.closed = True
        draining = time.perf_counter() if self.profile else 0.
        try:
            for future in self.futures:
                if future is not None:
                    future.result()
        finally:
            self.executor.shutdown(wait=True)
            if self.profile:
                self.stats["final_drain_ms"] += 1000*(time.perf_counter()-draining)
            self.futures = []
            self.slots = []
            self.rec = None


def write_surface_sync(recorder, n, scalars):
    profile = os.environ.get("GPU_TDSE_SURFACE_PROFILE", "0") == "1"
    start = time.perf_counter() if profile else 0.
    psi = cp.asnumpy(recorder._tile_psi[:n].T)
    dpsi = cp.asnumpy(recorder._tile_dpsi[:n].T)
    downloaded = time.perf_counter() if profile else 0.
    recorder._write_host_tile(psi, dpsi, scalars)
    if profile:
        if not hasattr(recorder, "_sync_profile"):
            recorder._sync_profile = {"mode": "sync", "tiles": 0, "bytes": 0,
                                      "download_and_pack_ms": 0., "hdf5_write_ms": 0.}
        stats = recorder._sync_profile
        stats["tiles"] += 1
        stats["bytes"] += psi.nbytes+dpsi.nbytes
        stats["download_and_pack_ms"] += 1000*(downloaded-start)
        stats["hdf5_write_ms"] += 1000*(time.perf_counter()-downloaded)


def make_surface_writer(recorder):
    if os.environ.get("GPU_TDSE_SURFACE_ASYNC", "1") == "1":
        return AsyncSurfaceWriter(recorder)
    return None


def finish_surface_writer(recorder):
    if recorder._async_writer is not None:
        try:
            recorder._async_writer.close()
        except BaseException:
            recorder._h5.close()
            raise
    if os.environ.get("GPU_TDSE_SURFACE_PROFILE", "0") == "1":
        stats = (recorder._async_writer.stats if recorder._async_writer is not None
                 else getattr(recorder, "_sync_profile", {}))
        (recorder._out_path.parent/"surface_io_profile.json").write_text(json.dumps(stats, indent=2))
