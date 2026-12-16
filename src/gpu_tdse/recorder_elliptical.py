"""Elliptical-polarisation surface recorder for the t-SURFF scheme-1 path.

Multi-m analogue of :class:`gpu_tdse.recorder.SurfaceRecorder`: buffers the
reduced wavefunction ``u_lm(R_l, t)`` and ``\\partial_r u_lm|_{R_l}`` at the
t-SURFF surface ``R_l`` for every packed ``(l, m)`` channel (full triangle,
``NLM = (lmax+1)**2``), plus the in-plane field components ``A_x(t)``,
``A_y(t)`` and their cumulative integrals ``alpha_{x,y}(t)``.

Storage convention (matching the linear recorder): ``u_lm`` / ``du_lm`` are
stored *reduced* (``u``, not ``R = u/r``); post-passes apply ``u -> R = u/r``
on load (HDF5 attribute ``wavefunction_form='reduced'``). ``alpha_{x,y}(t)``
are precomputed so the elliptical t-SURFF post-pass must not re-integrate
``A``.

Reference: Mosert-Bauer 2016 §3; Bauer 2017 §1.5.6 (elliptical / vector-A).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import cupy as cp
import h5py

from gpu_tdse.observables.base import Observable
from gpu_tdse.wavefunction import Wavefunction
from gpu_tdse.grid import GridRadialArrays
from gpu_tdse.lm_index import nlm_total, lm_table as lm_table_fn
from gpu_tdse.postpass._numerov_kernels import apply_numerov_row_dot
from gpu_tdse._surface_writer import make_surface_writer, finish_surface_writer, write_surface_sync
from gpu_tdse.postpass.tsurff import alpha_of_t


class EllipticalSurfaceRecorder(Observable):
    """Records reduced wavefunction values at the surface ``R_l`` (multi-m).

    At each :meth:`record` call, samples ``u_lm(R_l, t)`` and
    ``\\partial_r u_lm|_{R_l}`` for all ``NLM = (lmax+1)**2`` packed channels,
    together with the field components ``A_x(t)``, ``A_y(t)``.
    Samples accumulate in GPU tiles of shape ``(tile_size, NLM)`` and flush to
    HDF5 as ``(NLM, tile_size)`` blocks. ``alpha_x(t)`` / ``alpha_y(t)`` are
    computed once on :meth:`finalise` from the recorded fields and
    ``surface_t`` via the same ``cumulative_trapezoid(initial=0.0)`` convention
    as the linear recorder (``tsurff.alpha_of_t``).

    Args:
        ga: GridRadialArrays instance (must be ``is_multi_m=True``).
        R_l: Surface radius. Must satisfy ``R_l < rmax - W_im`` (absorber
            margin) and, if ``R_co`` is given, ``R_l > 2 * R_co``.
        lmax: Maximum angular momentum (``= ga.grid.lmax``); ``NLM =
            (lmax+1)**2``.
        radial_operator: QpropNumerovOperator (required) — provides the compact
            D1 row at ``j_l`` for derivative extraction.
        tile_size: GPU tile size for HDF5 chunking (default 1024).
        out_path: Path to the output HDF5 file.
        complex_dtype: CuPy complex dtype (default ``cp.complex128``).
        R_co: Optional cutoff radius for constraint check.
        W_im: Optional absorber width for constraint check.
    """

    def __init__(
        self,
        ga: GridRadialArrays,
        R_l: float,
        lmax: int,
        *,
        radial_operator,
        tile_size: int = 1024,
        out_path: Path = Path("surface_buffer_elliptical.h5"),
        complex_dtype=None,
        R_co: Optional[float] = None,
        W_im: Optional[float] = None,
    ) -> None:
        if complex_dtype is None:
            complex_dtype = cp.complex128
        if radial_operator is None:
            raise ValueError("EllipticalSurfaceRecorder requires a radial_operator")
        if not getattr(ga, "is_multi_m", False):
            raise ValueError(
                "EllipticalSurfaceRecorder requires a multi-m grid "
                "(ga.is_multi_m must be True)"
            )

        # Constraint checks (mirror the linear recorder).
        if W_im is not None:
            rmax = ga.grid.rmax
            if R_l >= rmax - W_im:
                raise RuntimeError(
                    f"R_l={R_l} must be < rmax - W_im = {rmax - W_im:.2f} "
                    "(surface must be inside the absorber start region)"
                )
        if R_co is not None:
            if R_l <= 2.0 * R_co:
                raise RuntimeError(
                    f"R_l={R_l} must be > 2 * R_co = {2.0 * R_co:.2f} "
                    "(Volkov channel requires V=0 outside R_l)"
                )

        self.ga = ga
        self.R_l = R_l
        self.lmax = lmax
        self.tile_size = tile_size
        self.complex_dtype = complex_dtype
        self.radial_operator = radial_operator

        self.NLM = nlm_total(lmax)
        # int32 (l, m) table; identical to ga.lm_table for the multi-m path.
        self._lm_table = lm_table_fn(lmax)

        # Locate surface grid index: r[j_l] = (j_l+1)*dr. If R_l/dr is not an
        # integer, snap the recorded surface radius to the actual sampled grid
        # point r[j_l] so t-SURFF/i-SURFV sample and evaluate at the same radius
        # (see the linear recorder for the full rationale).
        j_l = int(round(R_l / ga.dr)) - 1
        if not (2 <= j_l <= ga.grid.Nr - 3):
            raise RuntimeError(
                f"j_l={j_l} out of bounds for 5-pt stencil "
                f"(need 2 <= j_l <= Nr-3={ga.grid.Nr - 3})"
            )
        self.j_l = j_l
        R_l_grid = (j_l + 1) * ga.dr
        self.R_l_requested = R_l
        if abs(R_l_grid - R_l) > 1e-9 * max(1.0, abs(R_l)):
            import warnings

            warnings.warn(
                f"Surface radius R_l={R_l} is not grid-aligned (dr={ga.dr}); "
                f"snapping to the nearest grid point r[j_l]={R_l_grid}. Pass an "
                "R_l that is an integer multiple of dr to avoid this.",
                stacklevel=2,
            )
        R_l = R_l_grid
        self.R_l = R_l_grid

        # QpropNumerovOperator unconditionally defines d1_row_at; the row is
        # l-independent so a single (Nr,) row serves all NLM channels.
        self._d1_rows_numerov: cp.ndarray = cp.ascontiguousarray(
            radial_operator.d1_row_at(j_l)
        )

        # Pre-allocate GPU tile buffers: shape (tile_size, NLM).
        self._tile_psi = cp.zeros((tile_size, self.NLM), dtype=complex_dtype)
        self._tile_dpsi = cp.zeros((tile_size, self.NLM), dtype=complex_dtype)
        # Host tiles for scalar per-step series.
        self._tile_t = np.zeros(tile_size, dtype=np.float64)
        self._tile_ax = np.zeros(tile_size, dtype=np.float64)
        self._tile_ay = np.zeros(tile_size, dtype=np.float64)
        self._slot = 0
        self._n_flushed = 0

        # Open HDF5 file and create extensible datasets.
        self._out_path = Path(out_path)
        self._out_path.parent.mkdir(parents=True, exist_ok=True)
        self._h5 = h5py.File(self._out_path, "w")
        h5dtype = "complex128" if complex_dtype == cp.complex128 else "complex64"
        chunk = (self.NLM, tile_size)
        self._ds_psi = self._h5.create_dataset(
            "surface_psi",
            shape=(self.NLM, 0),
            maxshape=(self.NLM, None),
            dtype=h5dtype,
            chunks=chunk,
        )
        self._ds_dpsi = self._h5.create_dataset(
            "surface_dpsi",
            shape=(self.NLM, 0),
            maxshape=(self.NLM, None),
            dtype=h5dtype,
            chunks=chunk,
        )
        self._ds_t = self._h5.create_dataset(
            "surface_t",
            shape=(0,),
            maxshape=(None,),
            dtype="float64",
            chunks=(tile_size,),
        )
        self._ds_ax = self._h5.create_dataset(
            "A_x_t",
            shape=(0,),
            maxshape=(None,),
            dtype="float64",
            chunks=(tile_size,),
        )
        self._ds_ay = self._h5.create_dataset(
            "A_y_t",
            shape=(0,),
            maxshape=(None,),
            dtype="float64",
            chunks=(tile_size,),
        )

        # State tracking for the two-method API (mirrors the linear recorder).
        self._n_written = 0
        self._initial_written = False
        self._last_t: Optional[float] = None
        self._async_writer = make_surface_writer(self)

        # Metadata written to HDF5 root attributes on finalise().
        self._meta = {
            "R_l": float(R_l),  # snapped to r[j_l]; the radius actually sampled
            "R_l_requested": float(self.R_l_requested),
            "j_l": j_l,
            "lmax": int(lmax),
            "Nr": ga.grid.Nr,
            "dr": ga.dr,
            "wavefunction_form": "reduced",
            "pulse_polarisation": "elliptical",
        }

    def _extract_dpsi(self, psi_arr: cp.ndarray) -> cp.ndarray:
        """Extract ``\\partial_r u_lm`` at ``j_l`` using the compact Numerov D1 row.

        Args:
            psi_arr: Wavefunction array of shape ``(NLM, Nr)``.

        Returns:
            dpsi_at_jl: shape ``(NLM,)``.
        """
        return apply_numerov_row_dot(self._d1_rows_numerov, psi_arr)

    def record_initial(
        self,
        psi: Wavefunction,
        t0: float,
        A_x: float,
        A_y: float,
    ) -> None:
        """Write the ``n=0`` (initial state) slot.

        Must be called exactly once, before any :meth:`record` call.

        Args:
            psi: Initial wavefunction (reduced form, shape ``(NLM, Nr)``).
            t0: Initial time (atomic units).
            A_x: ``A_x(t0)`` vector-potential x-component.
            A_y: ``A_y(t0)`` vector-potential y-component.
        """
        assert (
            not self._initial_written
        ), "record_initial() called twice — must be called exactly once"
        assert (
            self._n_written == 0
        ), "record_initial() called after record() — wrong order"
        self._write_slot(psi, t0, A_x, A_y)
        self._initial_written = True

    def record(
        self,
        psi: Wavefunction,
        t: float,
        A_x: float,
        A_y: float,
        step_idx: int = 0,
    ) -> None:
        """Sample the surface at one end-of-step timestep.

        Args:
            psi: Current wavefunction (reduced form, shape ``(NLM, Nr)``).
            t: Current time (atomic units) — the actual endpoint time.
            A_x: ``A_x(t)`` vector-potential x-component.
            A_y: ``A_y(t)`` vector-potential y-component.
            step_idx: Step number (unused internally; kept for callback compat).
        """
        assert (
            self._initial_written
        ), "record() called before record_initial() — call record_initial() first"
        self._write_slot(psi, t, A_x, A_y)

    def _write_slot(
        self, psi: Wavefunction, t: float, A_x: float, A_y: float
    ) -> None:
        """Internal: write one sample into the tile buffers, flush when full."""
        assert (
            self._last_t is None or t > self._last_t
        ), f"Non-monotonic time: t={t} <= previous t={self._last_t}"
        if psi.array.shape != (self.NLM, self.ga.grid.Nr):
            raise ValueError(
                f"psi.array shape {psi.array.shape} != expected "
                f"({self.NLM}, {self.ga.grid.Nr})"
            )
        self._last_t = t
        slot = self._slot
        self._tile_psi[slot, :] = psi.array[:, self.j_l]
        self._tile_dpsi[slot, :] = self._extract_dpsi(psi.array)
        self._tile_t[slot] = t
        self._tile_ax[slot] = A_x
        self._tile_ay[slot] = A_y
        self._slot += 1
        self._n_written += 1
        if self._slot == self.tile_size:
            self._flush(self.tile_size)

    def _flush(self, n: int) -> None:
        """Flush ``n`` samples from the GPU/host tiles to HDF5.

        Transposes from ``(n, NLM)`` tile layout to ``(NLM, n)`` HDF5 layout.
        """
        scalars = {"surface_t": self._tile_t[:n], "A_x_t": self._tile_ax[:n],
                   "A_y_t": self._tile_ay[:n]}
        if self._async_writer is not None:
            self._async_writer.submit(n, scalars)
        else:
            write_surface_sync(self, n, scalars)
        self._n_flushed += n
        self._slot = 0

    def _write_host_tile(self, tile_psi_T, tile_dpsi_T, scalars):
        n = tile_psi_T.shape[1]
        old = self._ds_psi.shape[1]
        self._ds_psi.resize((self.NLM, old + n))
        self._ds_dpsi.resize((self.NLM, old + n))
        self._ds_psi[:, old : old + n] = tile_psi_T
        self._ds_dpsi[:, old : old + n] = tile_dpsi_T

        old_t = self._ds_t.shape[0]
        self._ds_t.resize((old_t + n,))
        self._ds_t[old_t : old_t + n] = scalars["surface_t"]
        self._ds_ax.resize((old_t + n,))
        self._ds_ax[old_t : old_t + n] = scalars["A_x_t"]
        self._ds_ay.resize((old_t + n,))
        self._ds_ay[old_t : old_t + n] = scalars["A_y_t"]

    def finalise(self, out_dir: Path) -> None:
        """Flush remaining samples, write ``lm_table`` + ``alpha_{x,y}``, close.

        ``alpha_{x,y}(t)`` are computed here (after all samples are on
        disk) as ``cumulative_trapezoid(A_i, surface_t, initial=0.0)``, the
        same convention the linear recorder's t-SURFF post-pass uses
        (``tsurff.alpha_of_t``), so the elliptical post-pass does not need to
        re-integrate ``A``.

        Args:
            out_dir: Output directory (ignored — output goes to ``out_path``
                supplied at construction; kept for Observable ABC compat).
        """
        if self._slot > 0:
            self._flush(self._slot)
        finish_surface_writer(self)

        # Static (l, m) table.
        self._h5.create_dataset(
            "lm_table", data=self._lm_table.astype(np.int32, copy=False)
        )

        # alpha_i(t) = cumulative_trapezoid(A_i, surface_t, initial=0).
        surface_t = np.asarray(self._ds_t[...], dtype=np.float64)
        A_x_t = np.asarray(self._ds_ax[...], dtype=np.float64)
        A_y_t = np.asarray(self._ds_ay[...], dtype=np.float64)
        alpha_x = alpha_of_t(A_x_t, surface_t, xp=np)
        alpha_y = alpha_of_t(A_y_t, surface_t, xp=np)
        self._h5.create_dataset("alpha_x_t", data=alpha_x.astype(np.float64))
        self._h5.create_dataset("alpha_y_t", data=alpha_y.astype(np.float64))

        for k, v in self._meta.items():
            self._h5.attrs[k] = v
        self._h5.attrs["convention"] = "endpoint, n=0 is initial state"
        self._h5.close()

    def save_snapshot(self, psi: Wavefunction, out_dir: Path) -> None:
        """Save the post-pulse wavefunction snapshot for i-SURFV.

        The snapshot is the full ``(NLM, Nr)`` reduced wavefunction at the end
        of the pulse (``t = T_p``).

        Args:
            psi: Final wavefunction (reduced form).
            out_dir: Output directory.
        """
        np.save(Path(out_dir) / "phi_taup_snapshot.npy", cp.asnumpy(psi.array))
