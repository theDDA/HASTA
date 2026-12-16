"""Surface recorder for t-SURFF and i-SURFV post-passes.

Buffers the reduced wavefunction and its radial derivative at the t-SURFF
surface R_l at every time step. Tile-based GPU accumulation with HDF5 output.

Storage convention (locked): u_lm(R_l, t) and ∂_r u_lm|_{R_l} stored as
reduced (u, not R=u/r). Post-passes apply the conversion u→R=u/r on load.
The HDF5 attribute 'wavefunction_form: reduced' records this.

Reference: Mosert-Bauer 2016 §3; Tulsky-Bauer 2020 Eq. 19.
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
from gpu_tdse.postpass._numerov_kernels import apply_numerov_row_dot
from gpu_tdse._surface_writer import make_surface_writer, finish_surface_writer, write_surface_sync


class SurfaceRecorder(Observable):
    """Records reduced wavefunction values at the t-SURFF surface R_l.

    At each call to record(), samples u_lm(R_l, t) and ∂_r u_lm|_{R_l}
    for all l channels. Samples are accumulated in GPU tiles of shape
    (tile_size, lmax+1) and flushed to HDF5 as (lmax+1, tile_size) blocks.

    Args:
        ga: GridRadialArrays instance.
        R_l: Surface radius. Must satisfy R_l < rmax - W_im (absorber margin)
             and, if R_co is given, R_l > 2 * R_co.
        lmax: Number of l channels (= ga.grid.lmax).
        radial_operator: QpropNumerovOperator (required) — provides the
            compact D1 row at j_l for derivative extraction.
        m: Magnetic quantum number (default 0).
        tile_size: GPU tile size for HDF5 chunking (default 1024).
        out_path: Path to the output HDF5 file.
        complex_dtype: CuPy complex dtype (default cp.complex128).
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
        m: int = 0,
        tile_size: int = 1024,
        out_path: Path = Path("surface_buffer.h5"),
        complex_dtype=None,
        R_co: Optional[float] = None,
        W_im: Optional[float] = None,
    ) -> None:
        if complex_dtype is None:
            complex_dtype = cp.complex128
        if radial_operator is None:
            raise ValueError("SurfaceRecorder requires a radial_operator")

        # Constraint checks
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
        self.m = m
        self.tile_size = tile_size
        self.complex_dtype = complex_dtype
        self.radial_operator = radial_operator

        # Locate surface grid index: r[j_l] = (j_l+1)*dr. Downstream t-SURFF /
        # i-SURFV sample at r[j_l] but evaluate the Volkov Bessel functions at
        # the stored R_l, so the two must match exactly; snap R_l to r[j_l]
        # and warn if it moved.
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
                f"snapping the recorded surface radius to the nearest grid point "
                f"r[j_l]={R_l_grid} so t-SURFF/i-SURFV sample and evaluate at the "
                "same radius. Pass an R_l that is an integer multiple of dr to "
                "avoid this.",
                stacklevel=2,
            )
        R_l = R_l_grid
        self.R_l = R_l_grid

        # QpropNumerovOperator unconditionally defines d1_row_at.
        self._d1_rows_numerov: cp.ndarray = cp.ascontiguousarray(
            radial_operator.d1_row_at(j_l)
        )

        # Pre-allocate GPU tile buffers: shape (tile_size, lmax+1)
        self._tile_psi = cp.zeros((tile_size, lmax + 1), dtype=complex_dtype)
        self._tile_dpsi = cp.zeros((tile_size, lmax + 1), dtype=complex_dtype)
        self._slot = 0
        self._n_flushed = 0  # total timesteps written to HDF5

        # Open HDF5 file and create extensible datasets
        self._out_path = Path(out_path)
        self._out_path.parent.mkdir(parents=True, exist_ok=True)
        self._h5 = h5py.File(self._out_path, "w")
        h5dtype = "complex128" if complex_dtype == cp.complex128 else "complex64"
        chunk = (lmax + 1, tile_size)
        self._ds_psi = self._h5.create_dataset(
            "surface_psi",
            shape=(lmax + 1, 0),
            maxshape=(lmax + 1, None),
            dtype=h5dtype,
            chunks=chunk,
        )
        self._ds_dpsi = self._h5.create_dataset(
            "surface_dpsi",
            shape=(lmax + 1, 0),
            maxshape=(lmax + 1, None),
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
        # State tracking for the two-method API
        self._n_written = 0  # total samples committed (initial + record calls)
        self._initial_written = False
        self._last_t: Optional[float] = None

        # Tile buffer for surface_t (parallel to _tile_psi / _tile_dpsi)
        self._tile_t = np.zeros(tile_size, dtype=np.float64)
        self._async_writer = make_surface_writer(self)

        # Metadata written to HDF5 root attributes on finalise()
        self._meta = {
            "R_l": R_l,  # snapped to r[j_l]; the radius actually sampled
            "R_l_requested": self.R_l_requested,
            "j_l": j_l,
            "lmax": lmax,
            "m": m,
            "Nr": ga.grid.Nr,
            "dr": ga.dr,
            "wavefunction_form": "reduced",
        }

    def _extract_dpsi(self, psi_arr: cp.ndarray) -> cp.ndarray:
        """Extract ∂_r u_lm at j_l using the compact Numerov D1 row.

        Args:
            psi_arr: Wavefunction array of shape (lmax+1, Nr).

        Returns:
            dpsi_at_jl: shape (lmax+1,).
        """
        return apply_numerov_row_dot(self._d1_rows_numerov, psi_arr)

    def record_initial(self, psi: Wavefunction, t0: float) -> None:
        """Write the n=0 (initial state) slot.

        Must be called exactly once, before any :meth:`record` call.

        Args:
            psi: Initial wavefunction (reduced form, shape (lmax+1, Nr)).
            t0: Initial time (atomic units).
        """
        assert (
            not self._initial_written
        ), "record_initial() called twice — must be called exactly once"
        assert (
            self._n_written == 0
        ), "record_initial() called after record() — wrong order"
        self._write_slot(psi, t0)
        self._initial_written = True

    def record(self, psi: Wavefunction, t: float, step_idx: int = 0) -> None:
        """Sample the surface at one end-of-step timestep.

        Args:
            psi: Current wavefunction (reduced form, shape (lmax+1, Nr)).
            t: Current time (atomic units) — the actual endpoint time.
            step_idx: Step number (unused internally; kept for callback compat).
        """
        assert (
            self._initial_written
        ), "record() called before record_initial() — call record_initial() first"
        self._write_slot(psi, t)

    def _write_slot(self, psi: Wavefunction, t: float) -> None:
        """Internal: write one sample into the tile buffer, flush when full."""
        assert (
            self._last_t is None or t > self._last_t
        ), f"Non-monotonic time: t={t} <= previous t={self._last_t}"
        self._last_t = t
        slot = self._slot
        self._tile_psi[slot, :] = psi.array[:, self.j_l]
        self._tile_dpsi[slot, :] = self._extract_dpsi(psi.array)
        self._tile_t[slot] = t
        self._slot += 1
        self._n_written += 1
        if self._slot == self.tile_size:
            self._flush(self.tile_size)

    def _flush(self, n: int) -> None:
        """Flush n samples from the GPU tile to HDF5.

        Transposes from (n, lmax+1) tile layout to (lmax+1, n) HDF5 layout.
        """
        scalars = {"surface_t": self._tile_t[:n]}
        if self._async_writer is not None:
            self._async_writer.submit(n, scalars)
        else:
            write_surface_sync(self, n, scalars)
        self._n_flushed += n
        self._slot = 0

    def _write_host_tile(self, tile_psi_T, tile_dpsi_T, scalars):
        n = tile_psi_T.shape[1]
        old = self._ds_psi.shape[1]
        self._ds_psi.resize((self.lmax + 1, old + n))
        self._ds_dpsi.resize((self.lmax + 1, old + n))
        self._ds_psi[:, old : old + n] = tile_psi_T
        self._ds_dpsi[:, old : old + n] = tile_dpsi_T
        # Flush surface_t
        old_t = self._ds_t.shape[0]
        self._ds_t.resize((old_t + n,))
        self._ds_t[old_t : old_t + n] = scalars["surface_t"]

    def finalise(self, out_dir: Path) -> None:
        """Flush remaining samples, write metadata attributes, close HDF5.

        Args:
            out_dir: Output directory (ignored — output goes to out_path
                     supplied at construction; kept for Observable ABC compat).
        """
        if self._slot > 0:
            self._flush(self._slot)
        finish_surface_writer(self)
        for k, v in self._meta.items():
            self._h5.attrs[k] = v
        self._h5.attrs["convention"] = "endpoint, n=0 is initial state"
        self._h5.close()

    def save_snapshot(self, psi: Wavefunction, out_dir: Path) -> None:
        """Save the post-pulse wavefunction snapshot for i-SURFV.

        The snapshot is the full (lmax+1, Nr) reduced wavefunction at the end
        of the pulse (t = T_p). i-SURFV uses it as φ(r, t=T_p) to extend the
        surface integral beyond the recorded window.

        Args:
            psi: Final wavefunction (reduced form).
            out_dir: Output directory.
        """
        np.save(Path(out_dir) / "phi_taup_snapshot.npy", cp.asnumpy(psi.array))
