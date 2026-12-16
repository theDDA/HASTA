# HASTA

GPU propagation of the single-active-electron time-dependent Schrödinger equation
in the velocity gauge: spherical harmonics, Numerov radial discretization and
Crank–Nicolson with preconditioned BiCGSTAB. The package is `gpu_tdse`; commands
use the `gpu-tdse-` prefix.

## Citation

If you use HASTA in your research, please cite the paper and report the Git
commit you used.

Damir Agačević, [HASTA: a GPU time-dependent Schrödinger equation solver for strong-field ionization](https://doi.org/10.1016/j.cpc.2026.110583),
accepted for publication in *Computer Physics Communications*, article 110583.

## Install and replicate

Requires **Linux, an NVIDIA GPU, Python 3.11+, a compatible NVIDIA driver and
CUDA Toolkit 12.4+** with `nvcc` on `PATH`. There is no CPU propagation backend.
From this directory, copy and paste:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

out="$HOME/hasta-results/$(date -u +%Y%m%dT%H%M%SZ)"
./validate.sh --list-queue
./validate.sh --output-root "$out/runs" --report-dir "$out/report"
printf 'Report: %s/report/report.md\n' "$out"
```

This runs the **13-run c128 validation queue** serially: five Qprop-parameter
workloads, four t-SURFF+i-SURFV production calculations and four full-Coulomb
i-SURFC references. The five physical cases are HHG, longwave, attoclock, vortex
and lissajous. Qprop is not rerun; its recorded results are bundled.

**Time estimate:** allow roughly **30–40 minutes on an H200**, excluding
installation. The 13 recorded run times sum to **25.1 minutes**; compilation,
plotting and storage add variable overhead. On an **RTX 3070 Laptop GPU**, the
nine parity/production runs took **2.50 hours** in c128. A full 13-run RTX time
was not measured: the published RTX reports reuse H200 reference calculations.

Dependencies are defined in `pyproject.toml`, including `cupy-cuda12x`. Do not
install another CuPy wheel variant into the same environment. Peak VRAM has not
been measured for the complete queue; GPU capacity must accommodate each deck.

## Recorded reports

Our measured results are in these Markdown files; no execution is needed to read them.

| Dataset | c128 | c64 |
|---|---|---|
| H200 validation | [H200_c128.md](validation/H200_c128.md) | [H200_c64.md](validation/H200_c64.md) |
| RTX 3070 Laptop validation | [RTX3070_c128.md](validation/RTX3070_c128.md) | [RTX3070_c64.md](validation/RTX3070_c64.md) |

`RAN` identifies a run launched by the recorded campaign; `AVAILABLE` identifies
an existing result reused during report generation.

The RTX reports identify the execution GPU per row: nine RTX runs and four reused
matched-timestep H200 c128 references. Both c64 reports use those c128 references.
`report_generation_host` describes the rendering machine; `Execution GPU` in
each timing row identifies where that calculation ran.
Report hashes identify the sources used at measurement time, not the current
curated tree. No new GPU campaign was run for these documentation changes.

Additional H200 THz precision diagnostics, each covering c64 and c128:
- [IR delay 500 periods, Ar 3p, m=0](validation/H200_THz_500.md)
- [IR delay 250 periods, Ar 3p, m=0](validation/H200_THz_250.md)

The THz examples are **outside the validation queue**. To run all four native
pipelines separately after installation (allow roughly **6 hours on H200**):

```bash
for deck in examples/thz/delay{250,500}_{c64,c128}.toml; do
    ./run.sh "$deck"
done
```

Their measured stage times sum to **5.48 hours**, excluding unmeasured startup
and export overhead. Reports also include separate c128 iSURFV corrections on
c64 snapshots. The fixed geometry and angular grid are not convergence-certified.

## Run controls

```bash
./run.sh validation/qprop_attoclock.toml --dry-run
./run.sh validation/qprop_attoclock.toml
./validate.sh --cases vortex,hhg --roles parity
```

`run.sh` validates a TOML deck, renders a shell plan and executes its stages.
Set `PYTHON` to select an interpreter. `[run].workdir` is relative to the deck;
other input paths are relative to the working directory. `validate.sh` refuses
nonempty run directories and preserves per-run logs and `campaign_state.json`.
Use a fresh output directory for each campaign.

Rebuild comparisons and plots from an existing campaign, without propagation:

```bash
./validate.sh --compare-only --output-root "$out/runs" --report-dir "$out/report"
```

To render only the Markdown tables from existing JSON:

```bash
python validation/campaign_report.py \
  --from-json "$out/report/report.json" --output "$out/report/report.md"
```

## Inputs and interpretation

- TOML stage tables: `[ground]`, `[propagate]`, `[tsurff]`, `[isurfv]`, `[isurfc]`,
  `[pmd]`, `[hhg]`. Shared tables define the grid, potential, absorber and pulses.
  See `gpu-tdse-config --help` and the bundled decks. Units are atomic unless stated.
- `gpu-tdse-hhg <run-dir>` detects scalar or vector HHG records and writes
  `hhg_spectrum.npz`. The default `--time-range auto` preserves scalar
  infinite-time truncation and uses the full recorded interval for vector data.
  Vector output contains complex `amplitude_x/y/z`, component powers `S_x/y/z`,
  and `S = S_x + S_y + S_z` (summed component power, without a viewing-direction
  projection). Circular channels use `amplitude_plus/minus =
  (amplitude_x ± i amplitude_y)/sqrt(2)` with NumPy's negative-exponent FFT;
  `S_plus/minus` are their squared magnitudes. These algebraic names do not
  assign observer-dependent left/right handedness. All components share the
  same interval and window (`none`, `hann`, or `blackman-harris`). `--time-range
  pulse` uses the saved pulse end; scalar velocity-zero truncation is rejected
  for vector records. Older xy-only records are accepted with zero z component.
  Spectral amplitudes use `dt * FFT(acceleration)`, matching the scalar scale.
  This postprocessor supports recorded xyz signals; propagation remains planar.
- Linear and planar elliptical fields are supported. t-SURFF/i-SURFV require a
  truncated potential inside the surface; Coulomb i-SURFC requires an untruncated
  tail and a field-free final snapshot. Geometry checks remain enabled.
- `[laser]` is the first pulse; `[laser.2]` is an optional second pulse with its
  own `wavelength`, `intensity` or `field`, `n_cycles`, `cep`, `envelope`,
  `ramp_cycles`, `ellipticity`, `helicity` and `angle` (major axis relative to
  the first pulse, which lies along x). Both envelopes default to `sin2`.
  `flat-top-sin2` uses sin² ramps of `ramp_cycles` cycles (default 2); cycle
  counts are in each pulse's own period. Intensity is the total
  over both axes at any ellipticity. Two-colour fields with different
  polarization directions (orthogonal or bi-elliptical) need
  `polarisation = "elliptical"`, which propagates in the xy plane;
  `polarisation = "linear"` places both pulses along z.
- Qprop planar decks use endpoint-inclusive azimuthal sampling and
  `k_scheme = "qprop-scheme1"`. These are deliberate compatibility settings.
- Headline PMD comparisons use **k > 0.1 a.u.**; low-k results remain separate.
  HHG uses **2 omega0 < omega < Ip + 3.17 Up**. Absolute-scale and normalized-shape
  errors are reported separately, without fitting amplitudes to agree.
- A completed run is not proof of convergence. Production/reference differences
  include the potential truncation; no convergence scans run automatically.
  Numerical acceptance tolerances and full-queue peak VRAM remain unestablished.
- Longwave still has a roughly **50% PMD difference from Qprop** at the matched
  workload. This is distinct from its much smaller HASTA production/reference difference.

## Files and examples

| Path | Contents |
|---|---|
| `run.sh`, `scripts/run.sh` | TOML pipeline runner |
| `validate.sh`, `validation/` | Validation runner, decks, reports and Qprop references |
| `examples/qprop/` | Editable copies of the five Qprop decks |
| `examples/douguet_2022/` | Six Douguet–Bartschat ellipticity-scan inputs; not validation cases |
| `examples/thz/` | Ar 3p m=0 at IR delays 250/500 periods, c64/c128; optional diagnostics |
| `validation/attoclock_coulomb.toml` | Standalone Coulomb i-SURFC example; outside the campaign |
| `src/gpu_tdse/` | Solver, CUDA kernels, atomic potentials and post-passes |
| `pyproject.toml`, `requirements.txt`, `uv.lock` | Dependencies, pip entry point and optional uv lockfile |

For example: `./run.sh examples/douguet_2022/fig6a.toml`. Example outputs use
`work/` beside the decks. Generated runs, plots, environments and caches do not
belong in the source distribution. The **five Qprop `reference.npz` files** are
the only bundled binary data; provenance is stored beside them.

## Licence and references

[MIT licence](LICENSE). Third-party dependencies and reference material retain
their own terms.

- Bauer and Koval, Comput. Phys. Commun. **174**, 396–421 (2006): Numerov TDSE.
- Tao and Scrinzi, New J. Phys. **14**, 013021 (2012): t-SURFF.
- Mosert and Bauer, Comput. Phys. Commun. **207**, 452–463 (2016): spectra.
- Morales, Bredtmann and Patchkovskii, J. Phys. B **49**, 245001 (2016): iSURF.
