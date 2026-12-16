"""Human-editable TOML run configuration for the gpu_tdse pipeline.

A single ``run.toml`` describes a full run (grid, laser, numerics, stages).
The translator forwards values as flags to the *unchanged* CLI entry points:

    gpu-tdse-config validate run.toml         # schema + unit check
    gpu-tdse-config flags run.toml propagate  # one stage's flag line
    gpu-tdse-config plan run.toml             # full bash pipeline to stdout
    scripts/run.sh run.toml                   # validate + plan + execute

Design notes
------------
* Config keys are argparse *dest* names (``Nr``, ``R_im``, ``bicgstab_tol``);
  the schema is introspected from the live CLI parsers, so a renamed flag
  fails loudly here instead of drifting silently.
* Lab units are first-class in the ``[laser]`` family: ``wavelength =
  "800 nm"``, ``intensity = "1e14 W/cm2"``, ``field = "50 MV/cm"``,
  ``frequency = "1 THz"``. Conversions prefer the CLI's native-unit flag
  (``--wavelength`` is nm-native, ``--intensity`` W/cm2-native, ...) and fall
  back to the atomic-unit flags (``--omega-au``, ``--E0-au``) otherwise.
"""

from gpu_tdse.config.schema import ConfigError, load_config
from gpu_tdse.config.emit import emit_stage_argv
from gpu_tdse.config.plan import build_plan

__all__ = ["ConfigError", "load_config", "emit_stage_argv", "build_plan"]
