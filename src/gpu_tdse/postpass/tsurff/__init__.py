"""t-SURFF spectral assembly post-pass.

Builds the complex partial-wave amplitudes a_{l,m}(k) from the surface
recorder buffer via the scheme-1 directional integral (Mosert-Bauer 2016
Eqs. 16, 26-29 / Qprop ``expansion-scheme=1``) projected onto Y_{l,m}.

Volkov phase convention (locked, must match i-SURFV):

    Phi(t, k, theta) = k^2/2 * t + k * cos(theta) * alpha(t)

where alpha(t) = +integral_0^t A(t') dt'. No A^2/2 term — the k-independent
global phase is absorbed into the Volkov-state normalisation (Mosert-Bauer
convention). The ``cos(theta)`` factor is the directional weight in the
velocity-gauge Volkov state; it is integrated out numerically by the
angular projection in :func:`tsurff_amplitude_scheme1`.

The primary output is the complex a_lm(k) array saved to
``tsurff_amplitude.npy`` — the angle-independent partial-wave amplitudes
that :mod:`gpu_tdse.postpass.pmd` reconstructs into chi via
``chi = sum_l a_l Y_{l,m}``. The derived PES dP/dE is also written for
convenience but is not the canonical artifact — i-SURFV adds a complex
delta-a to a_lm before squaring.

Reference: Mosert-Bauer 2016 Eqs. 16, 26-29, 30, 35. The directional
(theta-dependent) integral must be used — a scalar-phase closed form that
keeps only the cos(theta)=+1 slice introduces spurious front/back PMD
asymmetry.
"""


from gpu_tdse.postpass.tsurff.linear import (  # noqa: F401
    _resolve_scheme1_theta_batch,
    _resolve_xp,
    alpha_of_t,
    half_hanning,
    tsurff_amplitude_scheme1,
)
from gpu_tdse.postpass.tsurff.clebsch import (  # noqa: F401
    _tsurff_b_lm,
    _tsurff_b_lm_vec,
    _tsurff_d_lm,
    _tsurff_d_lm_vec,
)
from gpu_tdse.postpass.tsurff.elliptical import (  # noqa: F401
    _elliptical_Y_full,
    _elliptical_channel_maps,
    _elliptical_scheme1_assemble,
    tsurff_amplitude_elliptical_scheme1,
)
from gpu_tdse.postpass.tsurff.pes import (  # noqa: F401
    pes_from_amplitude,
    post_window_volkov_phase,
)

