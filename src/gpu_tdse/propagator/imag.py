"""Imaginary-time propagation note.

Imaginary-time propagation is implemented directly in each Propagator subclass
via the step_imag(u, dt) method (see Propagator ABC in base.py).

The find_initial_state() orchestrator in ground_state.py calls propagator.step_imag()
per step and handles per-step renormalisation. No separate wrapper class is needed.

Bauer-Koval 2006 §2.3: the imaginary-time substitution t → -i*t replaces
(-i*dt)^n with (-dt)^n, turning the polynomial series into a real decaying
series of ``exp(-tau H_0)``.

Cayley vs. polynomial ITP damping
---------------------------------
The Crank-Nicolson Cayley factor for ITP is
``|(1 - tau E / 2) / (1 + tau E / 2)|``, which approaches 1 as
``E -> infinity`` — i.e. grid-scale modes are damped only weakly.
Polynomial ITP propagators (Taylor / Arnoldi expansions of
``exp(-tau H_0)``) used to provide that decay; with those removed,
CN-BiCGSTAB ITP is the only available method and ``dtau`` must be small
enough that grid-scale modes are not the bottleneck.
"""
