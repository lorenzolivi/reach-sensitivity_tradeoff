"""Backward-compatible import shim.

The scaffold used to call the closed-form beta curves an "SDE reference".
That name was too strong: the current code is a reduced-theory reference, not
an SDE solver and not yet a Phi/IFT implementation.
"""

from core.reduced_reference import kappa_alpha, metrics_for_beta, reference_front
