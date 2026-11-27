"""Compatibility entry for :mod:`rstlib.experiments.rnn_decoupling`.

Use ``rst.sh decoupling`` for new runs and ``plot_all.sh decoupling`` for saved
results. The historical CLI still runs simulation followed by its analysis.
"""
import sys

from rstlib.experiments import rnn_decoupling as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    # Preserve the imported API and patches to its globals for existing callers.
    sys.modules[__name__] = _implementation
