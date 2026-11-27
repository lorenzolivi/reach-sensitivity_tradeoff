"""Compatibility entry point for the main Experiment 3 Pareto-front figure.

The artifact-only renderer now lives with the regular plotting code. Existing
saved local-exchange tables remain valid inputs; numerical estimates are not
changed by this presentation command.
"""
from rstlib.analysis.navigation_front_figure import (
    _coordinate, _display_coordinate, _number, _resolved_boundary, _status,
    _true, main, prepare_display, render,
)


if __name__ == "__main__":
    main()
