"""Analysis/plotting process: figure renderers dispatched by plot.py.

Modules here read ONLY persisted artifacts (CSV/JSON/npz under results/) and
never import experiment drivers or simulate (enforced by
tests/test_architecture.py). Changing a figure never requires rerunning an
experiment.
"""
