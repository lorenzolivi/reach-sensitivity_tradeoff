"""rstlib: library for the reach--sensitivity trade-off validation.

Role-based layout mirroring the two-process contract:

    core/         shared theory + statistics + I/O (leaf layer, no figures)
    experiments/  simulation drivers (run.py dispatch; write results/)
    analysis/     plotting/analysis (plot.py dispatch; read results/ only)
    quarantine/   quarantined forced-spectrum tooling (no dispatch entry)
    profiles.py   smoke/full experiment configurations (preregistered values)

The split is enforced by tests/test_architecture.py.
"""
