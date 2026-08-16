"""Simulation process: experiment drivers dispatched by run.py.

Modules here write artifacts under results/<exp>_<profile>/<modality>/ and
never render figures (no matplotlib; enforced by tests/test_architecture.py).
Every figure must be derivable from the persisted artifacts alone.
"""
