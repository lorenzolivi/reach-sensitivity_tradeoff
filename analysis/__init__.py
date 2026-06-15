"""Analysis + plotting stage.

Deliberately separate from data generation: the modules here only *read*
results/<experiment>/<profile>/ artifacts (CSV + summary.json) and render
figures. They never run an experiment. Generation (run.py) is standard-library
only and portable (DGX); analysis requires matplotlib and runs locally.
"""
