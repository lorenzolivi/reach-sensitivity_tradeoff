# Fisher-Scaling Diagnostic

This independent diagnostic checks the canonical-density and tail-envelope
calculations supporting the manuscript's Fisher-scaling bracket
`gamma in [2, 3]`. It is separate from the main experimental-validation grid.

From the project root, run:

```bash
python -m diagnostics.fisher_scaling.run
```

The command updates the artifacts in this directory:

- `fisher_scaling_curves.csv`: numerically evaluated tail-score moments;
- `fisher_scaling_fits.csv`: fitted and predicted exponents;
- `summary.json`: configuration, convergence errors, and scope statement;
- `fisher_scaling_diagnostic.png`: 600-dpi two-panel summary figure.

For `a < 1`, the evaluated quantity is a tail-envelope score moment rather
than the Fisher information of a standalone normalized density. The diagnostic
therefore verifies the appendix calculation but does not estimate the exponent
of the full stationary log-rate family.
