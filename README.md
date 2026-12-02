# The Reach–Sensitivity Trade-Off

Code accompanying *The Reach–Sensitivity Trade-Off in the Learning Dynamics of
Recurrent Neural Networks* by **Lorenzo Livi** and **Filippo Maria Bianchi**.

**Version 1** · **arXiv link** — to be added

The experiments train gated recurrent networks on synthetic time series and
measure temporal reach, steerability, and the stability of the time-scale
spectrum. Each run generates its inputs from its configured seeds.

| Experiment | Launcher task |
| --- | --- |
| 1. Sensitivity decoupling | `decoupling` |
| 2. Acquisition and maintenance | `maintenance` |
| 3. Navigation of the reach–stability trade-off | `navigation` |

## Setup

Use the Anaconda environment `torch-2.10-py311` with Python 3.11 and PyTorch
2.10.0. To create it, run `conda create -n torch-2.10-py311 python=3.11 pip`.
On the DGX, install the CUDA-enabled PyTorch build before installing the
requirements.

```bash
conda activate torch-2.10-py311
python -m pip install -r requirements.txt
```

Run commands from the repository root. Use CPU for smoke checks and saved-data
analysis, and CUDA for full simulations.

## Smoke checks

```bash
./rst.sh decoupling smoke --device cpu &&
./plot_all.sh decoupling smoke

./rst.sh maintenance smoke --device cpu &&
./plot_all.sh maintenance smoke

X_NAV_STAGE=development ./rst.sh navigation smoke --device cpu &&
X_NAV_STAGE=development ./plot_all.sh navigation smoke
```

Use `./rst.sh navigation smoke` to preview the Experiment 3 plan.

## Full experiments

Start from a fresh checkout. The launchers check for existing archives and
previously used seed banks before starting a full run.

```bash
./rst.sh decoupling full --device cuda --foreground &&
./plot_all.sh decoupling full

./rst.sh maintenance full --device cuda --foreground &&
./plot_all.sh maintenance full
```

For Experiment 1, the plotting command writes the all-neuron panels to
`results/exp1_decoupling_full/` for a new run. On the original archive it first
verifies the registered subset analysis, then writes the manuscript panels to
`results/exp1_decoupling_full/all_neurons/`.

To regenerate the Experiment 2 manuscript panels and their underlying tables
from the completed full run, use:

```bash
python -m rstlib.analysis.rnn_holding_manuscript \
  --run-dir results/exp2_acquisition_maintenance_full/rnn
```

The panels and tables are written to the run's `paper/` directory.

For Experiment 3, run development, pooled reach remeasurement, and the fiber
and precision follow-ups in order. Then freeze the design with the
[reviewed requirements](rstlib/experiments/navigation_validation_requirements.json)
and validate it on fresh seeds:

```bash
X_NAV_STAGE=development ./rst.sh navigation full --device cuda --foreground &&
X_NAV_STAGE=reach ./rst.sh navigation full --device cuda --foreground &&
X_NAV_STAGE=fiber ./rst.sh navigation full --device cuda --foreground &&
X_NAV_STAGE=precision ./rst.sh navigation full --device cuda --foreground &&
X_NAV_STAGE=freeze X_NAV_SET="navigation.development_dir=results/exp3_navigation_development_full/rnn navigation.requirements_file=rstlib/experiments/navigation_validation_requirements.json navigation.reviewed_requirements=true" \
  ./rst.sh navigation full --device cuda --foreground &&
X_NAV_STAGE=validation X_NAV_SET="navigation.frozen_file=results/exp3_navigation_freeze_full/rnn/frozen_navigation.json.gz" \
  ./rst.sh navigation full --device cuda --foreground
```

Full validation trains the registered bank, verifies or generates the development
calibration, and applies the same extended reach measurement at six controls on 24
paired seeds. The extended validation stage took about four days on the DGX.
If the registered bank is already complete, finish or resume the publication
measurements with:

```bash
python -m scripts.navigation_validation_workflow finish --results-root results --device cuda
```

## Rebuild navigation figures from saved runs

```bash
X_NAV_STAGE=validation ./plot_all.sh navigation full
```

To rebuild just the Pareto frontier and adjacent exchange rates, run:

```bash
X_NAV_STAGE=pareto X_NAV_PARETO_PHASE=validation ./plot_all.sh navigation full
```

The paired analysis and figures are under
`results/exp3_navigation_reach_validation_full/paired_analysis/`.
Set `X_NAV_PARETO_EXPORT=1` on the Pareto command to copy the verified PNGs to
`latex/figures/`. See the [frontier analysis specification](protocols/exp3/uniform_front_analysis.md)
for how the frontier and rates are computed. Set `X_NAV_REGISTERED_ONLY=1` on the
validation launcher to run or plot the registered bank alone.

For the validation spectra, run `python -m diagnostics.navigation_spectral_ccdf --phase validation`.
The validation and registered Pareto analyses
also produce the achieved-response, stability and Fisher measurements. Their
plotting routines produce combined diagnostic panels. The separate achieved
and Fisher panels and the revised Fisher-cap layout in the manuscript were
exported separately.

The appendix's nine-network Lyapunov calibration uses the saved development
checkpoints and a separate protocol:

```bash
X_NAV_STAGE=lyapunov_extension X_NAV_SOURCE=results/exp3_navigation_development_full/rnn \
  X_NAV_PROTOCOL=protocols/exp3/lyapunov_calibration.json \
  X_NAV_OUTPUT=results/exp3_navigation_lyapunov_calibration_full/rnn \
  X_NAV_EXECUTE=1 X_NAV_CPU_THREADS=4 ./rst.sh navigation full --device cpu --foreground &&
X_NAV_STAGE=lyapunov_extension X_NAV_SOURCE=results/exp3_navigation_lyapunov_calibration_full/rnn \
  ./plot_all.sh navigation full
```

## Outputs and tests

Results, figures, and logs are written under `results/` by default. Git ignores
`results/`, `data/`, and `latex/`. A fresh checkout generates its own results.
Replaying the published measurements exactly requires the original run archives.
The published full runs used PyTorch 2.10.0 with CUDA 13.0. Floating-point results
can vary across hardware and library builds. Use `./rst.sh --help` and
`./plot_all.sh --help` for launcher options.

Install the test runner with `python -m pip install pytest`, then run
`python -m pytest -o pythonpath=tests tests`.

See [CITATION.cff](CITATION.cff) for citation metadata and [LICENSE](LICENSE)
for the MIT license.
