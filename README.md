# A Pareto Front of Control Targets for the Learning Dynamics of Recurrent Neural Networks

[![arXiv:2612.06026](https://img.shields.io/badge/arXiv-2612.06026-b31b1b.svg)](https://arxiv.org/abs/2612.06026)

**Lorenzo Livi** and **Filippo Maria Bianchi**

*A Pareto Front of Control Targets for the Learning Dynamics of Recurrent Neural Networks*

**Version 1** · [Read the paper on arXiv](https://arxiv.org/abs/2612.06026)

---

## Overview

The experiments train gated recurrent networks on synthetic time series and
measure temporal reach, steerability, and the stability of the time-scale
spectrum. Each run generates its inputs from its configured seeds.

| Experiment | Launcher task |
| --- | --- |
| 1. Sensitivity decoupling | `decoupling` |
| 2. Acquisition and maintenance | `maintenance` |
| 3. Navigation of the reach–stability trade-off | `navigation` |

---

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

## Reproduce the manuscript from the saved runs

With the completed full runs under `results/`, execute the following command
in the pinned environment. It uses CPU and the Matplotlib Agg backend.

```bash
./plot_all.sh paper --verify-published
```

The command regenerates the 27 manuscript PNGs from the theoretical equations
and saved measurements. It also recomputes the seven numerical experimental
tables. Verification compares every PNG's SHA-256 digest and every table cell
at its printed precision with the released manuscript references. Missing
inputs, mismatches and unexpected figures produce a nonzero exit status.

| Output | Contents |
| --- | --- |
| `results/paper/figures/` | The figures used in the main text and appendices |
| `results/paper/experimental_tables.json` | Experimental tables in manuscript row and column order, keyed by LaTeX table label |
| `results/paper/analysis/front/front_contrasts.csv` | Adjacent rates, pointwise intervals and finite-window references for the empirical Pareto front |
| `results/paper/analysis/lyapunov.json` | Convergence, spectral adequacy, retention ratios and control comparisons in the validation and calibration samples |
| `results/paper/analysis/` | Navigation attainment, achieved contrasts, spectral and Fisher measurements, and tail-channel quadrature |
| `results/exp2_acquisition_maintenance_full/rnn/paper/` | Acquisition, maintenance and temporal-reach summaries with their underlying measurements |

Use `--results-dir PATH` for another results root. The full run archives are
excluded from Git. The commands below generate a new set of measurements.
For a new simulation, use `./plot_all.sh paper` to report its observed values.
The optional `--verify-published` check applies to replay of the original
archives in the reference rendering environment. The full simulations used
PyTorch 2.10.0 and CUDA 13.0. Hardware, numerical libraries and font rendering
can affect exact repetition.

## Full experiments

Use a fresh results directory and the full synthetic profiles. The launchers
check existing archives and previously used seed banks before training.

```bash
./rst.sh decoupling full --device cuda --foreground &&
./rst.sh maintenance full --device cuda --foreground
```

Experiment 1 uses all recorded neurons. When replaying the original archive,
the analysis verifies its registered subset calculation and recomputes the
all-neuron results under `exp1_decoupling_full/all_neurons/`. On a new run the
all-neuron results are native to `exp1_decoupling_full/`.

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

The appendix's nine-network Lyapunov calibration uses the saved development
checkpoints and a separate protocol:

```bash
X_NAV_STAGE=lyapunov_extension X_NAV_SOURCE=results/exp3_navigation_development_full/rnn \
  X_NAV_PROTOCOL=protocols/exp3/lyapunov_calibration.json \
  X_NAV_OUTPUT=results/exp3_navigation_lyapunov_calibration_full/rnn \
  X_NAV_EXECUTE=1 X_NAV_CPU_THREADS=4 ./rst.sh navigation full --device cpu --foreground
```

After the full experiments and the Lyapunov calibration have completed, run
`./plot_all.sh paper` to assemble the manuscript outputs. Use `./rst.sh --help`
and `./plot_all.sh --help` for individual experiment and diagnostic commands.

## Tests

Install the test runner with `python -m pip install pytest`, then run
`python -m pytest -o pythonpath=tests tests`.

See [CITATION.cff](CITATION.cff) for citation metadata and [LICENSE](LICENSE)
for the MIT license.
