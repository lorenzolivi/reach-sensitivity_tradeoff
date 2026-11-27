# The Reach–Sensitivity Trade-Off

Code accompanying *The Reach–Sensitivity Trade-Off in the Learning Dynamics of
Recurrent Neural Networks* by **Lorenzo Livi** and **Filippo Maria Bianchi**.

**arXiv link** — to be added

## Overview

The experiments train gated recurrent networks and measure the trade-off between
temporal reach, the ability to steer the learned dynamics, and the stability of
the time-scale spectrum.

| Experiment | Launcher task | Dataset |
| --- | --- | --- |
| 1. Sensitivity decoupling | `decoupling` | Synthetic and Electricity |
| 2. Acquisition and maintenance | `maintenance` | Synthetic and Electricity |
| 3. Navigation of the reach–stability trade-off | `navigation` | Synthetic |

## Setup

Use the Anaconda environment `torch-2.10-py311` with Python 3.11 and PyTorch
2.10.0. For a fresh environment, create it with
`conda create -n torch-2.10-py311 python=3.11 pip`. On the DGX, install the
CUDA-enabled PyTorch build for that machine before installing the requirements.

```bash
conda activate torch-2.10-py311
python -m pip install -r requirements.txt
```

Run commands from the repository root. Smoke checks and saved-data analysis run
on CPU. Full simulations are intended for CUDA.

## Smoke checks

```bash
./mac_smoke.sh exp1
./mac_smoke.sh exp2
./rst.sh navigation smoke
```

The first two commands run the synthetic CPU smoke tests and generate plots.
The navigation command previews the plan. To execute its development smoke run
and analyze the output, use:

```bash
X_NAV_STAGE=development ./rst.sh navigation smoke --device cpu
X_NAV_STAGE=development ./plot_all.sh navigation smoke
```

## Full simulations and figures

Run full simulations from a fresh checkout. Existing full runs reserve their
seed banks, including when you choose a different output directory. For the
synthetic experiments, run each pair in order:

```bash
./rst.sh decoupling full --device cuda --foreground
./plot_all.sh decoupling full

./rst.sh maintenance full --device cuda --foreground
./plot_all.sh maintenance full
```

For the Electricity experiments, prepare the dataset and run the
[decoupling](protocols/exp1/electricity_full.json) and
[maintenance](protocols/exp2/electricity_full.json) protocols:

```bash
python -m rstlib.core.real_data --download
./rst.sh all full --dataset electricity --device cuda --plan-only
./rst.sh all full --dataset electricity --device cuda --foreground
./plot_all.sh all full --dataset electricity
```

For a fresh navigation campaign, run development, pooled reach remeasurement, and
the fiber and precision follow-ups in order. Freeze the design with the
[reviewed requirements](rstlib/experiments/navigation_validation_requirements.json)
before running validation on fresh seeds:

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

Analyze a saved validation run and draw the empirical Pareto front:

```bash
X_NAV_STAGE=validation ./plot_all.sh navigation full
X_NAV_STAGE=pareto X_NAV_PARETO_PHASE=validation ./plot_all.sh navigation full
```

See `./rst.sh --help` and `./plot_all.sh --help` for launcher options. Generated
archives, figures, and logs are written under `results/` by default. Git ignores
`results/`, `data/`, and `latex/`.

## Repository layout

- `rst.sh` and `run.py` launch simulations.
- `plot_all.sh` and `plot.py` analyze saved runs and generate figures.
- `rstlib/` contains simulation, measurement, and analysis code.
- `protocols/` contains experiment declarations. `diagnostics/` contains supplementary checks.

Install the test runner with `python -m pip install pytest`, then run
`python -m pytest -o pythonpath=tests tests`.

See [CITATION.cff](CITATION.cff) for software citation metadata and
[LICENSE](LICENSE) for the MIT license.
