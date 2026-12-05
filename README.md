# Modelfit-lab

**Fit, diagnose and compare parameter-inference and optimisation methods for stochastic simulation models.**

*Author: Maryam Karimian · March 2026*

Modelfit-lab takes any simulation model and its observed data, and then:

1. fits the free parameters with **seven methods**: Grid Search, **SBI** (Neural Posterior Estimation),
   **CMA-ES**, Differential Evolution, Nelder-Mead, Basin-Hopping and Bayesian Optimisation;
2. checks the quality of each result with **diagnostics**: convergence, search paths, identifiability
   profiles, and for SBI the posterior predictive check, **Simulation-Based Calibration**, **L-C2ST** and a
   **model-misspecification** check, each with a plain-language interpretation;
3. **compares the methods systematically**: parameter error, honestly re-evaluated goodness of fit,
   statistical test against the truth, runtime, simulator calls, ranks and the Pareto front;
4. renders everything into **one self-contained HTML report**, with the running time of every step.

The social-contagion **Drift-Diffusion Model (DDM)** is the worked example (`models/ddm/`). Any other
model plugs in by writing one small class with `simulate(params)` and `summary_stats(raw)`.

## Quick start

```bash
pip install -r requirements.txt

python -m modelfit_lab configs/toy_gaussian.yaml --quick   # smoke test (seconds)
python -m modelfit_lab configs/toy_gaussian.yaml           # toy example (minutes)
python -m modelfit_lab configs/ddm_2d.yaml --n-jobs 8      # DDM, 2 free parameters (hours)
```

The results go to `results/<run_name>/`. Open `report.html` there in a browser.

The same pipeline from Python or Jupyter:

```python
from modelfit_lab import Experiment
exp = Experiment("configs/ddm_2d.yaml")
exp.run_all()          # or step by step: prepare_observed, run_method('sbi'), run_diagnostics, compare, report
```

Notebooks: [`examples/quickstart_toy.ipynb`](examples/quickstart_toy.ipynb) ·
[`examples/DDM_example.ipynb`](examples/DDM_example.ipynb)

## Your own model in three steps

```python
# models/my_model/model.py
from modelfit_lab import BaseModel

class MyModel(BaseModel):
    default_params = {'alpha': 0.5, 'beta': 1.0}
    def simulate(self, params):        # one simulation -> raw output
        ...
    def summary_stats(self, raw):      # raw output -> 1-D vector (the objectives)
        ...
```

```yaml
# configs/my_model.yaml
model:
  class: models.my_model.MyModel
  free_params:
    alpha: {bounds: [0, 1], true: 0.3}
    beta:  {bounds: [0.1, 5], true: 2.0}
observed: {source: synthetic}
```

```bash
python -m modelfit_lab configs/my_model.yaml
```

## Documentation

The **[user manual](docs/MANUAL.md)** covers installation, concepts, how to plug in a model, every
config option, each method and diagnostic and how to read it, the comparison metrics, budgets and
running time, HPC use, and troubleshooting.

## Repository layout

| Folder | Content |
|---|---|
| `modelfit_lab/` | the toolkit (model-agnostic) |
| `models/ddm/`, `models/toy_gaussian/` | example models |
| `configs/` | run configurations (toy, DDM 2D, DDM 5D, DDM real data on HPC) |
| `examples/` | Jupyter notebooks |
| `hpc/` | SLURM job template |
| `tests/` | `python -m pytest tests -q` |
| `docs/` | user manual |

## Licence

Released under the [MIT License](LICENSE). Copyright (c) 2026 Maryam Karimian.
