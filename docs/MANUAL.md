# Modelfit-lab — User Manual

*Author: Maryam Karimian · March 2026*

Modelfit-lab fits the free parameters of a **stochastic simulation model** to data with
several **inference and optimisation methods**. It then checks the quality of each result
with **diagnostics**, **compares the methods systematically** and renders everything into
**one HTML report**.

The social-contagion **Drift-Diffusion Model (DDM)** is the worked example. Nothing in the
toolkit is specific to the DDM, though: any model that maps parameters to summary statistics
can be plugged in by writing one small Python class.

---

## Contents

1. [What the toolkit does](#1-what-the-toolkit-does)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [Key concepts](#4-key-concepts)
5. [Plugging in your own model](#5-plugging-in-your-own-model)
6. [The configuration file](#6-the-configuration-file)
7. [The methods](#7-the-methods)
8. [Diagnostics and quality checks](#8-diagnostics-and-quality-checks)
9. [The systematic method comparison](#9-the-systematic-method-comparison)
10. [The output folder and the HTML report](#10-the-output-folder-and-the-html-report)
11. [Budgets, running time, parallel runs and HPC](#11-budgets-running-time-parallel-runs-and-hpc)
12. [Using the toolkit from Python / Jupyter](#12-using-the-toolkit-from-python--jupyter)
13. [Extending the toolkit](#13-extending-the-toolkit)
14. [Troubleshooting and FAQ](#14-troubleshooting-and-faq)
15. [Project structure](#15-project-structure)

---

## 1. What the toolkit does

```
 your model ──► observed data ──► 7 methods ──► diagnostics ──► comparison ──► report.html
 (simulator +    (synthetic or     grid search,    convergence,     accuracy,       everything,
  summary stats)  real)            SBI, CMA-ES,    PPC, SBC,        fit, cost,      with plain-
                                   DE, NM, BH, BO  L-C2ST, misspec. ranking         language
                                                   profiles                         interpretation
```

| Step | What happens |
|---|---|
| Observed data | Simulated with known "true" parameters (a **parameter-recovery** study), or loaded from real data. |
| Sanity check | Is the loss at the true parameters clearly lower than at random parameters? |
| Methods | Grid Search, SBI (Neural Posterior Estimation), CMA-ES, Differential Evolution, Nelder-Mead, Basin-Hopping and Bayesian Optimisation, all minimising the same loss (SBI estimates the posterior instead). |
| Diagnostics | Convergence and search-path plots for every optimiser; 1-D loss profiles (identifiability); for SBI: training curve, pairplot, posterior predictive check, recovery z-scores, **SBC**, **L-C2ST** and **misspecification** checks. |
| Comparison | Parameter errors, re-evaluated loss, statistical test against the truth, runtime, simulator calls, ranks, Pareto front, and a written verdict. |
| Report | `report.html`, one self-contained file with all tables, figures and interpretations. |

Every step **prints and stores its running time**.

---

## 2. Installation

Python ≥ 3.9 is required.

```bash
git clone https://github.com/MaryamKrm/Modelfit-lab.git
cd Modelfit-lab
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` installs everything: `sbi` and `torch` for SBI, `cma` for CMA-ES,
`scikit-optimize` for Bayesian optimisation, and `networkx`/`openpyxl`/`tables` for the
graph-based DDM. A method whose package is missing fails with a clear message, and the other
methods still run.

Check the installation (about 1 minute):

```bash
python -m pytest tests -q
```

---

## 3. Quick start

All commands are run from the project root.

```bash
# 1) Smoke test on the toy model (seconds): checks that the whole pipeline works
python -m modelfit_lab configs/toy_gaussian.yaml --quick

# 2) Full toy example (a few minutes)
python -m modelfit_lab configs/toy_gaussian.yaml

# 3) The DDM example: 2-parameter recovery (hours; use parallel processes)
python -m modelfit_lab configs/ddm_2d.yaml --n-jobs 8

# Only some methods / no diagnostics / another run name
python -m modelfit_lab configs/ddm_2d.yaml --methods cmaes,sbi --run-name ddm_2d_test
python -m modelfit_lab configs/ddm_2d.yaml --no-diagnostics
```

Open `results/<run_name>/report.html` in a browser when the run has finished.

For an interactive, step-by-step version with explanations, open
`examples/DDM_example.ipynb` (DDM) or `examples/quickstart_toy.ipynb` (toy model).

> `--quick` uses tiny budgets. It only shows that the pipeline runs; **its numbers are
> meaningless**.

---

## 4. Key concepts

**Model.** A Python class with a simulator `simulate(params) -> raw output` and a function
`summary_stats(raw) -> vector`. The summary vector is what the methods try to reproduce.
For the DDM, the objectives are **conformity and response time**, each summarised by
mean, std and the 10/25/50/75/90 % quantiles, which gives 14 statistics.

**Free and fixed parameters.** The config chooses which parameters are fitted (the free
ones, each with lower and upper bounds) and which keep a fixed value. The same model class
can therefore be used for a 2-D or a 5-D fit without changing any code. The bounds act as
the search box for the optimisers and as the uniform prior for SBI.

**Observed data.**
* `synthetic`: the data are simulated with the `true:` values from the config. Every method
  can then be scored on how well it **recovers** the known parameters. This is how a method
  is validated before it is trusted on real data.
* `file` or `function`: real data. The true parameters are unknown, so methods are compared
  on how well they fit and on what they cost.

**Loss (objective).** The distance between simulated and observed summary statistics.
The default `relative_mse` is `mean(((sim − obs)/|obs|)²)`, which puts statistics with
different units (% and seconds) on a common scale. Every optimiser and the grid search
minimise the same loss.

**Noise and repeats.** A stochastic simulator returns different outputs for the same
parameters. Each method has an `n_repeats` setting: the loss is averaged over that many
independent simulator calls, which reduces noise but costs proportionally more. One
simulator call may itself already average over many trials (the DDM averages over
participants × trials).

**Seeds.** One `seed` in the config makes the whole run reproducible. Each step gets its
own seed derived from it, and batch simulations give identical results whatever `n_jobs` is.

---

## 5. Plugging in your own model

### Step 1: write the model class

Create `models/my_model/model.py` (copy `models/toy_gaussian/model.py` as a template):

```python
import numpy as np
from modelfit_lab import BaseModel


class MyModel(BaseModel):
    name           = "My model"
    # EVERY parameter the simulator needs, with a default value
    default_params = {'alpha': 0.5, 'beta': 1.0, 'n_trials': 500}
    # optional: labels and groups used in plots
    stat_names     = ['mean RT', 'sd RT', 'accuracy']
    stat_groups    = {'Response time (s)': slice(0, 2), 'Accuracy': slice(2, 3)}

    def simulate(self, params: dict):
        """Run the simulator ONCE for a complete parameter dict -> raw output."""
        ...                                   # your simulation code
        return {'rt': rt_array, 'correct': correct_array}

    def summary_stats(self, raw) -> np.ndarray:
        """Raw output -> 1-D vector of summary statistics (the objectives)."""
        return np.array([raw['rt'].mean(), raw['rt'].std(), raw['correct'].mean()])

    # optional: exploratory plot of the observed data
    # def plot_data(self, raw, results_dir, show=None): ...
```

Add `models/my_model/__init__.py` containing `from .model import MyModel`.

**Rules:**
* Use NumPy's global RNG (`np.random.…`) or Python's `random` inside `simulate`. The
  toolkit seeds both before each simulation, which makes runs reproducible and parallel-safe.
* `summary_stats` must always return a vector of the **same length**. If a simulation
  fails, return NaNs: such simulations are dropped from SBI training and count as very
  bad fits for the optimisers.
* Choose summary statistics that **change when the parameters change**. Uninformative
  statistics make every method fail, and the loss profiles (§8) will show it.
* The model must be importable and picklable (a plain class at module level) so that
  `n_jobs > 1` works.

### Step 2: write a config

Copy `configs/toy_gaussian.yaml` to `configs/my_model.yaml` and edit it:

```yaml
run_name: my_model_recovery
model:
  class: models.my_model.MyModel
  free_params:
    alpha: {bounds: [0.0, 1.0], true: 0.3}
    beta:  {bounds: [0.1, 5.0], true: 2.0}
  fixed_params:
    n_trials: 500
observed:
  source: synthetic
```

### Step 3: run

```bash
python -m modelfit_lab configs/my_model.yaml --quick     # does everything run?
python -m modelfit_lab configs/my_model.yaml             # the real run
```

### Step 4: fit real data

Remove the `true:` values and point `observed` at your data:

```yaml
observed:
  source: file
  path: data/my_observed_summary.npy     # or .csv / .txt: the summary vector
```

or let a function compute the summary from raw data:

```yaml
observed:
  source: function
  function: models.my_model.data.load_observed     # f(model, **kwargs) -> vector
  kwargs: {path: data/raw_data.xlsx}               #  (or -> (vector, raw) for a data plot)
```

`models/ddm/experiment_model.py::load_experiment_summary` is a complete example.

---

## 6. The configuration file

Anything that is not set falls back to the defaults in `modelfit_lab/config.py`.
Relative paths are resolved against `base_dir`, which defaults to the parent of the folder
containing the YAML file, i.e. the project root for `configs/*.yaml`.

### General

| Key | Default | Meaning |
|---|---|---|
| `run_name` | `run` | Name of the output folder `results/<run_name>/` |
| `results_dir` | `results` | Parent folder of all runs |
| `base_dir` | (config's parent folder) | Root for relative paths and for importing `models.*` |
| `seed` | `42` | Master random seed (`null` = not reproducible) |
| `n_jobs` | `1` | Parallel simulator processes (joblib); `-1` = all cores |
| `show_plots` | `auto` | `auto` = show inline in Jupyter, only save in scripts |
| `fail_fast` | `false` | `true` = stop at the first failing step; otherwise it is reported and skipped |

### `model`

| Key | Meaning |
|---|---|
| `class` | Dotted import path of the model class, e.g. `models.ddm.DDMModel` |
| `free_params` | `name: {bounds: [lo, hi], true: value}`; `true` is only needed for synthetic data. Shorthand: `name: [lo, hi]` |
| `fixed_params` | `name: value`, overriding the model's `default_params` |
| `init_kwargs` | Extra keyword arguments for the model constructor |

### `observed`

| Key | Meaning |
|---|---|
| `source` | `synthetic` (simulate at the true values), `file`, or `function` |
| `path` | For `file`: `.npy`, `.csv` or `.txt` file holding the summary vector |
| `function`, `kwargs` | For `function`: dotted path of `f(model, **kwargs)` |

### `objective`

`loss`: `relative_mse` (default), `mse` or `mae` (relative absolute error).

### `methods.<name>`

Every method has `enabled: true/false`. The other settings are described in §7.

### `diagnostics.<name>`, `comparison`, `report`

Described in §8–§10.

---

## 7. The methods

All optimisers search inside the bounds. CMA-ES, Nelder-Mead and Basin-Hopping work in a
**normalised space** (each parameter scaled to [0, 1]), so step sizes mean the same for
parameters with very different ranges. Every method returns the same kind of result (point
estimate, loss, history, runtime and number of simulator calls) and produces at least a
convergence plot, an estimated-vs-true bar chart, parameter trajectories and a search-path
plot.

### Grid Search (`grid_search`)
Evaluates the loss on a regular grid. It is the most transparent method because it shows the
whole loss landscape, but it costs `n_points ** n_params` evaluations, so use it for 1–3
parameters only. Figure: **a coloured grid of the tested parameter values, where the colour
of each block is the loss**. With more than 2 parameters, each panel shows the lowest loss
over the other parameters.
Settings: `n_points` (15; an integer or a list per parameter), `n_repeats` (4).

### SBI, Neural Posterior Estimation (`sbi`)
Simulates `num_simulations` (θ, x) pairs from the prior, trains a neural density estimator
q(θ | x), and evaluates it at the observed data. It returns a **full posterior**: a point
estimate (posterior mean or median), credible intervals and parameter correlations.
Once trained, new data sets cost no new simulations ("amortised" inference).
Settings: `num_simulations` (10000), `batch_size` (1000, the checkpoint unit),
`density_estimator` (`maf` \| `nsf` \| `mdn` \| `made`), `training_batch_size` (200),
`n_samples` (20000; many samples give smooth, high-quality pairplots),
`point_estimate` (`mean` \| `median`), `n_repeats_loss` (4), `resume` (true).
Figures: training curve, pairplot (high resolution), marginals with the prior, 95 % CI and
true value, posterior correlation.

### CMA-ES (`cmaes`)
An evolution strategy that adapts a Gaussian search distribution, including its covariance,
so it learns which parameter combinations work together. It is robust to noise and is a
strong default for noisy simulators. Each generation's candidates are simulated in parallel
when `n_jobs > 1`.
Settings: `sigma0` (0.3, in normalised units), `maxiter` (200), `popsize` (null = CMA
default), `n_repeats` (4), `tolx`, `tolfun`, `estimate` (`mean` = centre of the search
distribution, which is more robust to noise than the single luckiest point; or `best`).

### Differential Evolution (`differential_evolution`)
A population-based global search: new candidates are built by adding scaled differences
between existing solutions. It is robust and easy to tune.
Settings: `maxiter` (100), `popsize` (10 × n_params individuals), `mutation`
([0.5, 1.0]), `recombination` (0.7), `tol`, `n_repeats` (1), `polish` (false; gradient
polishing is meaningless on a noisy loss).

### Nelder-Mead (`nelder_mead`)
A local simplex method. It is fast but sensitive to noise and to the starting point, so
several starts are used: the first from the centre of the box, the others random.
Settings: `maxiter` (300), `n_starts` (3), `x0` (null), `xatol`, `fatol`, `n_repeats` (2).

### Basin-Hopping (`basin_hopping`)
Random jumps followed by a local minimisation, accepted with a Metropolis rule.
Settings: `niter` (30), `stepsize` (0.15, normalised), `local_method` (`Nelder-Mead`;
gradient-based local methods are not suitable for noisy losses), `local_maxiter` (40),
`T` (1.0), `n_repeats` (2).

### Bayesian Optimisation (`bayesian_optimisation`)
A Gaussian-Process surrogate of the loss combined with an Expected-Improvement acquisition
function. It needs the fewest simulator calls but assumes a fairly smooth loss.
`noise: gaussian` lets the GP estimate the simulator noise. The default estimate is the
minimum of the GP mean (`estimate: gp_minimum`), which is more robust than the
best observed point.
Settings: `n_calls` (80), `n_initial_points` (15), `acq_func` (`EI`), `noise`,
`n_repeats` (2), `estimate`.
Extra figure: partial-dependence plot of the surrogate.

### Which method when?

| Situation | Good choice |
|---|---|
| You need uncertainty (credible intervals), or many data sets | **SBI** |
| A noisy simulator, and a best single estimate is enough | **CMA-ES**, **Differential Evolution** |
| Very slow simulator, few calls affordable | **Bayesian Optimisation** |
| 1–2 parameters, and you want to *see* the landscape | **Grid Search** |
| Refining a known good solution | **Nelder-Mead** |

---

## 8. Diagnostics and quality checks

Each diagnostic writes figures, a JSON file with its numbers, and a **plain-language
interpretation**, which is printed and also shown in the report. Every figure's
documentation contains a *HOW TO INTERPRET* section, and these texts are also used as
captions in the report.

### For every method
* **Convergence**: best loss so far against evaluations. A plateau means the method has
  converged (or is stuck).
* **Parameter trajectories**: lines that settle on a value indicate a well-identified
  parameter.
* **Search path**: where the method spent its evaluations. A long low-loss valley reveals a
  trade-off between two parameters.

### Loss profiles: identifiability (`loss_profiles`)
Each parameter is varied over its range while the others stay at the true values (or at
the best estimate when the truth is unknown). A **sharp minimum** means the parameter is
identifiable; a **flat** profile means no method can recover it, and large errors are then
not the method's fault. The interpretation reports the depth of each minimum relative to the
noise.
Settings: `n_points` (15), `n_repeats` (4).

### SBI: posterior predictive check (`posterior_predictive`)
Simulates data from `n_pp` posterior samples. The observed statistics should lie inside the
5–95 % band. A residual plot shows which statistics are missed (|z| > 2).

### SBI: recovery z-score and contraction (`recovery`, synthetic data only)
z = (posterior mean − true) / posterior sd: |z| < 2 is good recovery.
Contraction = 1 − posterior variance / prior variance: close to 1 means the data are very
informative. A high contraction with a large |z| means the posterior is **over-confident
and wrong**.

### SBI: Simulation-Based Calibration (`sbc`)
SBC asks: *if the model were true, would the posterior's uncertainty be right on average?*
For `num_sbc_samples` held-out (θ, x) pairs, it ranks the true θ among
`num_posterior_samples` posterior draws. For a calibrated posterior the ranks are
**uniform**, i.e. the histogram is flat.

| Rank histogram | Meaning |
|---|---|
| flat, inside the grey band | well calibrated |
| piled up on the right | true values usually larger: the posterior **under-estimates** |
| piled up on the left | the posterior **over-estimates** |
| U-shape | posterior too **narrow** (over-confident) |
| hill / ∩-shape | posterior too **wide** (under-confident) |

The interpretation gives, per parameter, the KS p-value (> 0.05 is good), the C2ST accuracy
on ranks (≈ 0.5 is good), and whether bias or a wrong width was detected.

### SBI: Local Classifier Two-Sample Test (`lc2st`)
SBC is a *global*, averaged check. L-C2ST checks the posterior **at the observed data
x_o**. A classifier tries to tell apart parameters drawn from the estimated posterior from
parameters that truly produced similar data. If it cannot (p > α), the posterior is locally
correct. If it can (p < α), the posterior is locally biased, too narrow or wide, or wrongly
shaped. In the P-P plot, the red curve should stay inside the grey band. One failed local
test does not mean SBI failed everywhere: x_o may be a hard case.
Settings: `num_cal` (1000 held-out simulations), `n_eval` (2000), `alpha` (0.05),
`num_trials_null` (100), `classifier` (`mlp`).

SBC and L-C2ST share one set of **held-out simulations**, which is cached in
`sbi/checkpoints/holdout.pt`.

### SBI: model misspecification (`misspecification`)
*Is the check necessary?* The toolkit decides automatically and says why:
* **Synthetic data**: not strictly necessary, because the data come from the same
  simulator, with parameters inside the prior, that trained SBI, so the model is correctly
  specified by construction. The check is still run as a sanity check.
* **Real data**: **necessary**. Neural posteriors can be confidently wrong for data unlike
  anything seen in training, for example human behaviour involving processes the model does
  not contain.

Two tests are run: (a) an **MMD test** (from `sbi`) between x_o and simulated data, where
p < α means x_o is an outlier; and (b) the **percentile of each observed statistic** among
all prior simulations, where a statistic outside the central 99 % cannot be produced by any
parameter in the prior. If either test flags x_o, revise the model, the prior bounds or the
summary statistics before trusting the posterior.

---

## 9. The systematic method comparison

The comparison (`comparison/`) evaluates all methods on the same footing.

| Metric | Meaning |
|---|---|
| `|err|` per parameter | absolute error vs. the true value (synthetic data) |
| **NMAE** | mean of the absolute errors divided by each parameter's range. 0 is perfect; about 0.33 is no better than a random guess |
| NRMSE | root-mean-square of the normalised errors (punishes single large errors) |
| Reported loss | the loss the method itself reported. **Optimistic** on noisy simulators (the "winner's curse") |
| **Re-eval loss** | loss at the estimate re-computed with `n_reeval` **fresh** simulations: the honest, comparable goodness of fit |
| **Fit ≈ reference** | Mann–Whitney test of the re-evaluated losses against those at the true parameters (or at the best method for real data). *yes* = statistically as good as the truth |
| True in 95 % CI | SBI only: how many true values lie inside the credible intervals |
| Runtime, Simulator calls | cost |
| Accuracy rank, Speed rank | ranks (1 = best); the accuracy rank combines NMAE and the re-evaluated loss |

Figures: **C1** estimates vs. truth (with SBI's 95 % CI) · **C2** convergence against
simulator calls · **C3** runtime and simulator calls · **C4** predicted vs. observed
statistics · **C5** error heat-map and NMAE · **C6** re-evaluated loss box plots with the
truth's noise floor · **C7** accuracy vs. cost (Pareto front) · **C8** rank heat-map.

A written **verdict** names the most accurate method, the fastest one, the methods that fit
as well as the truth, those that are significantly worse, and the Pareto-optimal
(accuracy/cost) methods.

Settings: `comparison.n_reeval` (20).

---

## 10. The output folder and the HTML report

```
results/<run_name>/
├── report.html               ← open this
├── config_used.yaml          the exact (merged) configuration
├── observed/                 observed summary (.npy/.json) + data plot
├── grid_search/ cmaes/ differential_evolution/ nelder_mead/ basin_hopping/ bayesian_optimisation/
│     <method>_result.json/.txt, convergence, final params, trajectories, search path
├── sbi/                      posterior summary, samples, all SBI figures and checks
│   └── checkpoints/          training batches, trained posterior, hold-out set
├── diagnostics/              loss profiles + JSON of every diagnostic
└── comparison/               comparison_table.csv, comparison.json, C1–C8 figures
```

The report contains: 1. set-up (model, free and fixed parameters, observed statistics),
2. verdict, 3. comparison table and figures, 4. results per method, 5. all diagnostics with
interpretations, 6. running times, 7. the configuration used. With
`report.embed_images: true` (the default) the images are embedded, so the report is
**one file** that can be e-mailed or archived.

The `results/` folder is ignored by git.

---

## 11. Budgets, running time, parallel runs and HPC

**Cost ≈ number of simulator calls × time per call.** One DDM call (10 participants × 20
trials) takes about 1–3 s on a laptop. With the budgets in `configs/ddm_2d.yaml`:

| Step | Simulator calls (approx.) |
|---|---|
| Grid search 15 × 15 × 8 repeats | 1 800 |
| SBI training | 10 000 |
| SBC + L-C2ST hold-out | 1 000 |
| Posterior predictive | 300 |
| CMA-ES (≤ 300 generations × 6 × 8) | ≤ 14 400 (usually stops earlier) |
| DE, NM, BH, BO | a few thousand together |

That is several hours on one core. Therefore:

* Use **`--n-jobs N`** (or `n_jobs:` in the config). Grid search, SBI training, the
  CMA-ES population, the hold-out set, posterior predictive, profiles and re-evaluation are
  all simulated in parallel. Results do not depend on `n_jobs`.
* Check the pipeline first with **`--quick`**.
* On a cluster, use `hpc/run_experiment.sh` (SLURM template):
  `sbatch hpc/run_experiment.sh configs/ddm_2d.yaml`.
* **Checkpoint / resume (SBI):** training simulations are saved in batches; the trained
  posterior and the hold-out set are saved too. If a job is killed, resubmit it unchanged
  and finished work is re-used. Checkpoints made with a different model, prior or budget are
  refused with a clear message: change `run_name`, delete the folder, or set
  `methods.sbi.resume: false`.

**How large should the budgets be?** Increase a budget until the results stop changing:
* `n_repeats`: until the convergence curves are smooth and the re-evaluated loss at the
  estimate is close to the reported loss.
* SBI `num_simulations`: until the SBC and L-C2ST checks pass and the validation loss in the
  training curve has flattened. As a rule of thumb, 5–10 k for 2 parameters and ≥ 30 k for 5.
* `num_sbc_samples` ≥ 200 (the `sbi` authors recommend several hundred), and `num_cal`
  ≈ 10 % of the training budget.

---

## 12. Using the toolkit from Python / Jupyter

```python
from modelfit_lab import Experiment

exp = Experiment("configs/ddm_2d.yaml", overrides={'n_jobs': 8})   # quick=True for a smoke test

exp.prepare_observed()            # synthetic data + EDA plot
exp.sanity_check()
exp.run_method('grid_search')     # any subset, in any order
exp.run_method('sbi')
exp.run_method('cmaes', maxiter=100)        # override settings for this call
exp.run_methods(['differential_evolution', 'nelder_mead'])
exp.run_diagnostics()             # profiles + all SBI checks
exp.compare()                     # table: exp.comparison['table']
exp.report()                      # -> results/ddm_2d/report.html

exp.run_all()                     # or all of the above in one call
exp.runtime_table()               # running time of every step
```

In Jupyter the figures are shown inline **and** saved. Results are kept in
`exp.results[<method>]`, `exp.diagnostics[<name>]` and `exp.comparison`.

The building blocks can also be used directly, e.g.
`modelfit_lab.methods.run_cmaes(model, observed, results_dir, settings)` or
`modelfit_lab.make_objective(model, observed, n_repeats=4)`.

---

## 13. Extending the toolkit

**A new method.** Write `run_mymethod(model, observed_summary, results_dir, settings=None,
true_params=None, loss='relative_mse', seed=42, n_jobs=1, show=None)`. It should return the
standard result dict built with `methods._common.build_result` (and `finalise_result` for
the standard plots). Then register it in `modelfit_lab/methods/__init__.py` (`METHODS`,
`METHOD_LABELS`) and in `config.ALL_METHODS` / `DEFAULT_CONFIG`. The comparison and the
report pick it up automatically.

**A new loss.** Add a function `f(sim, obs) -> float` to `objectives.LOSSES`.

**A new diagnostic.** Return `{'name', 'metrics', 'interpretation', 'figures', 'runtime'}`
and call it from `Experiment.run_diagnostics`. The report shows it automatically.

---

## 14. Troubleshooting and FAQ

**"Method X FAILED" but the run continued.** The other steps are not affected. The error is
listed at the end of the run and in `exp.errors`. Set `fail_fast: true` to stop
immediately while debugging.

**`ImportError: Install cma / scikit-optimize / sbi`.** Install the package, or disable the
method in the config.

**All methods give poor estimates for one parameter.** Look at the loss profiles and the
grid heat-map. If the profile is flat, the parameter is not identifiable from the chosen
summary statistics. Add informative statistics, fix the parameter, or accept the
uncertainty that SBI reports.

**Reported loss much lower than re-evaluated loss.** The method was "lucky" with noise.
Increase `n_repeats`.

**SBC shows a U-shape (over-confident).** Use more training simulations, try
`density_estimator: nsf`, or check the summary statistics for NaNs or outliers.

**L-C2ST rejects but SBC passes.** The posterior is fine on average but not at this
particular observation, which is often near a bound or in a weakly identifiable region.
Use more simulations, or interpret that posterior with care.

**Misspecification detected on real data.** The model cannot produce data like the
observed data. Check the prior bounds (is the best fit at a bound?), the summary
statistics, and the model itself.

**Different results with `n_jobs`?** They should be identical. If they are not, your
simulator probably uses its own RNG object (`np.random.default_rng()` without a seed).
Use the global `np.random` functions or seed your RNG from them.

**`n_jobs > 1` fails on Windows / in Jupyter.** The model class must be importable from
a file (not defined in a notebook cell). Put it in `models/...`.

**YAML: `true: 0.3` turns into something strange.** YAML reads the *key* `true` as a
boolean. The toolkit accepts this, but do not quote the value as a string.

---

## 15. Project structure

```
Modelfit-lab/
├── modelfit_lab/                  the toolkit (model-agnostic)
│   ├── model.py                   BaseModel interface
│   ├── config.py                  defaults, YAML loading, quick mode
│   ├── experiment.py              Experiment: runs the pipeline
│   ├── objectives.py              losses, objective factory, re-evaluation
│   ├── methods/                   grid search, SBI, CMA-ES, DE, NM, BH, BO
│   ├── diagnostics/               plots, PPC, SBC, L-C2ST, misspecification, profiles
│   ├── compare.py                 systematic comparison
│   ├── report.py                  HTML report
│   └── __main__.py                command line
├── models/
│   ├── ddm/                       the DDM example (simulator, wrappers, original model)
│   └── toy_gaussian/              minimal template model
├── configs/                       toy_gaussian, ddm_2d, ddm_5d, ddm_experiment_hpc
├── examples/                      DDM_example.ipynb, quickstart_toy.ipynb
├── hpc/run_experiment.sh          SLURM template
├── tests/                         pytest suite (toy model)
└── docs/MANUAL.md                 this manual
```
