"""
cmaes_runner.py
===============
CMA-ES (Covariance Matrix Adaptation Evolution Strategy) optimisation.

CMA-ES is a derivative-free, stochastic, population-based optimiser that is
well-suited to noisy, non-convex problems.  It keeps a multivariate Gaussian
over the parameter space and, every generation,
  1. samples a population of candidate parameter sets,
  2. evaluates the loss of each candidate,
  3. moves the mean and adapts the covariance towards the best candidates.
Because it learns the covariance, it also learns how parameters interact
(correlated parameters / curved valleys).

Implementation notes
--------------------
* The search runs in a NORMALISED space (every parameter scaled to [0, 1]),
  so `sigma0` means the same for every parameter whatever its units.
* With a noisy simulator the single best evaluation (`xbest`) is optimistic
  ("lucky" noise).  By default the final estimate is the mean of the search
  distribution (`xfavorite`), which averages over many evaluations and is
  more robust.  Set `estimate: best` to use `xbest` instead.
* The population of each generation can be simulated in parallel (n_jobs).

Settings (config: methods.cmaes)
--------------------------------
  sigma0    : initial step size in normalised units           (default 0.3)
  maxiter   : maximum number of generations                   (default 200)
  popsize   : candidates per generation (None = CMA default)  (default None)
  n_repeats : simulator repeats per evaluation                (default 4)
  tolx, tolfun : stopping tolerances                          (1e-4, 1e-6)
  estimate  : 'mean' (xfavorite) or 'best' (xbest)            (default 'mean')

Author : Maryam Karimian
Date   : March 2026
"""

import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..objectives import batch_loss
from ..utils import finish_figure
from ._common import build_result, finalise_result

LABEL = "CMA-ES"


def run_cmaes(model, observed_summary, results_dir, settings=None,
              true_params=None, loss='relative_mse', seed=42, n_jobs=1, show=None):
    try:
        import cma
    except ImportError:
        raise ImportError("Install CMA-ES:  pip install cma")

    settings    = settings or {}
    sigma0      = float(settings.get('sigma0', 0.3))
    maxiter     = int(settings.get('maxiter', 200))
    popsize     = settings.get('popsize', None)
    n_repeats   = int(settings.get('n_repeats', 4))
    estimate    = settings.get('estimate', 'mean')
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    lo, hi = model.lower_bounds, model.upper_bounds
    to_raw = lambda z: lo + np.clip(np.asarray(z, dtype=float), 0, 1) * (hi - lo)
    x0     = settings.get('x0', None)
    z0     = np.full(model.n_params, 0.5) if x0 is None else (np.asarray(x0) - lo) / (hi - lo)

    options = {
        'bounds':  [[0.0] * model.n_params, [1.0] * model.n_params],
        'maxiter': maxiter,
        'seed':    int(seed) if seed is not None else 0,
        'verbose': -9,                      # suppress CMA internal logging
        'tolx':    float(settings.get('tolx', 1e-4)),
        'tolfun':  float(settings.get('tolfun', 1e-6)),
    }
    if popsize is not None:
        options['popsize'] = int(popsize)

    print(f"Starting {LABEL} (maxiter={maxiter}, sigma0={sigma0}, "
          f"n_repeats={n_repeats}, n_jobs={n_jobs})...")
    t0 = time.time()
    es = cma.CMAEvolutionStrategy(z0.tolist(), sigma0, options)

    history_loss, history_params = [], []
    gen_best_loss, gen_mean      = [], []
    n_sims, generation           = 0, 0

    while not es.stop():
        solutions = es.ask()
        thetas    = np.array([to_raw(s) for s in solutions])
        fitness   = batch_loss(model, thetas, observed_summary, n_repeats=n_repeats, loss=loss,
                               n_jobs=n_jobs, seed=None if seed is None else seed + 10000 * generation)
        es.tell(solutions, fitness.tolist())

        n_sims += len(thetas) * n_repeats
        history_loss.extend(fitness.tolist())
        history_params.extend(list(thetas))
        gen_best_loss.append(float(fitness.min()))
        gen_mean.append(to_raw(es.result.xfavorite))
        generation += 1
        if generation % 10 == 0:
            print(f"  Generation {generation:4d}  best loss = {fitness.min():.6f}  "
                  f"sigma = {es.sigma:.4f}")

    if estimate == 'best':
        best_params = to_raw(es.result.xbest)
        best_loss   = float(es.result.fbest)
    else:
        best_params = to_raw(es.result.xfavorite)
        best_loss   = float(batch_loss(model, [best_params], observed_summary,
                                       n_repeats=n_repeats, loss=loss)[0])
        n_sims     += n_repeats
    runtime = time.time() - t0

    result = build_result('cmaes', LABEL, 'optimisation', best_params, best_loss,
                          history_loss, history_params, n_sims, runtime,
                          extra={'generations': generation, 'estimate': estimate,
                                 'stop_reason': str(dict(es.stop())),
                                 'xbest': to_raw(es.result.xbest),
                                 'fbest': float(es.result.fbest)})
    finalise_result(result, model, results_dir, true_params, show)
    result['figures'].append(
        _plot_generation_means(model, gen_mean, gen_best_loss, true_params,
                               results_dir / "cmaes_generation_mean.png", show))
    return result


def _plot_generation_means(model, gen_mean, gen_best_loss, true_params, path, show=None):
    """
    Mean of the CMA-ES search distribution per generation.

    HOW TO INTERPRET:
      Top panel: best loss of each generation.  Lower panels: the centre of
      the search distribution for each parameter.  Lines that settle on a
      value = the search has converged for that parameter; lines that keep
      wandering = the loss is flat in that direction (weak identifiability).
    """
    gm = np.asarray(gen_mean)
    n  = model.n_params
    fig, axes = plt.subplots(n + 1, 1, figsize=(9, 2.1 * (n + 1) + 0.6), sharex=True)
    axes[0].semilogy(gen_best_loss, color='steelblue')
    axes[0].set_ylabel("best loss")
    axes[0].grid(True, linestyle='--', alpha=0.4)
    for i, name in enumerate(model.param_names):
        ax = axes[i + 1]
        ax.plot(gm[:, i], color=plt.cm.tab10(i % 10), linewidth=1.6)
        if true_params is not None:
            ax.axhline(true_params[i], color='black', linestyle='--', linewidth=1.2)
        ax.set_ylim(model.lower_bounds[i], model.upper_bounds[i])
        ax.set_ylabel(name, fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.4)
    axes[-1].set_xlabel("Generation")
    fig.suptitle("CMA-ES — search-distribution mean per generation\n"
                 "Interpretation: stable lines = converged; black dashed = true value",
                 fontsize=11)
    plt.tight_layout()
    return finish_figure(fig, path, show)
