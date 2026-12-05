"""
bayes_opt.py
============
Bayesian Optimisation (BO) with a Gaussian-Process surrogate (scikit-optimize).

BO builds a cheap probabilistic model (surrogate) of the loss surface from
the evaluations made so far, and uses an ACQUISITION function (Expected
Improvement) to choose the next parameter set — balancing
  * exploration  (regions where the surrogate is uncertain) and
  * exploitation (regions where the surrogate predicts a low loss).
It needs few simulator calls, which makes it attractive for slow simulators,
but it assumes the loss is fairly smooth and can be confused by strong noise.

Implementation notes
--------------------
* noise='gaussian' lets the GP ESTIMATE the noise level of the stochastic
  simulator instead of assuming an (almost) noise-free objective.
* With noise, the lowest observed loss is "lucky".  By default the final
  estimate is the minimum of the GP MEAN (skopt.expected_minimum), which
  smooths over the noise.  Set `estimate: best_observed` to change this.

Settings (config: methods.bayesian_optimisation)
------------------------------------------------
  n_calls (80), n_initial_points (15), acq_func ('EI'), noise ('gaussian'),
  n_repeats (2), estimate ('gp_minimum' | 'best_observed')

Author : Maryam Karimian
Date   : March 2026
"""

import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..objectives import make_objective
from ..utils import finish_figure
from ._common import build_result, finalise_result

LABEL = "Bayesian Optimisation"


def run_bayesian_optimisation(model, observed_summary, results_dir, settings=None,
                              true_params=None, loss='relative_mse', seed=42,
                              n_jobs=1, show=None):
    try:
        from skopt import gp_minimize
        from skopt.space import Real
        from skopt.utils import expected_minimum
    except ImportError:
        raise ImportError("Install scikit-optimize:  pip install scikit-optimize")

    settings    = settings or {}
    n_calls     = int(settings.get('n_calls', 80))
    n_init      = int(settings.get('n_initial_points', 15))
    n_repeats   = int(settings.get('n_repeats', 2))
    estimate    = settings.get('estimate', 'gp_minimum')
    noise       = settings.get('noise', 'gaussian')
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    space = [Real(float(lo), float(hi), name=nm)
             for lo, hi, nm in zip(model.lower_bounds, model.upper_bounds, model.param_names)]
    objective = make_objective(model, observed_summary, n_repeats=n_repeats, loss=loss)

    print(f"Starting {LABEL} (n_calls={n_calls}, n_initial_points={n_init}, "
          f"n_repeats={n_repeats})...")
    t0 = time.time()
    sk = gp_minimize(
        lambda x: objective(np.asarray(x)), space,
        n_calls=n_calls, n_initial_points=n_init,
        acq_func=settings.get('acq_func', 'EI'),
        noise=noise, random_state=seed,
    )

    if estimate == 'gp_minimum':
        try:
            x_est, _  = expected_minimum(sk, n_random_starts=20, random_state=seed)
            best_params = model.clip(x_est)
            best_loss   = objective(best_params)          # honest loss at the estimate
        except Exception as e:
            print(f"  expected_minimum failed ({e}); using best observed point.")
            best_params, best_loss, estimate = model.clip(sk.x), float(sk.fun), 'best_observed'
    else:
        best_params, best_loss = model.clip(sk.x), float(sk.fun)
    runtime = time.time() - t0

    result = build_result('bayesian_optimisation', LABEL, 'optimisation',
                          best_params, best_loss,
                          objective.history['losses'], objective.history['params'],
                          objective.n_simulations, runtime,
                          extra={'n_calls': n_calls, 'estimate': estimate,
                                 'best_observed_x': model.clip(sk.x),
                                 'best_observed_loss': float(sk.fun)})
    finalise_result(result, model, results_dir, true_params, show)

    # Partial-dependence plot of the GP surrogate
    try:
        from skopt.plots import plot_objective
        axes = plot_objective(sk, dimensions=model.param_names, size=2.8)
        fig  = np.atleast_1d(axes).ravel()[0].get_figure()
        fig.suptitle("Bayesian Optimisation — GP surrogate of the loss\n"
                     "Interpretation: dark = low predicted loss; red star = estimate",
                     fontsize=11, y=1.02)
        result['figures'].append(
            finish_figure(fig, results_dir / "bayesian_optimisation_surrogate.png", show))
    except Exception as e:
        print(f"  Surrogate plot skipped: {e}")
        plt.close('all')
    return result
