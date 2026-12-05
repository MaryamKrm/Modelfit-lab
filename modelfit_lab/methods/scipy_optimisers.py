"""
scipy_optimisers.py
===================
Classical optimisers from scipy.optimize:

  1. Differential Evolution (DE)  — global, population-based, derivative-free.
     New candidates are built by adding scaled DIFFERENCES between existing
     solutions to another solution; a candidate replaces its parent if it is
     better.  Robust on noisy, multi-modal losses.

  2. Nelder-Mead simplex          — local, derivative-free.  Moves a simplex
     (a triangle in 2D) by reflection / expansion / contraction / shrinking.
     Fast but can get stuck in local minima and is sensitive to noise;
     use several starts (`n_starts`) for a fairer comparison.

  3. Basin-Hopping                — random jumps + local minimisation,
     accepted with a Metropolis criterion; balances exploration (global)
     and exploitation (local).

Nelder-Mead and Basin-Hopping work in a NORMALISED space (each parameter
scaled to [0, 1]), so step sizes / tolerances are comparable across
parameters with very different ranges.

Settings (config: methods.<name>)
---------------------------------
differential_evolution:
  maxiter (100), popsize (10, multiplier of n_params), mutation ([0.5, 1.0]),
  recombination (0.7), tol (1e-6), polish (false), n_repeats (1)
nelder_mead:
  maxiter (300), xatol (1e-3), fatol (1e-4), n_starts (3), x0 (null = centre,
  then random starts), n_repeats (2)
basin_hopping:
  niter (30), stepsize (0.15), local_method ('Nelder-Mead'),
  local_maxiter (40), T (1.0), n_repeats (2)

polish=False and a Nelder-Mead local minimiser are the defaults because
gradient-based polishing (L-BFGS-B with finite differences) is meaningless
on a noisy objective — the finite-difference gradient is dominated by noise.

Author : Maryam Karimian
Date   : March 2026
"""

import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize, basinhopping

from ..objectives import make_objective
from ._common import build_result, finalise_result


def _normaliser(model):
    lo, hi = model.lower_bounds, model.upper_bounds
    to_raw  = lambda z: lo + np.clip(np.asarray(z, dtype=float), 0, 1) * (hi - lo)
    to_norm = lambda x: (np.asarray(x, dtype=float) - lo) / (hi - lo)
    return to_raw, to_norm


# ─── 1. Differential Evolution ───────────────────────────────────────────────
def run_differential_evolution(model, observed_summary, results_dir, settings=None,
                               true_params=None, loss='relative_mse', seed=42,
                               n_jobs=1, show=None):
    settings  = settings or {}
    n_repeats = int(settings.get('n_repeats', 1))
    objective = make_objective(model, observed_summary, n_repeats=n_repeats, loss=loss)

    print(f"Starting Differential Evolution (n_repeats={n_repeats})...")
    t0 = time.time()
    res = differential_evolution(
        objective,
        bounds=model.bounds,
        maxiter=int(settings.get('maxiter', 100)),
        popsize=int(settings.get('popsize', 10)),
        mutation=tuple(settings.get('mutation', (0.5, 1.0))),
        recombination=float(settings.get('recombination', 0.7)),
        tol=float(settings.get('tol', 1e-6)),
        polish=bool(settings.get('polish', False)),
        updating='deferred',
        seed=seed,
        workers=1,
    )
    runtime = time.time() - t0

    result = build_result('differential_evolution', "Differential Evolution", 'optimisation',
                          model.clip(res.x), res.fun,
                          objective.history['losses'], objective.history['params'],
                          objective.n_simulations, runtime,
                          extra={'nfev': int(res.nfev), 'nit': int(res.nit),
                                 'message': str(res.message)})
    return finalise_result(result, model, Path(results_dir), true_params, show)


# ─── 2. Nelder-Mead Simplex ──────────────────────────────────────────────────
def run_nelder_mead(model, observed_summary, results_dir, settings=None,
                    true_params=None, loss='relative_mse', seed=42, n_jobs=1, show=None):
    settings  = settings or {}
    n_repeats = int(settings.get('n_repeats', 2))
    n_starts  = int(settings.get('n_starts', 3))
    objective = make_objective(model, observed_summary, n_repeats=n_repeats, loss=loss)
    to_raw, to_norm = _normaliser(model)
    rng       = np.random.default_rng(seed)

    x0 = settings.get('x0', None)
    starts = [np.full(model.n_params, 0.5) if x0 is None else to_norm(x0)]
    starts += [rng.uniform(0.1, 0.9, model.n_params) for _ in range(n_starts - 1)]

    print(f"Starting Nelder-Mead ({n_starts} start(s), n_repeats={n_repeats})...")
    t0 = time.time()
    best_res, all_starts = None, []
    for k, z0 in enumerate(starts):
        res = minimize(
            lambda z: objective(to_raw(z)), x0=z0, method='Nelder-Mead',
            bounds=[(0.0, 1.0)] * model.n_params,
            options={'maxiter': int(settings.get('maxiter', 300)),
                     'xatol':   float(settings.get('xatol', 1e-3)),
                     'fatol':   float(settings.get('fatol', 1e-4)),
                     'adaptive': True},
        )
        all_starts.append({'start': to_raw(z0), 'end': to_raw(res.x), 'loss': float(res.fun),
                           'nfev': int(res.nfev)})
        print(f"  start {k + 1}/{n_starts}: loss = {res.fun:.6f}  at {np.round(to_raw(res.x), 5)}")
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    runtime = time.time() - t0

    result = build_result('nelder_mead', "Nelder-Mead", 'optimisation',
                          to_raw(best_res.x), best_res.fun,
                          objective.history['losses'], objective.history['params'],
                          objective.n_simulations, runtime,
                          extra={'n_starts': n_starts, 'starts': all_starts})
    return finalise_result(result, model, Path(results_dir), true_params, show)


# ─── 3. Basin-Hopping ────────────────────────────────────────────────────────
class _BoundedStep:
    """Random jump of size `stepsize` that stays inside the normalised box [0, 1]."""

    def __init__(self, stepsize, seed=None):
        self.stepsize = stepsize                 # adapted by basinhopping itself
        self.rng      = np.random.default_rng(seed)

    def __call__(self, z):
        return np.clip(z + self.rng.uniform(-self.stepsize, self.stepsize, np.shape(z)), 0.0, 1.0)


def run_basin_hopping(model, observed_summary, results_dir, settings=None,
                      true_params=None, loss='relative_mse', seed=42, n_jobs=1, show=None):
    settings  = settings or {}
    n_repeats = int(settings.get('n_repeats', 2))
    objective = make_objective(model, observed_summary, n_repeats=n_repeats, loss=loss)
    to_raw, to_norm = _normaliser(model)

    x0 = settings.get('x0', None)
    z0 = np.full(model.n_params, 0.5) if x0 is None else to_norm(x0)
    local_method = settings.get('local_method', 'Nelder-Mead')
    minimizer_kwargs = {
        'method':  local_method,
        'bounds':  [(0.0, 1.0)] * model.n_params,
        'options': {'maxiter': int(settings.get('local_maxiter', 40))},
    }

    print(f"Starting Basin-Hopping (local={local_method}, n_repeats={n_repeats})...")
    t0 = time.time()
    res = basinhopping(
        lambda z: objective(to_raw(z)), x0=z0,
        niter=int(settings.get('niter', 30)),
        T=float(settings.get('T', 1.0)),
        minimizer_kwargs=minimizer_kwargs,
        take_step=_BoundedStep(float(settings.get('stepsize', 0.15)), seed),
        seed=seed,
    )
    runtime = time.time() - t0

    result = build_result('basin_hopping', "Basin-Hopping", 'optimisation',
                          to_raw(res.x), res.fun,
                          objective.history['losses'], objective.history['params'],
                          objective.n_simulations, runtime,
                          extra={'nfev': int(res.nfev), 'niter': int(settings.get('niter', 30)),
                                 'local_method': local_method})
    return finalise_result(result, model, Path(results_dir), true_params, show)
