"""
grid_search.py
==============
Exhaustive grid search over the free parameters.

The loss is evaluated on a regular grid; every grid point is simulated
`n_repeats` times and the losses are averaged to reduce the stochastic noise
of the simulator.  Grid search is the most transparent method: it shows the
whole loss landscape and therefore also the identifiability of the
parameters.  Its cost grows exponentially with the number of parameters
(n_points ** n_params), so it is only practical for 1–3 free parameters.

Settings (config: methods.grid_search)
--------------------------------------
  n_points  : int or list of int — grid points per parameter       (default 15)
  n_repeats : int — simulator repeats per grid point                (default 4)

Outputs
-------
  grid_search_result.json / .txt
  grid_search_heatmap.png       — coloured grid: colour of each block = loss
  grid_search_loss_grid.npy     — the full loss array

Author : Maryam Karimian
Date   : March 2026
"""

import time
from itertools import product, combinations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..objectives import batch_loss
from ..utils import finish_figure, save_json
from ._common import build_result, finalise_result

LABEL = "Grid Search"


def run_grid_search(model, observed_summary, results_dir, settings=None,
                    true_params=None, loss='relative_mse', seed=42, n_jobs=1, show=None):
    settings    = settings or {}
    n_points    = settings.get('n_points', 15)
    n_repeats   = int(settings.get('n_repeats', 4))
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if np.isscalar(n_points):
        n_points = [int(n_points)] * model.n_params
    axes_vals = [np.linspace(lo, hi, n) for lo, hi, n
                 in zip(model.lower_bounds, model.upper_bounds, n_points)]
    grid_pts  = np.array(list(product(*axes_vals)))
    total     = len(grid_pts)
    print(f"Starting {LABEL}: {' x '.join(map(str, n_points))} = {total} points, "
          f"{n_repeats} repeats/point ({total * n_repeats} simulator calls, n_jobs={n_jobs})...")
    if total * n_repeats > 200000:
        print("  Warning: this grid is very large; consider fewer points or another method.")

    t0     = time.time()
    losses = batch_loss(model, grid_pts, observed_summary, n_repeats=n_repeats, loss=loss,
                        n_jobs=n_jobs, seed=seed, verbose=True)
    runtime = time.time() - t0

    loss_grid = losses.reshape(n_points)
    best_i    = int(np.argmin(losses))
    best      = grid_pts[best_i]

    np.save(results_dir / "grid_search_loss_grid.npy", loss_grid)
    save_json({'axes': {n: v for n, v in zip(model.param_names, axes_vals)}},
              results_dir / "grid_search_axes.json")

    result = build_result('grid_search', LABEL, 'grid', best, losses[best_i],
                          losses, grid_pts, total * n_repeats, runtime,
                          extra={'n_points': n_points, 'n_repeats': n_repeats})
    # Convergence / trajectories are meaningless for a grid; only the final params
    finalise_result(result, model, results_dir, true_params, show, plots=('final_params',))
    result['figures'].append(
        plot_grid_heatmap(model.param_names, axes_vals, loss_grid, best, true_params,
                          results_dir / "grid_search_heatmap.png", show))
    result['extra']['axes']      = axes_vals
    result['extra']['loss_grid'] = loss_grid
    return result


def plot_grid_heatmap(param_names, axes_vals, loss_grid, best, true_params, path, show=None):
    """
    Coloured grid of the tested parameter values; the colour of each block is
    the loss (error) at that parameter combination.

    HOW TO INTERPRET:
      Green = low loss (good fit), red = high loss (poor fit), on a log10 scale.
      The blue star marks the true parameters, the white X the best grid point.
      * A small, sharp green spot around the star -> parameters are well
        identifiable and recovered.
      * A long green valley -> the two parameters trade off (many combinations
        fit equally well; only their combination is identifiable).
      * A flat colour along one axis -> the summary statistics hardly depend on
        that parameter (poorly identifiable).
      For more than 2 parameters each panel shows, for one pair, the LOWEST
      loss over all other parameters ("profile" projection).
    """
    n        = len(param_names)
    log_grid = np.log10(np.clip(loss_grid, 1e-12, None))

    if n == 1:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(axes_vals[0], loss_grid, 'o-', color='steelblue')
        ax.set_yscale('log')
        if true_params is not None:
            ax.axvline(true_params[0], color='blue', linestyle='--', label='True')
        ax.axvline(best[0], color='red', linestyle=':', label='Best grid point')
        ax.set_xlabel(param_names[0])
        ax.set_ylabel("Loss (log scale)")
        ax.set_title("Grid search — loss profile")
        ax.legend()
        plt.tight_layout()
        return finish_figure(fig, path, show)

    pairs = list(combinations(range(n), 2))
    ncol  = min(3, len(pairs))
    nrow  = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 5.0 * nrow), squeeze=False)
    for k, (i, j) in enumerate(pairs):
        ax    = axes[k // ncol, k % ncol]
        other = tuple(d for d in range(n) if d not in (i, j))
        proj  = log_grid.min(axis=other) if other else log_grid    # shape (n_i, n_j)
        # x-axis = parameter i, y-axis = parameter j  -> transpose for pcolormesh
        im = ax.pcolormesh(axes_vals[i], axes_vals[j], proj.T, cmap='RdYlGn_r',
                           shading='nearest', edgecolors='white', linewidth=0.3)
        fig.colorbar(im, ax=ax, label='log10(loss)')
        if proj.shape[0] <= 12 and proj.shape[1] <= 12:
            for a, xv in enumerate(axes_vals[i]):
                for b, yv in enumerate(axes_vals[j]):
                    ax.text(xv, yv, f"{proj[a, b]:.1f}", ha='center', va='center', fontsize=6)
        if true_params is not None:
            ax.scatter(true_params[i], true_params[j], marker='*', s=350, color='blue',
                       edgecolors='white', zorder=5, label='True params')
        ax.scatter(best[i], best[j], marker='X', s=230, color='white',
                   edgecolors='black', linewidths=1.5, zorder=6, label='Best grid point')
        ax.set_xlabel(param_names[i], fontsize=11)
        ax.set_ylabel(param_names[j], fontsize=11)
        ax.legend(fontsize=8, loc='upper right')
        if other:
            ax.set_title("min over " + ", ".join(param_names[d] for d in other), fontsize=9)
    for k in range(len(pairs), nrow * ncol):
        axes[k // ncol, k % ncol].axis('off')
    fig.suptitle("Grid search — colour of each block = log10(loss) at that parameter set\n"
                 "Blue ★ = true params  |  White ✗ = best grid point  |  green = good fit",
                 fontsize=12)
    plt.tight_layout()
    return finish_figure(fig, path, show)
