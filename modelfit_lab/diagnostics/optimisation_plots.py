"""
optimisation_plots.py
=====================
Diagnostic plots shared by all point-estimate (optimisation) methods:

  * convergence          — best loss so far vs. function evaluation
  * final parameters     — best-fit vs. true parameters
  * parameter trajectory — best-so-far parameter values vs. evaluation
  * search path          — where in parameter space the method evaluated

Each function documents HOW TO INTERPRET its figure.

Author : Maryam Karimian
Date   : March 2026
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..utils import finish_figure


def plot_convergence(history_loss, method_label, path, show=None):
    """
    Loss vs. function evaluation (raw evaluations + best-so-far curve).

    HOW TO INTERPRET:
      The thick line is the best loss found so far.  A decreasing curve means
      the method is still finding better parameters; a plateau means it has
      converged (or is stuck in a local minimum).  The grey dots are the raw,
      noisy evaluations — their spread shows how noisy the objective is.
      If the curve never decreases, increase the budget or the number of
      repeats per evaluation, or try a different method.
    """
    hist = np.asarray(history_loss, dtype=float)
    if hist.size == 0:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(hist, '.', color='grey', alpha=0.35, ms=3, label='Evaluations')
    ax.semilogy(np.minimum.accumulate(hist), linewidth=2, color='steelblue',
                label='Best so far')
    ax.set_xlabel("Function evaluation")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title(f"{method_label} convergence\n"
                 "Interpretation: decreasing = converging; flat = converged / stuck")
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    ax.legend(fontsize=8)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def plot_final_params(param_names, best_params, true_params, method_label, path,
                      lower=None, upper=None, show=None):
    """
    Bar chart: estimated vs. true parameters (normalised to the prior range).

    HOW TO INTERPRET:
      Blue bars = method output, orange bars = true parameters (synthetic
      experiments only).  Values are shown as a fraction of the parameter
      range, so parameters with different scales are comparable.
      Close agreement = successful parameter recovery.  A large discrepancy
      means the method missed the optimum or the parameter is poorly
      identifiable from the summary statistics.
    """
    best = np.asarray(best_params, dtype=float)
    true = None if true_params is None else np.asarray(true_params, dtype=float)
    if lower is not None and upper is not None:
        rng   = np.asarray(upper) - np.asarray(lower)
        b_plt = (best - lower) / rng
        t_plt = None if true is None else (true - lower) / rng
        ylab  = "Position in prior range (0 = lower, 1 = upper)"
    else:
        b_plt, t_plt, ylab = best, true, "Parameter value"

    x     = np.arange(len(param_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(param_names) + 3), 4))
    offset = -width / 2 if true is not None else 0
    ax.bar(x + offset, b_plt, width, label='Estimated', color='steelblue')
    if true is not None:
        ax.bar(x + width / 2, t_plt, width, label='True', color='darkorange', alpha=0.8)
    for xi in range(len(param_names)):
        txt = f"{best[xi]:.4g}"
        if true is not None:
            txt += f"\nΔ={abs(best[xi] - true[xi]):.3g}"
        ax.text(xi + offset, b_plt[xi] + 0.02, txt, ha='center', va='bottom',
                fontsize=8, color='steelblue')
    ax.set_xticks(x)
    ax.set_xticklabels(param_names, rotation=15)
    ax.set_ylabel(ylab)
    if lower is not None:
        ax.set_ylim(0, 1.25)
    ax.set_title(f"{method_label} — estimated vs. true parameters\n"
                 "Interpretation: blue should match orange for good recovery")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def plot_param_trajectories(param_names, history_params, history_loss, true_params,
                            lower, upper, method_label, path, show=None):
    """
    Best-so-far parameter values vs. function evaluation.

    HOW TO INTERPRET:
      Each panel is one parameter.  Parameters that stabilise quickly are
      well-constrained by the data.  Parameters that keep jumping or drift
      until the end are poorly identifiable (flat loss in that direction).
      The black dashed line is the true value (synthetic experiments).
    """
    if len(history_params) == 0:
        return None
    hp    = np.asarray(history_params, dtype=float)
    hl    = np.asarray(history_loss, dtype=float)
    best_idx = np.zeros(len(hl), dtype=int)
    cur = 0
    for i in range(len(hl)):
        if hl[i] <= hl[cur]:
            cur = i
        best_idx[i] = cur
    traj = hp[best_idx]

    n = len(param_names)
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.2 * n + 0.8), sharex=True, squeeze=False)
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(n, 2)))
    for i, name in enumerate(param_names):
        ax = axes[i, 0]
        ax.plot(hp[:, i], '.', color='grey', alpha=0.25, ms=2)
        ax.plot(traj[:, i], color=colors[i], linewidth=1.8)
        if true_params is not None:
            ax.axhline(true_params[i], color='black', linestyle='--', linewidth=1.3,
                       label=f"true = {true_params[i]:.4g}")
            ax.legend(fontsize=7, loc='upper right')
        ax.set_ylim(lower[i], upper[i])
        ax.set_ylabel(name, fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.4)
    axes[-1, 0].set_xlabel("Function evaluation")
    fig.suptitle(f"{method_label} — parameter trajectories (best so far; grey = evaluated)\n"
                 "Interpretation: stable lines = well-identified parameters", fontsize=11)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def plot_search_path(param_names, history_params, history_loss, best_params, true_params,
                     lower, upper, method_label, path, show=None, max_pairs=6):
    """
    Evaluated points in parameter space, coloured by loss.

    HOW TO INTERPRET:
      Each dot is one evaluated parameter set; darker / bluer = lower loss.
      A good global method first covers the space and then concentrates
      around the optimum.  Points piling up far from the true value (blue
      star) show where the method was misled.  A long valley of low-loss
      points reveals a trade-off between the two parameters.
    """
    hp = np.asarray(history_params, dtype=float)
    hl = np.asarray(history_loss, dtype=float)
    if hp.ndim != 2 or len(hp) < 2 or hp.shape[1] < 2:
        return None
    pairs = list(combinations(range(hp.shape[1]), 2))[:max_pairs]
    ncol  = min(3, len(pairs))
    nrow  = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.4 * nrow), squeeze=False)
    log_l = np.log10(np.clip(hl, 1e-12, None))
    for k, (i, j) in enumerate(pairs):
        ax = axes[k // ncol, k % ncol]
        sc = ax.scatter(hp[:, i], hp[:, j], c=log_l, cmap='viridis_r', s=12, alpha=0.8)
        if true_params is not None:
            ax.scatter(true_params[i], true_params[j], marker='*', s=300, color='blue',
                       edgecolors='white', zorder=5, label='True')
        ax.scatter(best_params[i], best_params[j], marker='X', s=180, color='red',
                   edgecolors='black', zorder=6, label='Best')
        ax.set_xlim(lower[i], upper[i])
        ax.set_ylim(lower[j], upper[j])
        ax.set_xlabel(param_names[i])
        ax.set_ylabel(param_names[j])
        ax.legend(fontsize=7)
        fig.colorbar(sc, ax=ax, label='log10(loss)')
    for k in range(len(pairs), nrow * ncol):
        axes[k // ncol, k % ncol].axis('off')
    fig.suptitle(f"{method_label} — search path in parameter space\n"
                 "Blue star = true, red X = best found", fontsize=11)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def write_result_txt(result: dict, param_names, true_params, path):
    """Human-readable text summary of one method's result."""
    path = Path(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"{result['label']} result\n{'=' * 40}\n")
        f.write(f"Best loss       : {result.get('best_loss', float('nan')):.6g}\n")
        f.write(f"Runtime         : {result.get('runtime', float('nan')):.1f} s\n")
        f.write(f"Evaluations     : {result.get('n_evals')}\n")
        f.write(f"Simulator calls : {result.get('n_simulations')}\n")
        for k, v in (result.get('extra') or {}).items():
            f.write(f"{k:16s}: {v}\n")
        f.write("\nEstimated parameters:\n")
        for name, val in zip(param_names, result['best_params']):
            f.write(f"  {name:20s} = {val:.6f}\n")
        if true_params is not None:
            f.write("\nTrue parameters:\n")
            for name, val in zip(param_names, true_params):
                f.write(f"  {name:20s} = {val:.6f}\n")
    print(f"Numeric results -> {path}")
    return path
