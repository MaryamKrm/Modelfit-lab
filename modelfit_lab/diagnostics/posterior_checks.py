"""
posterior_checks.py
===================
Quality checks of an SBI posterior that need no extra training:

  * posterior predictive check (PPC)  — do simulations from the posterior
                                        reproduce the observed statistics?
  * residual z-scores                 — which statistics are badly fitted?
  * parameter recovery z-score vs. posterior contraction
                                      — synthetic experiments only.

Every function returns a dict {'metrics', 'interpretation', 'figures'}.

Author : Maryam Karimian
Date   : March 2026
"""

import time

import numpy as np
import matplotlib.pyplot as plt

from ..utils import finish_figure, simulate_batch, format_seconds


# ─────────────────────────────────────────────────────────────────────────────
# Posterior predictive check
# ─────────────────────────────────────────────────────────────────────────────

def posterior_predictive_check(model, samples_np, observed_summary, results_dir,
                               n_pp=300, n_jobs=1, seed=42, show=None):
    """
    Simulate `n_pp` datasets from random posterior samples and compare their
    summary statistics with the observed ones.

    HOW TO INTERPRET:
      Shaded band = 5–95% predictive interval, line = predictive mean,
      red crosses = observed.  Good fit: the crosses lie inside the band for
      (almost) all statistics.  Crosses systematically outside the band show
      which aspect of the data the model (or the inferred parameters) cannot
      reproduce — a sign of poor inference or of model misspecification.
    """
    t0  = time.time()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples_np), size=min(n_pp, len(samples_np)), replace=False)
    print(f"Running {len(idx)} posterior-predictive simulations (n_jobs={n_jobs})...")
    pp  = simulate_batch(model, samples_np[idx], n_jobs=n_jobs, seed=seed)
    pp  = pp[np.isfinite(pp).all(axis=1)]
    obs = np.asarray(observed_summary, dtype=float)

    lo, hi = np.quantile(pp, 0.05, axis=0), np.quantile(pp, 0.95, axis=0)
    mean   = pp.mean(axis=0)
    sd     = pp.std(axis=0)
    sd[sd == 0] = 1e-12
    z      = (mean - obs) / sd
    inside = (obs >= lo) & (obs <= hi)
    names  = model.get_stat_names()

    figs = [_plot_ppc_bands(model, pp, obs, lo, hi, mean, results_dir / "sbi_posterior_predictive.png", show),
            _plot_residuals(names, z, results_dir / "sbi_residuals_zscore.png", show)]
    runtime = time.time() - t0

    coverage = float(inside.mean())
    bad      = [n for n, zz in zip(names, z) if abs(zz) > 2]
    interp   = (f"{inside.sum()} of {len(obs)} observed statistics ({100 * coverage:.0f}%) lie inside "
                f"the 90% posterior-predictive interval. ")
    if coverage >= 0.8 and not bad:
        interp += ("Simulations from the posterior reproduce the observed data well: "
                   "the inferred parameters explain the data.")
    else:
        interp += ("Some statistics are not reproduced well"
                   + (f" (|z| > 2: {', '.join(bad)})" if bad else "")
                   + ". Either the posterior is off, or the model cannot produce this "
                     "aspect of the data (possible misspecification).")
    print("PPC:", interp)
    print(f"[runtime] posterior predictive check: {format_seconds(runtime)}")
    return {'name': 'posterior_predictive',
            'metrics': {'coverage_90': coverage, 'z_scores': z, 'n_pp': len(pp),
                        'pp_mean': mean, 'pp_low': lo, 'pp_high': hi},
            'interpretation': interp, 'figures': [f for f in figs if f], 'runtime': runtime,
            'pp_sims': pp}


def _plot_ppc_bands(model, pp, obs, lo, hi, mean, path, show=None):
    groups = model.get_stat_groups()
    names  = model.get_stat_names()
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 3.8 * len(groups)), squeeze=False)
    for row, (label, sl) in enumerate(groups.items()):
        ax  = axes[row, 0]
        idx = np.arange(sl.start or 0, sl.stop)
        x   = np.arange(len(idx))
        ax.fill_between(x, lo[idx], hi[idx], alpha=0.35, label="5–95% predictive interval")
        ax.plot(x, mean[idx], marker='o', label="Predictive mean")
        ax.plot(x, obs[idx], marker='x', color='red', ms=10, lw=2, label="Observed")
        ax.set_xticks(x)
        ax.set_xticklabels([names[i] for i in idx], rotation=30, ha='right', fontsize=8)
        ax.set_ylabel(label)
        ax.set_title(f"Posterior predictive — {label}")
        ax.legend(fontsize=8)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def _plot_residuals(names, z, path, show=None):
    """
    HOW TO INTERPRET:
      Bar = (predictive mean − observed) / predictive std for each statistic.
      |z| < 2 (blue): fitted well.  |z| > 2 (red): systematically missed.
    """
    colors = ['tomato' if abs(v) > 2 else 'steelblue' for v in z]
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(z) + 2), 4))
    ax.bar(range(len(z)), z, color=colors)
    ax.axhline(0, color='black', linewidth=1)
    ax.axhline(2, color='red', linestyle='--', linewidth=1, label='±2 sd')
    ax.axhline(-2, color='red', linestyle='--', linewidth=1)
    ax.set_xticks(range(len(z)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel("z = (pred mean − observed) / pred sd")
    ax.set_title("Residuals of the posterior predictive\n|z| < 2 (blue) = good fit")
    ax.legend()
    plt.tight_layout()
    return finish_figure(fig, path, show)


# ─────────────────────────────────────────────────────────────────────────────
# Parameter recovery: z-score vs. contraction
# ─────────────────────────────────────────────────────────────────────────────

def recovery_zscore(model, stats, true_params, results_dir, show=None):
    """
    Posterior z-score  z = (posterior mean − true) / posterior sd
    and posterior contraction  c = 1 − var_post / var_prior.

    HOW TO INTERPRET:
      |z| < 1 excellent, |z| < 2 acceptable, |z| > 3 the true value is far
      outside the posterior (biased / over-confident posterior).
      c close to 1 = the data are very informative about the parameter;
      c close to 0 = the posterior is almost as wide as the prior.
      Ideal: high contraction AND small |z| (bottom-right of the right plot).
      High contraction with large |z| = over-confident and wrong (bad!).
    """
    true = np.asarray(true_params, dtype=float)
    z    = (stats['mean'] - true) / (stats['std'] + 1e-12)
    c    = stats['contraction']
    in_ci = (stats['ci95_low'] <= true) & (true <= stats['ci95_high'])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = ['tomato' if abs(v) > 2 else 'steelblue' for v in z]
    bars = axes[0].bar(model.param_names, z, color=colors)
    for b, v in zip(bars, z):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"z={v:.2f}", ha='center',
                     va='bottom' if v >= 0 else 'top', fontsize=9)
    axes[0].axhline(0, color='black')
    axes[0].axhline(2, color='red', linestyle='--', linewidth=1, label='±2')
    axes[0].axhline(-2, color='red', linestyle='--', linewidth=1)
    axes[0].set_ylabel("posterior z-score")
    axes[0].set_title("Recovery z-scores\n|z| < 2 (blue) = good recovery")
    axes[0].tick_params(axis='x', rotation=20)
    axes[0].legend()

    for i, name in enumerate(model.param_names):
        axes[1].scatter(c[i], abs(z[i]), s=90, color=plt.cm.tab10(i % 10), label=name, zorder=3)
    axes[1].axhspan(0, 2, color='green', alpha=0.08)
    axes[1].set_xlim(-0.05, 1.05)
    axes[1].set_xlabel("posterior contraction (0 = prior, 1 = point)")
    axes[1].set_ylabel("|z|")
    axes[1].set_title("|z| vs. contraction\nideal: right & low (green band)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    fig_path = finish_figure(fig, results_dir / "sbi_recovery_zscore.png", show)

    parts = []
    for i, name in enumerate(model.param_names):
        qual = "excellent" if abs(z[i]) < 1 else "acceptable" if abs(z[i]) < 2 else "poor"
        info = ("very informative" if c[i] > 0.9 else "informative" if c[i] > 0.5
                else "weakly informative" if c[i] > 0.1 else "hardly informative")
        parts.append(f"{name}: recovery {qual} (z = {z[i]:.2f}, true value "
                     f"{'inside' if in_ci[i] else 'OUTSIDE'} the 95% CI); the data are {info} "
                     f"about it (contraction {c[i]:.2f}).")
    interp = " ".join(parts)
    print("Recovery:", interp)
    return {'name': 'recovery', 'metrics': {'z': z, 'contraction': c, 'true_in_ci95': in_ci},
            'interpretation': interp, 'figures': [fig_path], 'runtime': 0.0}
