"""
profiles.py
===========
1-D loss profiles — a simple, method-independent identifiability check.

Starting from a reference point (the true parameters in a synthetic
experiment, otherwise the best estimate), each free parameter is varied over
its whole range while all others are kept at the reference value, and the
(averaged) loss is computed along the way.

HOW TO INTERPRET:
  * A sharp, deep V/U-shaped minimum -> the parameter is well identifiable:
    the summary statistics change clearly when it changes.
  * A flat profile -> the data hardly depend on the parameter; any method
    will struggle to recover it (large errors / wide posteriors are expected
    and are NOT the method's fault).
  * The grey band shows the noise of the loss (± 1 sd over repeats): a
    minimum that is shallower than the band cannot be located reliably.
  * A minimum away from the true value (dashed line) -> the summary
    statistics are biased w.r.t. that parameter, or the "observed" data
    set is an unlucky draw.

Author : Maryam Karimian
Date   : March 2026
"""

import time

import numpy as np
import matplotlib.pyplot as plt

from ..objectives import get_loss
from ..utils import finish_figure, simulate_batch, format_seconds


def loss_profiles(model, observed_summary, reference, results_dir, n_points=15,
                  n_repeats=4, loss='relative_mse', true_params=None, n_jobs=1,
                  seed=42, show=None):
    t0      = time.time()
    loss_fn = get_loss(loss)
    obs     = np.asarray(observed_summary, dtype=float)
    ref     = model.clip(reference)
    grids, means, sds = [], [], []

    thetas = []
    for i in range(model.n_params):
        g = np.linspace(model.lower_bounds[i], model.upper_bounds[i], n_points)
        grids.append(g)
        for v in g:
            th = ref.copy()
            th[i] = v
            thetas.extend([th] * n_repeats)
    print(f"Computing 1-D loss profiles: {model.n_params} x {n_points} points x "
          f"{n_repeats} repeats = {len(thetas)} simulations...")
    sims = simulate_batch(model, np.array(thetas), n_jobs=n_jobs, seed=seed)
    vals = np.array([loss_fn(s, obs) for s in sims]).reshape(model.n_params, n_points, n_repeats)
    means, sds = vals.mean(axis=2), vals.std(axis=2)

    n = model.n_params
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 3.8), squeeze=False)
    sharp = []
    for i, name in enumerate(model.param_names):
        ax = axes[0, i]
        ax.fill_between(grids[i], means[i] - sds[i], means[i] + sds[i], color='grey', alpha=0.25)
        ax.plot(grids[i], means[i], 'o-', color='steelblue', ms=3)
        if true_params is not None:
            ax.axvline(true_params[i], color='black', linestyle='--', label='True')
        ax.axvline(ref[i], color='red', linestyle=':', label='Reference')
        ax.set_yscale('log')
        ax.set_xlabel(name)
        if i == 0:
            ax.set_ylabel("Loss (log scale)")
        ax.legend(fontsize=7)
        # depth of the minimum relative to the noise
        depth = (np.median(means[i]) - means[i].min()) / (np.mean(sds[i]) + 1e-12)
        sharp.append(depth)
        ax.set_title(f"{name}\nminimum depth = {depth:.1f} x noise", fontsize=10)
    fig.suptitle("1-D loss profiles (others fixed at the reference)\n"
                 "sharp minimum = identifiable; flat = poorly identifiable", fontsize=11)
    plt.tight_layout()
    fig_path = finish_figure(fig, results_dir / "loss_profiles.png", show)

    parts = []
    for name, d in zip(model.param_names, sharp):
        if d > 5:
            parts.append(f"{name} is well identifiable (clear minimum, {d:.1f}x the noise).")
        elif d > 2:
            parts.append(f"{name} is moderately identifiable (minimum {d:.1f}x the noise).")
        else:
            parts.append(f"{name} is POORLY identifiable (minimum only {d:.1f}x the noise) — "
                         "expect large errors / wide posteriors for it with every method.")
    interp  = " ".join(parts)
    runtime = time.time() - t0
    print("Profiles:", interp)
    print(f"[runtime] loss profiles: {format_seconds(runtime)}")
    return {'name': 'loss_profiles',
            'metrics': {'grids': grids, 'mean_loss': means, 'sd_loss': sds,
                        'minimum_depth': np.array(sharp), 'reference': ref},
            'interpretation': interp, 'figures': [fig_path], 'runtime': runtime}
