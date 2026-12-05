"""
compare.py
==========
Systematic comparison of all inference / optimisation methods.

Metrics (one row per method)
----------------------------
Accuracy — only when the true parameters are known (synthetic experiments):
  |err| per parameter, normalised error |err| / (upper − lower),
  NMAE  = mean normalised absolute error over parameters  (0 = perfect,
          ~0.33 = no better than a random guess inside the bounds),
  NRMSE = root-mean-square of the normalised errors.
Goodness of fit — always available, also for real data:
  re-evaluated loss  = loss at the estimate, averaged over `n_reeval` FRESH
                       simulations (the "best loss" a method reports on a
                       noisy simulator is optimistically biased),
  fit vs. reference  = Mann–Whitney test of the re-evaluated losses against
                       those at the true parameters (or at the best method):
                       "yes" = the fit is statistically indistinguishable
                       from the reference fit.
Cost:
  runtime (s) and number of simulator calls.
Ranking:
  every method is ranked on each metric; the accuracy rank is the mean of the
  ranks on NMAE and re-evaluated loss (only re-evaluated loss for real data).

Figures (C1 … C8) are saved to <run>/comparison/ and each documents HOW TO
INTERPRET it.

Author : Maryam Karimian
Date   : March 2026
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

from .objectives import get_loss
from .utils import finish_figure, save_json, simulate_batch, format_seconds


def compare_methods(results: dict, model, observed_summary, results_dir, true_params=None,
                    n_reeval=20, loss='relative_mse', n_jobs=1, seed=42, show=None):
    """
    Parameters
    ----------
    results : {method_name: result dict}  (as returned by the method runners)

    Returns
    -------
    dict with 'table' (pandas DataFrame), 'reeval' (losses per method),
    'predictions', 'verdict' (plain-language text), 'figures'.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    loss_fn = get_loss(loss)
    obs     = np.asarray(observed_summary, dtype=float)
    rng_w   = model.upper_bounds - model.lower_bounds
    names   = list(results.keys())
    labels  = {m: results[m]['label'] for m in names}

    # ── 1. Re-evaluate every estimate (and the truth) with fresh simulations ─
    targets = {m: results[m]['best_params'] for m in names}
    if true_params is not None:
        targets['__truth__'] = np.asarray(true_params, dtype=float)
    print(f"Re-evaluating {len(targets)} parameter sets with {n_reeval} fresh simulations each...")
    keys   = list(targets)
    thetas = np.repeat(np.array([model.clip(targets[k]) for k in keys]), n_reeval, axis=0)
    sims   = simulate_batch(model, thetas, n_jobs=n_jobs, seed=seed).reshape(len(keys), n_reeval, -1)
    reeval, preds = {}, {}
    for k, s in zip(keys, sims):
        vals = np.array([loss_fn(row, obs) for row in s])
        reeval[k] = vals[np.isfinite(vals)]
        preds[k]  = np.nanmean(s, axis=0)

    ref_key = '__truth__' if true_params is not None else \
        min(names, key=lambda m: np.mean(reeval[m]))
    ref_lbl = "true parameters" if true_params is not None else f"best method ({labels[ref_key]})"

    # ── 2. Table ─────────────────────────────────────────────────────────────
    rows = []
    for m in names:
        r   = results[m]
        bp  = np.asarray(r['best_params'], dtype=float)
        row = {'Method': labels[m]}
        for i, p in enumerate(model.param_names):
            row[f"{p} (est)"] = bp[i]
        if true_params is not None:
            nerr = np.abs(bp - true_params) / rng_w
            for i, p in enumerate(model.param_names):
                row[f"{p} |err|"] = abs(bp[i] - true_params[i])
            row['NMAE']  = float(nerr.mean())
            row['NRMSE'] = float(np.sqrt(np.mean(nerr ** 2)))
        row['Reported loss']     = r.get('best_loss', np.nan)
        row['Re-eval loss mean'] = float(np.mean(reeval[m]))
        row['Re-eval loss sd']   = float(np.std(reeval[m]))
        if m != ref_key and len(reeval[m]) > 2 and len(reeval[ref_key]) > 2:
            p = mannwhitneyu(reeval[m], reeval[ref_key], alternative='greater').pvalue
            row['p (worse than ref)'] = float(p)
            row['Fit ≈ reference']    = 'yes' if p > 0.05 else 'no'
        else:
            row['p (worse than ref)'] = np.nan
            row['Fit ≈ reference']    = 'reference'
        if r['kind'] == 'inference' and true_params is not None:
            ex = r['extra']
            row['True in 95% CI'] = f"{int(np.sum((ex['ci95_low'] <= true_params) & (true_params <= ex['ci95_high'])))}" \
                                    f"/{model.n_params}"
        row['Runtime (s)']     = r.get('runtime', np.nan)
        row['Simulator calls'] = r.get('n_simulations', np.nan)
        rows.append(row)
    table = pd.DataFrame(rows).set_index('Method')

    rank_cols = (['NMAE'] if true_params is not None else []) + ['Re-eval loss mean']
    ranks = pd.DataFrame(index=table.index)
    for c in rank_cols + ['Runtime (s)', 'Simulator calls']:
        ranks[c] = table[c].rank(method='min')
    table['Accuracy rank'] = ranks[rank_cols].mean(axis=1).rank(method='min').astype(int)
    table['Speed rank']    = ranks['Runtime (s)'].astype(int)
    table = table.sort_values(['Accuracy rank', 'Runtime (s)'])

    table.to_csv(results_dir / "comparison_table.csv")
    print(f"Comparison table -> {results_dir / 'comparison_table.csv'}")
    with pd.option_context('display.width', 200, 'display.max_columns', 30,
                           'display.float_format', '{:.4g}'.format):
        print(table)

    # ── 3. Figures ──────────────────────────────────────────────────────────
    figs = [
        _plot_param_comparison(results, model, true_params, results_dir / "C1_parameter_comparison.png", show),
        _plot_convergence_comparison(results, results_dir / "C2_convergence_comparison.png", show),
        _plot_cost(table, results_dir / "C3_runtime_and_simulations.png", show),
        _plot_predictions(model, obs, preds, labels, results_dir / "C4_predictive_comparison.png", show),
        _plot_errors(table, model, true_params, results_dir / "C5_parameter_errors.png", show),
        _plot_reeval(reeval, labels, ref_key, results_dir / "C6_reevaluated_loss.png", show),
        _plot_tradeoff(table, true_params, results_dir / "C7_accuracy_vs_cost.png", show),
        _plot_ranks(ranks, results_dir / "C8_rank_heatmap.png", show),
    ]

    verdict = _verdict(table, true_params, ref_lbl)
    print("\nVERDICT:", verdict)
    save_json({'table': table.reset_index().to_dict(orient='records'),
               'reeval_losses': {(labels.get(k, k)): v for k, v in reeval.items()},
               'reference': ref_lbl, 'verdict': verdict},
              results_dir / "comparison.json")
    return {'table': table, 'ranks': ranks, 'reeval': reeval, 'predictions': preds,
            'reference': ref_lbl, 'verdict': verdict, 'figures': [f for f in figs if f]}


# ─────────────────────────────────────────────────────────────────────────────
# Verdict in plain words
# ─────────────────────────────────────────────────────────────────────────────

def _verdict(table, true_params, ref_lbl):
    tops    = list(table.index[table['Accuracy rank'] == table['Accuracy rank'].min()])
    fastest = table['Runtime (s)'].idxmin()
    if len(tops) == 1:
        txt = [f"Most accurate method overall: {tops[0]}."]
    else:
        txt = [f"Most accurate methods overall (tied): {', '.join(tops)}."]
    if true_params is not None:
        txt.append("Mean normalised parameter error: " +
                   ", ".join(f"{m} {100 * table.loc[m, 'NMAE']:.1f}%" for m in tops) +
                   " of the parameter range (0% = perfect, ~33% = random guess).")
    txt.append(f"Fastest method: {fastest} ({format_seconds(table.loc[fastest, 'Runtime (s)'])}).")
    good = [m for m in table.index if table.loc[m, 'Fit ≈ reference'] in ('yes', 'reference')]
    if good:
        txt.append(f"Methods whose fit is statistically indistinguishable from the {ref_lbl}: "
                   f"{', '.join(good)}.")
    bad = [m for m in table.index if table.loc[m, 'Fit ≈ reference'] == 'no']
    if bad:
        txt.append(f"Methods with a significantly worse fit: {', '.join(bad)}.")
    # Pareto front: no other method is both more accurate and faster
    acc = table['NMAE'] if true_params is not None else table['Re-eval loss mean']
    pareto = [m for m in table.index
              if not any((acc[o] <= acc[m]) and (table.loc[o, 'Runtime (s)'] <= table.loc[m, 'Runtime (s)'])
                         and (o != m) and ((acc[o] < acc[m]) or (table.loc[o, 'Runtime (s)'] < table.loc[m, 'Runtime (s)']))
                         for o in table.index)]
    txt.append(f"Best accuracy/cost trade-offs (Pareto front): {', '.join(pareto)}.")
    if 'SBI (NPE)' in table.index:
        txt.append("Only SBI also quantifies the uncertainty (full posterior); see its SBC / "
                   "L-C2ST / misspecification checks before trusting it.")
    return " ".join(txt)


# ─────────────────────────────────────────────────────────────────────────────
# Comparison plots
# ─────────────────────────────────────────────────────────────────────────────

def _colors(n):
    return plt.cm.tab10(np.linspace(0, 0.9, max(n, 2)))


def _plot_param_comparison(results, model, true_params, path, show=None):
    """
    C1 — estimated parameters of every method (position within the bounds).

    HOW TO INTERPRET:
      Each group = one parameter; each colour = one method; the black dashed
      line is the true value.  Bars closest to the line = best recovery.
      SBI has a 95% credible-interval error bar: the line should cross it.
    """
    names = list(results)
    n_m, n_p = len(names), model.n_params
    width = 0.8 / n_m
    rng_w = model.upper_bounds - model.lower_bounds
    fig, ax = plt.subplots(figsize=(max(8, 2.2 * n_p + 4), 4.8))
    for k, (m, col) in enumerate(zip(names, _colors(n_m))):
        r   = results[m]
        pos = (np.asarray(r['best_params']) - model.lower_bounds) / rng_w
        x   = np.arange(n_p) + (k - n_m / 2 + 0.5) * width
        yerr = None
        if r['kind'] == 'inference':
            lo = (r['extra']['ci95_low'] - model.lower_bounds) / rng_w
            hi = (r['extra']['ci95_high'] - model.lower_bounds) / rng_w
            yerr = [pos - lo, hi - pos]
        ax.bar(x, pos, width, yerr=yerr, capsize=3, label=r['label'], color=col, alpha=0.85)
    if true_params is not None:
        tpos = (np.asarray(true_params) - model.lower_bounds) / rng_w
        for xi, t in enumerate(tpos):
            ax.hlines(t, xi - 0.45, xi + 0.45, colors='black', linewidths=2.5, linestyles='--')
        ax.plot([], [], 'k--', linewidth=2.5, label='True value')
    ax.set_xticks(np.arange(n_p))
    ax.set_xticklabels(model.param_names, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Position in parameter range (0 = lower, 1 = upper bound)")
    ax.set_title("C1 — estimated vs. true parameters, all methods\n"
                 "Bars closest to the black dashed line = best recovery")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def _plot_convergence_comparison(results, path, show=None):
    """
    C2 — best loss so far vs. number of SIMULATOR CALLS (fair across methods
    that use different numbers of repeats per evaluation).

    HOW TO INTERPRET:
      Lower is better; a curve that drops early = sample-efficient method.
      Note these are the methods' own (optimistic, noisy) loss values; C6
      shows the honest re-evaluated losses.
    """
    conv = {m: r for m, r in results.items() if r['kind'] == 'optimisation' and r['history_loss']}
    if not conv:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    for (m, r), col in zip(conv.items(), _colors(len(conv))):
        h   = np.asarray(r['history_loss'])
        per = r['n_simulations'] / max(len(h), 1)
        ax.semilogy((np.arange(len(h)) + 1) * per, np.minimum.accumulate(h),
                    label=r['label'], color=col, linewidth=1.8)
    ax.set_xscale('log')
    ax.set_xlabel("Simulator calls (log scale)")
    ax.set_ylabel("Best loss so far (log scale)")
    ax.set_title("C2 — convergence comparison\nLower and earlier = more sample-efficient")
    ax.legend(fontsize=8)
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def _plot_cost(table, path, show=None):
    """
    C3 — runtime and number of simulator calls per method (log scale).

    HOW TO INTERPRET:
      Shorter bars = cheaper.  SBI pays a large up-front simulation cost
      but is amortised: new observations need no new simulations.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(table) + 2))
    cols = _colors(len(table))
    for ax, col_name, lab in zip(axes, ['Runtime (s)', 'Simulator calls'],
                                 ['Runtime (s, log)', 'Simulator calls (log)']):
        vals = table[col_name].astype(float)
        ax.barh(table.index, vals, color=cols)
        ax.set_xscale('log')
        ax.set_xlabel(lab)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3g}", va='center', fontsize=8)
        ax.invert_yaxis()
    axes[0].set_title("C3 — runtime")
    axes[1].set_title("C3 — simulator calls")
    plt.tight_layout()
    return finish_figure(fig, path, show)


def _plot_predictions(model, obs, preds, labels, path, show=None):
    """
    C4 — summary statistics simulated at each method's estimate vs. observed.

    HOW TO INTERPRET:
      Red crosses = observed data; black triangles = simulated at the true
      parameters (synthetic experiments).  Lines that lie on the red crosses
      = the estimate reproduces the data.  Methods can reproduce the data
      well even with wrong parameters when parameters trade off.
    """
    groups = model.get_stat_groups()
    names  = model.get_stat_names()
    keys   = [k for k in preds if k != '__truth__']
    fig, axes = plt.subplots(len(groups), 1, figsize=(11, 4 * len(groups)), squeeze=False)
    for row, (glab, sl) in enumerate(groups.items()):
        ax  = axes[row, 0]
        idx = np.arange(sl.start or 0, sl.stop)
        x   = np.arange(len(idx))
        ax.plot(x, obs[idx], 'rx', ms=13, mew=2.5, label="Observed", zorder=5)
        if '__truth__' in preds:
            ax.plot(x, preds['__truth__'][idx], 'k^--', ms=8, lw=1.2, label="True params")
        for k, col in zip(keys, _colors(len(keys))):
            ax.plot(x, preds[k][idx], 'o-', ms=4, lw=1.2, color=col, alpha=0.85, label=labels[k])
        ax.set_xticks(x)
        ax.set_xticklabels([names[i] for i in idx], rotation=30, ha='right', fontsize=8)
        ax.set_ylabel(glab)
        ax.set_title(f"C4 — predicted vs. observed: {glab}")
        ax.legend(fontsize=7, ncol=3)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def _plot_errors(table, model, true_params, path, show=None):
    """
    C5 — normalised absolute parameter errors (heat-map) and NMAE (bars).

    HOW TO INTERPRET:
      Each cell = |estimate − true| as a % of the parameter's range.
      Light = small error.  Columns that are dark for EVERY method point to
      a poorly identifiable parameter rather than to a bad method.
    """
    if true_params is None:
        return None
    rng_w = model.upper_bounds - model.lower_bounds
    err   = np.array([[table.loc[m, f"{p} |err|"] / rng_w[i]
                       for i, p in enumerate(model.param_names)] for m in table.index]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(table) + 2.5),
                             gridspec_kw={'width_ratios': [max(2, model.n_params), 3]})
    im = axes[0].imshow(err, cmap='Reds', aspect='auto', vmin=0)
    axes[0].set_xticks(range(model.n_params))
    axes[0].set_xticklabels(model.param_names, rotation=20)
    axes[0].set_yticks(range(len(table)))
    axes[0].set_yticklabels(table.index)
    for a in range(err.shape[0]):
        for b in range(err.shape[1]):
            axes[0].text(b, a, f"{err[a, b]:.1f}%", ha='center', va='center', fontsize=8)
    fig.colorbar(im, ax=axes[0], label='|error| (% of range)')
    axes[0].set_title("C5 — normalised parameter error")
    axes[1].barh(table.index, table['NMAE'] * 100, color=_colors(len(table)))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("NMAE (% of range)  — lower is better")
    axes[1].set_title("C5 — mean normalised absolute error")
    plt.tight_layout()
    return finish_figure(fig, path, show)


def _plot_reeval(reeval, labels, ref_key, path, show=None):
    """
    C6 — loss at each estimate, re-evaluated with fresh simulations.

    HOW TO INTERPRET:
      Box = distribution of the loss over independent simulations at the
      method's estimate.  The green band is the reference (true parameters,
      or the best method on real data): it is the "noise floor" — no method
      can be systematically better than the truth.  Boxes overlapping the
      band = fit as good as the truth; boxes clearly above = worse fit.
    """
    keys = [k for k in reeval if k != '__truth__']
    data = [reeval[k] for k in keys]
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(keys) + 3), 4.6))
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(np.arange(1, len(keys) + 1))
    ax.set_xticklabels([labels[k] for k in keys], rotation=20)
    ref = reeval[ref_key]
    ax.axhspan(np.quantile(ref, 0.25), np.quantile(ref, 0.75), color='green', alpha=0.15,
               label='reference IQR (true params)' if ref_key == '__truth__' else 'reference IQR (best method)')
    ax.axhline(np.median(ref), color='green', linestyle='--')
    ax.set_yscale('log')
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("C6 — re-evaluated loss at each estimate (fresh simulations)\n"
                 "inside / near the green band = as good as the reference")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def _plot_tradeoff(table, true_params, path, show=None):
    """
    C7 — accuracy vs. cost.

    HOW TO INTERPRET:
      Bottom-left = accurate AND cheap (best).  Methods not dominated by any
      other (no other method is both better and cheaper) form the Pareto front.
    """
    acc_col = 'NMAE' if true_params is not None else 'Re-eval loss mean'
    fig, ax = plt.subplots(figsize=(8, 5))
    for (m, row), col in zip(table.iterrows(), _colors(len(table))):
        ax.scatter(row['Runtime (s)'], row[acc_col], s=120, color=col, edgecolors='black', zorder=3)
        ax.annotate(m, (row['Runtime (s)'], row[acc_col]), textcoords='offset points',
                    xytext=(6, 6), fontsize=8)
    ax.set_xscale('log')
    if acc_col != 'NMAE':
        ax.set_yscale('log')
    ax.set_xlabel("Runtime (s, log scale)")
    ax.set_ylabel("NMAE (parameter error)" if acc_col == 'NMAE' else "Re-evaluated loss")
    ax.set_title("C7 — accuracy vs. cost\nbottom-left = accurate and fast")
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def _plot_ranks(ranks, path, show=None):
    """
    C8 — rank of each method on each metric (1 = best).

    HOW TO INTERPRET:
      Read row-wise: a method with small numbers everywhere is a good
      all-rounder; a method that is first in accuracy but last in speed shows
      the usual accuracy/cost trade-off.
    """
    fig, ax = plt.subplots(figsize=(1.6 * ranks.shape[1] + 4, 0.5 * len(ranks) + 2))
    im = ax.imshow(ranks.values, cmap='RdYlGn_r', aspect='auto')
    ax.set_xticks(range(ranks.shape[1]))
    ax.set_xticklabels(ranks.columns, rotation=20)
    ax.set_yticks(range(len(ranks)))
    ax.set_yticklabels(ranks.index)
    for a in range(ranks.shape[0]):
        for b in range(ranks.shape[1]):
            ax.text(b, a, f"{int(ranks.values[a, b])}", ha='center', va='center')
    fig.colorbar(im, ax=ax, label='rank (1 = best)')
    ax.set_title("C8 — ranking per metric (1 = best)")
    plt.tight_layout()
    return finish_figure(fig, path, show)
