"""
sbi_diagnostics.py
==================
Validation of an SBI posterior estimator:

  1. Simulation-Based Calibration (SBC)          — GLOBAL calibration.
  2. Local Classifier Two-Sample Test (L-C2ST)   — LOCAL correctness at x_o.
  3. Model misspecification checks               — is x_o something the
                                                   simulator can produce?

All three need simulations that the network has NOT seen during training
(a "hold-out" set: theta ~ prior, x ~ simulator(theta)).  The hold-out set
is simulated once, cached in <sbi results>/checkpoints/holdout.pt and shared
by SBC and L-C2ST.

Each check returns {'name', 'metrics', 'interpretation', 'figures',
'runtime'}; the interpretation is written in plain words and also goes into
the HTML report.

References
----------
sbi tutorials:  11_diagnostics_simulation_based_calibration,
                13_diagnostics_lc2st,
                21_diagnostics_misspecification_checks
(https://sbi.readthedocs.io/en/stable/advanced_tutorials/)

Author : Maryam Karimian
Date   : March 2026
"""

import time
import inspect
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..utils import finish_figure, simulate_batch, format_seconds


# ─────────────────────────────────────────────────────────────────────────────
# Shared hold-out set
# ─────────────────────────────────────────────────────────────────────────────

def get_holdout(model, n, ckpt_dir, n_jobs=1, seed=42):
    """Simulate (or load) n held-out (theta, x) pairs from the prior."""
    import torch
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    f = ckpt_dir / "holdout.pt"
    if f.exists():
        data = torch.load(f, weights_only=True)
        if len(data['theta']) >= n:
            print(f"Loaded {len(data['theta'])} hold-out simulations from checkpoint.")
            return data['theta'][:n], data['x'][:n]
    print(f"Simulating {n} hold-out (theta, x) pairs for SBC / L-C2ST (n_jobs={n_jobs})...")
    rng   = np.random.default_rng(None if seed is None else seed + 424242)
    theta = rng.uniform(model.lower_bounds, model.upper_bounds, size=(n, model.n_params))
    x     = simulate_batch(model, theta, n_jobs=n_jobs,
                           seed=None if seed is None else seed + 99_000_017)
    ok    = np.isfinite(x).all(axis=1)
    th_t  = torch.tensor(theta[ok], dtype=torch.float32)
    x_t   = torch.tensor(x[ok], dtype=torch.float32)
    torch.save({'theta': th_t, 'x': x_t}, f)
    return th_t, x_t


# ─────────────────────────────────────────────────────────────────────────────
# 1. Simulation-Based Calibration
# ─────────────────────────────────────────────────────────────────────────────

def run_sbc_check(model, posterior, thetas, xs, results_dir,
                  num_posterior_samples=1000, show=None):
    """
    SBC: for many (theta_i, x_i) from the prior/simulator, rank theta_i among
    posterior samples drawn given x_i.  If the posterior is calibrated, the
    true value is sometimes low, sometimes high, sometimes in the middle of
    the posterior -> ranks are UNIFORM (flat histogram).

    HOW TO INTERPRET the rank histogram (per parameter):
      flat (inside the grey band)          -> well calibrated
      piled up on the RIGHT (high ranks)   -> true values are usually larger
                                              than the posterior -> it UNDER-estimates
      piled up on the LEFT  (low ranks)    -> the posterior OVER-estimates
      U-shape (both ends)                  -> posterior too NARROW (over-confident)
      hill / ∩-shape (middle)              -> posterior too WIDE (under-confident)
    Quantitative: KS p-value > 0.05 and C2ST accuracy on ranks ≈ 0.5.
    """
    from sbi.diagnostics import run_sbc, check_sbc
    from sbi.analysis.plot import sbc_rank_plot

    t0 = time.time()
    n  = len(thetas)
    print(f"Running SBC: {n} hold-out pairs x {num_posterior_samples} posterior samples...")
    ranks, dap = run_sbc(thetas, xs, posterior, num_posterior_samples=num_posterior_samples,
                         num_workers=1, show_progress_bar=False)
    checks = check_sbc(ranks, thetas, dap, num_posterior_samples=num_posterior_samples)
    ks   = checks['ks_pvals'].numpy()
    c2r  = checks['c2st_ranks'].numpy()
    c2d  = checks['c2st_dap'].numpy()
    figs = []

    fig, _ = sbc_rank_plot(ranks, num_posterior_samples, plot_type="hist", num_bins=None,
                           parameter_labels=model.param_names,
                           figsize=(4.2 * model.n_params, 3.6))
    fig.suptitle("SBC rank histograms — flat (inside grey band) = calibrated", y=1.04)
    figs.append(finish_figure(fig, results_dir / "sbc_rank_hist.png", show))
    fig, _ = sbc_rank_plot(ranks, num_posterior_samples, plot_type="cdf",
                           parameter_labels=model.param_names)
    fig.suptitle("SBC rank ECDF — inside the grey band = calibrated")
    figs.append(finish_figure(fig, results_dir / "sbc_rank_cdf.png", show))

    # ── Plain-language interpretation, one line per parameter ────────────────
    u      = ranks.numpy().astype(float) / num_posterior_samples      # in [0, 1]
    lines  = []
    flags  = []
    for i, name in enumerate(model.param_names):
        m      = u[:, i].mean()
        v      = u[:, i].var()
        z_bias = (m - 0.5) / np.sqrt(1 / 12 / n)
        z_disp = (v - 1 / 12) / np.sqrt((1 / 80 - 1 / 144) / n)
        issues = []
        if z_bias > 3:
            issues.append("it tends to UNDER-estimate (true values often above the posterior)")
        elif z_bias < -3:
            issues.append("it tends to OVER-estimate (true values often below the posterior)")
        if z_disp > 3:
            issues.append("it is OVER-confident (too narrow; U-shaped ranks)")
        elif z_disp < -3:
            issues.append("it is UNDER-confident (too wide; hill-shaped ranks)")
        ok = ks[i] > 0.05 and not issues
        flags.append(ok)
        if ok:
            lines.append(f"{name}: well calibrated (KS p = {ks[i]:.3f}, C2ST on ranks = {c2r[i]:.2f}) — "
                         "the posterior's uncertainty can be trusted.")
        else:
            why = "; ".join(issues) if issues else "the ranks are not uniform"
            lines.append(f"{name}: possible mis-calibration (KS p = {ks[i]:.3f}, C2ST = {c2r[i]:.2f}): {why}.")
    overall = ("Overall: the posterior is calibrated for every parameter."
               if all(flags) else
               "Overall: at least one parameter is not perfectly calibrated — more training "
               "simulations, a different density estimator or more informative summary "
               "statistics may help. Treat its credible intervals with care.")
    interp = " ".join(lines) + " " + overall
    runtime = time.time() - t0
    print("SBC:", interp)
    print(f"[runtime] SBC: {format_seconds(runtime)}")
    return {'name': 'sbc',
            'metrics': {'ks_pvals': ks, 'c2st_ranks': c2r, 'c2st_dap': c2d,
                        'num_sbc_samples': n, 'num_posterior_samples': num_posterior_samples},
            'interpretation': interp, 'figures': figs, 'runtime': runtime}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Local Classifier Two-Sample Test
# ─────────────────────────────────────────────────────────────────────────────

def run_lc2st_check(model, posterior, thetas_cal, xs_cal, observed_summary, results_dir,
                    n_eval=2000, alpha=0.05, num_trials_null=100, classifier='mlp',
                    seed=42, show=None):
    """
    L-C2ST: is the estimated posterior q(theta | x_o) equal to the true
    posterior p(theta | x_o) AT THE OBSERVATION x_o?

    A classifier is trained to tell apart joint samples (theta, x) from the
    simulator and (theta', x) with theta' drawn from the estimated posterior.
    At x_o, if the posterior is correct the classifier is no better than a
    coin flip (predicted probabilities ≈ 0.5).  The test statistic is the
    mean squared distance of these probabilities from 0.5; its null
    distribution comes from classifiers trained on permuted (= correct) data.

    HOW TO INTERPRET:
      p > alpha (reject = False) -> no detectable discrepancy: the posterior
                                    is locally trustworthy at x_o.
      p < alpha (reject = True)  -> the classifier CAN tell them apart: the
                                    posterior is locally wrong at x_o (biased,
                                    too narrow/wide or wrong shape).
      P-P plot: the red curve inside the grey band = consistent.
    One failed local test does not mean SBI failed everywhere — x_o may be a
    hard case (e.g. weakly identifiable parameters).
    """
    import torch
    from sbi.diagnostics.lc2st import LC2ST
    from sbi.analysis.plot import pp_plot_lc2st

    t0 = time.time()
    x_o = torch.tensor(np.asarray(observed_summary), dtype=torch.float32)
    print(f"L-C2ST: sampling 1 posterior draw for each of {len(xs_cal)} calibration points...")
    post_cal = posterior.sample_batched((1,), x=xs_cal, max_sampling_batch_size=500,
                                        show_progress_bars=False)[0]

    kw = dict(xs=xs_cal, posterior_samples=post_cal, classifier=classifier,
              num_ensemble=1, num_trials_null=num_trials_null)
    sig = inspect.signature(LC2ST.__init__).parameters
    kw['prior_samples' if 'prior_samples' in sig else 'thetas'] = thetas_cal
    if 'seed' in sig:
        kw['seed'] = int(seed) if seed is not None else 1
    lc2st = LC2ST(**kw)

    print("Training L-C2ST classifiers (null hypothesis + observed)...")
    lc2st.train_under_null_hypothesis()
    lc2st.train_on_observed_data()

    theta_o = posterior.sample((n_eval,), x=x_o, show_progress_bars=False)
    T_data  = float(lc2st.get_statistic_on_observed_data(theta_o=theta_o, x_o=x_o))
    T_null, probs_null = _lc2st_null(lc2st, theta_o, x_o)
    p_val   = float(lc2st.p_value(theta_o=theta_o, x_o=x_o))
    reject  = bool(lc2st.reject_test(theta_o=theta_o, x_o=x_o, alpha=alpha))
    figs    = []

    # Test statistic vs. null distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(T_null, bins=40, density=True, alpha=0.6, label="Null distribution (H0)")
    ax.axvline(T_data, color='red', linewidth=2, label=f"Observed T = {T_data:.4f}")
    ax.axvline(np.quantile(T_null, 1 - alpha), color='black', linestyle='--',
               label=f"{100 * (1 - alpha):.0f}% quantile of H0")
    ax.set_xlabel("Test statistic (MSE of classifier probability from 0.5)")
    ax.set_ylabel("Density")
    ax.set_title(f"L-C2ST at x_o: p-value = {p_val:.3f}  |  reject H0: {reject}\n"
                 "Red line left of the dashed line = posterior locally consistent")
    ax.legend(fontsize=8)
    plt.tight_layout()
    figs.append(finish_figure(fig, results_dir / "lc2st_test_statistic.png", show))

    # P-P plot
    try:
        probs_data = _lc2st_probs_data(lc2st, theta_o, x_o)
        if probs_null is None or probs_data is None:
            raise RuntimeError("classifier probabilities not available in this sbi version")
        fig, ax = plt.subplots(figsize=(6, 5))
        pp_plot_lc2st(probs=[probs_data], probs_null=probs_null, conf_alpha=alpha,
                      labels=["Classifier probabilities at x_o"], colors=["red"], ax=ax)
        ax.set_title(f"L-C2ST P-P plot at x_o (p = {p_val:.3f})\n"
                     "inside grey band = consistent")
        plt.tight_layout()
        figs.append(finish_figure(fig, results_dir / "lc2st_pp_plot.png", show))
    except Exception as e:
        print(f"  L-C2ST P-P plot skipped: {e}")
        plt.close('all')

    if reject:
        interp = (f"L-C2ST REJECTS local consistency at the observed data (p = {p_val:.3f} < {alpha}). "
                  "A classifier can distinguish the estimated posterior from the true one at x_o, so the "
                  "posterior is locally inaccurate here (biased, too narrow/wide or wrongly shaped). "
                  "Consider more training simulations, another density estimator, or check "
                  "identifiability; this does not necessarily mean the posterior is wrong elsewhere.")
    else:
        interp = (f"L-C2ST finds NO significant discrepancy at the observed data (p = {p_val:.3f} > {alpha}). "
                  "A classifier cannot tell the estimated posterior from the true one at x_o, so the "
                  "posterior can be trusted locally for this observation.")
    runtime = time.time() - t0
    print("L-C2ST:", interp)
    print(f"[runtime] L-C2ST: {format_seconds(runtime)}")
    return {'name': 'lc2st',
            'metrics': {'T_data': T_data, 'p_value': p_val, 'reject': reject, 'alpha': alpha,
                        'num_cal': int(len(xs_cal))},
            'interpretation': interp, 'figures': figs, 'runtime': runtime}


def _lc2st_null(lc2st, theta_o, x_o):
    """(statistics under H0, classifier probabilities under H0) for old and new sbi."""
    res = lc2st.get_statistics_under_null_hypothesis(theta_o=theta_o, x_o=x_o)
    if hasattr(res, 'scores'):                               # sbi >= 0.28: LC2STScores
        return np.asarray(res.scores, dtype=float), res.probabilities
    try:                                                     # older sbi
        probs, stats = lc2st.get_statistics_under_null_hypothesis(theta_o=theta_o, x_o=x_o,
                                                                  return_probs=True)
        return np.asarray(stats, dtype=float), probs
    except TypeError:
        return np.asarray(res, dtype=float), None


def _lc2st_probs_data(lc2st, theta_o, x_o):
    """Classifier probabilities on the observed data for old and new sbi."""
    try:
        res = lc2st.get_scores(theta_o=theta_o, x_o=x_o, trained_clfs=lc2st.trained_clfs)
        if hasattr(res, 'probabilities'):
            return res.probabilities
    except TypeError:
        pass
    probs, _ = lc2st.get_scores(theta_o=theta_o, x_o=x_o, return_probs=True,
                                trained_clfs=lc2st.trained_clfs)
    return probs


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model misspecification
# ─────────────────────────────────────────────────────────────────────────────

def misspecification_needed(observed_source: str) -> tuple:
    """Is a misspecification check necessary?  Returns (needed: bool, reason: str)."""
    if observed_source == 'synthetic':
        return False, (
            "Not strictly necessary here: the 'observed' data were generated by the SAME "
            "simulator, with parameters inside the prior, that was used to train SBI. By "
            "construction the model is correctly specified, so the check should pass. It is "
            "still run as a sanity check and to demonstrate the method.")
    return True, (
        "NECESSARY: the observed data come from the real world (e.g. human participants), "
        "whose behaviour may include processes the simulator does not contain (learning, "
        "fatigue, lapses, ...). Neural posterior estimators can give confidently WRONG "
        "answers for data unlike anything seen in training, so we first test whether x_o "
        "looks like data the simulator can produce.")


def run_misspecification_check(model, x_reference, observed_summary, results_dir,
                               observed_source='synthetic', n_shuffle=1000,
                               max_samples=1000, alpha=0.05, show=None):
    """
    Two complementary checks of whether x_o is "typical" for the simulator:

    (a) MMD test (sbi.diagnostics.misspecification, x-space):
        Maximum Mean Discrepancy between x_o and simulated summaries; p < alpha
        -> x_o is an outlier -> misspecification.
    (b) Per-statistic prior-predictive percentile:
        where does each observed statistic fall among the simulated ones?
        Values outside the central 99% of ALL prior simulations cannot be
        reproduced by any parameter in the prior.

    HOW TO INTERPRET:
      p > alpha and all statistics inside the simulated range -> no evidence of
      misspecification; SBI results can be trusted (subject to SBC / L-C2ST).
      Otherwise -> the model (or the prior) cannot produce the observed data;
      revise the model, the prior bounds or the summary statistics before
      trusting the posterior.
    """
    import torch
    t0     = time.time()
    needed, reason = misspecification_needed(observed_source)
    x_ref  = x_reference if torch.is_tensor(x_reference) else torch.tensor(x_reference, dtype=torch.float32)
    x_o    = torch.tensor(np.asarray(observed_summary), dtype=torch.float32)
    figs, metrics = [], {}

    # (a) MMD
    p_mmd = float('nan')
    try:
        from sbi.diagnostics.misspecification import calc_misspecification_mmd
        p_mmd, (mmds_base, mmd_obs) = calc_misspecification_mmd(
            x_obs=x_o.unsqueeze(0), x=x_ref, mode='x_space',
            n_shuffle=n_shuffle, max_samples=max_samples)
        p_mmd = float(p_mmd)
        mmds_base = np.asarray(mmds_base)
        mmd_obs   = float(mmd_obs)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(mmds_base, bins=50, alpha=0.6, color='steelblue',
                label='MMD between simulated sets (baseline)')
        ax.axvline(mmd_obs, color='darkred', linewidth=2.5, label=f"MMD(x_o, simulations) = {mmd_obs:.4g}")
        ax.set_xlabel("MMD")
        ax.set_ylabel("Count")
        ax.set_title(f"Misspecification check (MMD, x-space): p = {p_mmd:.3f}\n"
                     "red line inside the blue histogram = no misspecification")
        ax.legend(fontsize=8)
        plt.tight_layout()
        figs.append(finish_figure(fig, results_dir / "misspecification_mmd.png", show))
        metrics.update({'mmd_p_value': p_mmd, 'mmd_obs': mmd_obs})
    except Exception as e:
        print(f"  MMD misspecification test skipped: {e}")
        plt.close('all')

    # (b) Percentile of x_o among simulations, per statistic
    xr    = x_ref.numpy()
    obs   = x_o.numpy()
    pct   = np.array([(xr[:, j] < obs[j]).mean() * 100 for j in range(len(obs))])
    out   = (pct < 0.5) | (pct > 99.5)
    names = model.get_stat_names()
    med   = np.median(xr, axis=0)
    iqr   = np.subtract(*np.percentile(xr, [75, 25], axis=0))
    iqr[iqr == 0] = 1e-12
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(obs) + 2), 4.5))
    ax.boxplot((xr - med) / iqr, whis=(0.5, 99.5), showfliers=False)
    ax.scatter(np.arange(1, len(obs) + 1), (obs - med) / iqr, color=['red' if o else 'green' for o in out],
               marker='D', s=50, zorder=3, label='observed')
    ax.set_xticks(np.arange(1, len(obs) + 1))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel("(value − median) / IQR of simulations")
    ax.set_title("Observed statistics within the prior-predictive simulations\n"
                 "whiskers = central 99%; red diamond = observed outside -> cannot be produced")
    ax.legend()
    plt.tight_layout()
    figs.append(finish_figure(fig, results_dir / "misspecification_percentiles.png", show))
    metrics.update({'percentiles': pct, 'stats_outside_99': [n for n, o in zip(names, out) if o]})

    detected = (np.isfinite(p_mmd) and p_mmd < alpha) or out.any()
    interp   = reason + " Result: "
    if detected:
        interp += ("POSSIBLE MISSPECIFICATION"
                   + (f" (MMD p = {p_mmd:.3f})" if np.isfinite(p_mmd) else "")
                   + (f"; statistics outside the simulated range: {', '.join(metrics['stats_outside_99'])}"
                      if out.any() else "")
                   + ". The simulator (with this prior) does not produce data like the observed "
                     "ones; the posterior should not be trusted until the model, prior or summary "
                     "statistics are revised.")
    else:
        interp += ("no misspecification detected"
                   + (f" (MMD p = {p_mmd:.3f} > {alpha})" if np.isfinite(p_mmd) else "")
                   + "; every observed statistic lies within the range of simulated data. "
                     "The observation looks like something the model can produce.")
    runtime = time.time() - t0
    metrics.update({'needed': needed, 'detected': bool(detected)})
    print("Misspecification:", interp)
    print(f"[runtime] misspecification check: {format_seconds(runtime)}")
    return {'name': 'misspecification', 'metrics': metrics, 'interpretation': interp,
            'figures': figs, 'runtime': runtime}
