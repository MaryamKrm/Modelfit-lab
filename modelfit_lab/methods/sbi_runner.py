"""
sbi_runner.py
=============
Simulation-Based Inference with Neural Posterior Estimation (NPE, `sbi`).

Pipeline
--------
  1. Sample parameters from the (uniform box) prior and simulate summary
     statistics for each of them  ->  training set {(theta_i, x_i)}.
  2. Train a neural density estimator q(theta | x) on the training set.
  3. Evaluate it at the observed summary x_o  ->  posterior p(theta | x_o).
  4. Draw many posterior samples (large n -> smooth, high-quality pairplots).

Unlike the optimisers, SBI returns a full DISTRIBUTION: point estimate +
uncertainty + parameter trade-offs.  It is "amortised": once trained, the
posterior for any new observation costs seconds (no new simulations).

Checkpoint / resume
-------------------
Training simulations are saved in batches (<results_dir>/checkpoints/
batch_XXXX.pt); the trained posterior and the training curve are saved too.
Re-running skips everything that is already done — useful on an HPC cluster
where a job may be killed.  A metadata file protects against re-using
checkpoints that belong to a different model / prior / budget.

Settings (config: methods.sbi)
------------------------------
  num_simulations     (10000)  training simulations
  batch_size          (1000)   simulations per checkpoint batch
  density_estimator   ('maf')  'maf' | 'nsf' | 'mdn' | 'made'
  training_batch_size (200)
  n_samples           (20000)  posterior samples at x_o
  point_estimate      ('mean') 'mean' | 'median'
  n_repeats_loss      (4)      simulator repeats to compute the loss at the estimate
  resume              (true)   re-use checkpoints if they match

Author : Maryam Karimian
Date   : March 2026
"""

import time
import json
import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..objectives import make_objective
from ..utils import finish_figure, save_json, simulate_batch, print_params, format_seconds

LABEL = "SBI (NPE)"


def make_prior(model):
    import torch
    from sbi.utils import BoxUniform
    return BoxUniform(low=torch.tensor(model.lower_bounds, dtype=torch.float32),
                      high=torch.tensor(model.upper_bounds, dtype=torch.float32))


def _density_estimator(name):
    """'maf' -> MAFConfig() on sbi >= 0.28 (string names are deprecated there)."""
    try:
        from sbi import neural_nets as nn
        configs = {'maf': 'MAFConfig', 'nsf': 'NSFConfig', 'mdn': 'MDNConfig', 'made': 'MADEConfig'}
        if isinstance(name, str) and hasattr(nn, configs.get(name.lower(), '')):
            return getattr(nn, configs[name.lower()])()
    except ImportError:
        pass
    return name


def _checkpoint_meta(model, settings):
    fixed = {k: v for k, v in model.params.items() if k not in model.param_names}
    return {
        'model':           type(model).__name__,
        'param_names':     model.param_names,
        'lower':           [float(v) for v in model.lower_bounds],
        'upper':           [float(v) for v in model.upper_bounds],
        'fixed_params':    {k: str(v) for k, v in fixed.items()},
        'num_simulations': int(settings.get('num_simulations', 10000)),
        'batch_size':      int(settings.get('batch_size', 1000)),
    }


def generate_training_data(model, settings, ckpt_dir, seed=42, n_jobs=1):
    """Phase 1 — training simulations with batch checkpointing."""
    import torch
    num_sim    = int(settings.get('num_simulations', 10000))
    batch_size = int(settings.get('batch_size', 1000))
    n_batches  = (num_sim + batch_size - 1) // batch_size

    theta_b, x_b = [], []
    for b in range(n_batches):
        f = ckpt_dir / f"batch_{b:04d}.pt"
        n_b = min(batch_size, num_sim - b * batch_size)
        if f.exists():
            data = torch.load(f, weights_only=True)
            theta_b.append(data['theta'])
            x_b.append(data['x'])
            print(f"  Loaded checkpoint {f.name}")
            continue
        print(f"  Generating batch {b + 1}/{n_batches} ({n_b} simulations, n_jobs={n_jobs})...")
        rng   = np.random.default_rng(None if seed is None else seed + 7919 * b)
        theta = rng.uniform(model.lower_bounds, model.upper_bounds, size=(n_b, model.n_params))
        x     = simulate_batch(model, theta, n_jobs=n_jobs,
                               seed=None if seed is None else seed + 1_000_003 * (b + 1))
        th_t  = torch.tensor(theta, dtype=torch.float32)
        x_t   = torch.tensor(x, dtype=torch.float32)
        torch.save({'theta': th_t, 'x': x_t}, f)
        theta_b.append(th_t)
        x_b.append(x_t)
        print(f"  Batch {b + 1} saved -> {f}")

    theta = torch.cat(theta_b, dim=0)
    x     = torch.cat(x_b, dim=0)
    ok    = torch.isfinite(x).all(dim=1)
    if (~ok).any():
        print(f"  Removed {int((~ok).sum())} simulations with NaN/inf output.")
    return theta[ok], x[ok]


def run_sbi(model, observed_summary, results_dir, settings=None, true_params=None,
            loss='relative_mse', seed=42, n_jobs=1, show=None):
    try:
        import torch
        from sbi.inference import NPE
    except ImportError:
        raise ImportError("Install sbi and torch:  pip install sbi")

    settings    = settings or {}
    results_dir = Path(results_dir)
    ckpt_dir    = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Checkpoint compatibility ─────────────────────────────────────────────
    meta      = _checkpoint_meta(model, settings)
    meta_file = ckpt_dir / "checkpoint_meta.json"
    if meta_file.exists() and settings.get('resume', True):
        old = json.loads(meta_file.read_text())
        if old != meta:
            raise RuntimeError(
                f"Checkpoints in {ckpt_dir} were made with different settings "
                "(model, prior or budget).  Delete that folder, change `run_name`, "
                "or set `resume: false` in methods.sbi.")
    elif not settings.get('resume', True):
        for f in ckpt_dir.glob("*"):
            f.unlink()
    meta_file.write_text(json.dumps(meta, indent=2))

    t_start = time.time()

    # ── Phase 1: training simulations ───────────────────────────────────────
    print(f"Starting {LABEL}: {meta['num_simulations']} training simulations...")
    t0 = time.time()
    theta_train, x_train = generate_training_data(model, settings, ckpt_dir, seed, n_jobs)
    sim_time = time.time() - t0
    print(f"[runtime] SBI simulations: {format_seconds(sim_time)}  "
          f"(theta {tuple(theta_train.shape)}, x {tuple(x_train.shape)})")

    # ── Phase 2: train NPE (checkpointed) ───────────────────────────────────
    prior       = make_prior(model)
    post_ckpt   = ckpt_dir / "posterior.pkl"
    curve_ckpt  = ckpt_dir / "training_curve.json"
    t1 = time.time()
    if post_ckpt.exists():
        with open(post_ckpt, 'rb') as f:
            posterior = pickle.load(f)
        curve = json.loads(curve_ckpt.read_text()) if curve_ckpt.exists() else {}
        print("Loaded trained posterior from checkpoint.")
    else:
        print(f"Training NPE (density estimator = {settings.get('density_estimator', 'maf')})...")
        if seed is not None:
            torch.manual_seed(seed)
        npe = NPE(prior=prior,
                  density_estimator=_density_estimator(settings.get('density_estimator', 'maf')),
                  show_progress_bars=False)
        npe.append_simulations(theta_train, x_train).train(
            training_batch_size=int(settings.get('training_batch_size', 200)),
            show_train_summary=False)
        posterior = npe.build_posterior()
        summ  = getattr(npe, 'summary', None) or getattr(npe, '_summary', {}) or {}
        curve = {k: [float(v) for v in summ.get(k, [])]
                 for k in ('training_loss', 'validation_loss')}
        with open(post_ckpt, 'wb') as f:
            pickle.dump(posterior, f)
        curve_ckpt.write_text(json.dumps(curve))
        print(f"NPE trained; posterior saved -> {post_ckpt}")
    train_time = time.time() - t1
    print(f"[runtime] NPE training: {format_seconds(train_time)}")

    # ── Phase 3: posterior samples at x_o ────────────────────────────────────
    n_samples  = int(settings.get('n_samples', 20000))
    observed_x = torch.tensor(np.asarray(observed_summary), dtype=torch.float32)
    t2 = time.time()
    samples    = posterior.sample((n_samples,), x=observed_x, show_progress_bars=False)
    samples_np = samples.numpy().astype(float)
    sample_time = time.time() - t2
    runtime     = time.time() - t_start
    print(f"[runtime] posterior sampling ({n_samples} samples): {format_seconds(sample_time)}")

    stats = posterior_summary(samples_np, model)
    point = stats['median'] if settings.get('point_estimate', 'mean') == 'median' else stats['mean']

    # Loss at the point estimate (same objective as the optimisers)
    n_rep_loss = int(settings.get('n_repeats_loss', 4))
    obj        = make_objective(model, observed_summary, n_repeats=n_rep_loss, loss=loss)
    best_loss  = obj(point)

    print(f"\n{LABEL} finished in {format_seconds(runtime)}")
    print(f"{'Parameter':20s} {'True':>9s} {'Mean':>9s} {'Std':>9s}  95% CI")
    for i, name in enumerate(model.param_names):
        tv   = f"{true_params[i]:9.4f}" if true_params is not None else f"{'-':>9s}"
        flag = ""
        if true_params is not None:
            flag = "OK" if stats['ci95_low'][i] <= true_params[i] <= stats['ci95_high'][i] else "OUT OF CI"
        print(f"{name:20s} {tv} {stats['mean'][i]:9.4f} {stats['std'][i]:9.4f}  "
              f"[{stats['ci95_low'][i]:.4f}, {stats['ci95_high'][i]:.4f}]  {flag}")

    result = {
        'method':         'sbi',
        'label':          LABEL,
        'kind':           'inference',
        'best_params':    np.asarray(point, dtype=float),
        'best_loss':      float(best_loss),
        'history_loss':   [],
        'history_params': [],
        'n_evals':        int(len(theta_train)),
        'n_simulations':  int(len(theta_train)) + n_rep_loss,
        'runtime':        float(runtime),
        'extra':          {**stats,
                           'runtime_simulations': sim_time,
                           'runtime_training':    train_time,
                           'runtime_sampling':    sample_time,
                           'n_samples':           n_samples,
                           'density_estimator':   settings.get('density_estimator', 'maf'),
                           'training_curve':      curve},
        'figures':        [],
        # Objects needed by the SBI diagnostics (not saved to JSON)
        'posterior':         posterior,
        'prior':             prior,
        'posterior_samples': samples_np,
        'theta_train':       theta_train,
        'x_train':           x_train,
    }

    save_json({k: v for k, v in result.items()
               if k not in ('figures', 'posterior', 'prior', 'posterior_samples',
                            'theta_train', 'x_train')},
              results_dir / "sbi_result.json")
    np.save(results_dir / "sbi_posterior_samples.npy", samples_np)
    _write_posterior_txt(stats, model, true_params, results_dir / "sbi_posterior_summary.txt")

    figs = [
        plot_training_curve(curve, results_dir / "sbi_training_curve.png", show),
        plot_pairplot(samples_np, model, true_params, results_dir / "sbi_pairplot.png", show),
        plot_pairplot(samples_np, model, true_params, results_dir / "sbi_pairplot_full_prior.png",
                      show, zoom=False),
        plot_marginals(samples_np, model, true_params, stats, results_dir / "sbi_marginals.png", show),
        plot_posterior_correlation(samples_np, model, results_dir / "sbi_posterior_correlation.png", show),
    ]
    result['figures'] = [f for f in figs if f is not None]
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Posterior summaries and plots
# ─────────────────────────────────────────────────────────────────────────────

def posterior_summary(samples_np, model) -> dict:
    prior_std = (model.upper_bounds - model.lower_bounds) / np.sqrt(12.0)
    std       = samples_np.std(axis=0)
    return {
        'mean':        samples_np.mean(axis=0),
        'median':      np.median(samples_np, axis=0),
        'std':         std,
        'ci95_low':    np.quantile(samples_np, 0.025, axis=0),
        'ci95_high':   np.quantile(samples_np, 0.975, axis=0),
        # 1 = posterior much narrower than the prior (data very informative)
        # 0 = posterior as wide as the prior (data uninformative)
        'contraction': 1.0 - (std ** 2) / (prior_std ** 2),
    }


def _write_posterior_txt(stats, model, true_params, path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write("Posterior summary (mean +/- std, median, 95% CI, contraction)\n")
        f.write("=" * 70 + "\n")
        for i, name in enumerate(model.param_names):
            f.write(f"{name:20s}  mean={stats['mean'][i]:.5f}  std={stats['std'][i]:.5f}  "
                    f"median={stats['median'][i]:.5f}  "
                    f"95%CI=[{stats['ci95_low'][i]:.5f}, {stats['ci95_high'][i]:.5f}]  "
                    f"contraction={stats['contraction'][i]:.3f}")
            if true_params is not None:
                f.write(f"  true={true_params[i]:.5f}")
            f.write("\n")
    print(f"Posterior numeric summary -> {path}")


def plot_training_curve(curve, path, show=None):
    """
    NPE training / validation loss per epoch.

    HOW TO INTERPRET:
      Both curves should decrease and flatten.  Training stops automatically
      when the validation loss has not improved for 20 epochs.  A validation
      curve that rises while the training curve keeps falling = over-fitting
      (more simulations needed).  A curve still falling steeply at the end =
      the network could benefit from more training data.
    """
    if not curve or not curve.get('training_loss'):
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(curve['training_loss'], label='Training loss')
    if curve.get('validation_loss'):
        ax.plot(curve['validation_loss'], label='Validation loss')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (negative log-probability)")
    ax.set_title("SBI — NPE training curve\n"
                 "Interpretation: both curves should decrease and flatten")
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    plt.tight_layout()
    return finish_figure(fig, path, show)


def plot_pairplot(samples_np, model, true_params, path, show=None, zoom=True):
    """
    Posterior pairplot (marginals on the diagonal, pairwise joints off-diagonal).

    HOW TO INTERPRET:
      Diagonal: marginal posterior of each parameter.  Off-diagonal: joint
      posterior of each pair.  Narrow marginals = the data are informative.
      Tilted / elongated joints = the two parameters trade off.
      The red star (if shown) marks the true parameters.
      The zoomed version shows the region where the posterior lives (high
      resolution); the full version shows it within the whole prior range.
    """
    from sbi.analysis import pairplot
    lo_b, hi_b = model.lower_bounds, model.upper_bounds
    if zoom:
        lo = np.quantile(samples_np, 0.001, axis=0)
        hi = np.quantile(samples_np, 0.999, axis=0)
        if true_params is not None:
            lo = np.minimum(lo, true_params)
            hi = np.maximum(hi, true_params)
        pad = 0.15 * (hi - lo) + 1e-9
        lo, hi = np.maximum(lo - pad, lo_b), np.minimum(hi + pad, hi_b)
    else:
        lo, hi = lo_b, hi_b
    limits = [(float(a), float(b)) for a, b in zip(lo, hi)]
    size   = max(6, 2.6 * model.n_params)
    points = None if true_params is None else [np.asarray(true_params, dtype=float)]
    try:
        fig, _ = pairplot(samples_np, points=points, limits=limits, labels=model.param_names,
                          figsize=(size, size), upper='kde', diag='kde',
                          fig_kwargs={'points_colors': ['red'],
                                      'points_offdiag': {'marker': '*', 'markersize': 14}})
    except Exception:
        fig, _ = pairplot(samples_np, points=points, limits=limits, labels=model.param_names,
                          figsize=(size, size))
    fig.suptitle(f"SBI (NPE) posterior — pairplot ({len(samples_np)} samples, "
                 f"{'zoomed on the posterior' if zoom else 'full prior range'})\n"
                 "Red star = true parameters", fontsize=13, y=1.02)
    return finish_figure(fig, path, show, dpi=200)


def plot_marginals(samples_np, model, true_params, stats, path, show=None):
    """
    Marginal posteriors with 95% credible interval and the (uniform) prior.

    HOW TO INTERPRET:
      Blue histogram = posterior; grey dashed = prior density.
      Red dotted = 95% CI; orange = median; black dashed = true value.
      Recovery is successful if the black line falls inside the red lines.
      A posterior much narrower than the prior = the data constrain the
      parameter; a posterior as flat as the prior = they do not.
    """
    n = model.n_params
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4), squeeze=False)
    for i, name in enumerate(model.param_names):
        ax = axes[0, i]
        ax.hist(samples_np[:, i], bins=60, density=True, color='steelblue', alpha=0.7,
                label='Posterior')
        ax.axhline(1.0 / (model.upper_bounds[i] - model.lower_bounds[i]), color='grey',
                   linestyle='--', linewidth=1.5, label='Prior (uniform)')
        ax.axvline(stats['ci95_low'][i], color='red', linestyle=':', linewidth=1.5)
        ax.axvline(stats['ci95_high'][i], color='red', linestyle=':', linewidth=1.5, label='95% CI')
        ax.axvline(stats['median'][i], color='orange', linewidth=2, label='Median')
        if true_params is not None:
            ax.axvline(true_params[i], color='black', linestyle='--', linewidth=2, label='True')
        ax.set_xlim(model.lower_bounds[i], model.upper_bounds[i])
        ax.set_title(f"{name}\ncontraction = {stats['contraction'][i]:.2f}", fontsize=11)
        ax.set_xlabel("Value")
        if i == 0:
            ax.set_ylabel("Density")
        ax.legend(fontsize=7)
    fig.suptitle("SBI marginal posteriors with 95% credible intervals", fontsize=13)
    plt.tight_layout()
    return finish_figure(fig, path, show)


def plot_posterior_correlation(samples_np, model, path, show=None):
    """
    Pearson correlation between posterior samples of every parameter pair.

    HOW TO INTERPRET:
      |r| > 0.5 -> the two parameters are not independently identifiable
      (their effects on the summary statistics compensate each other).
      r ~ 0     -> they are constrained independently.
    """
    if model.n_params < 2:
        return None
    corr = np.corrcoef(samples_np.T)
    n    = model.n_params
    fig, ax = plt.subplots(figsize=(1.3 * n + 3.5, 1.1 * n + 3))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(n))
    ax.set_xticklabels(model.param_names, rotation=45, ha='right')
    ax.set_yticks(range(n))
    ax.set_yticklabels(model.param_names)
    for a in range(n):
        for b in range(n):
            ax.text(b, a, f"{corr[a, b]:.2f}", ha='center', va='center', fontsize=9)
    fig.colorbar(im, ax=ax, label='Pearson r')
    ax.set_title("Posterior parameter correlation")
    plt.tight_layout()
    return finish_figure(fig, path, show)
