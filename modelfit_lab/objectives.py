"""
objectives.py
=============
Loss (distance) functions between simulated and observed summary statistics,
and the shared objective factory used by every optimisation method.

Available losses
----------------
  'relative_mse'  (default) mean( ((sim - obs) / (|obs| + eps))^2 )
                  Each statistic is scaled by its own observed magnitude, so
                  statistics with different units (e.g. % and seconds) get a
                  comparable weight.
  'mse'           mean( (sim - obs)^2 )       — only if all stats share a scale.
  'mae'           mean( |sim - obs| / (|obs| + eps) )  — relative, less sensitive
                  to single badly-fitted statistics.

A custom callable f(sim, obs) -> float can also be passed instead of a name.

Author : Maryam Karimian
Date   : March 2026
"""

import numpy as np

EPS = 1e-8


# ─── Loss functions ──────────────────────────────────────────────────────────
def relative_mse(sim: np.ndarray, obs: np.ndarray) -> float:
    denom = np.abs(obs) + EPS
    return float(np.mean(((sim - obs) / denom) ** 2))


def mse(sim: np.ndarray, obs: np.ndarray) -> float:
    return float(np.mean((sim - obs) ** 2))


def relative_mae(sim: np.ndarray, obs: np.ndarray) -> float:
    denom = np.abs(obs) + EPS
    return float(np.mean(np.abs(sim - obs) / denom))


LOSSES = {
    'relative_mse': relative_mse,
    'mse':          mse,
    'mae':          relative_mae,
}


def get_loss(loss):
    """Return a loss callable from a name or a callable."""
    if callable(loss):
        return loss
    if loss not in LOSSES:
        raise ValueError(f"Unknown loss '{loss}'. Choose one of {list(LOSSES)} "
                         "or pass a callable f(sim, obs) -> float.")
    return LOSSES[loss]


# ─── Shared objective factory ────────────────────────────────────────────────
def make_objective(model,
                   observed_summary: np.ndarray,
                   n_repeats: int = 1,
                   loss='relative_mse'):
    """
    Return a scalar objective function theta -> loss for any optimiser.

    Parameters
    ----------
    model            : BaseModel
    observed_summary : np.ndarray, shape (n_stats,)
    n_repeats        : int
        Number of independent simulator calls per evaluation.  The loss is
        averaged over the repeats to reduce stochastic noise.  Note that one
        simulator call may itself already average over many trials (as the
        DDM does over participants x trials).
    loss             : str or callable

    Returns
    -------
    objective : callable (theta) -> float
        With attributes
          objective.history = {'params': [...], 'losses': [...]}
          objective.n_simulations  (total simulator calls so far)
    """
    loss_fn  = get_loss(loss)
    observed = np.asarray(observed_summary, dtype=float)
    history  = {'params': [], 'losses': []}

    def objective(theta):
        theta_c = model.clip(theta)
        losses  = []
        for _ in range(n_repeats):
            sim = model.simulate_summary(theta_c)
            val = loss_fn(sim, observed)
            # A failed simulation (NaN) is treated as a very bad fit
            losses.append(val if np.isfinite(val) else 1e6)
        avg_loss = float(np.mean(losses))
        history['params'].append(theta_c.copy())
        history['losses'].append(avg_loss)
        objective.n_simulations += n_repeats
        return avg_loss

    objective.history       = history
    objective.n_simulations = 0
    objective.n_repeats     = n_repeats
    return objective


def batch_loss(model, thetas, observed_summary, n_repeats=1, loss='relative_mse',
               n_jobs=1, seed=None, verbose=False) -> np.ndarray:
    """
    Loss for many parameter vectors at once (optionally in parallel).
    Used by population / grid methods (grid search, CMA-ES).

    Returns
    -------
    np.ndarray, shape (n,) — loss averaged over `n_repeats` simulations each.
    """
    from .utils import simulate_batch
    loss_fn = get_loss(loss)
    obs     = np.asarray(observed_summary, dtype=float)
    thetas  = np.atleast_2d([model.clip(t) for t in thetas])
    rep     = np.repeat(thetas, n_repeats, axis=0)
    sims    = simulate_batch(model, rep, n_jobs=n_jobs, seed=seed, verbose=verbose)
    vals    = np.array([loss_fn(s, obs) for s in sims])
    vals[~np.isfinite(vals)] = 1e6
    return vals.reshape(len(thetas), n_repeats).mean(axis=1)


def reevaluate_loss(model, theta, observed_summary, n_reeval=20,
                    loss='relative_mse') -> np.ndarray:
    """
    Evaluate the loss at a FIXED parameter vector with `n_reeval` fresh,
    independent simulations.

    WHY:
      The "best loss" reported by an optimiser on a noisy simulator is
      optimistically biased (the optimiser keeps the luckiest evaluation —
      "winner's curse").  Re-evaluating with fresh simulations gives an
      honest, comparable estimate of how well each method's estimate fits.
    """
    loss_fn = get_loss(loss)
    obs     = np.asarray(observed_summary, dtype=float)
    theta   = model.clip(theta)
    return np.array([loss_fn(model.simulate_summary(theta), obs) for _ in range(n_reeval)])
