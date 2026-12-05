"""
model.py  (toy_gaussian)
========================
A minimal example model: data are `n_obs` draws from a Normal distribution
with unknown mean `loc` and standard deviation `scale`.

It runs in micro-seconds, so it is used
  * as a TEMPLATE — copy this file to plug in your own model,
  * as a SMOKE TEST — the whole pipeline runs on it in a few minutes.

Author : Maryam Karimian
Date   : March 2026
"""

import numpy as np
import matplotlib.pyplot as plt

from modelfit_lab import BaseModel
from modelfit_lab.utils import finish_figure

STAT_LABELS = ["Mean", "Std", "q10", "q25", "Median", "q75", "q90"]


class ToyGaussianModel(BaseModel):
    """
    Free parameters (choose in the config): loc, scale.
    Fixed parameters: n_obs (number of data points per simulation).
    """

    name           = "Toy Gaussian"
    default_params = {'loc': 0.0, 'scale': 1.0, 'n_obs': 200}
    stat_names     = STAT_LABELS
    stat_groups    = {'Data value': slice(0, 7)}

    # ── 1. Simulator: full parameter dict -> raw output ──────────────────────
    def simulate(self, params: dict):
        return np.random.normal(params['loc'], params['scale'], size=int(params['n_obs']))

    # ── 2. Summary statistics: raw output -> 1-D vector ──────────────────────
    def summary_stats(self, raw) -> np.ndarray:
        x = np.asarray(raw, dtype=float)
        q = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
        return np.concatenate([[x.mean(), x.std()], q])

    # ── 3. Optional: exploratory plot of the raw data ────────────────────────
    def plot_data(self, raw, results_dir, show=None):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(raw, bins=30, color='steelblue', edgecolor='white')
        ax.set_xlabel("value")
        ax.set_ylabel("count")
        ax.set_title("Observed (synthetic) data")
        plt.tight_layout()
        return finish_figure(fig, results_dir / "observed_data.png", show)
