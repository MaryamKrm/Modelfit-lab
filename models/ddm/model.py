"""
model.py  (ddm)
===============
The social-contagion Drift-Diffusion Model (2nd-order static DDM with
all-to-all social connectivity) wrapped as a Modelfit-lab model.

Objectives
----------
Conformity and response time, compressed into a 14-dimensional summary
vector (see simulator.compute_summary_stats):
  [0:7]  conformity (%) : mean, std, q10, q25, q50, q75, q90
  [7:14] RT (s)         : mean, std, q10, q25, q50, q75, q90

Each simulator call already averages over `participants` x `trials` DDM
trials, so one call returns one "data set" of the size of the experiment.

Which parameters are free (e.g. mu, gamma_beta) and the values of the fixed
ones (signal_amplitude, gamma, reliability_ind, ...) are set in the config
(configs/ddm_2d.yaml, configs/ddm_5d.yaml).

Author : Maryam Karimian
Date   : March 2026
"""

import numpy as np
import matplotlib.pyplot as plt

from modelfit_lab import BaseModel
from modelfit_lab.utils import finish_figure

from .simulator import run_simulation_standalone, compute_summary_stats, default_test_params

STAT_LABELS = ["Mean", "Std", "q10", "q25", "Median", "q75", "q90"]


class DDMModel(BaseModel):
    """Social-contagion DDM, standalone all-to-all simulator (no input files)."""

    name           = "Social-contagion DDM (2nd-order static, all-to-all)"
    default_params = default_test_params()
    stat_names     = [f"Conf-{s}" for s in STAT_LABELS] + [f"RT-{s}" for s in STAT_LABELS]
    stat_groups    = {'Conformity (%)':    slice(0, 7),
                      'Response time (s)': slice(7, 14)}

    def simulate(self, params: dict):
        p = dict(params)
        # keep derived settings consistent with the (possibly overridden) inputs
        p['steps']      = int(p['simtime'] / p['dt'])
        p['iterations'] = int(p['participants']) * int(p['trials'])
        return run_simulation_standalone(p)

    def summary_stats(self, raw) -> np.ndarray:
        return compute_summary_stats(raw['conformity'], raw['response_time'])

    def plot_data(self, raw, results_dir, show=None):
        """
        Distribution of the (synthetic) observed data.

        HOW TO INTERPRET:
          Left: per-participant conformity (%).  Values > 50 % indicate social
          influence (participants tend to follow the social cue).
          Right: per-participant median response time (s).  Long tails or
          bimodality can indicate parameter regimes near the boundary.
        """
        conf, rt = raw['conformity'], raw['response_time']
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(conf, bins=25, color='steelblue', edgecolor='white')
        axes[0].axvline(np.nanmean(conf), color='red', linestyle='--',
                        label=f"mean = {np.nanmean(conf):.1f}%")
        axes[0].set_xlabel("Conformity (%)")
        axes[0].set_ylabel("Count (participants)")
        axes[0].set_title("Conformity distribution\n(objective 1: social influence strength)")
        axes[0].legend()
        axes[1].hist(rt[np.isfinite(rt)], bins=25, color='darkorange', edgecolor='white')
        axes[1].axvline(np.nanmedian(rt), color='red', linestyle='--',
                        label=f"median = {np.nanmedian(rt):.2f}s")
        axes[1].set_xlabel("Median RT (s)")
        axes[1].set_ylabel("Count (participants)")
        axes[1].set_title("Response-time distribution\n(objective 2: decision speed)")
        axes[1].legend()
        plt.tight_layout()
        return finish_figure(fig, results_dir / "observed_data_eda.png", show)
