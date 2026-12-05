"""
methods
=======
Registry of all inference / optimisation methods.

Every runner has the same signature:

    run_<method>(model, observed_summary, results_dir, settings=None,
                 true_params=None, loss='relative_mse', seed=42,
                 n_jobs=1, show=None) -> result dict

To add a new method, write a function with this signature that returns the
standard result dict (see methods/_common.py) and register it below.

Author : Maryam Karimian
Date   : March 2026
"""

from .grid_search import run_grid_search
from .cmaes_runner import run_cmaes
from .scipy_optimisers import (run_differential_evolution, run_nelder_mead,
                               run_basin_hopping)
from .bayes_opt import run_bayesian_optimisation
from .sbi_runner import run_sbi

METHODS = {
    'grid_search':            run_grid_search,
    'sbi':                    run_sbi,
    'cmaes':                  run_cmaes,
    'differential_evolution': run_differential_evolution,
    'nelder_mead':            run_nelder_mead,
    'basin_hopping':          run_basin_hopping,
    'bayesian_optimisation':  run_bayesian_optimisation,
}

METHOD_LABELS = {
    'grid_search':            "Grid Search",
    'sbi':                    "SBI (NPE)",
    'cmaes':                  "CMA-ES",
    'differential_evolution': "Differential Evolution",
    'nelder_mead':            "Nelder-Mead",
    'basin_hopping':          "Basin-Hopping",
    'bayesian_optimisation':  "Bayesian Optimisation",
}

__all__ = ['METHODS', 'METHOD_LABELS'] + [f.__name__ for f in METHODS.values()]
