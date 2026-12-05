"""
_common.py
==========
Shared code for the optimisation methods: building the standard result
dictionary, printing, saving and plotting.

Every method returns the SAME result dictionary, so the comparison and the
report never need to know which method produced it:

    {
      'method'        : str    — internal name (e.g. 'cmaes')
      'label'         : str    — display name (e.g. 'CMA-ES')
      'kind'          : 'optimisation' | 'inference' | 'grid'
      'best_params'   : np.ndarray (n_params,)   — point estimate
      'best_loss'     : float                    — loss reported by the method
      'history_loss'  : list of float            — loss of every evaluation
      'history_params': list of np.ndarray       — every evaluated theta
      'n_evals'       : int                      — objective evaluations
      'n_simulations' : int                      — simulator calls
      'runtime'       : float                    — wall-clock seconds
      'extra'         : dict                     — method-specific info
      'figures'       : list of Path             — saved figures
    }

Author : Maryam Karimian
Date   : March 2026
"""

from pathlib import Path

import numpy as np

from ..utils import save_json, print_params, format_seconds
from ..diagnostics.optimisation_plots import (
    plot_convergence, plot_final_params, plot_param_trajectories,
    plot_search_path, write_result_txt,
)


def build_result(method, label, kind, best_params, best_loss,
                 history_loss, history_params, n_simulations, runtime, extra=None):
    return {
        'method':         method,
        'label':          label,
        'kind':           kind,
        'best_params':    np.asarray(best_params, dtype=float),
        'best_loss':      float(best_loss),
        'history_loss':   [float(v) for v in history_loss],
        'history_params': [np.asarray(p, dtype=float) for p in history_params],
        'n_evals':        len(history_loss),
        'n_simulations':  int(n_simulations),
        'runtime':        float(runtime),
        'extra':          extra or {},
        'figures':        [],
    }


def finalise_result(result, model, results_dir, true_params=None, show=None,
                    plots=('convergence', 'final_params', 'trajectories', 'search_path')):
    """Print, save (json + txt) and plot a method result."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    name, label = result['method'], result['label']

    print(f"\n{label} finished in {format_seconds(result['runtime'])}  "
          f"(evaluations = {result['n_evals']}, simulator calls = {result['n_simulations']})")
    print(f"  Best loss = {result['best_loss']:.6g}")
    print_params(model.param_names, result['best_params'], true_params)

    save_json({k: v for k, v in result.items() if k not in ('figures',)},
              results_dir / f"{name}_result.json")
    write_result_txt(result, model.param_names, true_params, results_dir / f"{name}_result.txt")

    figs = []
    if 'convergence' in plots:
        figs.append(plot_convergence(result['history_loss'], label,
                                     results_dir / f"{name}_convergence.png", show))
    if 'final_params' in plots:
        figs.append(plot_final_params(model.param_names, result['best_params'], true_params,
                                      label, results_dir / f"{name}_final_params.png",
                                      model.lower_bounds, model.upper_bounds, show))
    if 'trajectories' in plots:
        figs.append(plot_param_trajectories(model.param_names, result['history_params'],
                                            result['history_loss'], true_params,
                                            model.lower_bounds, model.upper_bounds, label,
                                            results_dir / f"{name}_param_trajectories.png", show))
    if 'search_path' in plots:
        figs.append(plot_search_path(model.param_names, result['history_params'],
                                     result['history_loss'], result['best_params'], true_params,
                                     model.lower_bounds, model.upper_bounds, label,
                                     results_dir / f"{name}_search_path.png", show))
    result['figures'] = [f for f in figs if f is not None]
    return result
