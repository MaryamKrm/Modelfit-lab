"""
config.py
=========
Default configuration, YAML loading and merging.

A run is fully described by one YAML file (see configs/ and docs/MANUAL.md).
Everything that is not given in the YAML file falls back to DEFAULT_CONFIG.

Relative paths (results_dir, observed.path, ...) are resolved against
`base_dir`.  If `base_dir` is not given it is the parent of the folder that
contains the YAML file (so `configs/my_run.yaml` -> the project root).

Author : Maryam Karimian
Date   : March 2026
"""

import copy
from pathlib import Path

import yaml

ALL_METHODS = ['grid_search', 'sbi', 'cmaes', 'differential_evolution',
               'nelder_mead', 'basin_hopping', 'bayesian_optimisation']

DEFAULT_CONFIG = {
    'run_name':    'run',
    'results_dir': 'results',
    'base_dir':    None,
    'seed':        42,
    'n_jobs':      1,            # parallel simulator processes (joblib); -1 = all cores
    'show_plots':  'auto',       # auto = show inline in Jupyter, save only in scripts
    'fail_fast':   False,        # True = stop at the first failing method / diagnostic

    'model': {
        'class':        None,    # e.g. models.ddm.DDMModel
        'init_kwargs':  {},      # extra keyword arguments for the model constructor
        'free_params':  {},      # name: {bounds: [lo, hi], true: value}
        'fixed_params': {},      # name: value
    },

    'observed': {
        'source':   'synthetic', # synthetic | file | function
        'path':     None,        # for 'file': .npy / .csv / .txt with the summary vector
        'function': None,        # for 'function': dotted path f(model, **kwargs) -> summary
        'kwargs':   {},
    },

    'objective': {'loss': 'relative_mse'},

    'methods': {
        'grid_search':            {'enabled': True, 'n_points': 15, 'n_repeats': 4},
        'sbi':                    {'enabled': True, 'num_simulations': 10000, 'batch_size': 1000,
                                   'density_estimator': 'maf', 'n_samples': 20000,
                                   'point_estimate': 'mean', 'n_repeats_loss': 4, 'resume': True},
        'cmaes':                  {'enabled': True, 'sigma0': 0.3, 'maxiter': 200, 'popsize': None,
                                   'n_repeats': 4, 'estimate': 'mean'},
        'differential_evolution': {'enabled': True, 'maxiter': 100, 'popsize': 10, 'n_repeats': 1,
                                   'polish': False},
        'nelder_mead':            {'enabled': True, 'maxiter': 300, 'n_starts': 3, 'n_repeats': 2},
        'basin_hopping':          {'enabled': True, 'niter': 30, 'stepsize': 0.15, 'n_repeats': 2,
                                   'local_method': 'Nelder-Mead', 'local_maxiter': 40},
        'bayesian_optimisation':  {'enabled': True, 'n_calls': 80, 'n_initial_points': 15,
                                   'n_repeats': 2, 'noise': 'gaussian', 'estimate': 'gp_minimum'},
    },

    'diagnostics': {
        'loss_profiles':        {'enabled': True, 'n_points': 15, 'n_repeats': 4},
        'posterior_predictive': {'enabled': True, 'n_pp': 300},
        'recovery':             {'enabled': True},
        'sbc':                  {'enabled': True, 'num_sbc_samples': 300, 'num_posterior_samples': 1000},
        'lc2st':                {'enabled': True, 'num_cal': 1000, 'n_eval': 2000, 'alpha': 0.05,
                                 'num_trials_null': 100, 'classifier': 'mlp'},
        'misspecification':     {'enabled': True, 'n_shuffle': 1000, 'max_samples': 1000, 'alpha': 0.05},
    },

    'comparison': {'enabled': True, 'n_reeval': 20},
    'report':     {'enabled': True, 'embed_images': True},
}

# Very small budgets: checks that the whole pipeline runs (NOT for real results)
QUICK_OVERRIDES = {
    'methods': {
        'grid_search':            {'n_points': 5, 'n_repeats': 1},
        'sbi':                    {'num_simulations': 300, 'batch_size': 150, 'n_samples': 2000,
                                   'n_repeats_loss': 1},
        'cmaes':                  {'maxiter': 5, 'n_repeats': 1},
        'differential_evolution': {'maxiter': 3, 'popsize': 4, 'n_repeats': 1},
        'nelder_mead':            {'maxiter': 20, 'n_starts': 1, 'n_repeats': 1},
        'basin_hopping':          {'niter': 2, 'local_maxiter': 10, 'n_repeats': 1},
        'bayesian_optimisation':  {'n_calls': 12, 'n_initial_points': 6, 'n_repeats': 1},
    },
    'diagnostics': {
        'loss_profiles':        {'n_points': 5, 'n_repeats': 1},
        'posterior_predictive': {'n_pp': 20},
        'sbc':                  {'num_sbc_samples': 40, 'num_posterior_samples': 100},
        'lc2st':                {'num_cal': 100, 'n_eval': 200, 'num_trials_null': 10},
        'misspecification':     {'n_shuffle': 100, 'max_samples': 200},
    },
    'comparison': {'n_reeval': 3},
}


def deep_update(base: dict, new: dict) -> dict:
    """Recursively merge `new` into a copy of `base`."""
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _normalise_free_params(free: dict) -> dict:
    """Accept `name: [lo, hi]` as a shorthand for `name: {bounds: [lo, hi]}`."""
    out = {}
    for name, spec in (free or {}).items():
        if isinstance(spec, (list, tuple)):
            spec = {'bounds': list(spec)}
        if 'bounds' not in spec or len(spec['bounds']) != 2:
            raise ValueError(f"free_params.{name} needs `bounds: [lower, upper]`.")
        # YAML 1.1 reads the key `true` as the boolean True -> accept both
        true_val = spec.get('true', spec.get(True))
        out[name] = {'bounds': [float(spec['bounds'][0]), float(spec['bounds'][1])],
                     'true': None if true_val is None else float(true_val)}
    return out


def load_config(config, overrides: dict = None, quick: bool = False) -> dict:
    """
    Load a configuration.

    Parameters
    ----------
    config    : str / Path to a YAML file, or a dict.
    overrides : dict, optional — merged on top (e.g. {'n_jobs': 8}).
    quick     : bool — apply QUICK_OVERRIDES (tiny budgets, smoke test only).
    """
    if isinstance(config, (str, Path)):
        path = Path(config).resolve()
        with open(path, 'r', encoding='utf-8') as f:
            user_cfg = yaml.safe_load(f) or {}
        default_base = path.parent.parent
    else:
        user_cfg     = copy.deepcopy(config)
        default_base = Path.cwd()

    cfg = deep_update(DEFAULT_CONFIG, user_cfg)
    if quick:
        cfg = deep_update(cfg, QUICK_OVERRIDES)
        cfg['run_name'] = f"{cfg['run_name']}_quick"
    cfg = deep_update(cfg, overrides or {})

    cfg['base_dir'] = str(Path(cfg['base_dir']).resolve() if cfg.get('base_dir') else default_base)
    if not cfg['model'].get('class'):
        raise ValueError("config.model.class is required (e.g. 'models.ddm.DDMModel').")
    cfg['model']['free_params'] = _normalise_free_params(cfg['model']['free_params'])
    if not cfg['model']['free_params']:
        raise ValueError("config.model.free_params must list at least one parameter.")
    unknown = set(cfg['methods']) - set(ALL_METHODS)
    if unknown:
        raise ValueError(f"Unknown method(s) {unknown}. Available: {ALL_METHODS}")
    return cfg


def resolve_path(cfg: dict, p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(cfg['base_dir']) / p
