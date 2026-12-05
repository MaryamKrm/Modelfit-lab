"""
utils.py
========
Small shared helpers: seeding, timing, saving figures / JSON, batch
simulation (optionally in parallel) and dynamic imports.

Author : Maryam Karimian
Date   : March 2026
"""

import json
import time
import random
import importlib
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed):
    """Seed Python's `random`, NumPy's global RNG and (if installed) PyTorch."""
    if seed is None:
        return
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    try:
        import torch
        torch.manual_seed(int(seed))
    except ImportError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Timing
# ─────────────────────────────────────────────────────────────────────────────

class Timer:
    """
    Context manager that measures and prints the wall-clock running time.

    Example
    -------
    with Timer("CMA-ES") as t:
        ...
    print(t.elapsed)
    """

    def __init__(self, label: str = "", verbose: bool = True):
        self.label   = label
        self.verbose = verbose
        self.elapsed = float('nan')

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self._t0
        if self.verbose:
            print(f"[runtime] {self.label}: {format_seconds(self.elapsed)}")
        return False


def format_seconds(sec: float) -> str:
    if sec is None or not np.isfinite(sec):
        return "N/A"
    if sec < 1:
        return f"{sec:.2f} s"
    if sec < 60:
        return f"{sec:.1f} s"
    if sec < 3600:
        return f"{sec / 60:.1f} min ({sec:.0f} s)"
    return f"{sec / 3600:.2f} h ({sec:.0f} s)"


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def in_notebook() -> bool:
    """True when matplotlib renders inline (Jupyter)."""
    return 'inline' in matplotlib.get_backend().lower()


def finish_figure(fig, path, show=None, dpi=150):
    """
    Save a figure and either display it (notebook) or close it (script).

    show = None -> display automatically when running inside Jupyter.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    if show is None:
        show = in_notebook()
    if show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Plot saved -> {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Saving results
# ─────────────────────────────────────────────────────────────────────────────

def to_serialisable(obj):
    """Convert NumPy / torch / Path objects to JSON-friendly Python types."""
    if isinstance(obj, dict):
        return {str(k): to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serialisable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_serialisable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, 'detach'):                       # torch tensor
        return to_serialisable(obj.detach().cpu().numpy())
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(to_serialisable(obj), f, indent=2)
    print(f"Numeric results -> {path}")
    return path


def print_params(param_names, values, true_params=None, title=None):
    """Print parameter estimates (and errors if the ground truth is known)."""
    if title:
        print(title)
    for i, (name, val) in enumerate(zip(param_names, values)):
        if true_params is not None:
            print(f"  {name:20s} = {val:.5f}   (true = {true_params[i]:.5f}, "
                  f"|err| = {abs(val - true_params[i]):.5f})")
        else:
            print(f"  {name:20s} = {val:.5f}")


# ─────────────────────────────────────────────────────────────────────────────
# Batch simulation
# ─────────────────────────────────────────────────────────────────────────────

def _simulate_one(model, theta, seed):
    set_seed(seed)
    try:
        return model.simulate_summary(theta)
    except Exception as e:                           # keep the batch alive
        print(f"  Simulation failed for theta={np.round(theta, 5)}: {e}")
        return np.full(model.n_stats, np.nan)


def simulate_batch(model, thetas, n_jobs=1, seed=None, verbose=True) -> np.ndarray:
    """
    Simulate summary statistics for many parameter vectors.

    Parameters
    ----------
    model  : BaseModel
    thetas : array-like, shape (n, n_params)
    n_jobs : int — number of parallel processes (joblib).  1 = sequential.
    seed   : int, optional — each simulation i gets seed + i, so results are
             reproducible whatever n_jobs is.

    Returns
    -------
    np.ndarray, shape (n, n_stats); failed simulations are rows of NaN.
    """
    thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
    n      = len(thetas)
    base   = int(seed) if seed is not None else int(np.random.randint(0, 2 ** 31 - n - 1))
    seeds  = [base + i for i in range(n)]

    if n_jobs is not None and n_jobs != 1 and n > 1:
        from joblib import Parallel, delayed
        out = Parallel(n_jobs=n_jobs, backend="loky", verbose=5 if verbose else 0)(
            delayed(_simulate_one)(model, th, sd) for th, sd in zip(thetas, seeds)
        )
    else:
        out = []
        step = max(1, n // 10)
        for i, (th, sd) in enumerate(zip(thetas, seeds)):
            out.append(_simulate_one(model, th, sd))
            if verbose and n >= 20 and (i + 1) % step == 0:
                print(f"  Simulated {i + 1}/{n}", end='\r')
        if verbose and n >= 20:
            print()
    return np.stack(out, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Dynamic imports (model classes / data loaders named in the config)
# ─────────────────────────────────────────────────────────────────────────────

def import_object(dotted_path: str):
    """'models.ddm.DDMModel' -> the DDMModel class."""
    module_name, _, attr = dotted_path.rpartition('.')
    if not module_name:
        raise ValueError(f"'{dotted_path}' must look like 'package.module.Name'.")
    module = importlib.import_module(module_name)
    return getattr(module, attr)
