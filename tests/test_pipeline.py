"""
test_pipeline.py
================
Fast tests of Modelfit-lab on the toy Gaussian model.

    python -m pytest tests -q

Author : Maryam Karimian
Date   : March 2026
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modelfit_lab import Experiment, load_config, make_objective          # noqa: E402
from modelfit_lab.utils import simulate_batch                              # noqa: E402
from models.toy_gaussian import ToyGaussianModel                           # noqa: E402

CONFIG = ROOT / "configs" / "toy_gaussian.yaml"


def _model():
    return ToyGaussianModel({'loc': (-2, 2), 'scale': (0.2, 3)}, {'n_obs': 200})


def test_config_reads_true_values():
    cfg = load_config(CONFIG)
    assert cfg['model']['free_params']['loc']['true'] == 0.5
    assert cfg['model']['free_params']['scale']['bounds'] == [0.2, 3.0]


def test_model_interface():
    m = _model()
    s = m.simulate_summary([0.5, 1.2])
    assert s.shape == (7,)
    assert m.n_stats == 7
    assert m.theta_to_params([0.1, 1.0])['n_obs'] == 200


def test_objective_prefers_truth():
    m   = _model()
    np.random.seed(0)
    obs = m.simulate_summary([0.5, 1.2])
    obj = make_objective(m, obs, n_repeats=5)
    assert obj([0.5, 1.2]) < obj([-1.5, 2.5])
    assert obj.n_simulations == 10


def test_batch_reproducible_in_parallel():
    m  = _model()
    th = np.array([[0.5, 1.2]] * 4)
    a  = simulate_batch(m, th, n_jobs=1, seed=3, verbose=False)
    b  = simulate_batch(m, th, n_jobs=2, seed=3, verbose=False)
    assert np.allclose(a, b)


@pytest.mark.parametrize("method", ['grid_search', 'differential_evolution', 'nelder_mead',
                                    'basin_hopping', 'cmaes', 'bayesian_optimisation'])
def test_optimisers_run(method, tmp_path):
    if method == 'cmaes':
        pytest.importorskip("cma")
    if method == 'bayesian_optimisation':
        pytest.importorskip("skopt")
    exp = Experiment(CONFIG, quick=True, overrides={'results_dir': str(tmp_path)})
    exp.prepare_observed()
    res = exp.run_method(method)
    assert res is not None, exp.errors
    assert res['best_params'].shape == (2,)
    assert np.all(res['best_params'] >= exp.model.lower_bounds)
    assert np.all(res['best_params'] <= exp.model.upper_bounds)
    assert res['runtime'] >= 0


def test_full_pipeline_quick(tmp_path):
    pytest.importorskip("sbi")
    pytest.importorskip("cma")
    pytest.importorskip("skopt")
    exp = Experiment(CONFIG, quick=True, overrides={'results_dir': str(tmp_path)})
    exp.run_all()
    assert not exp.errors, exp.errors
    assert (exp.run_dir / "report.html").exists()
    assert set(exp.diagnostics) >= {'sbc', 'lc2st', 'misspecification', 'posterior_predictive'}
    assert len(exp.comparison['table']) == 7
