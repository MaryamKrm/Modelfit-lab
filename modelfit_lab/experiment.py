"""
experiment.py
=============
The `Experiment` class: one object that runs the whole Modelfit-lab
pipeline for one configuration.

    exp = Experiment("configs/ddm_2d.yaml")
    exp.run_all()                       # everything, in this order:

      1. prepare_observed()   observed / synthetic data + EDA plot
      2. sanity_check()       is the loss at the truth lower than elsewhere?
      3. run_methods()        grid search, SBI, CMA-ES, DE, NM, BH, BO
      4. run_diagnostics()    loss profiles, PPC, recovery, SBC, L-C2ST,
                              misspecification
      5. compare()            systematic comparison of all methods
      6. report()             <run>/report.html

Each step can also be called on its own (e.g. step by step in a notebook),
and every step prints and stores its running time.

Output folder: <base_dir>/<results_dir>/<run_name>/
  observed/  <method>/  diagnostics/  comparison/  report.html  config_used.yaml

Author : Maryam Karimian
Date   : March 2026
"""

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import load_config, resolve_path, ALL_METHODS
from .methods import METHODS
from .objectives import make_objective
from .utils import (set_seed, import_object, save_json, finish_figure, format_seconds,
                    print_params, to_serialisable)
from . import diagnostics as diag
from .compare import compare_methods
from .report import build_report


def _offset(name: str) -> int:
    """Stable per-step seed offset (results do not depend on the step order)."""
    return sum(ord(c) * (i + 1) for i, c in enumerate(name)) % 100000


class Experiment:
    """
    Parameters
    ----------
    config    : path to a YAML file or a dict
    overrides : dict merged on top of the config (e.g. {'n_jobs': 8})
    quick     : True = tiny budgets (smoke test of the pipeline only)
    """

    def __init__(self, config, overrides=None, quick=False):
        self.config  = load_config(config, overrides=overrides, quick=quick)
        cfg          = self.config
        self.seed    = cfg['seed']
        self.n_jobs  = cfg['n_jobs']
        self.loss    = cfg['objective']['loss']
        self.show    = None if cfg['show_plots'] == 'auto' else bool(cfg['show_plots'])
        self.run_dir = resolve_path(cfg, cfg['results_dir']) / cfg['run_name']
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Make the model package importable (project root + base_dir)
        for p in (cfg['base_dir'], str(Path.cwd())):
            if p not in sys.path:
                sys.path.insert(0, p)
        model_cls = import_object(cfg['model']['class'])
        free      = cfg['model']['free_params']
        self.model = model_cls(free_params={n: s['bounds'] for n, s in free.items()},
                               fixed_params=cfg['model']['fixed_params'],
                               **cfg['model'].get('init_kwargs', {}))

        trues = [s['true'] for s in free.values()]
        self.true_params = None if any(t is None for t in trues) else np.array(trues, dtype=float)

        self.observed_summary = None
        self.observed_info    = {}
        self.results          = {}
        self.diagnostics      = {}
        self.comparison       = None
        self.runtimes         = {}
        self.errors           = {}

        with open(self.run_dir / "config_used.yaml", 'w', encoding='utf-8') as f:
            yaml.safe_dump(to_serialisable(cfg), f, sort_keys=False)
        print(f"Run directory: {self.run_dir}")
        print(self.model.describe())

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _step(self, label, fn, *args, **kwargs):
        """Run one step with timing, seeding and (optional) error isolation."""
        print(f"\n{'=' * 78}\n{label}\n{'=' * 78}")
        set_seed(None if self.seed is None else self.seed + _offset(label))
        t0 = time.time()
        try:
            out = fn(*args, **kwargs)
        except Exception as e:
            self.runtimes[label] = time.time() - t0
            if self.config['fail_fast']:
                raise
            self.errors[label] = f"{type(e).__name__}: {e}"
            print(f"!! {label} FAILED: {e}")
            traceback.print_exc()
            return None
        self.runtimes[label] = time.time() - t0
        print(f"[runtime] {label}: {format_seconds(self.runtimes[label])}")
        return out

    def _seed(self, name):
        return None if self.seed is None else self.seed + _offset(name)

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Observed data
    # ─────────────────────────────────────────────────────────────────────────
    def prepare_observed(self):
        """Create (synthetic) or load (real) the observed summary statistics."""
        def _do():
            obs_cfg = self.config['observed']
            out_dir = self.run_dir / "observed"
            out_dir.mkdir(exist_ok=True)
            src     = obs_cfg['source']
            figs    = []

            if src == 'synthetic':
                if self.true_params is None:
                    raise ValueError("observed.source = synthetic needs `true:` for every free parameter.")
                set_seed(self._seed('observed'))
                raw = self.model.simulate(self.model.theta_to_params(self.true_params))
                obs = np.asarray(self.model.summary_stats(raw), dtype=float)
                f   = self.model.plot_data(raw, out_dir, show=self.show)
                if f:
                    figs.append(f)
                print_params(self.model.param_names, self.true_params,
                             title="Synthetic data generated with the TRUE parameters:")
            elif src == 'file':
                path = resolve_path(self.config, obs_cfg['path'])
                if path.suffix == '.npy':
                    obs = np.load(path)
                else:
                    obs = np.loadtxt(path, delimiter=',' if path.suffix == '.csv' else None)
                obs = np.asarray(obs, dtype=float).ravel()
                print(f"Observed summary loaded from {path}")
            elif src == 'function':
                fn  = import_object(obs_cfg['function'])
                obs = fn(self.model, **obs_cfg.get('kwargs', {}))
                if isinstance(obs, tuple):
                    obs, raw = obs
                    f = self.model.plot_data(raw, out_dir, show=self.show)
                    if f:
                        figs.append(f)
                obs = np.asarray(obs, dtype=float).ravel()
            else:
                raise ValueError(f"Unknown observed.source '{src}' (synthetic | file | function).")

            if obs.size != self.model.n_stats:
                raise ValueError(f"Observed summary has {obs.size} values, the model produces "
                                 f"{self.model.n_stats}.")
            self.observed_summary = obs
            self.observed_info = {'source': src, 'summary': obs, 'true_params': self.true_params,
                                  'figures': figs}
            np.save(out_dir / "observed_summary.npy", obs)
            save_json({'source': src, 'stat_names': self.model.get_stat_names(), 'summary': obs,
                       'true_params': self.true_params, 'param_names': self.model.param_names},
                      out_dir / "observed_summary.json")
            print("Observed summary statistics:")
            for n, v in zip(self.model.get_stat_names(), obs):
                print(f"  {n:20s} = {v:.5g}")
            return obs
        out = self._step("Observed data", _do)
        if out is None:
            raise RuntimeError("Could not prepare the observed data; see the error above.")
        return out

    # ─────────────────────────────────────────────────────────────────────────
    # 2. Sanity check
    # ─────────────────────────────────────────────────────────────────────────
    def sanity_check(self, n_random=10, n_repeats=3):
        """
        Compare the loss at the true parameters (if known) with the loss at
        random parameters from the bounds.

        HOW TO INTERPRET:
          The loss at the truth should be clearly lower than at random points.
          If it is not, the summary statistics do not carry information about
          the parameters (or the simulator is very noisy) and no method can be
          expected to recover them.
        """
        self._need_observed()
        def _do():
            obj = make_objective(self.model, self.observed_summary, n_repeats=n_repeats, loss=self.loss)
            rng = np.random.default_rng(self._seed('sanity'))
            rand = [obj(rng.uniform(self.model.lower_bounds, self.model.upper_bounds))
                    for _ in range(n_random)]
            out = {'random_losses': rand}
            print(f"Loss at {n_random} random parameter sets: median = {np.median(rand):.4g} "
                  f"(min {np.min(rand):.4g}, max {np.max(rand):.4g})")
            if self.true_params is not None:
                lt = obj(self.true_params)
                out['true_loss'] = lt
                ratio = np.median(rand) / max(lt, 1e-12)
                print(f"Loss at the true parameters: {lt:.4g}  "
                      f"-> random/true ratio = {ratio:.1f}")
                print("  OK: the objective is informative." if ratio > 3 else
                      "  WARNING: the loss at the truth is not much lower than at random points; "
                      "parameters may be hard to identify.")
            return out
        return self._step("Sanity check", _do)

    # ─────────────────────────────────────────────────────────────────────────
    # 3. Methods
    # ─────────────────────────────────────────────────────────────────────────
    def run_method(self, name, **settings_override):
        """Run one inference / optimisation method (see modelfit_lab.methods.METHODS)."""
        self._need_observed()
        if name not in METHODS:
            raise ValueError(f"Unknown method '{name}'. Available: {list(METHODS)}")
        settings = dict(self.config['methods'].get(name, {}))
        settings.update(settings_override)
        n_jobs = settings.pop('n_jobs', self.n_jobs)
        settings.pop('enabled', None)
        res = self._step(f"Method: {name}", METHODS[name], self.model, self.observed_summary,
                         self.run_dir / name, settings=settings, true_params=self.true_params,
                         loss=self.loss, seed=self._seed(name), n_jobs=n_jobs, show=self.show)
        if res is not None:
            self.results[name] = res
        return res

    def run_methods(self, names=None):
        names = names or [m for m in ALL_METHODS if self.config['methods'].get(m, {}).get('enabled', False)]
        for m in names:
            self.run_method(m)
        return self.results

    # ─────────────────────────────────────────────────────────────────────────
    # 4. Diagnostics
    # ─────────────────────────────────────────────────────────────────────────
    def run_diagnostics(self, names=None):
        """Run every enabled diagnostic (SBI checks only if SBI was run)."""
        self._need_observed()
        dcfg   = self.config['diagnostics']
        names  = names or [d for d, s in dcfg.items() if s.get('enabled', False)]
        d_dir  = self.run_dir / "diagnostics"
        d_dir.mkdir(exist_ok=True)
        sbi    = self.results.get('sbi')
        s      = lambda k: {kk: vv for kk, vv in dcfg.get(k, {}).items() if kk != 'enabled'}

        if 'loss_profiles' in names:
            ref = self.true_params if self.true_params is not None else self._best_estimate()
            if ref is not None:
                out = self._step("Diagnostic: loss profiles", diag.loss_profiles, self.model,
                                 self.observed_summary, ref, d_dir, loss=self.loss,
                                 true_params=self.true_params, n_jobs=self.n_jobs,
                                 seed=self._seed('profiles'), show=self.show, **s('loss_profiles'))
                self._store_diag('loss_profiles', out)

        sbi_checks = [n for n in names if n in ('posterior_predictive', 'recovery', 'sbc',
                                                 'lc2st', 'misspecification')]
        if sbi_checks and sbi is None:
            print("\nSBI was not run (or failed): SBI diagnostics are skipped.")
            return self.diagnostics
        sbi_dir = self.run_dir / "sbi"

        if 'posterior_predictive' in names:
            out = self._step("Diagnostic: posterior predictive check", diag.posterior_predictive_check,
                             self.model, sbi['posterior_samples'], self.observed_summary, sbi_dir,
                             n_jobs=self.n_jobs, seed=self._seed('ppc'), show=self.show,
                             **s('posterior_predictive'))
            if out is not None:
                out.pop('pp_sims', None)
            self._store_diag('posterior_predictive', out)

        if 'recovery' in names and self.true_params is not None:
            out = self._step("Diagnostic: parameter recovery", diag.recovery_zscore, self.model,
                             sbi['extra'], self.true_params, sbi_dir, show=self.show)
            self._store_diag('recovery', out)

        need_holdout = [n for n in ('sbc', 'lc2st') if n in names]
        if need_holdout:
            n_hold = max(s('sbc').get('num_sbc_samples', 0) if 'sbc' in names else 0,
                         s('lc2st').get('num_cal', 0) if 'lc2st' in names else 0)
            hold = self._step("Hold-out simulations (SBC / L-C2ST)", diag.get_holdout, self.model,
                              n_hold, sbi_dir / "checkpoints", n_jobs=self.n_jobs,
                              seed=self._seed('holdout'))
            if hold is not None:
                th, xs = hold
                if 'sbc' in names:
                    k = s('sbc').get('num_sbc_samples', 300)
                    out = self._step("Diagnostic: SBC", diag.run_sbc_check, self.model, sbi['posterior'],
                                     th[:k], xs[:k], sbi_dir,
                                     num_posterior_samples=s('sbc').get('num_posterior_samples', 1000),
                                     show=self.show)
                    self._store_diag('sbc', out)
                if 'lc2st' in names:
                    lc = s('lc2st')
                    k  = lc.pop('num_cal', 1000)
                    out = self._step("Diagnostic: L-C2ST", diag.run_lc2st_check, self.model,
                                     sbi['posterior'], th[:k], xs[:k], self.observed_summary, sbi_dir,
                                     seed=self._seed('lc2st'), show=self.show, **lc)
                    self._store_diag('lc2st', out)

        if 'misspecification' in names:
            out = self._step("Diagnostic: model misspecification", diag.run_misspecification_check,
                             self.model, sbi['x_train'], self.observed_summary, sbi_dir,
                             observed_source=self.observed_info.get('source', 'synthetic'),
                             show=self.show, **s('misspecification'))
            self._store_diag('misspecification', out)
        return self.diagnostics

    def _store_diag(self, key, out):
        if out is not None:
            self.diagnostics[key] = out
            save_json({k: v for k, v in out.items() if k != 'figures'},
                      self.run_dir / "diagnostics" / f"{key}.json")

    def _best_estimate(self):
        if not self.results:
            return None
        best = min(self.results.values(), key=lambda r: r['best_loss'])
        return best['best_params']

    # ─────────────────────────────────────────────────────────────────────────
    # 5. Comparison and 6. report
    # ─────────────────────────────────────────────────────────────────────────
    def compare(self):
        self._need_observed()
        if not self.results:
            print("No method results to compare.")
            return None
        c = self.config['comparison']
        self.comparison = self._step("Method comparison", compare_methods, self.results, self.model,
                                     self.observed_summary, self.run_dir / "comparison",
                                     true_params=self.true_params, n_reeval=c.get('n_reeval', 20),
                                     loss=self.loss, n_jobs=self.n_jobs, seed=self._seed('compare'),
                                     show=self.show)
        return self.comparison

    def report(self):
        path = build_report(self.run_dir, self.config, self.model, self.observed_info, self.results,
                            self.diagnostics, self.comparison, self.runtime_table(as_dict=True),
                            embed_images=self.config['report'].get('embed_images', True))
        return path

    def runtime_table(self, as_dict=False):
        rt = dict(self.runtimes)
        if as_dict:
            return rt
        return pd.DataFrame({'Runtime (s)': rt}).rename_axis('Step')

    def run_all(self):
        """Run the complete pipeline and write the HTML report."""
        t0 = time.time()
        self.prepare_observed()
        self.sanity_check()
        self.run_methods()
        self.run_diagnostics()
        if self.config['comparison'].get('enabled', True):
            self.compare()
        path = self.report() if self.config['report'].get('enabled', True) else None
        print(f"\nAll done in {format_seconds(time.time() - t0)}.")
        if self.errors:
            print("Steps that FAILED (see messages above):")
            for k, v in self.errors.items():
                print(f"  {k}: {v}")
        if path:
            print(f"Open the report: {path}")
        return self

    def _need_observed(self):
        if self.observed_summary is None:
            self.prepare_observed()
