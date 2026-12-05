"""
__main__.py
===========
Command-line entry point.

Usage
-----
    python -m modelfit_lab configs/ddm_2d.yaml
    python -m modelfit_lab configs/ddm_2d.yaml --methods cmaes,sbi --n-jobs 8
    python -m modelfit_lab configs/toy_gaussian.yaml --quick      # smoke test

Author : Maryam Karimian
Date   : March 2026
"""

import argparse

import matplotlib
matplotlib.use("Agg")        # scripts / HPC: save figures, never open windows

from .experiment import Experiment
from .config import ALL_METHODS


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m modelfit_lab",
                                 description="Run the Modelfit-lab pipeline for one config file.")
    ap.add_argument("config", help="path to the YAML configuration")
    ap.add_argument("--methods", default=None,
                    help=f"comma-separated subset of: {','.join(ALL_METHODS)}")
    ap.add_argument("--n-jobs", type=int, default=None, help="parallel simulator processes")
    ap.add_argument("--run-name", default=None, help="override run_name")
    ap.add_argument("--quick", action="store_true",
                    help="tiny budgets: only checks that the pipeline runs")
    ap.add_argument("--no-diagnostics", action="store_true")
    args = ap.parse_args(argv)

    overrides = {}
    if args.n_jobs is not None:
        overrides['n_jobs'] = args.n_jobs
    if args.run_name:
        overrides['run_name'] = args.run_name
    if args.methods:
        chosen = [m.strip() for m in args.methods.split(',') if m.strip()]
        overrides['methods'] = {m: {'enabled': m in chosen} for m in ALL_METHODS}
    if args.no_diagnostics:
        overrides['diagnostics'] = {d: {'enabled': False} for d in
                                    ['loss_profiles', 'posterior_predictive', 'recovery',
                                     'sbc', 'lc2st', 'misspecification']}

    Experiment(args.config, overrides=overrides, quick=args.quick).run_all()


if __name__ == '__main__':
    main()
