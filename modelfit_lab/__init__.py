"""
Modelfit-lab
============
A reusable toolkit to fit the parameters of (stochastic) simulation models
with several inference and optimisation methods, check the quality of the
results with diagnostics, compare the methods systematically and render
everything into one HTML report.

    from modelfit_lab import Experiment
    exp = Experiment("configs/ddm_2d.yaml")
    exp.run_all()

See docs/MANUAL.md for the user manual.

Author : Maryam Karimian
Date   : March 2026
"""

from .model import BaseModel
from .experiment import Experiment
from .config import load_config, DEFAULT_CONFIG
from .objectives import make_objective, reevaluate_loss, LOSSES
from .methods import METHODS
from .compare import compare_methods

__version__ = "1.0.0"
__author__  = "Maryam Karimian"

__all__ = ['BaseModel', 'Experiment', 'load_config', 'DEFAULT_CONFIG', 'make_objective',
           'reevaluate_loss', 'LOSSES', 'METHODS', 'compare_methods']
