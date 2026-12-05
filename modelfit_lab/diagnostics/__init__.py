"""
diagnostics
===========
Quality checks and diagnostic plots.

  optimisation_plots — convergence, trajectories, search path (all optimisers)
  posterior_checks   — posterior predictive check, residuals, recovery z-score
  sbi_diagnostics    — SBC, L-C2ST, model misspecification (SBI)
  profiles           — 1-D loss profiles (identifiability, any method)

Author : Maryam Karimian
Date   : March 2026
"""

from .posterior_checks import posterior_predictive_check, recovery_zscore
from .profiles import loss_profiles
from .sbi_diagnostics import (get_holdout, run_sbc_check, run_lc2st_check,
                              run_misspecification_check, misspecification_needed)
