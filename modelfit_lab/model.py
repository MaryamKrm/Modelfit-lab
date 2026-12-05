"""
model.py
========
The `BaseModel` interface — the only thing a user has to implement to plug a
new mathematical / stochastic model into Modelfit-lab.

Every inference and optimisation method, every diagnostic and every plot in
the toolkit talks to the model *only* through this interface, so nothing in
the toolkit is specific to the DDM (the DDM is just one example model, see
models/ddm/).

What a model has to provide
---------------------------
  default_params          : dict  — every parameter the simulator needs,
                                    with a default value.
  simulate(params)        -> raw  — run the simulator ONCE for a complete
                                    parameter dict and return its raw output
                                    (any Python object: dict, array, ...).
  summary_stats(raw)      -> np.ndarray, shape (n_stats,)
                                  — compress the raw output into a 1-D vector
                                    of summary statistics (the "objectives").

Optional (for nicer plots / reports)
------------------------------------
  stat_names              : list of str, one label per summary statistic.
  stat_groups             : dict {group_label: slice} — statistics that are
                            plotted together (e.g. 'Conformity (%)': slice(0, 7)).
  plot_data(raw, results_dir, show) — exploratory plot of the raw output.

Free vs. fixed parameters
-------------------------
Which parameters are fitted ("free") and which are kept constant ("fixed") is
NOT hard-coded in the model: it is chosen in the YAML config.  The model only
receives a parameter vector `theta` (free parameters, in config order) and
merges it with the fixed parameters via `theta_to_params`.

Author : Maryam Karimian
Date   : March 2026
"""

import numpy as np


class BaseModel:
    """
    Base class for all models used with Modelfit-lab.

    Parameters
    ----------
    free_params : dict
        {param_name: (lower_bound, upper_bound)} for every parameter that is
        inferred / optimised.  The order of the keys defines the order of the
        parameter vector `theta`.
    fixed_params : dict, optional
        {param_name: value} — overrides of `default_params` that stay constant.
    """

    # ── To be defined by the sub-class ───────────────────────────────────────
    name           = "base_model"
    default_params = {}
    stat_names     = None
    stat_groups    = None

    def __init__(self, free_params: dict, fixed_params: dict = None):
        if not free_params:
            raise ValueError("At least one free parameter is required.")

        self.param_names  = list(free_params.keys())
        self.lower_bounds = np.array([float(free_params[n][0]) for n in self.param_names])
        self.upper_bounds = np.array([float(free_params[n][1]) for n in self.param_names])
        if np.any(self.lower_bounds >= self.upper_bounds):
            raise ValueError("Every lower bound must be smaller than its upper bound.")

        self.params = dict(self.default_params)
        self.params.update(fixed_params or {})

        unknown = [n for n in self.param_names if n not in self.params]
        if unknown and self.default_params:
            print(f"Warning: free parameters {unknown} are not in "
                  f"{type(self).__name__}.default_params — make sure simulate() uses them.")

        self._n_stats = None

    # ── Must be implemented by the sub-class ─────────────────────────────────
    def simulate(self, params: dict):
        """Run the simulator once for the full parameter dict; return raw output."""
        raise NotImplementedError("Implement simulate(params) in your model class.")

    def summary_stats(self, raw) -> np.ndarray:
        """Compress raw simulator output into a 1-D vector of summary statistics."""
        raise NotImplementedError("Implement summary_stats(raw) in your model class.")

    # ── Optional hook ────────────────────────────────────────────────────────
    def plot_data(self, raw, results_dir, show=False):
        """Exploratory plot of the raw (observed / synthetic) data. Optional."""
        return None

    # ── Generic helpers (normally not overridden) ────────────────────────────
    @property
    def n_params(self) -> int:
        return len(self.param_names)

    @property
    def bounds(self) -> list:
        return list(zip(self.lower_bounds, self.upper_bounds))

    def clip(self, theta) -> np.ndarray:
        """Clamp a parameter vector into the box bounds."""
        return np.clip(np.asarray(theta, dtype=float), self.lower_bounds, self.upper_bounds)

    def theta_to_params(self, theta) -> dict:
        """Merge a free-parameter vector with the fixed parameters."""
        theta = np.asarray(theta, dtype=float).ravel()
        if theta.size != self.n_params:
            raise ValueError(f"Expected {self.n_params} free parameters, got {theta.size}.")
        params = dict(self.params)
        for name, val in zip(self.param_names, theta):
            params[name] = float(val)
        return params

    def simulate_summary(self, theta) -> np.ndarray:
        """theta (free parameters) -> summary statistics. Used by every method."""
        raw = self.simulate(self.theta_to_params(theta))
        return np.asarray(self.summary_stats(raw), dtype=float).ravel()

    @property
    def n_stats(self) -> int:
        if self._n_stats is None:
            if self.stat_names is not None:
                self._n_stats = len(self.stat_names)
            else:
                mid = 0.5 * (self.lower_bounds + self.upper_bounds)
                self._n_stats = self.simulate_summary(mid).size
        return self._n_stats

    def get_stat_names(self) -> list:
        if self.stat_names is not None:
            return list(self.stat_names)
        return [f"stat_{i}" for i in range(self.n_stats)]

    def get_stat_groups(self) -> dict:
        if self.stat_groups:
            return dict(self.stat_groups)
        return {"Summary statistics": slice(0, self.n_stats)}

    def describe(self) -> str:
        """Short text description of the fitting problem."""
        lines = [f"Model: {self.name}  ({type(self).__name__})",
                 "Free parameters (bounds):"]
        for n, lo, hi in zip(self.param_names, self.lower_bounds, self.upper_bounds):
            lines.append(f"  {n:20s} [{lo}, {hi}]")
        fixed = {k: v for k, v in self.params.items() if k not in self.param_names}
        if fixed:
            lines.append("Fixed parameters:")
            for k, v in fixed.items():
                lines.append(f"  {k:20s} = {v}")
        return "\n".join(lines)
