"""
ddm
===
The social-contagion Drift-Diffusion Model — the main example model.

  simulator.py         standalone all-to-all simulator (no input files)
  model.py             DDMModel           — Modelfit-lab wrapper (synthetic experiments)
  contagion_model.py   original graph-based DDM implementation
  experiment_model.py  DDMExperimentModel — real experimental data (HPC, graph files)

Author : Maryam Karimian
Date   : March 2026
"""

from .model import DDMModel
