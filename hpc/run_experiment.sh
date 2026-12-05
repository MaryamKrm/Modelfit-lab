#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# SLURM job template: run Modelfit-lab on the cluster.
#
#   sbatch hpc/run_experiment.sh                          # real experimental data
#   sbatch hpc/run_experiment.sh configs/ddm_2d.yaml      # any other config
#
# SBI training simulations are checkpointed in batches: if the job is killed,
# simply submit it again with the same config — finished batches are re-used.
# Author : Maryam Karimian      Date : March 2026
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=modelfit-lab
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=modelfit-lab_%j.out

CONFIG=${1:-configs/ddm_experiment_hpc.yaml}

# module load Python/3.11      # <- adapt to your cluster
# source ~/venvs/modelfit-lab/bin/activate

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# n_jobs comes from the config.  Override with:  N_JOBS=16 sbatch hpc/run_experiment.sh ...
# (for ddm_experiment_hpc.yaml keep  n_jobs x inner_n_jobs <= cpus-per-task)
python -m modelfit_lab "$CONFIG" ${N_JOBS:+--n-jobs $N_JOBS}
