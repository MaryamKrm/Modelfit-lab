"""
experiment_model.py  (ddm)
==========================
The social-contagion DDM for fitting the REAL experimental data (HPC).

Ported from the earlier Contagion_SBI_HPC.py script:
  * `DDMExperimentModel` — simulates the experiment with the graph-based
    model (contagion_model.expSetup_singlePOV_SingleRun) over all
    experimental conditions (Nagents x density x group size), repeated
    `n_repeats_per_theta` times, and pools all simulated participants.
  * `load_experiment_summary` — builds the observed 14-dim summary vector
    from the experiment's Excel file (or from the cached .h5 summary).
    Used in the config as  observed: {source: function, function: ...}.

All file locations come from the config (no hard-coded paths), see
configs/ddm_experiment_hpc.yaml.

Requires the graph input files (FOV_Nagents*_dens*_smp*) and the
experiment Excel file, which are NOT part of this repository.

Author : Maryam Karimian
Date   : March 2026
"""

from pathlib import Path

import numpy as np
import pandas as pd

from modelfit_lab import BaseModel

from .contagion_model import expSetup_singlePOV_SingleRun
from .simulator import compute_summary_stats
from .model import STAT_LABELS

SEATS  = 15
MAX_VF = np.pi / 3

OUTLIERS = [18, 37, 41, 59, 80, 126, 148, 153, 156, 169, 175, 188,
            220, 223, 226, 227, 235, 245, 246, 252, 259, 266, 267, 269, 271, 282]


def experiment_default_params() -> dict:
    """Default parameters (from the former Contagion_SBI_HPC.parameter_setup)."""
    dt, simtime = 0.1, 300
    return {
        'input_folder':      None,     # folder with the graph files  (config!)
        'expdata_filepath':  None,     # experiment Excel file        (config!)
        'expdata_summary':   None,     # cached .h5 summary           (config!)
        'graph_type':        'all-to-all',
        'exp_version':       'size_1',
        'contagion_model':   'staticDDM',
        'Group_size_factor': 'responding_avatars',
        'Only_first_row_gets_env_signal': False,
        'force_decision':    False,
        'interactions_scaling_by_power_law': True,
        'model_type':        'threshold',
        'model_order':       2,
        'participants':      10,
        'trials':            20,
        'Nagents_list':      [7, 14],
        'group_size':        [1, 4, 7],
        'group_dens':        [round((SEATS + 1) / (MAX_VF * (r ** 2)), 3) for r in [5.4]],
        'samples':           30,
        'ind_signal_rate':   0.3,
        'ind_noise_rate':    1,
        'ind_noise_amplitude': 0,
        'noise':             0,
        'reliability_ind':   0.6,
        'misinformation_ratio': 0.5,
        'signal_amplitude':  0.1,
        'gamma':             0.02,
        'gamma_beta':        0.02,
        'mu':                0.3,
        'dt':                dt,
        'simtime':           simtime,
        'fixation_time':     0.5,
        'motor_response_time': 0.2,
        'SocDecOnset':       1 / 30,
        'SocDecTime':        1 / 3,
        'n_repeats_per_theta': 5,
        'inner_n_jobs':      8,        # joblib processes over the trials of one condition
    }


# ─────────────────────────────────────────────────────────────────────────────
# Simulation of one experimental condition
# ─────────────────────────────────────────────────────────────────────────────

def process_iteration(s, params, sample_nr):
    params_iter              = params.copy()
    params_iter['s']         = s
    params_iter['sample_nr'] = sample_nr
    filename   = (f"FOV_Nagents{params_iter['Nagents']}"
                  f"_dens{params_iter['dens']}"
                  f"_smp{sample_nr[s - 1]}")
    GRAPH_PATH = Path(params_iter['input_folder']) / filename
    if not GRAPH_PATH.exists():
        raise FileNotFoundError(f"Graph path not found: {GRAPH_PATH}")
    params_iter['GRAPH_PATH'] = GRAPH_PATH
    (_, _, _, _, dataDecision, _,
     dataResponseTime, _, Neighbours) = expSetup_singlePOV_SingleRun(params_iter)
    social_signal = [v for v in Neighbours[3].tolist() if v != 0]
    return {
        'dataDecision':     dataDecision,
        'dataResponseTime': dataResponseTime,
        'social_signal':    social_signal,
    }


def run_condition(params):
    """Simulate `participants` x `trials` for one condition -> per-participant stats."""
    from joblib import Parallel, delayed
    sample_nr = np.random.randint(1, params['samples'] + 1, params['iterations'])
    results = Parallel(n_jobs=params.get('inner_n_jobs', 1), backend="loky")(
        delayed(process_iteration)(s, params, sample_nr)
        for s in range(1, params['iterations'] + 1)
    )

    participants = params['participants']
    trials       = params['trials']
    dt           = params['dt']
    conformity_arr = np.zeros(participants)
    rt_arr         = np.zeros(participants)

    for p in range(participants):
        SocSig   = np.zeros(trials)
        RT       = np.zeros(trials)
        decision = np.zeros(trials)
        for t in range(trials):
            idx         = p * trials + t
            ss          = results[idx]['social_signal']
            SocSig[t]   = np.mean(ss) if ss else 0.0
            # dt is the real-time duration of one simulation step (s)
            RT[t]       = results[idx]['dataResponseTime'] * dt
            decision[t] = results[idx]['dataDecision']
        conformity_arr[p] = 100 * np.mean(((SocSig * decision) + 1) * 0.5)
        RT[RT == 0] = np.nan
        RT[~np.isnan(RT)] += params['motor_response_time']
        rt_arr[p] = np.nanmedian(RT) if np.isfinite(RT).any() else np.nan

    return {'response_time': rt_arr, 'conformity': conformity_arr}


# ─────────────────────────────────────────────────────────────────────────────
# The model
# ─────────────────────────────────────────────────────────────────────────────

class DDMExperimentModel(BaseModel):
    """Graph-based social-contagion DDM over all experimental conditions."""

    name           = "Social-contagion DDM (graph-based, experimental conditions)"
    default_params = experiment_default_params()
    stat_names     = [f"Conf-{s}" for s in STAT_LABELS] + [f"RT-{s}" for s in STAT_LABELS]
    stat_groups    = {'Conformity (%)':    slice(0, 7),
                      'Response time (s)': slice(7, 14)}

    def simulate(self, params: dict):
        base = dict(params)
        base['steps']      = int(base['simtime'] / base['dt'])
        base['iterations'] = int(base['participants']) * int(base['trials'])
        if base.get('input_folder') is None:
            raise ValueError("fixed_params.input_folder (graph files) must be set in the config.")

        all_conf, all_rt = [], []
        for _ in range(int(base['n_repeats_per_theta'])):
            for Nagents in base['Nagents_list']:
                for dens in base['group_dens']:
                    for Nresp in base['group_size']:
                        pp = dict(base)
                        pp.update({'Nagents': Nagents, 'dens': dens, 'Nresp': Nresp})
                        out = run_condition(pp)
                        all_conf.extend(out['conformity'].tolist())
                        all_rt.extend(np.asarray(out['response_time'], dtype=float).tolist())
        return {'conformity': np.array(all_conf), 'response_time': np.array(all_rt)}

    def summary_stats(self, raw) -> np.ndarray:
        return compute_summary_stats(raw['conformity'], raw['response_time'])


# ─────────────────────────────────────────────────────────────────────────────
# Observed data: experiment summary
# ─────────────────────────────────────────────────────────────────────────────

def extract_experiment_summary(params) -> pd.DataFrame:
    """Read the experiment Excel file -> one row per participant x condition."""
    expdata_filepath = Path(params['expdata_filepath'])
    if not expdata_filepath.exists():
        raise FileNotFoundError(f"Excel file not found: {expdata_filepath}")

    df = pd.read_excel(expdata_filepath, header=None)
    summary_rows = []
    for Nagents in params['Nagents_list']:
        for dens in params['group_dens']:
            for Nresp in params['group_size']:
                for row_idx in range(300):
                    if row_idx + 1 in OUTLIERS:
                        continue
                    participant = row_idx + 1
                    SocSig = []; RT = []; decision = []
                    for col_idx in range(30, 300):
                        cell_value = df.iloc[row_idx, col_idx]
                        if pd.isna(cell_value):
                            continue
                        try:
                            data = [float(x) if '.' in x else int(x)
                                    for x in str(cell_value).split(',')]
                            if (data[0] in [2, 3]
                                    and data[1] == 0
                                    and data[3] == Nresp
                                    and (data[6] - params['fixation_time']) < params['simtime']
                                    and data[7] == Nagents):
                                SocSig.append(-1 * (((data[4] - 1) * 2) - 1))
                                decision.append(((data[5] - 1) * 2) - 1)
                                RT.append(data[6] - params['fixation_time'])
                        except Exception:
                            continue
                    if SocSig and decision and RT:
                        SocSig_arr   = np.array(SocSig)
                        decision_arr = np.array(decision)
                        RT_arr       = np.array(RT, dtype=float)
                        conformity   = ((SocSig_arr * decision_arr) + 1) * 0.5
                        RT_arr[RT_arr == 0] = np.nan
                        summary_rows.append({
                            'participant': participant,
                            'Nagents':    Nagents,
                            'Nresp':      Nresp,
                            'density':    dens,
                            'mean_conformity_with_SocSig': round(100 * np.mean(conformity), 2),
                            'median_response_time':        round(np.nanmedian(RT_arr), 2),
                        })
    return pd.DataFrame(summary_rows)


def load_experiment_summary(model, expdata_filepath=None, expdata_summary=None):
    """
    Observed-data function for the config (observed.source: function).

    Uses the cached .h5 summary if it exists, otherwise extracts it from the
    Excel file (and caches it).  Returns (summary_vector, raw) so that the
    toolkit can also plot the raw per-participant data.
    """
    params = dict(model.params)
    if expdata_filepath:
        params['expdata_filepath'] = expdata_filepath
    if expdata_summary:
        params['expdata_summary'] = expdata_summary

    cache = Path(params['expdata_summary']) if params.get('expdata_summary') else None
    if cache is not None and cache.exists():
        exp_df = pd.read_hdf(cache, key='summary')
        print(f"Experiment summary loaded from {cache}  (rows: {len(exp_df)})")
    else:
        exp_df = extract_experiment_summary(params)
        if cache is not None:
            exp_df.to_hdf(cache, key='summary', mode='w')
            print(f"Saved experiment summary at {cache}")

    conf = exp_df['mean_conformity_with_SocSig'].values.astype(float)
    rt   = exp_df['median_response_time'].values.astype(float)
    return compute_summary_stats(conf, rt), {'conformity': conf, 'response_time': rt}
