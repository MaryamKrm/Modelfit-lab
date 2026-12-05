"""
simulator.py  (ddm)
===================
A self-contained (no external files required) implementation of the
2nd-order static DDM with all-to-all social connectivity.

Used by models.ddm.DDMModel for synthetic-data (parameter recovery)
experiments with Modelfit-lab:
  * Run N trials with known parameters to generate "observed" summary statistics.
  * Feed those summaries to SBI / CMA-ES / other optimisers and check recovery.

Exposed public API
------------------
run_single_trial(params)           -> (decision, response_time_steps, social_signal)
run_simulation_standalone(params)  -> {'conformity': array, 'response_time': array}
compute_summary_stats(conformity, rt) -> np.ndarray of shape (14,)

Author : Maryam Karimian
Date   : March 2026
"""

import random
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Core DDM trial
# ─────────────────────────────────────────────────────────────────────────────

def run_single_trial(params: dict):
    """
    Simulate one trial of the focal agent using the 2nd-order static DDM with
    all-to-all social coupling (weight = 1 for every responding neighbour).

    Parameters
    ----------
    params : dict
        Must contain:
        signal_amplitude, gamma, gamma_beta, mu,
        ind_signal_rate, reliability_ind, misinformation_ratio,
        noise, dt, steps, Nresp,
        SocDecOnset, SocDecTime, motor_response_time

    Returns
    -------
    decision        : float  (+1 / -1 / 0)
    response_time   : int    (time-step index, 0 if never decided)
    social_signal   : float  (+1 / -1, direction of the social cue)
    """
    Nresp              = int(params['Nresp'])
    SocDecOnset        = float(params['SocDecOnset'])
    SocDecTime         = float(params['SocDecTime'])
    steps              = int(params['steps'])
    reliability_ind    = float(params['reliability_ind'])
    misinformation_ratio = float(params['misinformation_ratio'])
    signal_amplitude   = float(params['signal_amplitude'])
    gamma              = float(params['gamma'])
    gamma_beta         = float(params['gamma_beta'])
    mu                 = float(params['mu'])
    ind_signal_rate    = float(params['ind_signal_rate'])
    noise              = float(params['noise'])
    dt                 = float(params['dt'])

    # For all-to-all topology each neighbour has weight = 1
    foc_Neighweight = float(Nresp) if Nresp > 0 else 1.0

    # Social decision of responding agents (all same direction)
    value = random.choices([1, -1],
                           weights=[1 - misinformation_ratio, misinformation_ratio],
                           k=1)[0]
    neighbour_decisions = np.full(Nresp, float(value))

    # Uniform-random onset of each neighbour's decision
    onset_lo = int(SocDecOnset * steps)
    onset_hi = max(onset_lo + 1, int((SocDecOnset + SocDecTime) * steps))
    neighbour_rts = np.random.randint(onset_lo, onset_hi, size=Nresp)

    state    = 0.0
    drift    = 0.0
    decision = 0
    resp_t   = 0
    taken    = False

    for t in range(steps):
        # Environmental signal (Poisson-like; fires with prob = ind_signal_rate * dt)
        env_signal = 0.0
        if np.random.rand() < ind_signal_rate * dt:
            env_signal = random.choices(
                [signal_amplitude, -signal_amplitude],
                weights=[reliability_ind, 1.0 - reliability_ind],
                k=1
            )[0]

        # Social coupling: each neighbour that decided exactly at t-1 contributes
        neigh_input = 0.0
        for n in range(Nresp):
            if abs(neighbour_decisions[n]) == 1 and neighbour_rts[n] == t - 1:
                neigh_input += neighbour_decisions[n]  # weight = 1

        # 2nd-order DDM update (staticDDM)
        drift += (-gamma_beta * drift + env_signal +
                  mu * (neigh_input / foc_Neighweight)) * dt
        state += (-gamma * state + drift +
                  np.random.normal(0.0, noise)) * dt

        if abs(state) > 1.0:
            state = np.sign(state)
        state = round(state, 3)
        drift = round(drift, 3)

        if abs(state) >= 1.0 and not taken:
            decision = int(np.sign(state))
            resp_t   = t
            taken    = True
            break

    return decision, resp_t, float(value)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-trial simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation_standalone(params: dict) -> dict:
    """
    Run `iterations` trials and aggregate per-participant statistics.

    Returns
    -------
    dict with keys
      'conformity'     : np.ndarray, shape (participants,), values 0-100 (%)
      'response_time'  : np.ndarray, shape (participants,), in seconds
    """
    participants    = params['participants']
    trials          = params['trials']
    motor_rt        = params.get('motor_response_time', 0.2)
    # `step_duration_s` is the real-time duration of one simulation step in
    # seconds.  It is kept separate from `dt` (the DDM numerical integration
    # constant) because the two need not be equal.
    # Contagion_SBI_HPC.py uses `dt=0.1 s` as the step duration, matching
    # the real-time meaning of its `dt` parameter.  The original HPC code
    # used `* 0.001` (1 ms/step), which corresponds to `step_duration_s=0.001`.
    # Both are valid — they just reflect different choices of simulation time
    # resolution.  Set `step_duration_s` in the params dict to match whichever
    # convention your HPC pipeline uses.
    step_duration_s = params.get('step_duration_s', 0.001)

    conformity_arr = np.zeros(participants)
    rt_arr         = np.zeros(participants)

    for p in range(participants):
        SocSig   = np.zeros(trials)
        RT       = np.zeros(trials)
        decision = np.zeros(trials)

        for t in range(trials):
            dec, resp_t, soc_sig = run_single_trial(params)
            SocSig[t]   = soc_sig
            RT[t]       = resp_t * step_duration_s   # convert steps → seconds
            decision[t] = dec

        # Conformity: proportion of trials where decision matches social signal
        conformity_arr[p] = 100.0 * np.mean(((SocSig * decision) + 1) * 0.5)

        RT_sec = RT.copy()
        RT_sec[RT_sec == 0] = np.nan           # treat no-decision as NaN
        RT_sec[~np.isnan(RT_sec)] += motor_rt  # add motor time
        valid = RT_sec[~np.isnan(RT_sec)]
        rt_arr[p] = np.nanmedian(RT_sec) if valid.size > 0 else np.nan

    return {'conformity': conformity_arr, 'response_time': rt_arr}


# ─────────────────────────────────────────────────────────────────────────────
# Summary statistics
# ─────────────────────────────────────────────────────────────────────────────

def compute_summary_stats(conformity: np.ndarray, rt: np.ndarray) -> np.ndarray:
    """
    Compute a 14-dimensional summary vector:
      first 7  → conformity: [mean, std, q10, q25, q50, q75, q90]
      last  7  → RT        : [mean, std, q10, q25, q50, q75, q90]
    """
    def _stats(arr):
        arr = np.asarray(arr, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            return np.zeros(7, dtype=np.float32)
        q = np.quantile(arr, [0.1, 0.25, 0.5, 0.75, 0.9])
        return np.concatenate([[arr.mean(), arr.std()], q]).astype(np.float32)

    return np.concatenate([_stats(conformity), _stats(rt)]).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: default test parameters (no files needed)
# ─────────────────────────────────────────────────────────────────────────────
def default_test_params_5d(signal_amplitude=0.1, mu=0.3, gamma=0.02,
                        gamma_beta=0.01, noise=0.05) -> dict:
    """Return a self-consistent parameter dict for all-to-all standalone runs."""
    dt       = 0.1
    simtime  = 300
    steps    = int(simtime / dt)
    participants = 10
    trials       = 20
    return {
        # DDM parameters (free parameters to infer / optimise)
        'signal_amplitude': signal_amplitude,
        'mu':               mu,
        'gamma':            gamma,
        'gamma_beta':       gamma_beta,
        'noise':            noise,
        # Fixed simulation settings
        'graph_type':        'all-to-all',
        'contagion_model':   'staticDDM',
        'model_order':       2,
        'Nagents':           7,
        'Nresp':             4,
        'participants':      participants,
        'trials':            trials,
        'iterations':        participants * trials,
        'dt':                dt,
        'simtime':           simtime,
        'steps':             steps,
        'ind_signal_rate':   0.3,
        'reliability_ind':   0.6,
        'misinformation_ratio': 0.5,
        'SocDecOnset':       1 / 30,
        'SocDecTime':        1 / 3,
        'motor_response_time': 0.2,
        'fixation_time':     0.5,
    }




def default_test_params(signal_amplitude=0.1, gamma=0.02,
                        gamma_beta=0.02, mu=0.3) -> dict:
    """Return a self-consistent parameter dict for all-to-all standalone runs."""
    dt       = 0.1
    simtime  = 300
    steps    = int(simtime / dt)
    participants = 10
    trials       = 20
    return {
        # DDM parameters (free parameters to infer / optimise)
        'signal_amplitude': signal_amplitude,
        'gamma':            gamma,
        'gamma_beta':       gamma_beta,
        'mu':               mu,
        # Fixed simulation settings
        'graph_type':        'all-to-all',
        'contagion_model':   'staticDDM',
        'model_order':       2,
        'Nagents':           7,
        'Nresp':             4,
        'participants':      participants,
        'trials':            trials,
        'iterations':        participants * trials,
        'dt':                dt,
        'simtime':           simtime,
        'steps':             steps,
        'ind_signal_rate':   0.3,
        'reliability_ind':   0.6,
        'misinformation_ratio': 0.5,
        'noise':             0.0,
        'SocDecOnset':       1 / 30,
        'SocDecTime':        1 / 3,
        'motor_response_time': 0.2,
        'fixation_time':     0.5,
    }
