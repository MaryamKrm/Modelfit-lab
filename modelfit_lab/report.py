"""
report.py
=========
Render all results of a run into ONE self-contained HTML report
(<run>/report.html): set-up, verdict, comparison table and figures, every
method's results, all SBI diagnostics with plain-language interpretations,
identifiability profiles and the configuration used.

Images are embedded (base64) by default, so the report is a single file that
can be e-mailed or archived.  Set report.embed_images: false to link the PNG
files instead (smaller file, but the folder must travel with it).

Author : Maryam Karimian
Date   : March 2026
"""

import html
import base64
import datetime
from pathlib import Path

import numpy as np
import yaml

from .utils import format_seconds, to_serialisable

METHOD_DESCRIPTIONS = {
    'grid_search': "Evaluates the loss on a regular grid over the bounds. Fully transparent "
                   "(shows the whole loss landscape) but its cost grows exponentially with the "
                   "number of parameters.",
    'sbi': "Neural Posterior Estimation: a neural network learns p(θ | x) from simulations; "
           "returns a full posterior (estimate + uncertainty + trade-offs). Amortised: new "
           "data cost no new simulations.",
    'cmaes': "Evolution strategy that adapts a Gaussian search distribution (mean + covariance) "
             "towards good solutions; robust to noise, learns parameter correlations.",
    'differential_evolution': "Population-based global search; new candidates are built from "
                              "scaled differences between existing solutions.",
    'nelder_mead': "Local simplex method (reflect / expand / contract / shrink). Fast, but can "
                   "get stuck in local minima and is sensitive to noise.",
    'basin_hopping': "Random jumps followed by local minimisation, accepted with a Metropolis "
                     "rule; mixes global exploration and local refinement.",
    'bayesian_optimisation': "Gaussian-Process surrogate of the loss + Expected-Improvement "
                             "acquisition; needs few simulator calls but assumes a smooth loss.",
}

CSS = """
body { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
       max-width: 1150px; margin: 2em auto; padding: 0 1.2em; color: #222; line-height: 1.5; }
h1 { border-bottom: 3px solid #4682b4; padding-bottom: .3em; }
h2 { border-bottom: 1px solid #ccc; padding-bottom: .2em; margin-top: 2.2em; color: #1f4e79; }
h3 { color: #333; margin-top: 1.6em; }
table { border-collapse: collapse; font-size: 0.85em; margin: 1em 0; display: block; overflow-x: auto; }
th, td { border: 1px solid #ddd; padding: 4px 8px; text-align: right; white-space: nowrap; }
th { background: #eef3f8; }
td:first-child, th:first-child { text-align: left; }
.verdict { background: #f0f7ee; border-left: 5px solid #4a9a3a; padding: .8em 1.2em; }
.interp  { background: #f5f8fc; border-left: 5px solid #4682b4; padding: .6em 1.1em; }
.warn    { background: #fff6e6; border-left: 5px solid #e69500; padding: .6em 1.1em; }
.fig { margin: 1em 0 1.6em 0; text-align: center; }
.fig img { max-width: 100%; border: 1px solid #eee; }
.fig .cap { font-size: 0.85em; color: #555; text-align: left; white-space: pre-wrap; }
pre { background: #f7f7f7; padding: .8em; overflow-x: auto; font-size: 0.82em; }
.small { font-size: 0.85em; color: #666; }
"""


def _img(path, run_dir, embed=True, caption=None):
    path = Path(path)
    if not path.exists():
        return ""
    if embed:
        src = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    else:
        src = html.escape(str(path.relative_to(run_dir)).replace("\\", "/"))
    cap = f'<div class="cap">{html.escape(caption)}</div>' if caption else ""
    return f'<div class="fig"><img src="{src}" alt="{html.escape(path.name)}">{cap}</div>'


def _figure_caption(fn):
    """Use the 'HOW TO INTERPRET' part of a plotting function's docstring."""
    doc = (fn.__doc__ or "")
    if "HOW TO INTERPRET" in doc:
        return "How to interpret: " + " ".join(doc.split("HOW TO INTERPRET:")[1].split())
    return None


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "–"
        return f"{v:.4g}"
    return html.escape(str(v))


def _df_html(df):
    head = "<tr><th>" + html.escape(df.index.name or "") + "</th>" + \
           "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>"
    rows = "".join("<tr><td>" + html.escape(str(i)) + "</td>" +
                   "".join(f"<td>{_fmt(v)}</td>" for v in r) + "</tr>"
                   for i, r in zip(df.index, df.values))
    return f"<table>{head}{rows}</table>"


def build_report(run_dir, config, model, observed_info, results, diagnostics,
                 comparison, runtimes, embed_images=True):
    """
    Parameters
    ----------
    run_dir       : Path of the run
    config        : dict (full configuration)
    model         : BaseModel
    observed_info : dict {'source', 'summary', 'true_params', 'figures'}
    results       : {method: result dict}
    diagnostics   : {name: diagnostic dict}
    comparison    : dict from compare_methods (or None)
    runtimes      : {step label: seconds}
    """
    from . import compare as cmp_mod
    run_dir = Path(run_dir)
    E       = embed_images
    true    = observed_info.get('true_params')
    out     = []
    w       = out.append

    w(f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
      f"<title>Modelfit-lab report — {html.escape(config.get('run_name', ''))}</title>"
      f"<style>{CSS}</style></head><body>")
    w(f"<h1>Modelfit-lab report — {html.escape(config.get('run_name', ''))}</h1>")
    w(f"<p class='small'>Generated {datetime.datetime.now():%Y-%m-%d %H:%M} · total runtime "
      f"{format_seconds(sum(v for v in runtimes.values() if np.isfinite(v)))}</p>")

    # ── Contents ─────────────────────────────────────────────────────────────
    w("<p><b>Contents:</b> <a href='#setup'>1. Set-up</a> · <a href='#verdict'>2. Verdict</a> · "
      "<a href='#comparison'>3. Method comparison</a> · <a href='#methods'>4. Results per method</a> · "
      "<a href='#diagnostics'>5. Diagnostics &amp; quality checks</a> · "
      "<a href='#runtime'>6. Running times</a> · <a href='#config'>7. Configuration</a></p>")

    # ── 1. Set-up ────────────────────────────────────────────────────────────
    w("<h2 id='setup'>1. Set-up</h2>")
    w(f"<pre>{html.escape(model.describe())}</pre>")
    src = observed_info.get('source', 'synthetic')
    if src == 'synthetic':
        w("<p>The <b>observed data are synthetic</b>: they were simulated with the true parameters "
          "below, so every method can be checked against the ground truth (parameter recovery).</p>")
        w("<table><tr><th>Parameter</th><th>True value</th></tr>" +
          "".join(f"<tr><td>{n}</td><td>{v:.5g}</td></tr>" for n, v in zip(model.param_names, true)) +
          "</table>")
    else:
        w(f"<p>The <b>observed data are real data</b> (source: {html.escape(str(src))}). The true "
          "parameters are unknown, so methods are compared on goodness of fit and cost.</p>")
    obs   = np.asarray(observed_info['summary'])
    names = model.get_stat_names()
    w("<p>Observed summary statistics (the objectives):</p><table><tr>" +
      "".join(f"<th>{html.escape(n)}</th>" for n in names) + "</tr><tr>" +
      "".join(f"<td>{v:.4g}</td>" for v in obs) + "</tr></table>")
    w(f"<p>Loss: <code>{html.escape(str(config.get('objective', {}).get('loss', 'relative_mse')))}</code> "
      "between simulated and observed summary statistics.</p>")
    for f in observed_info.get('figures', []):
        w(_img(f, run_dir, E))

    # ── 2. Verdict ───────────────────────────────────────────────────────────
    w("<h2 id='verdict'>2. Verdict</h2>")
    if comparison:
        w(f"<div class='verdict'>{html.escape(comparison['verdict'])}</div>")
    else:
        w("<p>No comparison was run.</p>")
    warn = [d for d in diagnostics.values() if d.get('name') == 'misspecification'
            and d['metrics'].get('detected')]
    if warn:
        w("<div class='warn'><b>Warning:</b> possible model misspecification — see section 5.</div>")

    # ── 3. Comparison ────────────────────────────────────────────────────────
    w("<h2 id='comparison'>3. Systematic method comparison</h2>")
    if comparison:
        w("<p>Accuracy metrics use the true parameters (synthetic data). <i>Re-eval loss</i> is the "
          "loss at each estimate re-computed with fresh simulations (the loss reported by a method on a "
          "noisy simulator is optimistic). <i>Fit ≈ reference</i>: Mann–Whitney test of the "
          f"re-evaluated losses against the {html.escape(comparison['reference'])}. "
          "NMAE = mean |error| as a fraction of the parameter range.</p>")
        w(_df_html(comparison['table']))
        fns = [cmp_mod._plot_param_comparison, cmp_mod._plot_convergence_comparison, cmp_mod._plot_cost,
               cmp_mod._plot_predictions, cmp_mod._plot_errors, cmp_mod._plot_reeval,
               cmp_mod._plot_tradeoff, cmp_mod._plot_ranks]
        figs = {Path(f).name[:2]: f for f in comparison['figures']}
        for k, fn in enumerate(fns, start=1):
            if f"C{k}" in figs:
                w(_img(figs[f"C{k}"], run_dir, E, _figure_caption(fn)))

    # ── 4. Per method ────────────────────────────────────────────────────────
    w("<h2 id='methods'>4. Results per method</h2>")
    for m, r in results.items():
        w(f"<h3>{html.escape(r['label'])}</h3>")
        w(f"<p class='small'>{html.escape(METHOD_DESCRIPTIONS.get(m, ''))}</p>")
        rows = "".join(
            f"<tr><td>{n}</td><td>{v:.5g}</td>" +
            (f"<td>{true[i]:.5g}</td><td>{abs(v - true[i]):.4g}</td>" if true is not None else "") +
            (f"<td>[{r['extra']['ci95_low'][i]:.4g}, {r['extra']['ci95_high'][i]:.4g}]</td>"
             if r['kind'] == 'inference' else "") + "</tr>"
            for i, (n, v) in enumerate(zip(model.param_names, r['best_params'])))
        head = ("<tr><th>Parameter</th><th>Estimate</th>" +
                ("<th>True</th><th>|error|</th>" if true is not None else "") +
                ("<th>95% CI</th>" if r['kind'] == 'inference' else "") + "</tr>")
        w(f"<table>{head}{rows}</table>")
        w(f"<p>Loss at estimate: {r['best_loss']:.4g} · simulator calls: {r['n_simulations']} · "
          f"runtime: {format_seconds(r['runtime'])}</p>")
        for f in r.get('figures', []):
            w(_img(f, run_dir, E))

    # ── 5. Diagnostics ───────────────────────────────────────────────────────
    w("<h2 id='diagnostics'>5. Diagnostics &amp; quality checks</h2>")
    titles = {
        'loss_profiles':        "Identifiability — 1-D loss profiles",
        'posterior_predictive': "SBI — posterior predictive check",
        'recovery':             "SBI — parameter recovery (z-score & contraction)",
        'sbc':                  "SBI — Simulation-Based Calibration (SBC)",
        'lc2st':                "SBI — Local Classifier Two-Sample Test (L-C2ST)",
        'misspecification':     "SBI — model misspecification check",
    }
    if not diagnostics:
        w("<p>No diagnostics were run.</p>")
    for key, d in diagnostics.items():
        w(f"<h3>{html.escape(titles.get(key, key))}</h3>")
        w(f"<div class='interp'><b>Interpretation:</b> {html.escape(d['interpretation'])}</div>")
        for f in d.get('figures', []):
            w(_img(f, run_dir, E))

    # ── 6. Runtime ───────────────────────────────────────────────────────────
    w("<h2 id='runtime'>6. Running times</h2><table><tr><th>Step</th><th>Runtime</th></tr>" +
      "".join(f"<tr><td>{html.escape(k)}</td><td>{format_seconds(v)}</td></tr>"
              for k, v in runtimes.items()) + "</table>")

    # ── 7. Config ────────────────────────────────────────────────────────────
    w("<h2 id='config'>7. Configuration used</h2>")
    w(f"<pre>{html.escape(yaml.safe_dump(to_serialisable(config), sort_keys=False))}</pre>")
    w("<p class='small'>Generated with Modelfit-lab.</p></body></html>")

    path = run_dir / "report.html"
    path.write_text("\n".join(out), encoding='utf-8')
    print(f"HTML report -> {path}")
    return path
