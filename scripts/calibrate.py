"""Turn the model's risk into the two outputs the organizers score: years and low / medium / high.

python scripts/calibrate.py --oof <models>/mil_v1/oof.csv

Uses the out-of-fold risk percentiles ("pct" in oof.csv):
- years: restricted mean time free of recurrence up to tau (90th percentile of follow-up), from a Cox
  model on the percentile. It is a mean over similar patients, not a predicted date of recurrence.
  The model must give more hazard to a higher percentile; otherwise the script stops.
- groups: the two cut-offs that best separate the three groups (log-rank), each group >= 15%.

Two evaluations of the groups:
- honest: for each fold, cut-offs chosen on the other folds only and applied to it (no patient helps
  choose its own cut-offs). This is the log-rank to report.
- exploratory: cut-offs chosen and tested on all patients (optimistic, only to describe the final cut-offs).

Writes calibration.json (lookup table percentile -> years, final cut-offs, both evaluations) next to
oof.csv, plus groups.png with the honest groups.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl.survival import cindex  # noqa: E402

GROUPS = ("low", "medium", "high")
MIN_SHARE = 0.15


def groups_for(pct, cuts):
    return np.digitize(pct, cuts)  # 0 low, 1 medium, 2 high


def best_cuts(pct, time, event):
    """Cut-offs (on the percentile) maximising the log-rank statistic; None if no valid split exists."""
    best = None
    for c1, c2 in itertools.combinations(np.round(np.arange(0.15, 0.86, 0.05), 2), 2):
        g = groups_for(pct, (c1, c2))
        if np.bincount(g, minlength=3).min() < MIN_SHARE * len(pct):
            continue
        stat = multivariate_logrank_test(time, g, event).test_statistic
        if best is None or stat > best[0]:
            best = (stat, (float(c1), float(c2)))
    return None if best is None else best[1]


def rmst(times, surv, tau):
    """Area under a right-continuous step survival curve from 0 to exactly tau."""
    t = np.concatenate([[0.0], times[times < tau], [tau]])
    s = np.concatenate([[1.0], surv[times < tau]])
    return float(np.sum(s * np.diff(t)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.oof)
    pct, T, E, F = (df[c].to_numpy() for c in ("pct", "follow_up_years", "event", "fold"))
    if np.unique(pct).size < 10:
        raise SystemExit(f"only {np.unique(pct).size} different risk values: the model is (almost) constant")
    tau = float(np.percentile(T, 90))

    # years
    cph = CoxPHFitter().fit(df[["pct", "follow_up_years", "event"]], "follow_up_years", "event")
    beta = float(cph.params_["pct"])
    if not np.isfinite(beta) or beta <= 0:
        raise SystemExit(f"Cox coefficient of the risk percentile is {beta:.3f}: a higher risk does not mean "
                         "earlier recurrence, so years cannot be derived. Check the model before calibrating.")
    grid = np.linspace(0, 1, 101)
    curves = cph.predict_survival_function(pd.DataFrame({"pct": grid}))
    years = np.array([rmst(curves.index.to_numpy(), curves[c].to_numpy(), tau) for c in curves.columns])
    if not np.all(np.isfinite(years)) or np.any(np.diff(years) > 1e-9) or years[0] - years[-1] < 0.1:
        raise SystemExit(f"years are not a usable decreasing function of risk (range {years.min():.2f}-{years.max():.2f})")
    pred_years = np.interp(pct, grid, years)
    c_risk, c_years = cindex(T, E, pct), cindex(T, E, -pred_years)
    if abs(c_risk - c_years) > 0.01:
        raise SystemExit(f"C-index changed from {c_risk:.3f} (risk) to {c_years:.3f} (years)")

    # groups: honest evaluation, then final cut-offs on everyone
    honest = np.zeros(len(pct), int)
    for k in np.unique(F):
        cuts_k = best_cuts(pct[F != k], T[F != k], E[F != k])
        if cuts_k is None:
            raise SystemExit(f"no valid cut-offs without fold {k}: risks are too concentrated")
        honest[F == k] = groups_for(pct[F == k], cuts_k)
    honest_test = multivariate_logrank_test(T, honest, E)
    cuts = best_cuts(pct, T, E)
    if cuts is None:
        raise SystemExit("no pair of cut-offs keeps every group above 15% of patients")
    exploratory = multivariate_logrank_test(T, groups_for(pct, cuts), E)

    out = Path(args.oof).parent
    (out / "calibration.json").write_text(json.dumps({
        "pct_grid": grid.round(2).tolist(), "years": years.round(4).tolist(), "tau_years": round(tau, 3),
        "cox_coefficient_pct": round(beta, 4), "cuts": cuts, "groups": GROUPS,
        "cindex_risk": round(c_risk, 4), "cindex_years": round(c_years, 4),
        "honest_logrank_p": honest_test.p_value, "honest_group_sizes": np.bincount(honest, minlength=3).tolist(),
        "exploratory_logrank_p": exploratory.p_value}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, name in enumerate(GROUPS):
        sel = honest == i
        KaplanMeierFitter().fit(T[sel], E[sel], label=f"{name} (n={sel.sum()})").plot_survival_function(
            ax=ax, ci_show=False)
    ax.set_xlabel("years after prostatectomy")
    ax.set_ylabel("free of biochemical recurrence")
    ax.set_title(f"Risk groups, cut-offs chosen without each fold\nlog-rank p = {honest_test.p_value:.1e}")
    fig.tight_layout()
    fig.savefig(out / "groups.png", dpi=150)

    print(f"Cox coefficient of the risk percentile: {beta:.2f} (must be > 0)")
    print(f"C-index: {c_risk:.3f} with the risk, {c_years:.3f} with the predicted years")
    print(f"years: {pred_years.min():.1f}-{pred_years.max():.1f} (mean time free of recurrence up to {tau:.1f} years)")
    print(f"groups, honest (cut-offs chosen without each fold): sizes {np.bincount(honest, minlength=3).tolist()}, "
          f"log-rank p = {honest_test.p_value:.2e}")
    print(f"final cut-offs at percentiles {cuts} (exploratory log-rank on the same patients: p = {exploratory.p_value:.2e})")
    print(f"written {out / 'calibration.json'} and {out / 'groups.png'}")


if __name__ == "__main__":
    main()
