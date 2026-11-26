"""Which heat map would score best in the organizers' faithfulness test? A proxy on our features.

python scripts/faithfulness_orders.py --cache <features>/uni2-h_bags_4096 --models <models>/mil_v2

The organizers (faithfulness_blackbox.ipynb) rank tissue by the exported map, remove the top 1, 2, 4, 8, 16,
32 and 64% of it (cumulative) and, separately, a random share; each time they predict years again. Score per
slide: y = |z(years) - z(years unperturbed)|, z over all slides; AUC of y over the percent removed (trapezoid,
from 0 at 0%, divided by the range); gap = AUC(map order) - AUC(random). Larger is better.

Here, with the model that did not see each patient, the same steps remove patches from its bag in the order
each candidate map would give:
- magnitude: |contribution - median|, our current map (red and blue tissue removed together)
- up_first: contribution - median, highest first (red tissue only, then the rest)
- down_first: lowest first (blue tissue only)
Writes faithfulness_orders.csv (per slide) next to the models and prints the mean gap with a 95% bootstrap CI.

A proxy: it removes analysed patches, not mask regions, so the container does not refill the bag with other
patches, and the map's smoothing and the organizers' 128 µm blocks are ignored. Good to compare orders, not
to predict the official number.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl.bags import load_model_bags  # noqa: E402
from owl.mil import contributions, load_model  # noqa: E402

STEPS = (1, 2, 4, 8, 16, 32, 64)
SEEDS = (33, 79, 98)
ORDERS = ("magnitude", "up_first", "down_first")


def auc(values):
    """The organizers' curve_auc: trapezoid over linear percent removed, from 0 at 0%, divided by the range."""
    x = np.r_[0.0, np.asarray(STEPS, float) / 100]
    y = np.r_[0.0, np.asarray(values, float)]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) / (x[-1] - x[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--models", required=True, help="folder with fold<k>.pt, oof.csv and calibration.json")
    p.add_argument("--max-cases", type=int, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models_dir = Path(args.models)
    case_ids, feats, counts, _ = load_model_bags(args.cache, args.models)
    oof = pd.read_csv(models_dir / "oof.csv").set_index("case_id")
    cal = json.loads((models_dir / "calibration.json").read_text())
    grid, years_grid = np.array(cal["pct_grid"]), np.array(cal["years"])
    models = {k: load_model(models_dir / f"fold{k}.pt", device) for k in sorted(oof["fold"].unique())}

    def years(risk, fold):
        train_risks = models[fold][1]
        return float(np.interp(np.searchsorted(train_risks, risk) / len(train_risks), grid, years_grid))

    n_cases = len(case_ids) if args.max_cases is None else min(args.max_cases, len(case_ids))
    curves = []  # per slide: unperturbed years and years at each step of each order
    for i in range(n_cases):
        fold = int(oof.loc[case_ids[i], "fold"])
        model = models[fold][0]
        x = feats[i, :counts[i]].astype(np.float32)
        risk, contrib = contributions(model, x, device)
        shift = contrib - np.median(contrib)
        orders = {"magnitude": np.argsort(-np.abs(shift), kind="stable"),
                  "up_first": np.argsort(-shift, kind="stable"), "down_first": np.argsort(shift, kind="stable"),
                  **{f"seed{s}": np.random.default_rng(s).permutation(len(x)) for s in SEEDS}}
        row = {"case_id": case_ids[i], "base": years(risk, fold)}
        for name, order in orders.items():
            for pct in STEPS:
                k = math.ceil(round(pct * len(x) / 100, 6))
                keep = np.sort(order[k:])
                row[f"{name}_{pct}"] = years(contributions(model, x[keep], device)[0], fold) if len(keep) else np.nan
        curves.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n_cases} cases", flush=True)

    df = pd.DataFrame(curves)
    mean, sd = df["base"].mean(), df["base"].std(ddof=1)
    out = df[["case_id"]].copy()
    for name in (*ORDERS, *[f"seed{s}" for s in SEEDS]):
        out[f"auc_{name}"] = [auc(np.abs((df.loc[j, [f"{name}_{p}" for p in STEPS]].to_numpy(float) - df.loc[j, "base"]) / sd))
                              for j in df.index]
    out["auc_random"] = out[[f"auc_seed{s}" for s in SEEDS]].mean(axis=1)
    rng = np.random.default_rng(0)
    print(f"{len(out)} slides; unperturbed years mean {mean:.2f}, SD {sd:.2f}")
    for name in ORDERS:
        gap = (out[f"auc_{name}"] - out["auc_random"]).to_numpy()
        out[f"gap_{name}"] = gap
        boot = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(2000)]
        print(f"{name:11s} gap {gap.mean():+.4f} (95% CI {np.percentile(boot, 2.5):+.4f} to "
              f"{np.percentile(boot, 97.5):+.4f}), positive in {np.mean(gap > 0):.0%} of slides; "
              f"AUC {out[f'auc_{name}'].mean():.4f} vs random {out['auc_random'].mean():.4f}")
    out.to_csv(models_dir / "faithfulness_orders.csv", index=False)
    print(f"written {models_dir / 'faithfulness_orders.csv'}")


if __name__ == "__main__":
    main()
