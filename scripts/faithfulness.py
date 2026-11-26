"""Our version of the organizers' faithfulness test, on the features instead of the image.

python scripts/faithfulness.py --cache <features>/uni2-h_bags_4096 --models <models>/mil_v1

For every case, with the model that did not see it in training: remove the k% patches the heat map
ranks as most important and measure how much the risk changes, then do the same removing k% random
patches. A faithful heat map moves the risk much more when its top patches are removed.
Writes faithfulness.csv next to the models and prints the summary.

Limits: it removes features, not image regions, so it is a proxy of the official test, not a promise of
its result. Attention depends on the whole bag, so removing patches also changes the others' weights.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl.bags import load_model_bags  # noqa: E402
from owl.mil import contributions, importance, load_model  # noqa: E402

SHARES = (0.1, 0.2, 0.3)
RANDOM_DRAWS = 5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--models", required=True, help="folder with fold<k>.pt and oof.csv")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    case_ids, feats, counts, _ = load_model_bags(args.cache, args.models)
    oof = pd.read_csv(Path(args.models) / "oof.csv").set_index("case_id")
    models = {k: load_model(Path(args.models) / f"fold{k}.pt", device)[0] for k in sorted(oof["fold"].unique())}
    rng = np.random.default_rng(0)

    rows = []
    for i, case_id in enumerate(case_ids):
        model = models[int(oof.loc[case_id, "fold"])]
        x = feats[i, :counts[i]].astype(np.float32)
        risk, contrib = contributions(model, x, device)
        order = np.argsort(-importance(contrib))
        row = {"case_id": case_id}
        for share in SHARES:
            k = max(1, int(share * len(x)))
            top = abs(contributions(model, x[np.sort(order[k:])], device)[0] - risk)
            rand = np.mean([abs(contributions(model, x[np.sort(rng.choice(len(x), len(x) - k, replace=False))],
                                              device)[0] - risk) for _ in range(RANDOM_DRAWS)])
            row[f"top_{int(share * 100)}"], row[f"random_{int(share * 100)}"] = top, rand
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(case_ids)} cases", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(Path(args.models) / "faithfulness.csv", index=False)
    for share in SHARES:
        s = int(share * 100)
        ratio = df[f"top_{s}"].mean() / max(df[f"random_{s}"].mean(), 1e-9)
        wins = (df[f"top_{s}"] > df[f"random_{s}"]).mean()
        print(f"remove {s}%: risk change top {df[f'top_{s}'].mean():.3f} vs random {df[f'random_{s}'].mean():.3f} "
              f"({ratio:.1f}x), top beats random in {wins:.0%} of cases")


if __name__ == "__main__":
    main()
