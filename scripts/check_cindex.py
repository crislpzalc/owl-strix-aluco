"""Last check of the cross-validated C-index, as the container picks its patches today.

python scripts/check_cindex.py --features <features>/uni2-h --keep <features>/uni2-h_keep.h5 \
    --models <models>/mil_v2 --labels training_labels.csv

1. From the saved out-of-fold predictions (oof.csv): reproduces the reported numbers (0.725 mean over folds),
   to make sure the files are the ones the paper describes.
2. Again with the fold models, but with each patient's patches chosen as the container chooses them since Nov 5
   (owl.predict.stable_subset: up to 4,096 clean patches picked by their position on the slide, instead of a
   random draw). If the C-index stays close, that change did not affect the predictions.
Both: mean C-index over the 5 folds (as reported) and the C-index of the predicted years over all patients
pooled (as the organizers compute it on the test set). The model itself is not retrained.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl.data import load_labels  # noqa: E402
from owl.features import clean_rows, load_features  # noqa: E402
from owl.mil import contributions, load_model  # noqa: E402
from owl.predict import BAG_PATCHES, stable_subset  # noqa: E402
from owl.survival import cindex  # noqa: E402


def summary(name, df, years):
    folds = [cindex(d["follow_up_years"], d["event"], d["risk"]) for _, d in df.groupby("fold")]
    pooled = cindex(df["follow_up_years"], df["event"], -years)
    print(f"{name}: C-index {np.mean(folds):.3f} ± {np.std(folds):.3f} (folds {' '.join(f'{c:.3f}' for c in folds)}); "
          f"predicted years, all patients pooled: {pooled:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--keep", default=None, help="artefact filter file (as in training); none: all patches")
    p.add_argument("--models", required=True, help="folder with fold<k>.pt, oof.csv and calibration.json")
    p.add_argument("--labels", required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models_dir = Path(args.models)
    oof = pd.read_csv(models_dir / "oof.csv")
    cal = json.loads((models_dir / "calibration.json").read_text())
    grid, years_grid = np.array(cal["pct_grid"]), np.array(cal["years"])
    summary("1. saved out-of-fold predictions", oof, np.interp(oof["pct"], grid, years_grid))

    labels = load_labels(args.labels)
    models = {k: load_model(models_dir / f"fold{k}.pt", device) for k in sorted(oof["fold"].unique())}
    rows = []
    for n, row in enumerate(oof.itertuples(), 1):
        feats, coords, attrs = load_features(Path(args.features) / f"{row.case_id}.h5")
        keep = clean_rows(args.keep, row.case_id, coords)
        size0 = int(attrs["patch_size_level0"])
        chosen = stable_subset(coords[keep], size0, BAG_PATCHES)
        rows_chosen = keep[np.isin(coords[keep][:, 0] * 10**7 + coords[keep][:, 1],
                                   chosen[:, 0] * 10**7 + chosen[:, 1])]
        model, train_risks = models[int(row.fold)]
        risk, _ = contributions(model, feats[rows_chosen].astype(np.float32), device)
        pct = np.searchsorted(train_risks, risk) / len(train_risks)
        years, event = labels[row.case_id]
        rows.append({"case_id": row.case_id, "fold": row.fold, "risk": risk, "pct": pct,
                     "follow_up_years": years, "event": event})
        if n % 100 == 0:
            print(f"  {n}/{len(oof)} cases", flush=True)
    new = pd.DataFrame(rows)
    summary("2. patches chosen as the container does", new, np.interp(new["pct"], grid, years_grid))
    new.to_csv(models_dir / "oof_container_sampling.csv", index=False)
    print(f"written {models_dir / 'oof_container_sampling.csv'}")


if __name__ == "__main__":
    main()
