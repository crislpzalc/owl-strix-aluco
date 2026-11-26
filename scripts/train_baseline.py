"""Baseline: mean of patch features -> standardise -> PCA -> Cox model, 5-fold cross-validation.
With --keep, only the patches kept by clean_patches.py are averaged.

python scripts/train_baseline.py --features data/features/uni2-h --labels data/raw/training_labels.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from owl.data import load_labels  # noqa: E402
from owl.features import clean_rows, load_features  # noqa: E402
from owl.survival import cindex  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--folds", default=str(ROOT / "splits/folds.csv"))
    p.add_argument("--components", type=int, default=16)
    p.add_argument("--penalizer", type=float, default=0.1)
    p.add_argument("--keep", default=None, help="keep file from clean_patches.py: use only clean patches")
    args = p.parse_args()

    labels = load_labels(args.labels)
    with open(args.folds, newline="") as f:
        folds = {r["case_id"]: int(r["fold"]) for r in csv.DictReader(f)}

    cases = [c for c in sorted(folds) if (Path(args.features) / f"{c}.h5").exists()]
    print(f"{len(cases)} cases with features")

    def case_vector(case_id):
        feats, coords, _ = load_features(Path(args.features) / f"{case_id}.h5")
        return feats[clean_rows(args.keep, case_id, coords)].astype(np.float32).mean(0)

    X = np.stack([case_vector(c) for c in cases])
    T = np.array([labels[c][0] for c in cases])
    E = np.array([labels[c][1] for c in cases])
    F = np.array([folds[c] for c in cases])

    scores = []
    for k in sorted(set(F)):
        tr, te = F != k, F == k
        scaler = StandardScaler().fit(X[tr])
        pca = PCA(n_components=min(args.components, tr.sum() - 1), random_state=0).fit(scaler.transform(X[tr]))
        Z_tr, Z_te = pca.transform(scaler.transform(X[tr])), pca.transform(scaler.transform(X[te]))

        cols = [f"pc{i}" for i in range(Z_tr.shape[1])]
        df = pd.DataFrame(Z_tr, columns=cols).assign(T=T[tr], E=E[tr])
        cph = CoxPHFitter(penalizer=args.penalizer).fit(df, duration_col="T", event_col="E")
        risk = cph.predict_partial_hazard(pd.DataFrame(Z_te, columns=cols)).to_numpy()
        scores.append(cindex(T[te], E[te], risk))
        print(f"fold {k}: C-index {scores[-1]:.3f}")

    print(f"mean {np.mean(scores):.3f} ± {np.std(scores):.3f}")


if __name__ == "__main__":
    main()
