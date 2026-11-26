"""Write the 5 cross-validation folds we both use: splits/folds.csv (case_id, fold).

python scripts/make_splits.py data/raw/training_labels.csv
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from owl.data import load_labels  # noqa: E402
from owl.survival import make_folds  # noqa: E402

labels = load_labels(sys.argv[1])
cases = sorted(labels)
folds = make_folds([labels[c][1] for c in cases], k=5, seed=0)

out = ROOT / "splits/folds.csv"
out.parent.mkdir(exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case_id", "fold"])
    w.writerows(zip(cases, folds))

for k in range(5):
    in_fold = [c for c, f in zip(cases, folds) if f == k]
    print(f"fold {k}: {len(in_fold)} cases, {sum(labels[c][1] for c in in_fold)} recurrences")
