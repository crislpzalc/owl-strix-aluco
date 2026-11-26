"""Fill the folder that becomes model.tar.gz (extracted to /opt/ml/model in the container).

python scripts/prepare_model_dir.py --models <owl>/models/mil_v2 --out algorithm/model

Copies final.pt (train_mil.py --final-only) and calibration.json (calibrate.py) from --models and the
UNI2-h weights (downloaded with your Hugging Face login, or --encoder-weights for a local copy), and
writes owl_model.json. For the patient report it also copies tissue_types.npz and writes
report_reference.json: the training cohort, outcome of each risk group, cross-validated C-index, and for each
tissue type its name and artefact flag (concepts/tissue_types_<version>.csv), association with recurrence and usual share.
The folder is git-ignored: the UNI2-h weights are gated and never go in the repo,
only to our private algorithm on Grand Challenge. Then: cd algorithm && ./do_test_run.sh && ./do_save.sh
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENCODER, WEIGHTS = "uni2-h", "uni2-h.bin"
ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("low", "medium", "high")


def report_reference(models, names_path=None):
    """Everything the report compares a new patient with, computed once from the training outputs."""
    from lifelines import KaplanMeierFitter

    from owl.survival import cindex

    oof = pd.read_csv(models / "oof.csv")
    cal = json.loads((models / "calibration.json").read_text())
    T, E = oof["follow_up_years"].to_numpy(), oof["event"].to_numpy()
    folds = [cindex(d["follow_up_years"], d["event"], d["risk"]) for _, d in oof.groupby("fold")]
    ref = {"cohort": {"patients": len(oof), "recurrences": int(E.sum()),
                      "median_follow_up_years": round(float(np.median(T)), 1),
                      "tau_years": cal["tau_years"], "cindex_cv_mean": round(float(np.mean(folds)), 3),
                      "cindex_cv_std": round(float(np.std(folds)), 3),
                      "years_range": [round(min(cal["years"]), 1), round(max(cal["years"]), 1)]},
           "groups": {"cuts": cal["cuts"]}, "model_name": models.name}
    groups = np.digitize(oof["pct"], cal["cuts"])
    for g, name in enumerate(GROUPS):
        sel = groups == g
        km = KaplanMeierFitter().fit(T[sel], E[sel])
        ref["groups"][name] = {"patients": int(sel.sum()), "recurrences": int(E[sel].sum()),
                               **{f"recurrence_free_{y}y": round(float(km.predict(y)), 3) for y in (5, 10)}}
    if (models / "faithfulness.csv").exists():
        f = pd.read_csv(models / "faithfulness.csv")
        ref["faithfulness_top10_vs_random"] = round(float(f["top_10"].mean() / f["random_10"].mean()), 1)

    if (models / "tissue_types.csv").exists():
        table = pd.read_csv(models / "tissue_types.csv", dtype={"version": str}).set_index("type").sort_index()
        version = table["version"].iloc[0]
        shares = pd.read_csv(models / "tissue_type_shares.csv", index_col=0)
        names_path = Path(names_path) if names_path else ROOT / "concepts" / f"tissue_types_{version}.csv"
        names = pd.read_csv(names_path, dtype=str).fillna("").set_index("type") if names_path.exists() else None
        if names is None:
            print(f"no names in {names_path}: the report shows type numbers only")
        ref["tissue_types_version"] = version
        ref["tissue_types"] = []
        for t, row in table.iterrows():
            share = shares[f"type_{t}"]
            name = names.loc[str(t), "name"] if names is not None and str(t) in names.index else ""
            ref["tissue_types"].append({
                "type": int(t), "name": name,
                "artefact": names is not None and names.loc[str(t), "artefact"].strip().lower() == "yes",
                "hazard_ratio_per_sd": float(row["hazard_ratio_per_sd"]), "hr_low_95": float(row["hr_low_95"]),
                "hr_high_95": float(row["hr_high_95"]), "q_value": float(row["q_value"]),
                "share_p10": round(float(share.quantile(0.1)), 4), "share_p50": round(float(share.median()), 4),
                "share_p90": round(float(share.quantile(0.9)), 4), "share_sd": round(float(share.std()), 4)})
    return ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, help="folder with final.pt and calibration.json")
    p.add_argument("--out", required=True)
    p.add_argument("--encoder-weights", default=None, help="local UNI2-h pytorch_model.bin (default: download)")
    p.add_argument("--names", default=None, help="tissue type names (default: concepts/tissue_types_<version>.csv)")
    args = p.parse_args()

    models, out = Path(args.models), Path(args.out)
    for name in ("final.pt", "calibration.json"):
        if not (models / name).exists():
            raise SystemExit(f"{models / name} is missing (final.pt: train_mil.py --final-only; calibration.json: calibrate.py)")
    ckpt = torch.load(models / "final.pt", map_location="cpu", weights_only=False)
    if ckpt["in_dim"] != 1536:
        raise SystemExit(f"final.pt expects {ckpt['in_dim']}-dim features, UNI2-h gives 1536")

    out.mkdir(parents=True, exist_ok=True)
    if not (out / WEIGHTS).exists():
        src = args.encoder_weights
        if src is None:
            from huggingface_hub import hf_hub_download
            src = hf_hub_download("MahmoodLab/UNI2-h", "pytorch_model.bin")
        shutil.copy(src, out / WEIGHTS)
    for name in ("final.pt", "calibration.json"):
        shutil.copy(models / name, out / name)
    if (models / "tissue_types.npz").exists():
        shutil.copy(models / "tissue_types.npz", out / "tissue_types.npz")
    else:
        print("no tissue_types.npz: the report will not show tissue types")
    (out / "report_reference.json").write_text(json.dumps(report_reference(models, args.names), indent=1))
    (out / "owl_model.json").write_text(json.dumps({
        "encoder": ENCODER, "encoder_weights": WEIGHTS, "models_from": str(models),
        "bag_hash": ckpt.get("bag_hash"), "train_args": ckpt["args"]}, indent=1))

    from owl.features import load_encoder
    load_encoder(ENCODER, out / WEIGHTS)  # the weights must load without the hub, as in the container
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e9
    print(f"model folder ready: {out} ({size:.1f} GB)")


if __name__ == "__main__":
    main()
