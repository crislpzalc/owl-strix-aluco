"""Additive MIL + Cox on the clean patch features, 5-fold cross-validation.

python scripts/train_mil.py --features <features>/uni2-h --labels training_labels.csv \
    --keep <features>/uni2-h_keep.h5 --cache <features>/uni2-h_bags_4096 --out <models>/mil_v1

The first run reads the 508 .h5 files and saves all bags in --cache (~6 GB) with a manifest of their
origin; later runs only load it, and stop if the configuration changed (use a new --cache folder then).
Writes one model per fold (fold<k>.pt), out-of-fold risks (oof.csv), the C-index per fold (summary.txt)
and bags.json (which cache the models were trained and evaluated on: later steps check it).
Each model's risk scale is different, so oof.csv also has the risk as a percentile of that model's
training risks ("pct", 0-1): comparable across models, and what the later steps use.
The Cox loss is computed within each mini-batch, so risk sets are partial (a common approximation).
--seeds N trains N networks per fold with different seeds and saves their mean (owl.mil.Ensemble),
which is still additive. --seed changes only the training; the bags depend on --bag-seed.
--final-only trains one model on all cases with the same settings (final.pt, used by the container)
and leaves the cross-validation files in --out untouched.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from owl.bags import build_bags, load_bags, manifest, manifest_hash, save_bags  # noqa: E402
from owl.data import load_labels  # noqa: E402
from owl.mil import AdditiveMIL, Ensemble, cox_loss  # noqa: E402
from owl.survival import cindex  # noqa: E402


def batch_tensors(feats, counts, cases, n_patches, rng, device):
    """Features (len(cases), n_patches, dim) and mask; a random subset of each bag if it is larger."""
    x = np.zeros((len(cases), n_patches, feats.shape[2]), np.float32)
    mask = np.zeros((len(cases), n_patches), bool)
    for j, c in enumerate(cases):
        rows = np.arange(counts[c])
        if len(rows) > n_patches:
            rows = rng.choice(rows, n_patches, replace=False)
        x[j, :len(rows)] = feats[c, rows]
        mask[j, :len(rows)] = True
    return torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)


@torch.no_grad()
def predict(model, feats, counts, cases, device, chunk=8):
    model.eval()
    n = int(counts[cases].max())
    out = []
    for i in range(0, len(cases), chunk):
        part = cases[i:i + chunk]
        x, mask = batch_tensors(feats, counts, part, n, None, device)
        risk, _ = model(x, mask)  # float32, like every later explanation of these predictions
        out.append(risk.cpu())
    risks = torch.cat(out).numpy()
    if not np.isfinite(risks).all():
        raise ValueError("the model produced non-finite risks")
    return risks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--folds", default=str(ROOT / "splits/folds.csv"))
    p.add_argument("--keep", default=None, help="keep file from clean_patches.py")
    p.add_argument("--cache", required=True, help="folder for the bags of all cases")
    p.add_argument("--out", required=True)
    p.add_argument("--max-patches", type=int, default=4096, help="patches per case kept in memory")
    p.add_argument("--train-patches", type=int, default=1024, help="random patches per case at each step")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0, help="training seed (the first one if --seeds > 1)")
    p.add_argument("--seeds", type=int, default=1, help="networks per fold, averaged")
    p.add_argument("--bag-seed", type=int, default=0, help="which patches go in each bag (part of the cache)")
    p.add_argument("--final-only", action="store_true", help="train on all cases only and save final.pt")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels = load_labels(args.labels)
    with open(args.folds, newline="") as f:
        fold_of = {r["case_id"]: int(r["fold"]) for r in csv.DictReader(f)}

    case_ids = sorted(fold_of)
    missing = [c for c in case_ids if not (Path(args.features) / f"{c}.h5").exists() or c not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} cases of the folds have no features or no label: {missing[:10]}")
    expected = manifest(args.features, case_ids, args.max_patches, args.keep, args.bag_seed)
    cache = Path(args.cache)
    if (cache / "manifest.json").exists():
        case_ids, feats, counts, _, bag_hash = load_bags(cache, expected)
        print(f"bags loaded from {cache}")
    else:
        print(f"building bags for {len(case_ids)} cases (once)...", flush=True)
        feats, counts, idx = build_bags(args.features, case_ids, args.max_patches, args.keep, args.bag_seed)
        save_bags(cache, expected, feats, counts, idx)
        bag_hash = manifest_hash(expected)
    print(f"{len(case_ids)} cases, {int(np.median(counts))} patches per case (median, min {counts.min()}), "
          f"on {device}")

    T = np.array([labels[c][0] for c in case_ids], np.float32)
    E = np.array([labels[c][1] for c in case_ids], np.float32)
    F = np.array([fold_of[c] for c in case_ids])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def fit(train, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = AdditiveMIL(feats.shape[2], args.hidden, args.dropout).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        for epoch in range(args.epochs):
            model.train()
            order = rng.permutation(train)
            losses = []
            for i in range(0, len(order), args.batch):
                cases = order[i:i + args.batch]
                x, mask = batch_tensors(feats, counts, cases, args.train_patches, rng, device)
                t = torch.from_numpy(T[cases]).to(device)
                e = torch.from_numpy(E[cases]).to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    risk, _ = model(x, mask)
                loss = cox_loss(risk.float(), t, e)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
            if (epoch + 1) % 10 == 0:
                print(f"  seed {seed} epoch {epoch + 1}: loss {np.mean(losses):.3f}", flush=True)
        return model

    def fit_saved(train):
        """The model of one training set (an ensemble with --seeds > 1) and what to save of it."""
        members = [fit(train, args.seed + m) for m in range(args.seeds)]
        if args.seeds == 1:
            return members[0], {"state_dict": members[0].state_dict()}
        scales = [predict(m, feats, counts, train, device).std() for m in members]
        return (Ensemble(members, scales).to(device),
                {"state_dicts": [m.state_dict() for m in members], "scales": scales})

    if args.final_only:
        t0 = time.time()
        everyone = np.arange(len(case_ids))
        model, saved = fit_saved(everyone)
        train_risks = np.sort(predict(model, feats, counts, everyone, device))
        torch.save({**saved, "args": vars(args), "in_dim": feats.shape[2],
                    "train_risks": train_risks, "bag_hash": bag_hash}, out / "final.pt")
        print(f"final model on all {len(case_ids)} cases: {out / 'final.pt'} ({time.time() - t0:.0f}s)")
        return

    oof, pct, scores = np.zeros(len(case_ids)), np.zeros(len(case_ids)), []
    for k in sorted(set(F)):
        t0 = time.time()
        train, val = np.flatnonzero(F != k), np.flatnonzero(F == k)
        model, saved = fit_saved(train)
        oof[val] = predict(model, feats, counts, val, device)
        train_risks = np.sort(predict(model, feats, counts, train, device))
        pct[val] = np.searchsorted(train_risks, oof[val]) / len(train_risks)
        scores.append(cindex(T[val], E[val], oof[val]))
        torch.save({**saved, "args": vars(args), "in_dim": feats.shape[2],
                    "train_risks": train_risks, "bag_hash": bag_hash}, out / f"fold{k}.pt")
        print(f"fold {k}: C-index {scores[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)

    with open(out / "oof.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "fold", "risk", "pct", "follow_up_years", "event"])
        w.writerows(zip(case_ids, F, oof.round(5), pct.round(4), T, E.astype(int)))
    (out / "bags.json").write_text(json.dumps({"cache": str(cache), "bag_hash": bag_hash}))
    summary = f"mean {np.mean(scores):.3f} ± {np.std(scores):.3f} (folds: {' '.join(f'{s:.3f}' for s in scores)})"
    (out / "summary.txt").write_text(summary + "\n" + str(vars(args)) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
