"""Checks of the tissue-type results for the paper, on the development cohort, with the saved models and
types (nothing is retrained or clustered again).

python scripts/type_checks.py --cache <features>/uni2-h_bags_4096 --models <models>/mil_v2 \
    --features <features>/uni2-h --masks <masks> --labels training_labels.csv --out <owl>/checks/<version>

1. folds.csv: patients, recurrences, follow-up and early censoring of each fold, its C-index with a
   bootstrap 95% interval, and how often a random group of the same size and recurrences (drawn from all
   patients) scores as low or lower: is a weak fold different, or ordinary variation of a small sample?
2. type_correlation.csv / .png: Spearman correlation between the patients' shares of every pair of types.
   cox_types.csv: the --types alone, adjusted for tissue area (mm², from the mask), in pairs and all together.
3. without_type.csv: C-index when the patches of one type are removed from every bag (same models), next
   to removing as many random patches: how much the prediction depends on that type.
4. highlighted_types.csv: share of each type among all patches and among the 10% of patches that raise /
   lower the risk most in each slide (the warm and cold areas of the heat map).
5. top_tiles.csv and top_tiles/<case>.png: the --tiles patches that raise and lower the risk most in 6 cases
   (a recurrence and a long censored case near the middle of each risk group, or --cases), with type and
   position, each inside a region --context times wider: to check for artefacts and for a figure.

All exploratory: the p-values here are extra looks at the same 508 patients and do not change the
correction of the 16 tests in tissue_types.csv.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tiffslide  # noqa: E402
import torch  # noqa: E402
from lifelines import CoxPHFitter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl import leopard  # noqa: E402
from owl.bags import load_model_bags  # noqa: E402
from owl.data import find_case_file, load_labels  # noqa: E402
from owl.features import load_coords  # noqa: E402
from owl.gc_io import load_mask  # noqa: E402
from owl.mil import contributions, load_model  # noqa: E402
from owl.survival import cindex  # noqa: E402
from scripts.tissue_types import CONTEXT_PX, contact_sheet, context_tile, normalise  # noqa: E402

GROUPS = ("low", "medium", "high")
TOP_SHARE = 0.1
DRAWS = 2000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--models", required=True, help="folder with fold<k>.pt, oof.csv, calibration.json, tissue_types.*")
    p.add_argument("--features", required=True, help="folder with the .h5 files (for patch positions)")
    p.add_argument("--masks", required=True, help="tissue masks, for the tissue area")
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--types", default="3,13,15", help="types for the Cox models")
    p.add_argument("--tiles", type=int, default=10, help="patches that raise / lower the risk most, per case")
    p.add_argument("--cases", default=None, help="comma-separated case ids for the tiles (default: 2 per group)")
    p.add_argument("--context", type=int, default=3)
    p.add_argument("--images", default=None, help="folder with the slides; default: LEOPARD bucket")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    models_dir, out = Path(args.models), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(models_dir / "oof.csv").set_index("case_id")
    table = pd.read_csv(models_dir / "tissue_types.csv", dtype={"version": str})
    saved = np.load(models_dir / "tissue_types.npz")
    version = str(saved["version"])
    if set(table["version"]) != {version}:
        raise SystemExit("tissue_types.csv and tissue_types.npz come from different runs")
    k = len(saved["centers"])
    names = type_names(models_dir, version, k)
    chosen = [int(t) for t in args.types.split(",")]
    print(f"tissue types version {version}: {k} types, checks of {chosen}", flush=True)

    # 1. folds
    folds = fold_table(oof, rng)
    folds.to_csv(out / "folds.csv", index=False)
    print(folds.to_string(index=False), flush=True)

    # 2. correlation of the shares and Cox models with tissue area
    shares = pd.read_csv(models_dir / "tissue_type_shares.csv", index_col=0)
    rho = shares.corr(method="spearman")
    rho.to_csv(out / "type_correlation.csv")
    plot_correlation(rho, out / "type_correlation.png")
    pairs = [(a, b, rho.iloc[a, b]) for a, b in itertools.combinations(range(k), 2) if abs(rho.iloc[a, b]) >= 0.4]
    print("type pairs with |Spearman| >= 0.4: " + (", ".join(f"{a}-{b} {r:+.2f}" for a, b, r in pairs) or "none"))

    labels = load_labels(args.labels)
    print("tissue area from the masks...", flush=True)
    area = pd.Series({c: tissue_area(find_case_file(args.masks, c)) for c in shares.index})
    cox = cox_table(shares, area, labels, chosen)
    cox.to_csv(out / "cox_types.csv", index=False)
    print(cox.to_string(index=False), flush=True)

    # 3-5. one pass over the bags with the model that did not see each case
    case_ids, feats, counts, idx = load_model_bags(args.cache, args.models)
    models = {f: load_model(models_dir / f"fold{f}.pt", device)[0] for f in sorted(oof["fold"].unique())}
    groups = np.digitize(oof["pct"], json.loads((models_dir / "calibration.json").read_text())["cuts"])
    oof["group"] = [GROUPS[g] for g in groups]
    tile_cases = args.cases.split(",") if args.cases else pick_cases(oof)
    risk_without = {t: {} for t in range(k)}
    risk_random = {t: {} for t in range(k)}
    n_all, n_up, n_down = np.zeros(k), np.zeros(k), np.zeros(k)
    tiles = []
    for i, case_id in enumerate(case_ids):
        model = models[int(oof.loc[case_id, "fold"])]
        x = feats[i, :counts[i]].astype(np.float32)
        types = assign_types(x, saved)
        risk, contrib = contributions(model, x, device)
        if not np.isclose(risk, oof.loc[case_id, "risk"], atol=1e-3):
            raise ValueError(f"{case_id}: risk {risk:.4f}, oof.csv has {oof.loc[case_id, 'risk']:.4f}")
        shift = contrib - np.median(contrib)
        order = np.argsort(shift)
        top = max(1, int(TOP_SHARE * len(x)))
        n_all += np.bincount(types, minlength=k)
        n_up += np.bincount(types[order[-top:]], minlength=k)
        n_down += np.bincount(types[order[:top]], minlength=k)
        for t in range(k):
            keep = types != t
            if keep.all() or not keep.any():  # nothing to remove, or nothing left
                risk_without[t][case_id] = risk_random[t][case_id] = risk
                continue
            risk_without[t][case_id] = contributions(model, x[keep], device)[0]
            rand = np.sort(rng.choice(len(x), int(keep.sum()), replace=False))
            risk_random[t][case_id] = contributions(model, x[rand], device)[0]
        if case_id in tile_cases:
            coords, size0 = load_coords(Path(args.features) / f"{case_id}.h5")
            coords = coords[idx[i, :counts[i]]]
            for direction, rows in (("raises", order[::-1][:args.tiles]), ("lowers", order[:args.tiles])):
                for rank, r in enumerate(rows, 1):
                    tiles.append({"case_id": case_id, "group": oof.loc[case_id, "group"],
                                  "event": int(oof.loc[case_id, "event"]),
                                  "follow_up_years": oof.loc[case_id, "follow_up_years"],
                                  "direction": direction, "rank": rank,
                                  "contribution": round(float(shift[r]), 5), "type": int(types[r]),
                                  "type_name": names[int(types[r])], "x_level0": int(coords[r, 0]),
                                  "y_level0": int(coords[r, 1]), "size_level0": int(size0)})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(case_ids)} cases", flush=True)

    without = without_table(oof, risk_without, risk_random, table, names, k)
    without.to_csv(out / "without_type.csv", index=False)
    print(without.to_string(index=False), flush=True)

    highlighted = pd.DataFrame({"type": range(k), "name": names,
                                "share_all": (n_all / n_all.sum()).round(4),
                                "share_raising": (n_up / n_up.sum()).round(4),
                                "share_lowering": (n_down / n_down.sum()).round(4)})
    highlighted["raising_vs_all"] = (highlighted["share_raising"] / highlighted["share_all"].clip(1e-9)).round(2)
    highlighted["lowering_vs_all"] = (highlighted["share_lowering"] / highlighted["share_all"].clip(1e-9)).round(2)
    highlighted.to_csv(out / "highlighted_types.csv", index=False)
    print(highlighted.to_string(index=False), flush=True)

    tiles = pd.DataFrame(tiles)
    tiles.to_csv(out / "top_tiles.csv", index=False)
    if len(tiles):
        save_tile_sheets(tiles, args, out / "top_tiles")
    else:
        print(f"none of the cases {tile_cases} is in the bags: no tiles")
    print(f"all written in {out}")


def type_names(models_dir, version, k):
    """Names written by the pathologists, or "type t" while they are empty."""
    names = [f"type {t}" for t in range(k)]
    for path in sorted(models_dir.glob("tissue_type_names*.csv")):
        df = pd.read_csv(path, dtype=str).fillna("")
        if set(df["version"]) == {version}:
            for _, row in df.iterrows():
                if row["name"].strip():
                    names[int(row["type"])] = f"{row['type']}: {row['name'].strip()}"
    return names


def assign_types(x, saved):
    """Nearest type centre, the same assignment as tissue_types.py."""
    z = (normalise(x) - saved["pca_mean"]) @ saved["pca_components"].T
    return np.argmin(((z[:, None, :] - saved["centers"][None]) ** 2).sum(-1), axis=1)


def fold_table(oof, rng):
    rows = []
    T_all, E_all, P_all = oof["follow_up_years"].values, oof["event"].values, oof["pct"].values
    for f, d in oof.groupby("fold"):
        T, E, R = d["follow_up_years"].values, d["event"].values, d["risk"].values
        c = cindex(T, E, R)
        boot = []
        for _ in range(DRAWS):
            s = rng.integers(0, len(d), len(d))
            try:
                boot.append(cindex(T[s], E[s], R[s]))
            except ZeroDivisionError:  # a draw without comparable pairs (very small folds only)
                pass
        # random groups with as many patients and recurrences as this fold, from all patients; their
        # out-of-fold percentiles are comparable across folds
        random_c = []
        for _ in range(DRAWS):
            s = np.concatenate([rng.choice(np.flatnonzero(E_all == 1), int(E.sum()), replace=False),
                                rng.choice(np.flatnonzero(E_all == 0), int((E == 0).sum()), replace=False)])
            random_c.append(cindex(T_all[s], E_all[s], P_all[s]))
        rows.append({"fold": f, "patients": len(d), "recurrences": int(E.sum()),
                     "median_years_to_recurrence": round(float(np.median(T[E == 1])), 2),
                     "median_follow_up_censored": round(float(np.median(T[E == 0])), 2),
                     "censored_before_2_years": int(((E == 0) & (T < 2)).sum()),
                     "censored_before_5_years": int(((E == 0) & (T < 5)).sum()),
                     "cindex": round(c, 3), "bootstrap_low_95": round(float(np.percentile(boot, 2.5)), 3),
                     "bootstrap_high_95": round(float(np.percentile(boot, 97.5)), 3),
                     "random_groups_as_low": round(float(np.mean(np.array(random_c) <= c)), 3)})
    return pd.DataFrame(rows)


def plot_correlation(rho, path):
    k = len(rho)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(rho.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for a in range(k):
        for b in range(k):
            ax.text(b, a, f"{rho.iloc[a, b]:.1f}", ha="center", va="center", fontsize=6)
    ax.set_xticks(range(k), range(k))
    ax.set_yticks(range(k), range(k))
    ax.set_title("Spearman correlation of the patients' shares of each tissue type")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tissue_area(path):
    """Tissue area in mm² from the mask (in mask pixels if the file has no resolution)."""
    mask = load_mask(path)
    pixels = float((mask > 0).avg()) / 255 * mask.width * mask.height
    return pixels / (mask.xres * mask.yres) if mask.xres > 1 else pixels


def zscore(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / max(v.std(), 1e-9)


def cox_table(shares, area, labels, chosen):
    """Hazard ratio per SD of each chosen type's share: alone, with tissue area, in pairs, all together."""
    df = pd.DataFrame({f"type_{t}": zscore(shares[f"type_{t}"]) for t in chosen}, index=shares.index)
    df["log_tissue_area"] = zscore(np.log(area.loc[shares.index]))
    df["T"] = [labels[c][0] for c in shares.index]
    df["E"] = [labels[c][1] for c in shares.index]
    with_area = df["log_tissue_area"].std() > 0
    if not with_area:
        print("all masks have the same tissue area: no adjustment for it")
    models = [(f"type {t} alone", [f"type_{t}"]) for t in chosen]
    if with_area:
        models += [(f"type {t} + tissue area", [f"type_{t}", "log_tissue_area"]) for t in chosen]
    models += [(f"types {a} + {b}", [f"type_{a}", f"type_{b}"]) for a, b in itertools.combinations(chosen, 2)]
    if len(chosen) > 2:
        models.append(("all together", [f"type_{t}" for t in chosen]))
        if with_area:
            models.append(("all together + tissue area", [f"type_{t}" for t in chosen] + ["log_tissue_area"]))
    rows = []
    for name, terms in models:
        s = CoxPHFitter(penalizer=0.01).fit(df[terms + ["T", "E"]], "T", "E").summary
        for term in terms:
            rows.append({"model": name, "term": term, "hazard_ratio_per_sd": round(float(s.loc[term, "exp(coef)"]), 3),
                         "hr_low_95": round(float(s.loc[term, "exp(coef) lower 95%"]), 3),
                         "hr_high_95": round(float(s.loc[term, "exp(coef) upper 95%"]), 3),
                         "p_value": float(s.loc[term, "p"])})
    rows.append({"model": "Spearman with log tissue area", "term": ", ".join(
        f"type_{t} {shares[f'type_{t}'].corr(np.log(area), method='spearman'):+.2f}" for t in chosen)})
    return pd.DataFrame(rows)


def without_table(oof, risk_without, risk_random, table, names, k):
    """Mean C-index over the folds (as the cross-validation results) without each type."""
    def mean_cindex(risks):
        return float(np.mean([cindex(d["follow_up_years"], d["event"], [risks[c] for c in d.index])
                              for _, d in oof.groupby("fold")]))

    base = mean_cindex(oof["risk"].to_dict())
    print(f"C-index with all patches (mean over folds): {base:.3f}")
    share = table.set_index("type")["share_of_patches"]
    rows = [{"type": t, "name": names[t], "share_of_patches": share[t], "cindex_all": round(base, 3),
             "cindex_without_type": round(mean_cindex(risk_without[t]), 3),
             "cindex_without_as_many_random": round(mean_cindex(risk_random[t]), 3)} for t in range(k)]
    df = pd.DataFrame(rows)
    df["change"] = (df["cindex_without_type"] - df["cindex_all"]).round(3)
    return df.sort_values("change")


def pick_cases(oof):
    """Per risk group, a recurrence and a censored case followed >= 5 years, closest to the group's median."""
    cases = []
    for g in GROUPS:
        d = oof[oof["group"] == g]
        middle = d["pct"].median()
        for subset in (d[d["event"] == 1], d[(d["event"] == 0) & (d["follow_up_years"] >= 5)]):
            if len(subset):
                cases.append((subset["pct"] - middle).abs().idxmin())
    return cases


def save_tile_sheets(tiles, args, folder, attempts=5):
    folder.mkdir(exist_ok=True)
    for case_id, d in tiles.groupby("case_id", sort=False):
        path = str(find_case_file(args.images, case_id)) if args.images else f"{leopard.BUCKET}/training/{case_id}.tif"
        for attempt in range(attempts):
            try:
                with tiffslide.TiffSlide(path) as slide:
                    images = [context_tile(slide, r.x_level0, r.y_level0, r.size_level0, args.context)
                              for r in d.itertuples()]
                break
            except Exception as e:
                if attempt == attempts - 1:
                    print(f"  {case_id}: no tile sheet ({type(e).__name__}: {e})", flush=True)
                    images = None
                else:
                    time.sleep(2 ** attempt * 5)
        if images is None:
            continue
        labels = [f"{'+' if r.direction == 'raises' else '-'}{r.rank} t{r.type}" for r in d.itertuples()]
        first = d.iloc[0]
        title = (f"{case_id}: {first['group']} risk, {'recurrence' if first['event'] else 'censored'} at "
                 f"{first['follow_up_years']:.1f} y - first row(s): patches that raise the risk most (+), "
                 f"then lower it most (-), each in a region {args.context}x wider")
        contact_sheet(images, CONTEXT_PX, 5, title, labels).save(folder / f"{case_id}.png")
    print(f"tile sheets in {folder}")


if __name__ == "__main__":
    main()
