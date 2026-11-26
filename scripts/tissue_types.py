"""Find tissue types (phenotypes) without prior hypotheses, measure their link with recurrence,
and make a gallery of examples for each one so a pathologist can name it.

python scripts/tissue_types.py --cache <features>/uni2-h_bags_4096 --models <models>/mil_v1 \
    --features <features>/uni2-h --labels training_labels.csv --galleries <owl>/thumbnails/tissue_types

1. Clusters a sample of clean patches from all patients (L2-normalised features, PCA, k-means).
2. For every type: share of all patches; mean contribution to the risk in the MIL, with the model that
   did not see the patient, in units of that model's training-risk standard deviation (so the 5 models
   are comparable), and its spread across folds; hazard ratio of a patient's share of that type
   (univariate Cox, per standard deviation) with 95% interval and Benjamini-Hochberg q-value.
   These associations are exploratory: 16 tests on the development cohort, not validated biomarkers.
3. Gallery: 25 patches close to the centre of each type, from different patients, in
   <galleries>/<version>/ so galleries of an older clustering are never mistaken for these.
   The chosen examples are saved first (tissue_type_examples.json): --galleries-only makes the galleries
   again from them, without loading the bags (if reading the slides failed half-way).
   --context N (with --galleries-only) also shows each example inside a region N times wider, the patch
   outlined in green, in <galleries>/<version>/context/, with tissue_type_examples.csv (type, case,
   position) to open the same places in a slide viewer.

Writes next to the models: tissue_types.csv (results, regenerated every run), tissue_types.npz (to
assign new patches), tissue_type_shares.csv, and tissue_type_names.csv: the names a pathologist fills
in. That file is never overwritten; it is tied to the clustering "version" (the bags and settings that were
clustered), and if the clustering changes a new template is written beside it.
"""

import argparse
import gc
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tiffslide
import torch
from lifelines import CoxPHFitter
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl import leopard  # noqa: E402
from owl.bags import load_model_bags  # noqa: E402
from owl.data import find_case_file, load_labels  # noqa: E402
from owl.features import load_coords  # noqa: E402
from owl.mil import contributions, load_model  # noqa: E402
from owl.tiling import read_patch  # noqa: E402

THUMB = 160
CONTEXT_PX = 400  # side of a context tile


def normalise(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(q)
    out[order] = q
    return out


def save_names_template(models_dir, version, k):
    """Names are human work: never overwrite them. A new clustering gets its own template."""
    names = Path(models_dir) / "tissue_type_names.csv"
    template = pd.DataFrame({"version": version, "type": range(k), "name": "", "artefact": "", "notes": ""})
    if not names.exists():
        template.to_csv(names, index=False)
        return names
    existing = pd.read_csv(names, dtype=str)
    if set(existing["version"]) == {version}:
        return names
    new = Path(models_dir) / f"tissue_type_names_{version}.csv"
    if not new.exists():
        template.to_csv(new, index=False)
    print(f"the clustering changed: names in {names.name} belong to another version, new template {new.name}")
    return new


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--features", required=True, help="folder with the .h5 files (for patch positions)")
    p.add_argument("--labels", required=True)
    p.add_argument("--galleries", required=True)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--per-case", type=int, default=200, help="patches per case used to find the types")
    p.add_argument("--examples", type=int, default=25)
    p.add_argument("--images", default=None, help="folder with the slides; default: LEOPARD bucket")
    p.add_argument("--workers", type=int, default=4, help="slides read at the same time for the galleries")
    p.add_argument("--galleries-only", action="store_true", help="only the galleries, from the saved examples")
    p.add_argument("--context", type=int, default=0,
                   help="also galleries of each patch inside a region this many times wider (e.g. 5)")
    args = p.parse_args()

    if not args.galleries_only:
        analyse(args)
        gc.collect()  # the bags (~6 GB) are no longer needed while reading the slides
    make_galleries(args)


def analyse(args):
    """Steps 1 and 2, and the choice of the gallery examples (saved for make_galleries)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    case_ids, feats, counts, idx = load_model_bags(args.cache, args.models)
    labels = load_labels(args.labels)
    oof = pd.read_csv(Path(args.models) / "oof.csv").set_index("case_id")
    folds = sorted(oof["fold"].unique())
    models, scale = {}, {}
    for k in folds:
        models[k], train_risks = load_model(Path(args.models) / f"fold{k}.pt", device)
        scale[k] = max(float(np.std(train_risks)), 1e-9)

    # 1. types from a sample of patches of every patient
    sample = [(i, r) for i in range(len(case_ids))
              for r in rng.choice(counts[i], min(args.per_case, counts[i]), replace=False)]
    xs = normalise(np.stack([feats[i, r] for i, r in sample]).astype(np.float32))
    pca = PCA(n_components=min(64, xs.shape[1], len(xs)), random_state=0).fit(xs)
    kmeans = KMeans(n_clusters=args.k, n_init=4, random_state=0).fit(pca.transform(xs))
    print(f"{args.k} tissue types from {len(sample)} patches", flush=True)

    # the version names what was clustered and how (same bags and settings -> same types, whatever the
    # model), not the centres themselves: their last decimals change slightly from one run to another
    bag_hash = json.loads((Path(args.models) / "bags.json").read_text())["bag_hash"]
    version = hashlib.sha1(json.dumps([bag_hash, args.k, args.per_case, 0]).encode()).hexdigest()[:8]

    # 2. every patch of every patient: type and contribution to the risk (in its model's risk SD,
    #    relative to the median patch of the slide), accumulated per fold
    shares = np.zeros((len(case_ids), args.k))
    fold_sum = {k: np.zeros(args.k) for k in folds}
    fold_n = {k: np.zeros(args.k) for k in folds}
    for i, case_id in enumerate(case_ids):
        k = int(oof.loc[case_id, "fold"])
        x = feats[i, :counts[i]].astype(np.float32)
        types = kmeans.predict(pca.transform(normalise(x)))
        _, contrib = contributions(models[k], x, device)
        shares[i] = np.bincount(types, minlength=args.k) / len(types)
        fold_sum[k] += np.bincount(types, weights=(contrib - np.median(contrib)) / scale[k], minlength=args.k)
        fold_n[k] += np.bincount(types, minlength=args.k)
    pooled = sum(fold_sum.values()) / np.maximum(sum(fold_n.values()), 1)
    per_fold = np.stack([fold_sum[k] / np.maximum(fold_n[k], 1) for k in folds])

    T = np.array([labels[c][0] for c in case_ids])
    E = np.array([labels[c][1] for c in case_ids])
    rows = []
    for t in range(args.k):
        z = (shares[:, t] - shares[:, t].mean()) / max(shares[:, t].std(), 1e-9)
        cph = CoxPHFitter(penalizer=0.01).fit(pd.DataFrame({"z": z, "T": T, "E": E}), "T", "E")
        summ = cph.summary.loc["z"]
        rows.append({"type": t, "share_of_patches": round(float(shares[:, t].mean()), 4),
                     "patients_with_1pct": int((shares[:, t] > 0.01).sum()),
                     "contribution_sd": round(float(pooled[t]), 4),
                     "contribution_fold_spread": round(float(per_fold[:, t].std()), 4),
                     "hazard_ratio_per_sd": round(float(summ["exp(coef)"]), 3),
                     "hr_low_95": round(float(summ["exp(coef) lower 95%"]), 3),
                     "hr_high_95": round(float(summ["exp(coef) upper 95%"]), 3),
                     "p_value": float(summ["p"])})
    table = pd.DataFrame(rows)
    table["q_value"] = bh_qvalues(table["p_value"])
    table.insert(0, "version", version)
    table = table.sort_values("contribution_sd", ascending=False)
    table.to_csv(Path(args.models) / "tissue_types.csv", index=False)
    np.savez(Path(args.models) / "tissue_types.npz", pca_mean=pca.mean_, pca_components=pca.components_,
             centers=kmeans.cluster_centers_, version=version)
    names = save_names_template(args.models, version, args.k)
    pd.DataFrame(shares, index=case_ids, columns=[f"type_{t}" for t in range(args.k)]).to_csv(
        Path(args.models) / "tissue_type_shares.csv")
    print(table.to_string(index=False), flush=True)
    print(f"names to fill in: {names}")

    # 3. galleries: patches close to each centre, at most one per patient
    sample_types = kmeans.predict(pca.transform(xs))
    dist = np.linalg.norm(pca.transform(xs) - kmeans.cluster_centers_[sample_types], axis=1)
    picks = {}
    for t in range(args.k):
        seen = set()
        for j in np.flatnonzero(sample_types == t)[np.argsort(dist[sample_types == t])]:
            i, r = sample[j]
            if i not in seen:
                seen.add(i)
                picks.setdefault(case_ids[i], []).append((t, int(idx[i, r])))  # row in the .h5 file
            if len(seen) == args.examples:
                break
    (Path(args.models) / "tissue_type_examples.json").write_text(json.dumps({"version": version, "examples": picks}))


def make_galleries(args):
    table = pd.read_csv(Path(args.models) / "tissue_types.csv", dtype={"version": str})
    saved = json.loads((Path(args.models) / "tissue_type_examples.json").read_text())
    version, picks = saved["version"], saved["examples"]
    if set(table["version"]) != {version}:
        raise SystemExit("tissue_types.csv and tissue_type_examples.json come from different runs: run without --galleries-only")

    # patch positions read one file at a time (Google Drive in Colab breaks with many files open at once)
    print(f"galleries: patch positions of {len(picks)} slides...", flush=True)
    positions = {c: load_coords(Path(args.features) / f"{c}.h5") for c in sorted(picks)}
    print("galleries: reading the patches from the slides...", flush=True)

    def read_case(case_id, attempts=5):
        """Gallery patches of one slide. AWS sometimes answers 503 (too many requests): wait and retry,
        and if the slide still fails, skip it (each type has other examples) instead of stopping."""
        coords, size0 = positions[case_id]
        path = str(find_case_file(args.images, case_id)) if args.images else f"{leopard.BUCKET}/training/{case_id}.tif"
        for attempt in range(attempts):
            try:
                with tiffslide.TiffSlide(path) as slide:
                    return [(t, case_id, coords[row], size0, read_patch(slide, *coords[row], size0, 224)
                             .resize((THUMB, THUMB)), context_tile(slide, *coords[row], size0, args.context))
                            for t, row in picks[case_id]]
            except Exception as e:
                if attempt == attempts - 1:
                    print(f"  {case_id}: skipped in the galleries ({type(e).__name__}: {e})", flush=True)
                    return []
                time.sleep(2 ** attempt * 5)

    examples = {int(t): [] for t in table["type"]}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, result in enumerate(pool.map(read_case, sorted(picks)), 1):
            for t, *example in result:
                examples[int(t)].append(example)
            if n % 50 == 0:
                print(f"  {n}/{len(picks)} slides", flush=True)

    out = Path(args.galleries) / version
    out.mkdir(parents=True, exist_ok=True)
    for _, row in table.iterrows():
        t = int(row["type"])
        title = (f"type {t}: {row['share_of_patches']:.1%} of patches, contribution {row['contribution_sd']:+.3f} SD, "
                 f"HR {row['hazard_ratio_per_sd']:.2f} [{row['hr_low_95']:.2f}-{row['hr_high_95']:.2f}], "
                 f"q={row['q_value']:.2g}")
        contact_sheet([e[3] for e in examples[t]], THUMB, 5, title).save(out / f"type_{t:02d}.png")
        if args.context:
            (out / "context").mkdir(exist_ok=True)
            labels = [f"{n + 1}. {e[0]}" for n, e in enumerate(examples[t])]
            contact_sheet([e[4] for e in examples[t]], CONTEXT_PX, 4,
                          f"{title} - each patch (green) in a region {args.context}x wider", labels
                          ).save(out / "context" / f"type_{t:02d}.png")
    if args.context:
        pd.DataFrame([{"type": t, "example": n + 1, "case_id": e[0], "x_level0": int(e[1][0]),
                       "y_level0": int(e[1][1]), "size_level0": int(e[2])}
                      for t, ex in examples.items() for n, e in enumerate(ex)]
                     ).to_csv(out / "tissue_type_examples.csv", index=False)
        print(f"context galleries in {out / 'context'}, positions in {out / 'tissue_type_examples.csv'}")
    print(f"galleries in {out}")


def context_tile(slide, x, y, size0, factor):
    """The patch inside a region `factor` times wider, the patch outlined; None if factor is 0."""
    if not factor:
        return None
    w, h = slide.dimensions
    side = int(size0 * factor)
    x0 = int(min(max(x + size0 / 2 - side / 2, 0), max(w - side, 0)))  # kept inside the slide
    y0 = int(min(max(y + size0 / 2 - side / 2, 0), max(h - side, 0)))
    tile = read_patch(slide, x0, y0, side, CONTEXT_PX)
    scale = CONTEXT_PX / side
    box = [(x - x0) * scale, (y - y0) * scale, (x - x0 + size0) * scale, (y - y0 + size0) * scale]
    ImageDraw.Draw(tile).rectangle(box, outline=(0, 200, 0), width=3)
    return tile


def contact_sheet(images, size, cols, title, labels=None):
    """Images in a grid under a title, each with an optional label in its corner."""
    sheet = Image.new("RGB", (cols * size, 36 + int(np.ceil(len(images) / cols)) * size), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 10), title, fill="black")
    for n, img in enumerate(images):
        x, y = (n % cols) * size, 36 + (n // cols) * size
        sheet.paste(img, (x, y))
        if labels:
            draw.rectangle([x, y, x + 8 * len(labels[n]), y + 16], fill="white")
            draw.text((x + 3, y + 3), labels[n], fill="black")
    return sheet


if __name__ == "__main__":
    main()
