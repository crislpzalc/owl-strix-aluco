"""Week 3 end to end on synthetic data: train -> calibrate -> faithfulness -> heat maps -> tissue types."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tiffslide

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from make_synthetic_case import make_case  # noqa: E402
from owl.features import save_features  # noqa: E402
from owl.tiling import load_mask_array, tile_coords  # noqa: E402

N_CASES = 60


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True, check=True).stdout


def test_week3_pipeline(tmp_path):
    case = make_case(tmp_path / "one", size=2048, mask_mpp=8.0)
    slide_file = case / "images/prostatectomy-wsi/synthetic.tif"
    mask_file = case / "images/prostatectomy-tissue-mask/synthetic_mask.tif"
    with tiffslide.TiffSlide(str(slide_file)) as slide:
        coords, size0 = tile_coords(slide, load_mask_array(mask_file))

    images, masks, features = tmp_path / "images", tmp_path / "masks", tmp_path / "features"
    images.mkdir(), masks.mkdir()
    rng = np.random.default_rng(0)
    labels, folds = [], []
    for i in range(N_CASES):
        cid = f"case{i:03d}"
        shutil.copy(slide_file, images / f"{cid}.tif")
        shutil.copy(mask_file, masks / f"{cid}_tissue.tif")
        share = rng.uniform(0, 0.5)
        feats = rng.normal(size=(len(coords), 16)).astype(np.float16)
        feats[rng.random(len(coords)) < share, 0] += 3
        save_features(features / f"{cid}.h5", feats, coords, size0)
        labels.append([cid, int(rng.random() < 0.6), float(np.exp(-4 * share) * 10 + rng.normal(0, 0.3))])
        folds.append([cid, i % 5])
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "event", "follow_up_years"], *labels])
    with open(tmp_path / "folds.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "fold"], *folds])

    models, bags = tmp_path / "models", tmp_path / "bags"
    train = ["--features", features, "--labels", tmp_path / "labels.csv", "--folds", tmp_path / "folds.csv",
             "--cache", bags, "--out", models, "--train-patches", 64, "--epochs", 30, "--batch", 16,
             "--hidden", 32, "--lr", 1e-3]
    out = run("train_mil.py", *train, "--max-patches", 100, "--seeds", 2)  # ensemble through every later step
    assert float(out.strip().splitlines()[-1].split()[1]) > 0.65
    oof = pd.read_csv(models / "oof.csv")
    assert oof["pct"].between(0, 1).all()

    # the container's model: all cases, same settings, cross-validation files untouched
    run("train_mil.py", *train, "--max-patches", 100, "--seeds", 2, "--final-only")
    from owl.mil import load_model
    final, final_risks = load_model(models / "final.pt")
    assert len(final_risks) == N_CASES and pd.read_csv(models / "oof.csv").equals(oof)

    # audit A03: same cache, different configuration -> stop, never reuse silently
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train_mil.py"),
                        *map(str, [*train, "--max-patches", 50, "--out", tmp_path / "other"])],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "different max_patches" in r.stderr

    out = run("calibrate.py", "--oof", models / "oof.csv")
    cal = json.loads((models / "calibration.json").read_text())
    assert np.all(np.diff(cal["years"]) <= 0) and len(cal["cuts"]) == 2   # more risk, fewer years
    assert "honest_logrank_p" in cal and (models / "groups.png").exists()

    out = run("faithfulness.py", "--cache", bags, "--models", models)
    top, rand = out.splitlines()[0].split("top ")[1].split(" vs random ")
    assert float(top) > float(rand.split()[0])                            # top patches matter more

    # last check of the C-index with the container's patch choice: reproduces the saved out-of-fold numbers
    out = run("check_cindex.py", "--features", features, "--models", models, "--labels", tmp_path / "labels.csv")
    assert "1. saved out-of-fold predictions" in out and "2. patches chosen as the container does" in out
    assert len(pd.read_csv(models / "oof_container_sampling.csv")) == N_CASES

    # which map order the organizers' faithfulness test would prefer (proxy on the features)
    out = run("faithfulness_orders.py", "--cache", bags, "--models", models, "--max-cases", 12)
    orders = pd.read_csv(models / "faithfulness_orders.csv")
    assert len(orders) == 12 and {"gap_magnitude", "gap_up_first", "gap_down_first"} <= set(orders.columns)
    assert "magnitude" in out and "up_first" in out

    # audit A06: the map explains exactly the out-of-fold prediction (checked inside the script)
    out = run("heatmaps.py", "--cache", bags, "--models", models, "--features", features, "--masks", masks,
              "--out", tmp_path / "heat", "--cases", "case000,case001", "--images", images)
    assert (tmp_path / "heat" / "heatmap_case000.png").exists()
    heat = tiffslide.TiffSlide(str(tmp_path / "heat" / "heatmap_case000.tif"))
    mask = tiffslide.TiffSlide(str(mask_file))
    assert heat.dimensions == mask.dimensions                               # same grid as the mask
    heat.close(), mask.close()
    assert "as in oof.csv" in out and "top-10% share" in out

    types = ["--cache", bags, "--models", models, "--features", features, "--labels", tmp_path / "labels.csv",
             "--galleries", tmp_path / "types", "--k", 4, "--per-case", 20, "--examples", 5, "--images", images]
    run("tissue_types.py", *types)
    table = pd.read_csv(models / "tissue_types.csv")
    assert len(table) == 4 and {"hr_low_95", "hr_high_95", "q_value"} <= set(table.columns)
    version = table["version"].iloc[0]
    assert len(list((tmp_path / "types" / version).glob("type_*.png"))) == 4

    # galleries again on their own, from the saved examples (no bags loaded)
    shutil.rmtree(tmp_path / "types")
    run("tissue_types.py", *types, "--galleries-only", "--context", 3)
    assert len(list((tmp_path / "types" / version).glob("type_*.png"))) == 4
    assert len(list((tmp_path / "types" / version / "context").glob("type_*.png"))) == 4
    where = pd.read_csv(tmp_path / "types" / version / "tissue_type_examples.csv")
    assert len(where) == 4 * 5 and where["case_id"].str.startswith("case").all()

    # checks for the paper: folds, correlations, Cox with tissue area, C-index without each type, tiles
    checks = tmp_path / "checks"
    run("type_checks.py", "--cache", bags, "--models", models, "--features", features, "--masks", masks,
        "--labels", tmp_path / "labels.csv", "--out", checks, "--types", "0,1,2", "--tiles", 3, "--images", images)
    assert len(pd.read_csv(checks / "folds.csv")) == 5
    assert pd.read_csv(checks / "type_correlation.csv", index_col=0).shape == (4, 4)
    assert "all together" in set(pd.read_csv(checks / "cox_types.csv")["model"])
    assert len(pd.read_csv(checks / "without_type.csv")) == 4
    assert np.isclose(pd.read_csv(checks / "highlighted_types.csv")["share_raising"].sum(), 1, atol=1e-3)
    tiles = pd.read_csv(checks / "top_tiles.csv")
    assert len(tiles) == 6 * tiles["case_id"].nunique() and tiles["case_id"].nunique() >= 3
    assert len(list((checks / "top_tiles").glob("*.png"))) == tiles["case_id"].nunique()

    # what the container's report compares a patient with (prepare_model_dir.py writes it to the model folder)
    from prepare_model_dir import report_reference
    ref = report_reference(models)
    assert ref["cohort"]["patients"] == N_CASES and len(ref["tissue_types"]) == 4
    assert {"low", "medium", "high"} <= set(ref["groups"]) and ref["faithfulness_top10_vs_random"] > 1
    assert all(0 <= t["share_p10"] <= t["share_p90"] <= 1 for t in ref["tissue_types"])

    # audit A11: names written by a pathologist survive a new run
    names = pd.read_csv(models / "tissue_type_names.csv", dtype=str)
    names.loc[0, "name"] = "dense stroma"
    names.to_csv(models / "tissue_type_names.csv", index=False)
    run("tissue_types.py", *types)
    assert pd.read_csv(models / "tissue_type_names.csv", dtype=str).loc[0, "name"] == "dense stroma"


def test_fill_grid_covers_the_tissue():
    from owl.heatmap import fill_grid

    tissue = np.zeros((40, 40), bool)
    tissue[5:35, 5:35] = True
    scored = np.zeros_like(tissue)
    scored[6:35:5, 6:35:5] = True                      # a sparse sample, as the bag of a slide
    grid = np.where(scored, 0.7, 0.0).astype(np.float32)
    filled = fill_grid(grid, scored, tissue)
    assert np.allclose(filled[tissue], 0.7, atol=1e-4)  # a flat sample gives a flat map over all the tissue
    assert (filled[~tissue] == 0).all()

    far = tissue.copy()
    far[38, 5:35] = True                                # a strip of mask far from every scored patch
    assert (fill_grid(grid, scored, far)[38] == 0).all()

    grid[16, 16] = 1.0                                   # one strong patch stays the strongest point
    filled = fill_grid(grid, scored, tissue)
    assert np.unravel_index(filled.argmax(), filled.shape) == (16, 16)
