import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tiffslide

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from make_synthetic_case import make_case  # noqa: E402
from owl.features import extract, load_encoder, load_features, save_features  # noqa: E402
from owl.survival import cindex, make_folds  # noqa: E402
from owl.tiling import load_mask_array, read_patch, tile_coords  # noqa: E402


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    d = make_case(tmp_path_factory.mktemp("case") / "input", size=2048, mask_mpp=8.0)
    return d / "images/prostatectomy-wsi/synthetic.tif", d / "images/prostatectomy-tissue-mask/synthetic_mask.tif"


def test_tiles_fall_inside_tissue(case):
    wsi, mask_path = case
    mask = load_mask_array(mask_path)
    with tiffslide.TiffSlide(str(wsi)) as slide:
        coords, size0 = tile_coords(slide, mask, target_mpp=0.5, patch_px=224)
        assert size0 == 224  # synthetic slide is already 0.5 mpp
        assert 10 < len(coords) < 81  # some, but not all, of the 9x9 grid
        centre = 1024
        r = np.hypot(coords[:, 0] + size0 / 2 - centre, coords[:, 1] + size0 / 2 - centre)
        assert r.max() < 2048 / 3 + size0  # tissue disc radius plus one patch

        capped, _ = tile_coords(slide, mask, max_patches=5)
        assert len(capped) == 5

        patch = read_patch(slide, *coords[0], size0, 224)
        assert patch.size == (224, 224) and patch.mode == "RGB"


def test_half_resolution_patches_are_bigger(case):
    wsi, mask_path = case
    with tiffslide.TiffSlide(str(wsi)) as slide:
        _, size0 = tile_coords(slide, load_mask_array(mask_path), target_mpp=1.0, patch_px=224)
    assert size0 == 448


def test_extract_and_save(case, tmp_path):
    wsi, mask_path = case
    with tiffslide.TiffSlide(str(wsi)) as slide:
        coords, size0 = tile_coords(slide, load_mask_array(mask_path), max_patches=6)
    model, norm, embed = load_encoder("debug")
    feats = extract(model.eval(), embed, norm, wsi, coords, size0, batch_size=4, workers=0, device="cpu")
    assert feats.shape == (6, 192) and feats.dtype == np.float16

    save_features(tmp_path / "c.h5", feats, coords, size0, model="debug")
    f2, c2, attrs = load_features(tmp_path / "c.h5")
    assert np.array_equal(c2, coords) and attrs["patch_size_level0"] == size0


def test_cindex_direction():
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.ones(4)
    assert cindex(times, events, risk=[4, 3, 2, 1]) == 1.0  # highest risk recurs first
    assert cindex(times, events, risk=[1, 2, 3, 4]) == 0.0


def test_folds_balance_events():
    events = np.array([1] * 100 + [0] * 400)
    folds = make_folds(events)
    for k in range(5):
        assert (events[folds == k]).sum() == 20


def test_baseline_runs(tmp_path):
    rng = np.random.default_rng(0)
    feat_dir = tmp_path / "features"
    rows, fold_rows = [], []
    for i in range(60):
        case_id = f"case{i:03d}"
        risk = rng.normal()
        feats = rng.normal(size=(20, 8)).astype(np.float16)
        feats[:, 0] += risk  # one feature carries the signal
        save_features(feat_dir / f"{case_id}.h5", feats, np.zeros((20, 2), int), 224)
        rows.append([case_id, int(rng.random() < 0.4), float(np.exp(-risk) * 5)])
        fold_rows.append([case_id, i % 5])
    labels, folds = tmp_path / "labels.csv", tmp_path / "folds.csv"
    with open(labels, "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "event", "follow_up_years"], *rows])
    with open(folds, "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "fold"], *fold_rows])

    out = subprocess.run([sys.executable, str(ROOT / "scripts/train_baseline.py"), "--features", str(feat_dir),
                          "--labels", str(labels), "--folds", str(folds), "--components", "4"],
                         capture_output=True, text=True, check=True).stdout
    mean = float(out.strip().splitlines()[-1].split()[1])
    assert mean > 0.7
