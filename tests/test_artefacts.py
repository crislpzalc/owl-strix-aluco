import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pyvips

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from owl import artefacts  # noqa: E402
from owl.features import load_keep, save_features  # noqa: E402

MPP = 2.0      # synthetic slide, so the 16 µm level is a 8x downsample
SIZE = 2048
PATCH = 64     # level-0 pixels


def make_slide(path):
    """White glass with: a pink tissue block, pale stroma inside it, green ink on its left edge,
    a thin pink stain line and pink specks on the glass."""
    img = np.full((SIZE, SIZE, 3), 245, np.uint8)
    img[400:1600, 400:1600] = (225, 140, 185)        # tissue
    img[700:1000, 700:1000] = (240, 212, 226)        # pale stroma, still tissue
    img[400:1600, 400:440] = (40, 140, 90)           # margin ink
    img[200:1800, 1800:1804] = (225, 140, 185)       # 8 µm stain line on the glass
    for y in range(150, 1900, 120):
        img[y:y + 6, 200:206] = (225, 140, 185)      # specks
    pyvips.Image.new_from_array(img, interpretation="srgb").tiffsave(
        str(path), tile=True, pyramid=True, compression="deflate", resunit="cm",
        xres=1000 / MPP, yres=1000 / MPP)


def reason_at(reasons, coords, x, y):
    i = int(np.flatnonzero((coords[:, 0] == x) & (coords[:, 1] == y))[0])
    return reasons[i]


def test_clean_patches_marks_debris_and_ink(tmp_path):
    images, features = tmp_path / "images", tmp_path / "features"
    images.mkdir()
    make_slide(images / "case1.tif")
    grid = np.arange(0, SIZE - PATCH + 1, PATCH)
    coords = np.array([(x, y) for y in grid for x in grid])
    save_features(features / "case1.h5", np.zeros((len(coords), 4), np.float16), coords, PATCH)

    subprocess.run([sys.executable, str(ROOT / "scripts/clean_patches.py"), "--features", str(features),
                    "--images", str(images), "--workers", "1"], check=True, capture_output=True)

    keep_file = tmp_path / "features_keep.h5"
    with h5py.File(keep_file) as f:
        reasons = f["case1"][:]
    assert reason_at(reasons, coords, 1024, 1024) == artefacts.KEEP        # tissue centre
    assert reason_at(reasons, coords, 768, 768) == artefacts.KEEP          # pale stroma
    assert reason_at(reasons, coords, 384, 1024) == artefacts.INK          # margin ink
    assert reason_at(reasons, coords, 1792, 1024) == artefacts.BACKGROUND  # stain line on the glass
    assert reason_at(reasons, coords, 192, 1024) == artefacts.BACKGROUND   # specks
    assert reason_at(reasons, coords, 64, 64) == artefacts.BACKGROUND      # empty glass
    assert load_keep(keep_file, "case1").sum() == (reasons == artefacts.KEEP).sum()
    assert (tmp_path / "features_keep.csv").exists()


def test_keep_policy_never_brings_back_discarded_patches(tmp_path):
    import pytest

    from owl.features import clean_rows, coords_fingerprint

    coords = np.array([[0, 0], [64, 0], [128, 0]])
    keep_file = tmp_path / "keep.h5"
    with h5py.File(keep_file, "w") as f:
        f.create_dataset("all_bad", data=np.array([1, 2, 1], np.int8))
        f["all_bad"].attrs["coords_fingerprint"] = coords_fingerprint(coords)
        f.create_dataset("ok", data=np.array([0, 2, 0], np.int8))
        f["ok"].attrs["coords_fingerprint"] = coords_fingerprint(coords)

    assert list(clean_rows(keep_file, "ok", coords)) == [0, 2]
    assert list(clean_rows(None, "ok", coords)) == [0, 1, 2]                 # no filter asked for
    with pytest.raises(ValueError, match="no clean patch"):                  # audit A02: [1, 2, 1] -> error, not 3 patches
        clean_rows(keep_file, "all_bad", coords)
    with pytest.raises(KeyError):                                            # case never filtered
        clean_rows(keep_file, "missing", coords)
    with pytest.raises(ValueError, match="other patches"):                   # filter made for other patches
        clean_rows(keep_file, "ok", coords + 64)


def test_clean_patches_resumes_only_for_the_same_patches(tmp_path):
    images, features = tmp_path / "images", tmp_path / "features"
    images.mkdir()
    make_slide(images / "case1.tif")
    grid = np.arange(0, SIZE - PATCH + 1, PATCH)
    coords = np.array([(x, y) for y in grid for x in grid])
    save_features(features / "case1.h5", np.zeros((len(coords), 4), np.float16), coords, PATCH)
    cmd = [sys.executable, str(ROOT / "scripts/clean_patches.py"), "--features", str(features),
           "--images", str(images), "--workers", "1"]

    subprocess.run(cmd, check=True, capture_output=True)
    again = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    assert "1 already filtered, 0 to do" in again

    save_features(features / "case1.h5", np.zeros((len(coords), 4), np.float16), coords[::-1].copy(), PATCH)
    redone = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    assert "0 already filtered, 1 to do" in redone                           # new patches: filtered again
    assert not list(tmp_path.glob("*.tmp"))
