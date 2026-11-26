"""Fake case (pyramidal tif + low-res mask) with the same layout as /input, for testing."""

import json
import sys
from pathlib import Path

import numpy as np
import pyvips

WSI_MPP = 0.5
MASK_MPP = 8.0


def make_case(input_dir, size=4096, mask_mpp=MASK_MPP):
    input_dir = Path(input_dir)
    rng = np.random.default_rng(0)

    yy, xx = np.mgrid[0:size, 0:size]
    tissue = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (size / 3) ** 2
    rgb = np.full((size, size, 3), 240, dtype=np.uint8)
    colours = rng.integers(120, 200, size=(int(tissue.sum()), 3), dtype=np.uint8)
    # A persistent pink stain survives downsampling. Independent grey-centred RGB noise
    # averages to grey glass and is correctly rejected by the real artefact filter.
    colours[:, 0] += 30
    colours[:, 2] += 15
    rgb[tissue] = colours
    wsi = pyvips.Image.new_from_array(rgb, interpretation="srgb")

    step = int(mask_mpp / WSI_MPP)
    mask = pyvips.Image.new_from_array(tissue[::step, ::step].astype(np.uint8))

    wsi_dir = input_dir / "images/prostatectomy-wsi"
    mask_dir = input_dir / "images/prostatectomy-tissue-mask"
    wsi_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    opts = dict(tile=True, tile_width=256, tile_height=256, pyramid=True, resunit="cm")
    wsi.tiffsave(str(wsi_dir / "synthetic.tif"), compression="jpeg", Q=90,
                 xres=1000 / WSI_MPP, yres=1000 / WSI_MPP, **opts)
    mask.tiffsave(str(mask_dir / "synthetic_mask.tif"), compression="deflate",
                  xres=1000 / mask_mpp, yres=1000 / mask_mpp, **opts)

    inputs = [
        {"socket": {"slug": "prostatectomy-tissue-whole-slide-image", "relative_path": "images/prostatectomy-wsi"}},
        {"socket": {"slug": "prostatectomy-tissue-mask", "relative_path": "images/prostatectomy-tissue-mask"}},
    ]
    (input_dir / "inputs.json").write_text(json.dumps(inputs, indent=4))
    return input_dir


if __name__ == "__main__":
    out = make_case(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic/input")
    print(f"written to {out}")
