"""Thumbnails with the tissue mask outline, half recurrence / half no recurrence.

python scripts/inspect_slides.py --images data/raw/images --masks data/raw/tissue_masks \
    --labels data/raw/training_labels.csv --n 20

--patches also draws the patches the feature extraction would keep (blue squares),
to check that we keep tissue and drop background, ink and folds.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pyvips
import tiffslide
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl.data import case_id_of, find_case_file  # noqa: E402
from owl.tiling import load_mask_array, tile_coords  # noqa: E402

THUMB_SIZE = 1600


def pick_cases(labels_csv, n, images):
    """Half with recurrence, half without, among the slides present in `images`."""
    with open(labels_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if find_case_file(images, r["case_id"])]
    events = [r for r in rows if r["event"] == "1"][: n // 2]
    censored = [r for r in rows if r["event"] == "0"][: n - len(events)]
    return events + censored


def thumbnail(wsi_path, mask_path):
    thumb = pyvips.Image.thumbnail(str(wsi_path), THUMB_SIZE)
    if thumb.bands == 4:
        thumb = thumb.flatten()
    if mask_path is None:
        return thumb
    mask = pyvips.Image.thumbnail(str(mask_path), THUMB_SIZE)[0]
    mask = mask.resize(thumb.width / mask.width, vscale=thumb.height / mask.height, kernel="nearest")
    mask = mask.embed(0, 0, thumb.width, thumb.height, extend="copy") > 0
    outline = mask.morph(pyvips.Image.new_from_array([[255] * 5] * 5), "dilate") ^ mask
    return outline.ifthenelse([0, 200, 0], thumb)


def draw_patches(thumb, coords, size0, level0_width):
    img = Image.fromarray(np.ascontiguousarray(thumb.numpy()[..., :3]))
    scale = thumb.width / level0_width
    draw = ImageDraw.Draw(img)
    for x, y in coords:
        draw.rectangle([x * scale, y * scale, (x + size0) * scale, (y + size0) * scale], outline=(30, 60, 220))
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out", default="data/thumbnails")
    parser.add_argument("--patches", action="store_true", help="draw the patch grid")
    parser.add_argument("--target-mpp", type=float, default=0.5)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in pick_cases(args.labels, args.n, args.images):
        case_id = case_id_of(row["case_id"])
        wsi_path = find_case_file(args.images, case_id)
        if wsi_path is None:
            print(f"{case_id}: not found")
            continue
        mask_path = find_case_file(args.masks, case_id)

        name = f"event{row['event']}_{float(row['follow_up_years']):.1f}y_{case_id}.png"
        thumb = thumbnail(wsi_path, mask_path)
        with tiffslide.TiffSlide(str(wsi_path)) as slide:
            dims = slide.level_dimensions
            mpp = slide.properties.get("tiffslide.mpp-x")
            n_patches = None
            if args.patches and mask_path is not None:
                coords, size0 = tile_coords(slide, load_mask_array(mask_path), target_mpp=args.target_mpp)
                n_patches = len(coords)
                draw_patches(thumb, coords, size0, dims[0][0]).save(out / name)
        if n_patches is None:
            thumb.write_to_file(str(out / name))

        rows.append({
            "case_id": case_id,
            "event": row["event"],
            "follow_up_years": row["follow_up_years"],
            "width": dims[0][0],
            "height": dims[0][1],
            "levels": len(dims),
            "mpp": mpp,
            "size_gb": round(wsi_path.stat().st_size / 1e9, 2),
            "has_mask": mask_path is not None,
            "patches": n_patches,
        })
        print(f"{case_id}: {dims[0][0]}x{dims[0][1]}, {len(dims)} levels, mpp {mpp}, patches {n_patches}")

    if rows:
        with open(out / "summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
