"""Mark which extracted patches are real tissue (drops background debris and margin ink).

python scripts/clean_patches.py --features <features>/uni2-h --from-leopard \
    --previews <thumbnails>/clean --preview-cases case_radboud_0123,case_radboud_0309

Writes <features>_keep.h5 (one array per case: 0 keep, 1 background/debris, 2 ink) and
<features>_keep.csv (counts per case). The feature files are not modified.
Only a low-resolution copy of each slide is read (a few MB from AWS), so no GPU is needed.
Cases already in the keep file are skipped if they were made for the same patches (each entry stores a
fingerprint of the patch coordinates), so it can be stopped and restarted.
Google Drive in Colab breaks with many files open at once, so everything that touches the
features folder runs one file at a time; only the slide reading (AWS) runs in parallel.
"""

import argparse
import csv
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import tiffslide
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl import artefacts, leopard  # noqa: E402
from owl.data import find_case_file  # noqa: E402
from owl.features import coords_fingerprint, load_coords  # noqa: E402

COLOURS = {artefacts.KEEP: (40, 70, 230), artefacts.BACKGROUND: (230, 20, 20), artefacts.INK: (255, 160, 0)}


def preview(rgb, coords, size0, scale, reasons, path):
    """Low-res slide with kept patches in blue, background/debris in red, ink in orange."""
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    for (x, y), r in zip(coords, reasons):
        draw.rectangle([x * scale, y * scale, (x + size0) * scale, (y + size0) * scale], outline=COLOURS[int(r)])
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, help="folder with one .h5 per case")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="folder with the slides")
    src.add_argument("--from-leopard", action="store_true", help="read the slides from the LEOPARD bucket")
    p.add_argument("--keep-file", default=None, help="default: <features>_keep.h5")
    p.add_argument("--previews", default=None, help="folder for preview images")
    p.add_argument("--preview-cases", default="", help="comma-separated case ids to preview")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    features = Path(args.features)
    keep_file = Path(args.keep_file or f"{features}_keep.h5")
    preview_cases = {c for c in args.preview_cases.split(",") if c}

    cases = sorted(path.stem for path in features.glob("*.h5"))
    print("reading patch coordinates...", flush=True)
    coords = {case_id: load_coords(features / f"{case_id}.h5") for case_id in cases}
    fingerprints = {case_id: coords_fingerprint(coords[case_id][0]) for case_id in cases}

    # results go to a local copy first and replace the shared file atomically every 50 cases
    local = Path(tempfile.mkdtemp()) / keep_file.name
    if keep_file.exists():
        shutil.copy(keep_file, local)

    def publish():
        tmp = keep_file.with_name(keep_file.name + ".tmp")
        shutil.copy(local, tmp)
        with h5py.File(tmp, "r") as f:  # the copy must be readable before it replaces the old file
            len(f.keys())
        os.replace(tmp, keep_file)

    done = set()
    with h5py.File(local, "a") as f:
        for case_id in [c for c in cases if c in f]:
            stored = f[case_id].attrs.get("coords_fingerprint")
            if len(f[case_id]) != len(coords[case_id][0]):
                continue
            if stored is None:  # made before fingerprints existed: same length and the features were not re-extracted
                f[case_id].attrs["coords_fingerprint"] = fingerprints[case_id]
            elif stored != fingerprints[case_id]:
                continue
            done.add(case_id)
    todo = [c for c in cases if c not in done or c in preview_cases]
    print(f"{len(cases)} cases with features, {len(done)} already filtered, {len(todo)} to do")

    def slide_path(case_id):
        if args.from_leopard:
            return f"{leopard.BUCKET}/training/{case_id}.tif"
        return str(find_case_file(args.images, case_id))

    def run(case_id):
        xy, size0 = coords[case_id]
        with tiffslide.TiffSlide(slide_path(case_id)) as slide:
            reasons, rgb, scale = artefacts.patch_reasons(slide, xy, size0)
        return case_id, reasons, (rgb, scale) if case_id in preview_cases else None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, (case_id, reasons, image) in enumerate(pool.map(run, todo), 1):
            with h5py.File(local, "a") as f:
                if case_id in f:
                    del f[case_id]
                f.create_dataset(case_id, data=reasons)
                f[case_id].attrs["coords_fingerprint"] = fingerprints[case_id]
            if image and args.previews:
                xy, size0 = coords[case_id]
                preview(image[0], xy, size0, image[1], reasons, Path(args.previews) / f"clean_{case_id}.png")
            print(f"[{n}/{len(todo)}] {case_id}: kept {np.mean(reasons == artefacts.KEEP):.0%}, "
                  f"background {np.mean(reasons == artefacts.BACKGROUND):.0%}, "
                  f"ink {np.mean(reasons == artefacts.INK):.0%}", flush=True)
            if n % 50 == 0:
                publish()
    publish()

    with h5py.File(local, "r") as f, open(f"{keep_file.with_suffix('')}.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["case_id", "patches", "kept", "background", "ink"])
        kept = []
        for case_id in sorted(f.keys()):
            r = f[case_id][:]
            w.writerow([case_id, len(r), int((r == 0).sum()), int((r == 1).sum()), int((r == 2).sum())])
            kept.append(np.mean(r == 0))
    print(f"{len(kept)} cases filtered, median kept {np.median(kept):.0%}, lowest {min(kept):.0%}")


if __name__ == "__main__":
    main()
