"""Patch every slide inside its tissue mask and save foundation-model features, one .h5 per case.

From a folder of slides:
    python scripts/extract_features.py --images data/raw/images --masks data/raw/tissue_masks \
        --model uni2-h --out data/features/uni2-h

Straight from the public LEOPARD bucket on AWS (all 508 slides), downloading each one to
--stage-dir, the next one while the current one is processed:
    python scripts/extract_features.py --from-leopard --stage-dir /content/stage \
        --masks <masks> --model uni2-h --out <features>

Cases that already have a .h5 are skipped, so it can be stopped and restarted.
Two people can run it at the same time on the same output folder with disjoint shares of the cases:
--shard 0/2 on one account and --shard 1/2 on the other (each case belongs to exactly one shard).
An existing .h5 is only reused if it was made with the same model, resolution and patch size.
--stage-dir with --images copies each slide to a local folder first (faster than Google Drive).
--delete-slides removes each slide from --images after its features are saved.
"""

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import tiffslide
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl import leopard  # noqa: E402
from owl.data import find_case_file, list_slides  # noqa: E402
from owl.features import ENCODERS, extract, load_encoder, save_features  # noqa: E402
from owl.tiling import load_mask_array, tile_coords  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="folder with the slides")
    src.add_argument("--from-leopard", action="store_true", help="download slides from the LEOPARD bucket")
    p.add_argument("--masks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, choices=ENCODERS)
    p.add_argument("--target-mpp", type=float, default=0.5)
    p.add_argument("--patch-px", type=int, default=224)
    p.add_argument("--min-tissue", type=float, default=0.5)
    p.add_argument("--max-patches", type=int, default=None)
    p.add_argument("--default-mpp", type=float, default=None, help="used if a slide has no mpp")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--stage-dir", default=None, help="local folder where each slide is copied before reading")
    p.add_argument("--delete-slides", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="stop after this many new cases")
    p.add_argument("--shard", default="0/1", help="i/n: process only the cases whose index modulo n is i")
    args = p.parse_args()
    if args.from_leopard and not args.stage_dir:
        p.error("--from-leopard needs --stage-dir")

    out = Path(args.out)
    stage = Path(args.stage_dir) if args.stage_dir else None

    # every case as (case_id, source); source is a key in the bucket or a local path
    if args.from_leopard:
        objects = leopard.list_objects()
        cases = sorted(leopard.slide_keys(objects).items())
    else:
        cases = [(path.stem, path) for path in list_slides(args.images)]

    shard, n_shards = (int(v) for v in args.shard.split("/"))
    cases = [c for i, c in enumerate(cases) if i % n_shards == shard]

    todo = []
    for case_id, source in cases:
        target = out / f"{case_id}.h5"
        if target.exists():
            with h5py.File(target, "r") as f:
                made = (f.attrs.get("model"), float(f.attrs.get("target_mpp", -1)), int(f.attrs.get("patch_px", -1)))
            if made != (args.model, args.target_mpp, args.patch_px):
                raise SystemExit(f"{target} was made with {made}, not {args.model}/{args.target_mpp}/{args.patch_px}: "
                                 "use another --out folder")
            continue
        mask = find_case_file(args.masks, case_id)
        if mask is None:
            print(f"{case_id}: no mask, skipped")
            continue
        todo.append((case_id, source, mask))
    pending = len(todo)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(cases)} slides in shard {args.shard}, {len(cases) - pending} already done or without mask, "
          f"{len(todo)} to process now, {args.workers} reader processes")
    if not todo:
        return

    def fetch(source):
        """Local path of the slide, downloaded or copied to the stage folder if needed."""
        if args.from_leopard:
            local = stage / Path(source).name
            leopard.download(source, objects[source], local)
            return local
        if stage:
            local = stage / source.name
            stage.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, local)
            return local
        return source

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, norm, embed = load_encoder(args.model)
    model = model.to(device).eval()
    print(f"{args.model} on {device}")

    with ThreadPoolExecutor(max_workers=1) as pool:
        next_slide = pool.submit(fetch, todo[0][1])
        for n, (case_id, source, mask_path) in enumerate(todo):
            t0 = time.time()
            print(f"[{n + 1}/{len(todo)}] {case_id}: waiting for the slide...", flush=True)
            local = next_slide.result()
            t_fetch = time.time() - t0
            if n + 1 < len(todo):
                next_slide = pool.submit(fetch, todo[n + 1][1])

            with tiffslide.TiffSlide(str(local)) as slide:
                coords, size0 = tile_coords(slide, load_mask_array(mask_path), args.target_mpp, args.patch_px,
                                            args.min_tissue, args.max_patches, default_mpp=args.default_mpp)
            print(f"    slide ready after {t_fetch:.0f}s, {len(coords)} patches", flush=True)
            if len(coords) == 0:
                print(f"    {case_id}: no patch with enough tissue in its mask, skipped (check the mask)", flush=True)
                if stage:
                    local.unlink()
                continue
            feats = extract(model, embed, norm, local, coords, size0, args.patch_px, args.batch_size,
                            args.workers, device, log_every=5000)
            # write next to the target and rename, so an interrupted run never leaves a half-written file
            target = out / f"{case_id}.h5"
            tmp = target.with_suffix(f".{os.getpid()}.tmp")
            save_features(tmp, feats, coords, size0, model=args.model, target_mpp=args.target_mpp,
                          patch_px=args.patch_px)
            tmp.replace(target)
            print(f"[{n + 1}/{len(todo)}] {case_id}: done in {time.time() - t0:.0f}s", flush=True)

            if stage:
                local.unlink()
            if args.delete_slides and not args.from_leopard:
                source.unlink()


if __name__ == "__main__":
    main()
