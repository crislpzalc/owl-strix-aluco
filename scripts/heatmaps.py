"""Heat maps of a few cases from the trained MIL, as previews and in the organizers' format.

python scripts/heatmaps.py --cache <features>/uni2-h_bags_4096 --models <models>/mil_v1 \
    --features <features>/uni2-h --masks <owl>/tissue_masks --out <owl>/thumbnails/heatmaps \
    --cases case_radboud_0123,case_radboud_0309

Each map explains exactly the out-of-fold prediction in oof.csv: same model (the fold that did not
see the case), same bag of patches (from the cache), and the script checks that the sum of the patch
contributions equals that risk. Outputs per case:
- heatmap_<case>.png: red / blue = patch contribution above / below the median patch of that slide
  (the median is the reference, so colours show what stands out, not the sign of the raw contribution)
- heatmap_<case>.tif: the 8-bit map the container will output: |contribution - median|, scaled to the
  99th percentile, on the same grid as the tissue mask
Only the patches of the bag are scored (a sample of the tissue), so both maps spread their values over
all the tissue cells around them (owl.heatmap.fill_grid). The script prints the two map metrics the organizers compute (top-10% share and normalized entropy).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyvips
import tiffslide

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl import artefacts, leopard  # noqa: E402
from owl.bags import load_model_bags  # noqa: E402
from owl.data import find_case_file  # noqa: E402
from owl.features import load_coords  # noqa: E402
from owl.gc_io import load_mask, write_attribution_heatmap  # noqa: E402
from owl.heatmap import attribution_maps, heatmap_metrics, preview  # noqa: E402
from owl.mil import contributions, load_model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--models", required=True, help="folder with fold<k>.pt, oof.csv and bags.json")
    p.add_argument("--features", required=True, help="folder with the .h5 files (for patch positions)")
    p.add_argument("--masks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", required=True, help="comma-separated case ids")
    p.add_argument("--images", default=None, help="folder with the slides; default: LEOPARD bucket")
    args = p.parse_args()

    case_ids, feats, counts, idx = load_model_bags(args.cache, args.models)
    position = {c: i for i, c in enumerate(case_ids)}
    oof = pd.read_csv(Path(args.models) / "oof.csv").set_index("case_id")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for case_id in args.cases.split(","):
        i = position[case_id]
        model, train_risks = load_model(Path(args.models) / f"fold{int(oof.loc[case_id, 'fold'])}.pt")
        risk, contrib = contributions(model, feats[i, :counts[i]].astype(np.float32))
        if not np.isclose(risk, oof.loc[case_id, "risk"], atol=1e-3):
            raise ValueError(f"{case_id}: the map explains risk {risk:.4f}, oof.csv has {oof.loc[case_id, 'risk']:.4f}")
        if not np.isclose(contrib.sum(), risk, atol=1e-4):
            raise ValueError(f"{case_id}: contributions do not add up to the risk")
        pct = np.searchsorted(train_risks, risk) / len(train_risks)

        all_coords, size0 = load_coords(Path(args.features) / f"{case_id}.h5")
        coords = all_coords[idx[i, :counts[i]]]
        slide_path = (str(find_case_file(args.images, case_id)) if args.images
                      else f"{leopard.BUCKET}/training/{case_id}.tif")
        with tiffslide.TiffSlide(slide_path) as slide:
            rgb, _ = artefacts.read_lowres(slide)
            level0 = slide.dimensions
        mask = load_mask(find_case_file(args.masks, case_id))
        grid, signed, cell_px = attribution_maps(coords, size0, contrib, level0, mask)
        preview(rgb, signed, size0 * rgb.shape[1] / level0[0]).save(out / f"heatmap_{case_id}.png")
        final = write_attribution_heatmap(None, grid, mask, cell_px=cell_px, path=out / f"heatmap_{case_id}.tif")
        m = heatmap_metrics(pyvips.Image.new_from_file(str(final)).numpy(), mask.numpy())
        print(f"{case_id}: risk {risk:.3f} (percentile {pct:.2f}, as in oof.csv), {len(contrib)} patches, "
              f"top-10% share {m['top10_share']:.2f}, entropy {m['entropy_normalized']:.2f}", flush=True)


if __name__ == "__main__":
    main()
