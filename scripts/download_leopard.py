"""Download labels, tissue masks and (optionally) slides from the public LEOPARD bucket on AWS.

Same 508 training cases as OWL; no AWS account or CLI needed.

python scripts/download_leopard.py --out data/raw                        # labels + all masks (0.65 GB)
python scripts/download_leopard.py --out data/raw --slides 6             # + 3 slides with and 3 without recurrence

Writes <out>/training_labels.csv, <out>/tissue_masks/*_tissue.tif and <out>/images/*.tif.
Files already downloaded with the right size are skipped.
"""

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl.data import MASK_SUFFIX, case_id_of  # noqa: E402
from owl.leopard import LABELS_KEY, download, list_objects  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--no-masks", action="store_true")
    p.add_argument("--slides", type=int, default=0, help="number of slides, half with recurrence")
    args = p.parse_args()

    out = Path(args.out)
    objects = list_objects()

    download(LABELS_KEY, objects[LABELS_KEY], out / "training_labels.csv")
    with open(out / "training_labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"labels: {len(rows)} cases, {sum(r['event'] == '1' for r in rows)} with recurrence")

    if not args.no_masks:
        masks = sorted((k, s) for k, s in objects.items() if k.endswith(MASK_SUFFIX + ".tif"))
        new = 0
        # several at a time: writing many small files to Google Drive is the slow part
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(download, k, s, out / "tissue_masks" / Path(k).name) for k, s in masks]
            for i, job in enumerate(jobs, 1):
                new += job.result()
                if i % 50 == 0 or i == len(jobs):
                    print(f"masks: {i}/{len(jobs)}", flush=True)
        print(f"masks: {len(masks)} ({new} new)")

    if args.slides:
        events = [r for r in rows if r["event"] == "1"][: args.slides // 2]
        censored = [r for r in rows if r["event"] == "0"][: args.slides - len(events)]
        for r in events + censored:
            key = f"training/{case_id_of(r['case_id'])}.tif"
            print(f"slide {key} ({objects[key] / 1e9:.1f} GB)...", flush=True)
            download(key, objects[key], out / "images" / Path(key).name)


if __name__ == "__main__":
    main()
