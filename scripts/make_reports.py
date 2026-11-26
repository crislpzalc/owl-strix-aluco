"""Patient reports exactly as the container writes them, for a few training slides, to read and score them.

python scripts/make_reports.py --model-dir <owl>/container_model --models <owl>/models/mil_v2 \
    --masks <owl>/tissue_masks --out <owl>/reports

Default cases: per risk group, a recurrence and a patient followed >= 5 years without one, close to the
middle of the group (out-of-fold percentiles); or --cases; or --random N: N other patients drawn at random,
leaving out those that already have a report in --out (for a blind review of new cases). Each slide is downloaded from the LEOPARD bucket,
run through owl.predict.Predictor and owl.report.build_report (the same code as algorithm/inference.py) and
deleted again. These patients were in the training set of the final model: read the reports for clarity and
plausibility, not as an estimate of accuracy.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl import gc_io, leopard  # noqa: E402
from owl.data import find_case_file  # noqa: E402
from owl.heatmap import attribution_maps  # noqa: E402
from owl.predict import GROUPS, Predictor  # noqa: E402
from owl.report import build_report  # noqa: E402


def pick_cases(oof, cuts):
    groups = np.digitize(oof["pct"], cuts)
    cases = []
    for g in range(len(GROUPS)):
        d = oof[groups == g]
        middle = d["pct"].median()
        for subset in (d[d["event"] == 1], d[(d["event"] == 0) & (d["follow_up_years"] >= 5)]):
            if len(subset):
                cases.append((subset["pct"] - middle).abs().idxmin())
    return cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True, help="the container's model folder (prepare_model_dir.py)")
    p.add_argument("--models", required=True, help="folder with oof.csv (to choose the cases)")
    p.add_argument("--masks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", default=None, help="comma-separated case ids")
    p.add_argument("--random", type=int, default=0, help="N random patients without a report in --out yet")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tmp", default="/tmp/owl_reports")
    args = p.parse_args()

    predictor = Predictor(args.model_dir)
    oof = pd.read_csv(Path(args.models) / "oof.csv").set_index("case_id")
    out, tmp = Path(args.out), Path(args.tmp)
    if args.cases:
        cases = args.cases.split(",")
    elif args.random:
        done = {f.stem.removeprefix("report_") for f in out.glob("report_*.pdf")}
        pool = sorted(set(oof.index) - done)
        cases = list(np.random.default_rng(args.seed).choice(pool, args.random, replace=False))
    else:
        cases = pick_cases(oof, predictor.cuts)
    objects = leopard.list_objects()
    keys = leopard.slide_keys(objects)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_id in cases:
        t0 = time.time()
        slide = tmp / f"{case_id}.tif"
        leopard.download(keys[case_id], objects[keys[case_id]], slide)
        mask = gc_io.load_mask(find_case_file(args.masks, case_id))
        pred = predictor(slide, mask)
        _, signed, _ = attribution_maps(pred.coords, pred.size0, pred.contrib, pred.level0, mask)
        (out / f"report_{case_id}.pdf").write_bytes(build_report(case_id, pred, slide, signed, predictor.reference))
        slide.unlink()
        row = oof.loc[case_id] if case_id in oof.index else None
        rows.append({"case_id": case_id, "years": round(pred.years, 2), "group": pred.group,
                     "event": None if row is None else int(row["event"]),
                     "follow_up_years": None if row is None else round(float(row["follow_up_years"]), 2)})
        print(f"{case_id}: {pred.years:.1f} years, {pred.group} ({time.time() - t0:.0f}s)", flush=True)
    previous = pd.read_csv(out / "reports.csv") if (out / "reports.csv").exists() else pd.DataFrame()
    pd.concat([previous, pd.DataFrame(rows)]).drop_duplicates("case_id", keep="last").to_csv(out / "reports.csv",
                                                                                              index=False)
    print(f"reports in {out}")


if __name__ == "__main__":
    main()
