import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from calibrate import rmst  # noqa: E402


def test_rmst_integrates_exactly_to_tau():
    times = np.array([1.0, 2.0, 3.0])
    assert rmst(times, np.ones(3), 2.9) == 2.9                        # audit A08 case: constant curve
    assert abs(rmst(times, np.array([0.5, 0.5, 0.5]), 2.0) - 1.5) < 1e-12   # 1 until t=1, then 0.5
    assert abs(rmst(times, np.array([1.0, 0.5, 0.0]), 2.5) - 2.25) < 1e-12


def write_oof(path, pct, years, events, folds):
    pd.DataFrame({"case_id": [f"c{i}" for i in range(len(pct))], "fold": folds, "risk": pct, "pct": pct,
                  "follow_up_years": years, "event": events}).to_csv(path, index=False)


def run(oof):
    return subprocess.run([sys.executable, str(ROOT / "scripts/calibrate.py"), "--oof", str(oof)],
                          capture_output=True, text=True)


def cohort(n=200, sign=1, seed=0):
    rng = np.random.default_rng(seed)
    pct = rng.random(n)
    years = rng.exponential(8 / np.exp(sign * 2.5 * pct))
    events = (years < 10).astype(int)
    return pct, np.minimum(years, 10), events, np.arange(n) % 5


def test_calibration_valid_case(tmp_path):
    write_oof(tmp_path / "oof.csv", *cohort())
    r = run(tmp_path / "oof.csv")
    assert r.returncode == 0, r.stderr
    cal = json.loads((tmp_path / "calibration.json").read_text())
    years = np.array(cal["years"])
    assert np.all(np.diff(years) <= 0) and years[0] - years[-1] > 0.5   # decreasing, not constant
    assert abs(cal["cindex_risk"] - cal["cindex_years"]) <= 0.01
    assert sum(cal["honest_group_sizes"]) == 200 and len(cal["cuts"]) == 2
    assert (tmp_path / "groups.png").exists()


def test_calibration_stops_when_risk_goes_the_wrong_way(tmp_path):
    write_oof(tmp_path / "oof.csv", *cohort(sign=-1))                    # audit A04: negative coefficient
    r = run(tmp_path / "oof.csv")
    assert r.returncode != 0 and "Cox coefficient" in r.stderr
    assert not (tmp_path / "calibration.json").exists()


def test_calibration_stops_on_constant_risk(tmp_path):
    pct, years, events, folds = cohort(n=20)
    write_oof(tmp_path / "oof.csv", np.full(20, 0.5), years, events, folds)   # audit A09
    r = run(tmp_path / "oof.csv")
    assert r.returncode != 0 and "constant" in r.stderr
