import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from owl.features import save_features  # noqa: E402
from owl.mil import AdditiveMIL, Ensemble, cox_loss  # noqa: E402


def test_risk_is_sum_of_contributions_and_ignores_padding():
    torch.manual_seed(0)
    model = AdditiveMIL(in_dim=8, hidden=16).eval()
    x = torch.randn(2, 5, 8)
    risk, contrib = model(x)
    assert torch.allclose(risk, contrib.sum(1), atol=1e-6)

    padded = torch.cat([x, torch.randn(2, 3, 8)], dim=1)
    mask = torch.tensor([[True] * 5 + [False] * 3] * 2)
    risk_padded, contrib_padded = model(padded, mask)
    assert torch.allclose(risk, risk_padded, atol=1e-5)
    assert (contrib_padded[:, 5:] == 0).all()


def test_ensemble_stays_additive():
    torch.manual_seed(0)
    members = [AdditiveMIL(in_dim=8, hidden=16).eval() for _ in range(3)]
    model = Ensemble(members, [0.5, 1.0, 2.0])
    x = torch.randn(2, 5, 8)
    risk, contrib = model(x)
    assert torch.allclose(risk, contrib.sum(1), atol=1e-6)
    expected = sum(m(x)[0] / s for m, s in zip(members, [0.5, 1.0, 2.0])) / 3
    assert torch.allclose(risk, expected, atol=1e-6)


def test_cox_loss_prefers_high_risk_for_early_events():
    time = torch.tensor([1.0, 2.0, 3.0, 4.0])
    event = torch.tensor([1.0, 1.0, 0.0, 1.0])
    good = cox_loss(torch.tensor([3.0, 2.0, 1.0, 0.0]), time, event)
    bad = cox_loss(torch.tensor([0.0, 1.0, 2.0, 3.0]), time, event)
    assert good < bad


def breslow_reference(risk, time, event):
    """Direct formula: for each event, log of the sum over everyone with time >= its time."""
    terms = [np.log(np.exp(risk[time >= t]).sum()) - r for r, t, e in zip(risk, time, event) if e]
    return float(np.mean(terms))


def test_cox_loss_handles_ties_like_breslow():
    t = torch.tensor([1.0, 1.0])
    e = torch.tensor([1.0, 1.0])
    a = cox_loss(torch.tensor([0.0, 2.0]), t, e).item()
    b = cox_loss(torch.tensor([2.0, 0.0]), t, e).item()
    assert abs(a - b) < 1e-6 and abs(a - 1.126928) < 1e-5     # value from the audit (A01)

    rng = np.random.default_rng(0)
    for _ in range(20):
        n = 30
        time = rng.integers(1, 6, n).astype(np.float32)      # many ties, events and censored mixed
        event = (rng.random(n) < 0.5).astype(np.float32)
        event[0] = 1
        risk = rng.normal(size=n).astype(np.float32)
        expected = breslow_reference(risk, time, event)
        perm = rng.permutation(n)
        got = cox_loss(torch.tensor(risk[perm]), torch.tensor(time[perm]), torch.tensor(event[perm])).item()
        assert abs(got - expected) < 1e-4


def test_training_learns_a_patch_level_signal(tmp_path):
    """Risk depends on the share of 'bad' patches (one feature raised): the model should rank patients."""
    rng = np.random.default_rng(0)
    features, rows, folds = tmp_path / "features", [], []
    for i in range(100):
        share = rng.uniform(0, 0.5)
        feats = rng.normal(size=(200, 16)).astype(np.float16)
        bad = rng.random(200) < share
        feats[bad, 0] += 3
        save_features(features / f"case{i:03d}.h5", feats, np.zeros((200, 2), int), 224)
        rows.append([f"case{i:03d}", int(rng.random() < 0.6), float(np.exp(-4 * share) * 10 + rng.normal(0, 0.3))])
        folds.append([f"case{i:03d}", i % 5])
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "event", "follow_up_years"], *rows])
    with open(tmp_path / "folds.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "fold"], *folds])

    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts/train_mil.py"), "--features", str(features),
         "--labels", str(tmp_path / "labels.csv"), "--folds", str(tmp_path / "folds.csv"),
         "--cache", str(tmp_path / "bags"), "--out", str(tmp_path / "model"), "--max-patches", "200",
         "--train-patches", "128", "--epochs", "30", "--batch", "16", "--hidden", "32", "--lr", "1e-3"],
        capture_output=True, text=True, check=True).stdout
    mean = float(out.strip().splitlines()[-1].split()[1])
    assert mean > 0.7
    assert (tmp_path / "model" / "oof.csv").exists() and (tmp_path / "model" / "fold4.pt").exists()
