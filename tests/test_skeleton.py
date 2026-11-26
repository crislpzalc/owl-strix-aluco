import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvips
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "algorithm"), str(ROOT / "scripts")]

from make_synthetic_case import make_case  # noqa: E402
from owl.mil import AdditiveMIL  # noqa: E402

MASK_MPP = 2.0  # 512 px mask, enough for more than one pyramid level


def make_model_dir(folder):
    """A model folder like prepare_model_dir.py writes, with the small random 'debug' encoder."""
    folder.mkdir(parents=True)
    torch.manual_seed(0)
    mil = AdditiveMIL(in_dim=192, hidden=16)
    torch.save({"state_dict": mil.state_dict(), "args": {"hidden": 16, "dropout": 0.25}, "in_dim": 192,
                "train_risks": np.sort(np.random.default_rng(0).normal(size=100))}, folder / "final.pt")
    grid = np.linspace(0, 1, 101)
    (folder / "calibration.json").write_text(json.dumps(
        {"pct_grid": grid.tolist(), "years": (10 - 4 * grid).tolist(), "cuts": [0.6, 0.8]}))
    (folder / "owl_model.json").write_text(json.dumps({"encoder": "debug"}))
    # tissue types and reference data for the report, as prepare_model_dir.py writes them
    rng = np.random.default_rng(1)
    np.savez(folder / "tissue_types.npz", pca_mean=rng.normal(size=192) * 0.01,
             pca_components=np.linalg.qr(rng.normal(size=(192, 8)))[0].T, centers=rng.normal(size=(4, 8)) * 0.05,
             version="test")
    groups = {"cuts": [0.6, 0.8], **{g: {"patients": 100, "recurrences": 10, "recurrence_free_5y": 0.9,
                                          "recurrence_free_10y": 0.8} for g in ("low", "medium", "high")}}
    types = [{"type": t, "name": ["Fibromuscular stroma", "Glandular epithelium", "", "Striated muscle"][t],
              "artefact": t == 3, "hazard_ratio_per_sd": [0.8, 1.25, 1.0, 0.7][t], "hr_low_95": 0.6,
              "hr_high_95": 1.4, "q_value": [0.04, 0.001, 0.6, 0.07][t], "share_p10": 0.05, "share_p50": 0.25,
              "share_p90": 0.45, "share_sd": 0.1} for t in range(4)]
    (folder / "report_reference.json").write_text(json.dumps({
        "cohort": {"patients": 508, "recurrences": 87, "median_follow_up_years": 4.8, "tau_years": 11.2,
                   "cindex_cv_mean": 0.725, "cindex_cv_std": 0.072, "years_range": [6.5, 10.7]},
        "groups": groups, "faithfulness_top10_vs_random": 28.2, "tissue_types_version": "test",
        "tissue_types": types}))
    return folder


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    input_dir = make_case(tmp_path / "input", size=4096, mask_mpp=MASK_MPP)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    monkeypatch.setenv("OWL_INPUT", str(input_dir))
    monkeypatch.setenv("OWL_OUTPUT", str(output_dir))
    monkeypatch.setenv("OWL_MODEL_DIR", str(make_model_dir(tmp_path / "model")))

    inference = importlib.reload(importlib.import_module("inference"))
    assert inference.run(inference.init_model()) == 0
    return input_dir, output_dir


def test_model_counts_as_loaded(tmp_path, monkeypatch):
    # app.py answers /health with 503 while the model is None, so Grand Challenge would never start the job
    monkeypatch.setenv("OWL_MODEL_DIR", str(make_model_dir(tmp_path / "model")))
    inference = importlib.reload(importlib.import_module("inference"))
    assert inference.init_model() is not None


def test_incomplete_model_folder_fails_at_start(tmp_path, monkeypatch):
    monkeypatch.setenv("OWL_MODEL_DIR", str(tmp_path / "empty"))
    inference = importlib.reload(importlib.import_module("inference"))
    with pytest.raises(FileNotFoundError):
        inference.init_model()


def test_local_smoke_uses_real_prediction_with_a_small_bag(tmp_path, monkeypatch):
    from owl.gc_io import load_mask

    monkeypatch.setenv("OWL_MODEL_DIR", str(make_model_dir(tmp_path / "model")))
    monkeypatch.setenv("OWL_STRICT_INFERENCE", "1")
    monkeypatch.setenv("OWL_TEST_MAX_PATCHES", "8")
    inference = importlib.reload(importlib.import_module("inference"))
    predictor = inference.init_model()
    case = make_case(tmp_path / "case", size=4096, mask_mpp=MASK_MPP)
    prediction = predictor(case / "images/prostatectomy-wsi/synthetic.tif",
                           load_mask(case / "images/prostatectomy-tissue-mask/synthetic_mask.tif"))
    assert len(prediction.coords) == len(prediction.contrib) == 8
    assert np.isfinite(prediction.risk) and 6 <= prediction.years <= 10
    assert np.isclose(prediction.contrib.sum(), prediction.risk)


def test_smoke_override_requires_strict_test_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("OWL_TEST_MAX_PATCHES", "8")
    monkeypatch.delenv("OWL_STRICT_INFERENCE", raising=False)
    inference = importlib.reload(importlib.import_module("inference"))
    with pytest.raises(ValueError, match="local smoke test only"):
        inference.init_model()


def test_strict_container_test_does_not_accept_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("OWL_INPUT", str(make_case(tmp_path / "case", size=1024)))
    monkeypatch.setenv("OWL_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setenv("OWL_STRICT_INFERENCE", "1")
    inference = importlib.reload(importlib.import_module("inference"))

    def failed_prediction(*args):
        raise RuntimeError("encoder failed")

    with pytest.raises(RuntimeError, match="encoder failed"):
        inference.run(failed_prediction)
    assert not (tmp_path / "out" / "overall-survival-years.json").exists()


def test_inference_never_reintroduces_discarded_artefacts(monkeypatch):
    from owl import predict

    coords = np.array([[0, 0], [224, 0]])
    monkeypatch.setattr(predict, "mask_array", lambda mask: np.ones((2, 2), bool))
    monkeypatch.setattr(predict, "tile_coords", lambda *args: (coords, 224))
    monkeypatch.setattr(predict.artefacts, "patch_reasons",
                        lambda *args: (np.array([1, 2]), None, 1.0))
    predictor = object.__new__(predict.Predictor)
    predictor.max_patches = 4096
    with pytest.raises(ValueError, match="no clean patch"):
        predictor.patches(None, None, [])


def test_json_outputs(outputs):
    _, out = outputs
    years = json.loads((out / "overall-survival-years.json").read_text())
    group = json.loads((out / "prostate-cancer-risk-classification.json").read_text())
    assert isinstance(years, float) and 6 <= years <= 10   # inside the calibration table
    assert group in ("low", "medium", "high")


def report_text(path):
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return len(reader.pages), "\n".join(page.extract_text() for page in reader.pages)


def test_report_is_complete(outputs):
    _, out = outputs
    pages, text = report_text(out / "pathology-report.pdf")
    assert 1 < pages <= 5                                               # the rules: at most 5 pages
    for expected in ("Predicted time free of recurrence", "Risk group", "Clinical context", "What the model relies on",
                     "Conclusion", "Where the prediction comes from", "Analysis quality", "Tissue composition",
                     "The regions that weigh most", "Transferability", "Limits", "Review checklist",
                     "Not validated by a pathologist", "508 development patients"):
        assert expected in " ".join(text.split()), expected            # extractable text
    flat = " ".join(text.split())
    assert "Report synthetic" in flat                                  # title: Report <case>
    assert f"page 1 / {pages}" in flat and f"page {pages} / {pages}" in flat
    years = json.loads((out / "overall-survival-years.json").read_text())
    assert f"{years:.1f} years" in text                                # same numbers as the outputs


def test_report_has_no_grading_terms(outputs):
    _, out = outputs
    _, text = report_text(out / "pathology-report.pdf")
    for term in ("gleason", "grade group", "isup", "cribriform", "perineural", "extraprostatic"):
        assert term not in text.lower()


def test_failed_case_report_says_so(tmp_path):
    from owl.report import build_failed_report

    path = tmp_path / "r.pdf"
    path.write_bytes(build_failed_report("case_x", 8.5, "medium"))
    pages, text = report_text(path)
    assert pages == 1 and "failed" in text and "not a prediction" in " ".join(text.split())


def test_heatmap_matches_mask(outputs):
    input_dir, out = outputs
    mask = pyvips.Image.new_from_file(str(next((input_dir / "images/prostatectomy-tissue-mask").iterdir())))
    heat = pyvips.Image.new_from_file(
        str(out / "images/prostatectomy-overall-survival-attribution-heatmap/output.tif")
    )
    assert (heat.width, heat.height) == (mask.width, mask.height)
    assert heat.format == "uchar" and heat.bands == 1
    assert heat.xres == pytest.approx(1000 / MASK_MPP, rel=1e-3)
    assert heat.get("n-pages") > 1
    assert heat.max() > 0
    # a real map from the model, not the flat fallback
    values = heat.numpy()[mask.numpy() > 0]
    assert values.std() > 5


def test_outputs_refuse_impossible_values(tmp_path):
    from owl import gc_io

    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            gc_io.write_survival_years(tmp_path, bad)
    with pytest.raises(ValueError):
        gc_io.write_risk_group(tmp_path, "very high")


def test_patch_sample_survives_removing_tiles():
    """Faithfulness test of the organizers: tiles are removed from the mask and the model runs again.
    The patches that are left and were sampled before must still be sampled."""
    from owl.predict import stable_subset

    size0 = 224
    grid = np.stack(np.meshgrid(np.arange(100), np.arange(100)), -1).reshape(-1, 2) * size0
    first = stable_subset(grid, size0, 4096)
    assert len(first) == 4096 and len(np.unique(first, axis=0)) == 4096
    assert np.array_equal(first, stable_subset(grid, size0, 4096))                   # deterministic
    rows = (grid[:, 1] // size0) < 30                                                 # 30% of the tiles removed
    second = stable_subset(grid[~rows], size0, 4096)
    kept = {tuple(c) for c in first if c[1] // size0 >= 30}
    assert kept <= {tuple(c) for c in second}
    assert abs(np.mean(first[:, 1] // size0 < 30) - 0.3) < 0.05                         # spread over the slide
    assert len(stable_subset(grid[:100], size0, 4096)) == 100                          # small slides: all


def test_faithfulness_notebook_call(tmp_path, monkeypatch):
    """The organizers' faithfulness notebook: run(args) from get_args_parser(), its own slide and mask folders,
    the mask named <slide>_tissue.tif, no inputs.json, the model loaded inside run()."""
    import shutil

    case = make_case(tmp_path / "case", size=4096, mask_mpp=MASK_MPP)
    wsi_dir, mask_dir, out = tmp_path / "wsi", tmp_path / "masks", tmp_path / "out"
    wsi_dir.mkdir(), mask_dir.mkdir()
    shutil.copy(case / "images/prostatectomy-wsi/synthetic.tif", wsi_dir / "slide.tif")
    shutil.copy(case / "images/prostatectomy-tissue-mask/synthetic_mask.tif", mask_dir / "slide_tissue.tif")
    monkeypatch.setenv("OWL_STRICT_INFERENCE", "1")
    inference = importlib.reload(importlib.import_module("inference"))
    args = inference.get_args_parser().parse_args(
        ["--input", str(tmp_path / "nothing"), "--output", str(out), "--model-dir", str(make_model_dir(tmp_path / "m")),
         "--wsi-dir", str(wsi_dir), "--mask-dir", str(mask_dir)])
    assert inference.run(args) == 0
    first = json.loads((out / "overall-survival-years.json").read_text())
    assert inference.run(args) == 0                                      # repeated run: same prediction
    assert json.loads((out / "overall-survival-years.json").read_text()) == pytest.approx(first, abs=1e-6)
