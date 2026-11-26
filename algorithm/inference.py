"""
init_model() is called once when the server starts, run() once per case.
Paths can be changed with OWL_INPUT / OWL_OUTPUT / OWL_MODEL_DIR to run outside docker.

The organizers' faithfulness notebook (faithfulness_blackbox.ipynb) instead calls run(args) with the arguments
of get_args_parser(), once per perturbed mask: run() then loads the model itself. It may give its own slide
and mask folders, and an input folder without inputs.json.

The work is done by owl.predict.Predictor. If a case fails anyway, the outputs are still written
(median years, "medium", flat map) and the log says FALLBACK: a missing output would lose the case.
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from owl import gc_io
from owl.heatmap import attribution_maps
from owl.predict import Predictor
from owl.report import build_failed_report, build_minimal_report, build_report

INPUT_PATH = Path(os.environ.get("OWL_INPUT", "/input"))
OUTPUT_PATH = Path(os.environ.get("OWL_OUTPUT", "/output"))
MODEL_DIR = Path(os.environ.get("OWL_MODEL_DIR", "/opt/ml/model"))
WSI_DIR = MASK_DIR = None  # default: INPUT_PATH/images/<socket folder>

WSI_SOCKET = "prostatectomy-tissue-whole-slide-image"
MASK_SOCKET = "prostatectomy-tissue-mask"


def init_model():
    show_torch_info()
    t0 = time.time()
    test_patches = os.environ.get("OWL_TEST_MAX_PATCHES")
    kwargs = {}
    if test_patches is not None:
        if os.environ.get("OWL_STRICT_INFERENCE") != "1":
            raise ValueError("OWL_TEST_MAX_PATCHES requires OWL_STRICT_INFERENCE=1 (local smoke test only)")
        kwargs["max_patches"] = int(test_patches)
        print(f"SMOKE TEST: at most {test_patches} patches; predictions are not for evaluation")
    predictor = Predictor(MODEL_DIR, **kwargs)  # incomplete model folders fail at start-up
    print(f"model loaded from {MODEL_DIR} on {predictor.device} ({time.time() - t0:.0f}s)")
    return predictor


def get_args_parser():
    """For the organizers' faithfulness notebook: the same paths as the Grand Challenge container by default."""
    p = argparse.ArgumentParser("OWL inference")
    p.add_argument("--input", default=str(INPUT_PATH), help="input root (images/<socket>/ and inputs.json)")
    p.add_argument("--output", default=str(OUTPUT_PATH))
    p.add_argument("--model-dir", default=str(MODEL_DIR))
    p.add_argument("--wsi-dir", default=None, help="folder with the slide (default: <input>/images/prostatectomy-wsi)")
    p.add_argument("--mask-dir", default=None,
                   help="folder with the tissue mask (default: <input>/images/prostatectomy-tissue-mask)")
    return p


def run(model):
    if isinstance(model, argparse.Namespace):  # run(args) from the faithfulness notebook: one independent run
        global INPUT_PATH, OUTPUT_PATH, MODEL_DIR, WSI_DIR, MASK_DIR
        INPUT_PATH, OUTPUT_PATH, MODEL_DIR = Path(model.input), Path(model.output), Path(model.model_dir)
        WSI_DIR = Path(model.wsi_dir) if model.wsi_dir else None
        MASK_DIR = Path(model.mask_dir) if model.mask_dir else None
        model = init_model()
    handler = {
        (MASK_SOCKET, WSI_SOCKET): interf0_handler,
    }[get_interface_key()]
    return handler(model)


def interf0_handler(predictor):
    t0 = time.time()
    wsi_path = gc_io.find_image(WSI_DIR or INPUT_PATH / "images/prostatectomy-wsi")
    mask_path = gc_io.find_image(MASK_DIR or INPUT_PATH / "images/prostatectomy-tissue-mask")
    print(f"wsi {wsi_path.name}: {gc_io.describe_wsi(wsi_path)}")
    mask = gc_io.load_mask(mask_path)
    print(f"mask {mask.width}x{mask.height}, {mask.xres:.4f} px/mm")

    try:
        p = predictor(wsi_path, mask)
        attribution, signed, cell_px = attribution_maps(p.coords, p.size0, p.contrib, p.level0, mask)
        years, risk_group = p.years, p.group
        for note in p.notes:
            print(f"note: {note}")
        print(f"risk {p.risk:.3f}, percentile {p.pct:.2f} -> {years:.2f} years, {risk_group}")
        try:
            report = build_report(wsi_path.stem, p, wsi_path, signed, predictor.reference)
        except Exception:
            if os.environ.get("OWL_STRICT_INFERENCE") == "1":
                raise
            traceback.print_exc()
            print("REPORT FALLBACK: writing a one-page report with the prediction only")
            report = build_minimal_report(wsi_path.stem, years, risk_group, p.pct)
    except Exception:
        if os.environ.get("OWL_STRICT_INFERENCE") == "1":
            raise  # a local test must fail instead of accepting neutral fallback predictions
        traceback.print_exc()
        print("FALLBACK: this case failed, writing median years, 'medium' and a flat map")
        years, risk_group = predictor.years_for(0.5), "medium"
        attribution, cell_px = np.full((8, 8), 0.5, dtype=np.float32), None
        report = build_failed_report(wsi_path.stem, years, risk_group)

    gc_io.write_survival_years(OUTPUT_PATH, years)
    gc_io.write_risk_group(OUTPUT_PATH, risk_group)
    gc_io.write_report(OUTPUT_PATH, report)
    gc_io.write_attribution_heatmap(OUTPUT_PATH, attribution, mask, cell_px=cell_px)
    print(f"case done in {time.time() - t0:.0f}s")
    return 0


def get_interface_key():
    if not (INPUT_PATH / "inputs.json").exists():  # e.g. the faithfulness notebook: our only interface
        return tuple(sorted((MASK_SOCKET, WSI_SOCKET)))
    inputs = json.loads((INPUT_PATH / "inputs.json").read_text())
    return tuple(sorted(sv["socket"]["slug"] for sv in inputs))


def show_torch_info():
    try:
        import torch
    except ImportError:
        print("torch not installed")
        return
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(torch.cuda.get_device_properties(torch.cuda.current_device()))


if __name__ == "__main__":
    raise SystemExit(run(model=init_model()))
