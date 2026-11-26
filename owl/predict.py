"""What the container does for one case: patches, artefact filter, features, risk, years, group.
Kept apart from the web server (algorithm/inference.py) so it can be tested on synthetic data.

The model folder (Grand Challenge extracts our model.tar.gz to /opt/ml/model) holds, as written by
scripts/prepare_model_dir.py:
- owl_model.json: encoder name and weights file
- the encoder weights, final.pt (MIL on all cases, train_mil.py --final-only) and calibration.json
- optional, for the report: tissue_types.npz (scripts/tissue_types.py) and report_reference.json
  (training cohort, groups and tissue types); without them the report leaves out the tissue types
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tiffslide
import torch

from owl import artefacts
from owl.features import extract, load_encoder
from owl.mil import contributions, load_model
from owl.tiling import mask_array, slide_mpp, tile_coords

TARGET_MPP, PATCH_PX, MIN_TISSUE = 0.5, 224, 0.5   # as in feature extraction
BAG_PATCHES = 4096                                   # as the bags the model was trained and calibrated on
GROUPS = ("low", "medium", "high")


def stable_subset(coords, size0, n):
    """At most n patches, a pseudo-random sample that depends only on each patch's grid position.

    The organizers' faithfulness test removes tiles from the mask and runs the model again. A sample
    drawn by index would change completely when one tile goes; this one keeps every remaining selected
    patch, and only the removed ones are replaced by the next patches in the same fixed order."""
    if len(coords) <= n:
        return coords
    cells = (coords // size0).astype(np.uint64)
    key = cells[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ cells[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F)
    key ^= key >> np.uint64(31)
    key *= np.uint64(0xBF58476D1CE4E5B9)  # splitmix64 finaliser: positions -> well-mixed keys
    key ^= key >> np.uint64(29)
    return coords[np.sort(np.argsort(key, kind="stable")[:n])]


@dataclass
class Prediction:
    years: float
    group: str
    pct: float          # risk as a percentile of the training patients' risks
    risk: float
    coords: np.ndarray  # level-0 top-left corner of each patch used
    size0: int
    contrib: np.ndarray
    level0: tuple
    notes: list = field(default_factory=list)
    types: np.ndarray = None     # tissue type of each patch (None without tissue_types.npz)
    thumb: np.ndarray = None     # low-resolution RGB of the slide (artefact filter resolution)
    n_mask_tiles: int = 0        # patches with enough tissue in the mask
    n_clean: int = 0             # of those, kept by the artefact filter
    mpp: float = None            # slide resolution, µm per pixel at level 0


class Predictor:
    def __init__(self, model_dir, device=None, batch_size=None, workers=0, max_patches=BAG_PATCHES):
        if not isinstance(max_patches, int) or not 1 <= max_patches <= BAG_PATCHES:
            raise ValueError(f"max_patches must be between 1 and {BAG_PATCHES}")
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "owl_model.json").read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = cfg.get("encoder_weights")
        encoder, self.norm, self.embed = load_encoder(cfg["encoder"], model_dir / weights if weights else None)
        self.encoder = encoder.to(self.device).eval()
        self.mil, self.train_risks = load_model(model_dir / "final.pt", self.device)
        cal = json.loads((model_dir / "calibration.json").read_text())
        self.pct_grid, self.years_grid, self.cuts = np.array(cal["pct_grid"]), np.array(cal["years"]), cal["cuts"]
        # workers=0: patches are read in this process (Grand Challenge may give little shared memory)
        self.batch_size = batch_size or (64 if self.device == "cuda" else 8)
        self.workers, self.max_patches = workers, max_patches
        ref = model_dir / "report_reference.json"
        self.reference = json.loads(ref.read_text()) if ref.exists() else {}
        self.tissue_types = None
        if (model_dir / "tissue_types.npz").exists():
            t = np.load(model_dir / "tissue_types.npz")
            self.tissue_types = {k: t[k] for k in ("pca_mean", "pca_components", "centers")}
            self.tissue_types["version"] = str(t["version"])

    def years_for(self, pct):
        return float(np.interp(pct, self.pct_grid, self.years_grid))

    def assign_types(self, feats):
        """Nearest tissue type of each patch, as scripts/tissue_types.py assigns them."""
        t = self.tissue_types
        x = feats / np.linalg.norm(feats, axis=1, keepdims=True).clip(1e-6)
        z = (x - t["pca_mean"]) @ t["pca_components"].T
        return np.argmin(((z[:, None, :] - t["centers"][None]) ** 2).sum(-1), axis=1)

    def patches(self, slide, mask, notes, info=None):
        """Random clean tissue patches. Empty clean tissue is an error, handled by the caller;
        discarded artefacts must never be brought back into the model. `info` (a dict) receives the
        counts and the low-resolution image for the report."""
        tissue = mask_array(mask)
        coords, size0 = tile_coords(slide, tissue, TARGET_MPP, PATCH_PX, MIN_TISSUE)
        if len(coords) == 0:
            coords, size0 = tile_coords(slide, tissue, TARGET_MPP, PATCH_PX, 0.01)
            notes.append("little tissue in the mask: patches with any tissue were used")
        if len(coords) == 0:
            raise ValueError("no tissue in the mask")
        reasons, rgb, _ = artefacts.patch_reasons(slide, coords, size0)
        clean = coords[reasons == artefacts.KEEP]
        if info is not None:
            info.update(n_mask_tiles=len(coords), n_clean=len(clean), thumb=rgb)
            try:
                info["mpp"] = float(slide_mpp(slide))
            except (ValueError, TypeError):  # no resolution in the file: the report leaves it out
                pass
        if len(clean) == 0:
            raise ValueError("no clean patch left after the artefact filter")
        return stable_subset(clean, size0, self.max_patches), size0

    def __call__(self, slide_path, mask):
        """slide_path: the WSI; mask: the tissue mask opened with pyvips (owl.gc_io.load_mask)."""
        t0, notes, info = time.time(), [], {}
        with tiffslide.TiffSlide(str(slide_path)) as slide:
            coords, size0 = self.patches(slide, mask, notes, info)
            level0 = slide.dimensions
        print(f"{len(coords)} patches ({time.time() - t0:.0f}s)", flush=True)
        feats = extract(self.encoder, self.embed, self.norm, slide_path, coords, size0, PATCH_PX,
                        self.batch_size, self.workers, self.device,
                        log_every=self.batch_size if self.device == "cpu" else 1024)
        print(f"features done ({time.time() - t0:.0f}s)", flush=True)
        risk, contrib = contributions(self.mil, feats.astype(np.float32), self.device)
        pct = float(np.searchsorted(self.train_risks, risk) / len(self.train_risks))
        group = GROUPS[int(np.digitize(pct, self.cuts))]
        types = self.assign_types(feats.astype(np.float32)) if self.tissue_types is not None else None
        return Prediction(self.years_for(pct), group, pct, risk, coords, size0, contrib, level0, notes,
                          types=types, **info)
