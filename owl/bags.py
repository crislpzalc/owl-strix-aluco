"""All patients' clean patch features in one array, so training does not re-read 508 files from Drive.

The cache stores a manifest of where it comes from (feature files, artefact filter, patches per case,
seed). Loading it with a different configuration is an error, never a silent reuse.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np

from owl.features import clean_rows, load_features


def manifest(features_dir, case_ids, max_patches, keep_file, seed):
    """Everything that decides the content of the bags, cheap to compute (no feature reading)."""
    files = {}
    for case_id in case_ids:
        st = os.stat(Path(features_dir) / f"{case_id}.h5")
        files[case_id] = [st.st_size, int(st.st_mtime)]
    keep = {}
    if keep_file:
        with h5py.File(keep_file, "r") as f:
            for case_id in case_ids:
                keep[case_id] = hashlib.sha1(f[case_id][:].tobytes()).hexdigest()[:16] if case_id in f else None
    return {"features_dir": str(features_dir), "keep_file": str(keep_file) if keep_file else None,
            "max_patches": int(max_patches), "seed": int(seed), "cases": list(case_ids),
            "feature_files": files, "keep": keep}


def manifest_hash(m):
    return hashlib.sha1(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]


def build_bags(features_dir, case_ids, max_patches, keep_file=None, seed=0):
    """Returns features (cases, max_patches, dim) float16 zero-padded, counts (cases,) and
    idx (cases, max_patches): row of each patch in the case's .h5 file, -1 on padding."""
    rng = np.random.default_rng(seed)
    feats_all, counts, idx_all = None, np.zeros(len(case_ids), np.int32), None
    for i, case_id in enumerate(case_ids):
        feats, coords, _ = load_features(Path(features_dir) / f"{case_id}.h5")
        rows = clean_rows(keep_file, case_id, coords)
        if len(rows) > max_patches:
            rows = np.sort(rng.choice(rows, max_patches, replace=False))
        if feats_all is None:
            feats_all = np.zeros((len(case_ids), max_patches, feats.shape[1]), np.float16)
            idx_all = np.full((len(case_ids), max_patches), -1, np.int32)
        feats_all[i, :len(rows)] = feats[rows]
        idx_all[i, :len(rows)] = rows
        counts[i] = len(rows)
        if (i + 1) % 50 == 0 or i + 1 == len(case_ids):
            print(f"  loaded {i + 1}/{len(case_ids)} cases", flush=True)
    return feats_all, counts, idx_all


def save_bags(folder, m, feats, counts, idx):
    """Written to a temporary folder first, so an interrupted run never leaves a half cache."""
    folder = Path(folder)
    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.save(tmp / "feats.npy", feats)
    np.savez(tmp / "meta.npz", case_ids=np.array(m["cases"]), counts=counts, idx=idx)
    (tmp / "manifest.json").write_text(json.dumps(m, indent=1))
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(tmp, folder)


def load_bags(folder, expected=None):
    """Returns case_ids, feats, counts, idx and the manifest hash. With `expected`, the cache must
    have been built from exactly that configuration."""
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text())
    if expected is not None and m != expected:
        diff = [k for k in expected if m.get(k) != expected[k]]
        raise ValueError(f"the cache in {folder} was built with a different {', '.join(diff)}: "
                         "use a new --cache folder (or delete this one)")
    meta = np.load(folder / "meta.npz")
    return list(meta["case_ids"]), np.load(folder / "feats.npy"), meta["counts"], meta["idx"], manifest_hash(m)


def load_model_bags(cache, models_dir):
    """The bags the models in models_dir were trained and evaluated on (checked through their hash),
    so heat maps, faithfulness and tissue types explain exactly the out-of-fold predictions."""
    expected = json.loads((Path(models_dir) / "bags.json").read_text())["bag_hash"]
    case_ids, feats, counts, idx, bag_hash = load_bags(cache)
    if bag_hash != expected:
        raise ValueError(f"{cache} is not the cache the models in {models_dir} were trained on")
    return case_ids, feats, counts, idx
