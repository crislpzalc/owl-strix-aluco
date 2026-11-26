import time

import h5py
import numpy as np
import tiffslide
import torch
from torch.utils.data import DataLoader, Dataset

from owl.tiling import read_patch

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# Settings from each model's Hugging Face card. Gated models need `huggingface-cli login`
# and accepting their terms on the website first.
ENCODERS = ("uni2-h", "h-optimus-0", "virchow2", "phikon-v2", "debug")


def load_encoder(name, weights=None):
    """Returns (model, (mean, std), embed) where embed(model, batch) gives one vector per patch.
    weights: local file with the encoder's weights (no download, as in the offline container);
    only for uni2-h (debug ignores it)."""
    import timm

    if weights is not None and name not in ("uni2-h", "debug"):
        raise NotImplementedError(f"loading {name} from a local file is not set up")

    if name == "uni2-h":
        kwargs = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                      mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                      act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        if weights is None:
            model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kwargs)
        else:  # same architecture built without asking the hub, as on the model card
            model = timm.create_model("vit_giant_patch14_224", pretrained=False, **kwargs)
            model.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
        return model, IMAGENET, lambda m, x: m(x)

    if name == "h-optimus-0":
        model = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5,
                                  dynamic_img_size=False)
        norm = ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))
        return model, norm, lambda m, x: m(x)

    if name == "virchow2":
        model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                                  mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)

        def embed(m, x):
            tokens = m(x)  # class token, 4 register tokens, then patch tokens
            return torch.cat([tokens[:, 0], tokens[:, 5:].mean(1)], dim=-1)

        return model, IMAGENET, embed

    if name == "phikon-v2":
        from transformers import AutoModel

        model = AutoModel.from_pretrained("owkin/phikon-v2")
        return model, IMAGENET, lambda m, x: m(pixel_values=x).last_hidden_state[:, 0]

    if name == "debug":  # small random network, only to test the pipeline without downloads
        with torch.random.fork_rng():  # the same weights at every load, like a real encoder
            torch.manual_seed(0)
            model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
        return model, IMAGENET, lambda m, x: m(x)

    raise ValueError(f"unknown encoder {name!r}, choose from {ENCODERS}")


class PatchDataset(Dataset):
    def __init__(self, slide_path, coords, size0, patch_px, norm):
        self.slide_path = str(slide_path)
        self.coords = coords
        self.size0 = size0
        self.patch_px = patch_px
        self.mean = torch.tensor(norm[0]).view(3, 1, 1)
        self.std = torch.tensor(norm[1]).view(3, 1, 1)
        self.slide = None  # opened lazily, once per worker

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self.slide is None:
            self.slide = tiffslide.TiffSlide(self.slide_path)
        x, y = self.coords[i]
        img = read_patch(self.slide, x, y, self.size0, self.patch_px)
        t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)
        return (t - self.mean) / self.std


@torch.inference_mode()
def extract(model, embed, norm, slide_path, coords, size0, patch_px=224, batch_size=64, workers=4,
            device="cuda", log_every=None):
    """Features of every patch. With log_every=N, prints progress every N patches."""
    dataset = PatchDataset(slide_path, coords, size0, patch_px, norm)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=device == "cuda")
    use_amp = device == "cuda"
    out = []
    done, next_log, t0 = 0, log_every, time.time()
    try:
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out.append(embed(model, batch.to(device, non_blocking=True)).float().cpu())
            done += len(batch)
            if log_every and done >= next_log:
                rate = done / (time.time() - t0)
                print(f"    {done}/{len(coords)} patches, {rate:.2f}/s, "
                      f"~{(len(coords) - done) / rate / 60:.1f} min left", flush=True)
                next_log += log_every
    finally:
        if dataset.slide is not None:  # opened here when workers=0
            dataset.slide.close()
    return torch.cat(out).numpy().astype(np.float16)


def save_features(path, feats, coords, size0, **attrs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("feats", data=feats)
        f.create_dataset("coords", data=coords)
        f.attrs["patch_size_level0"] = size0
        for k, v in attrs.items():
            f.attrs[k] = v


def load_features(path):
    with h5py.File(path, "r") as f:
        return f["feats"][:], f["coords"][:], dict(f.attrs)


def load_coords(path):
    """Patch coordinates and level-0 patch size, without reading the features."""
    with h5py.File(path, "r") as f:
        return f["coords"][:], int(f.attrs["patch_size_level0"])


def coords_fingerprint(coords):
    """Short hash of a case's patch positions: ties filter decisions to the exact patches they describe."""
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(coords, dtype=np.int64).tobytes()).hexdigest()[:16]


def load_keep(keep_file, case_id, coords=None):
    """Boolean mask of the patches to use (artefact filter). Fails loudly instead of guessing:
    if the case was not filtered, or (when coords are given) the filter was made for other patches."""
    with h5py.File(keep_file, "r") as f:
        if case_id not in f:
            raise KeyError(f"{case_id} is not in {keep_file}: run clean_patches.py for it")
        reasons = f[case_id][:]
        stored = f[case_id].attrs.get("coords_fingerprint")
    if coords is not None:
        if len(reasons) != len(coords) or (stored is not None and stored != coords_fingerprint(coords)):
            raise ValueError(f"{case_id}: the artefact filter was made for other patches, run clean_patches.py again")
    return reasons == 0


def clean_rows(keep_file, case_id, coords):
    """Indices of the clean patches of a case (all patches if keep_file is None).
    A case with no clean patch is an error: the discarded tissue is never brought back silently."""
    if keep_file is None:
        return np.arange(len(coords))
    rows = np.flatnonzero(load_keep(keep_file, case_id, coords))
    if len(rows) == 0:
        raise ValueError(f"{case_id}: no clean patch left after the artefact filter, check its preview")
    return rows
