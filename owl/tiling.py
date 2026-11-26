import numpy as np
import pyvips
from PIL import Image


def slide_mpp(slide, default=None):
    mpp = slide.properties.get("tiffslide.mpp-x")
    if mpp is not None:
        return float(mpp)
    if default is None:
        raise ValueError("slide has no mpp in its metadata, pass a default")
    return default


def load_mask_array(mask_path, max_side=8192):
    """Tissue mask as a bool array, downscaled so its longest side is at most max_side."""
    return mask_array(pyvips.Image.new_from_file(str(mask_path)), max_side)


def mask_array(mask, max_side=8192):
    """Same as load_mask_array, from a mask already opened with pyvips."""
    if mask.bands > 1:
        mask = mask[0]
    scale = min(1.0, max_side / max(mask.width, mask.height))
    if scale < 1:
        mask = mask.resize(scale, kernel="nearest")
    return mask.numpy() > 0


def tile_coords(slide, mask, target_mpp=0.5, patch_px=224, min_tissue=0.5, max_patches=None, seed=0,
                default_mpp=None):
    """Top-left level-0 coordinates of a non-overlapping grid of patches with enough tissue.

    The mask is assumed to cover the same extent as the slide, at any resolution.
    Returns (coords as an (N, 2) int array of x, y; patch size in level-0 pixels).
    """
    w0, h0 = slide.dimensions
    size0 = int(round(patch_px * target_mpp / slide_mpp(slide, default_mpp)))
    mh, mw = mask.shape
    sx, sy = mw / w0, mh / h0

    xs = np.arange(0, w0 - size0 + 1, size0)
    ys = np.arange(0, h0 - size0 + 1, size0)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((0, 2), dtype=np.int64), size0

    def mask_span(starts, scale, limit):
        a = np.clip(np.floor(starts * scale).astype(int), 0, limit - 1)
        b = np.clip(np.floor((starts + size0) * scale).astype(int), a + 1, limit)
        return a, b

    x0, x1 = mask_span(xs, sx, mw)
    y0, y1 = mask_span(ys, sy, mh)

    # tissue fraction of every grid cell from an integral image of the mask
    integral = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    Y0, X0 = np.meshgrid(y0, x0, indexing="ij")
    Y1, X1 = np.meshgrid(y1, x1, indexing="ij")
    tissue = integral[Y1, X1] - integral[Y0, X1] - integral[Y1, X0] + integral[Y0, X0]
    frac = tissue / ((X1 - X0) * (Y1 - Y0))

    YS, XS = np.meshgrid(ys, xs, indexing="ij")
    keep = frac >= min_tissue
    coords = np.stack([XS[keep], YS[keep]], axis=1).astype(np.int64)

    if max_patches is not None and len(coords) > max_patches:
        idx = np.sort(np.random.default_rng(seed).choice(len(coords), max_patches, replace=False))
        coords = coords[idx]
    return coords, size0


def read_patch(slide, x, y, size0, patch_px):
    """RGB patch of size0 level-0 pixels at (x, y), read from the closest pyramid level and resized."""
    level = slide.get_best_level_for_downsample(size0 / patch_px)
    size = max(1, int(round(size0 / slide.level_downsamples[level])))
    img = slide.read_region((int(x), int(y)), level, (size, size)).convert("RGB")
    if size != patch_px:
        img = img.resize((patch_px, patch_px), Image.BILINEAR)
    return img
