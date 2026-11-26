"""Heat maps from patch contributions: grid, preview image and the organizers' map metrics."""

import numpy as np
from PIL import Image


def patch_grid(coords, size0, values, level0_size):
    """Values on a grid of patch-sized cells covering the slide (patches sit on a grid of step size0)."""
    width, height = level0_size
    grid = np.zeros((int(np.ceil(height / size0)), int(np.ceil(width / size0))), np.float32)
    grid[coords[:, 1] // size0, coords[:, 0] // size0] = values
    return grid


def tissue_grid(mask, cell_px, shape):
    """Which grid cells are tissue (at least a quarter of the cell), from the mask at its own spacing."""
    small = ((mask > 0) / 255).resize(1 / cell_px).numpy()
    out = np.zeros(shape, bool)
    h, w = min(shape[0], small.shape[0]), min(shape[1], small.shape[1])
    out[:h, :w] = small[:h, :w] >= 0.25
    return out


def fill_grid(grid, scored, tissue):
    """Spread the values of the scored patches over the tissue around them, so the map covers the tissue
    and not only the sampled patches. Each cell gets the Gaussian-weighted mean of the scored patches
    around it (sigma: half the typical distance between them). Cells with no scored patch within about
    two sigmas (tissue the artefact filter removed, or outside tissue) stay 0."""
    from scipy import ndimage

    if not scored.any():
        return np.zeros_like(grid)
    sigma = max(1.0, 0.5 * np.sqrt(max(tissue.sum(), 1) / scored.sum()))
    w = scored.astype(np.float32)
    num = ndimage.gaussian_filter(grid * w, sigma)
    den = ndimage.gaussian_filter(w, sigma)
    # den * 2 pi sigma^2 is ~1 on a lone scored patch and exp(-2) ~ 0.14 two sigmas away from it
    near = den * 2 * np.pi * sigma ** 2 > np.exp(-2)
    filled = np.where(near, num / np.maximum(den, 1e-12), 0)
    return np.where((tissue & near) | scored, filled, 0).astype(np.float32)


def attribution_maps(coords, size0, contrib, level0, mask, mode="up"):
    """The maps of one case from its patch contributions, spread over the tissue (fill_grid):
    - importance in [0, 1] for the organizers' tiff, scaled to its 99th percentile. Default ("up"): how much
      each patch raises the risk above the median patch of the slide (the red of the previews), 0 for the rest.
      The organizers' faithfulness test removes the tissue the map ranks highest; on our features, removing
      the red tissue first changed the predicted years 1.9 times more than removing by |contribution - median|
      ("magnitude", where red and blue removals partly cancel), Nov 10, scripts/faithfulness_orders.py
    - signed: contribution - median, for the red / blue previews
    Returns (importance, signed, cell_px), cell_px being one grid cell in mask pixels."""
    cell_px = size0 * mask.width / level0[0]
    scored = patch_grid(coords, size0, np.ones(len(coords)), level0) > 0
    tissue = tissue_grid(mask, cell_px, scored.shape)
    centred = contrib - np.median(contrib)
    imp = np.abs(centred) if mode == "magnitude" else np.clip(centred, 0, None)
    lim = np.percentile(imp[imp > 0], 99) if (imp > 0).any() else 1.0
    importance = fill_grid(patch_grid(coords, size0, np.clip(imp / max(lim, 1e-9), 0, 1), level0), scored, tissue)
    signed = fill_grid(patch_grid(coords, size0, centred, level0), scored, tissue)
    return importance, signed, cell_px


def heatmap_metrics(heat, tissue):
    """As in the Sanity Check output: share of the attribution in the top 10% of tissue pixels
    (0.1 = flat map) and normalized entropy (1 = flat map)."""
    v = heat[tissue > 0].astype(np.float64)
    total = v.sum()
    if total == 0:
        return {"top10_share": float("nan"), "entropy_normalized": float("nan")}
    top = np.sort(v)[::-1][: max(1, int(0.1 * len(v)))].sum()
    p = v[v > 0] / total
    return {"top10_share": float(top / total), "entropy_normalized": float(-(p * np.log(p)).sum() / np.log(len(v)))}


def preview(rgb, grid, scale_to_rgb, alpha=0.55):
    """Low-res slide with signed contributions on top: red raises the risk, blue lowers it."""
    lim = np.percentile(np.abs(grid[grid != 0]), 99) if (grid != 0).any() else 1.0
    g = np.clip(grid / max(lim, 1e-9), -1, 1)
    cells = Image.fromarray(((g + 1) * 127.5).astype(np.uint8))
    cells = np.asarray(cells.resize((round(grid.shape[1] * scale_to_rgb), round(grid.shape[0] * scale_to_rgb)),
                                    Image.NEAREST), np.float32) / 127.5 - 1
    h, w = rgb.shape[:2]
    canvas = np.zeros((h, w), np.float32)
    ch, cw = min(h, cells.shape[0]), min(w, cells.shape[1])
    canvas[:ch, :cw] = cells[:ch, :cw]
    colour = np.zeros((h, w, 3), np.float32)
    colour[..., 0] = np.clip(canvas, 0, 1) * 255            # red: raises the risk
    colour[..., 2] = np.clip(-canvas, 0, 1) * 255           # blue: lowers it
    a = (np.abs(canvas) * alpha)[..., None]
    return Image.fromarray((rgb * (1 - a) + colour * a).astype(np.uint8))
