"""Which patches are real tissue: drops background debris and margin ink.

Works on a low-resolution copy of the slide (~16 µm/px). A patch is kept only if it lies inside a
large, continuous piece of stained tissue and has (almost) no ink. Deciding on whole tissue pieces
instead of single patches handles debris that has the same colour as tissue (stain specks and lines
on the glass): those pieces are small or thin and get removed as a whole.
"""

import numpy as np
from scipy import ndimage

LOW_MPP = 16.0          # resolution used for the decision
MIN_PIECE_MM2 = 0.5     # smaller tissue pieces are treated as debris
MIN_INK_MM2 = 0.02      # smaller dark/green/blue spots are not margin ink
STAINED_SAT = 0.05      # colour saturation above which a pixel counts as stained
OPENING_UM = 60         # thinner structures (stain lines on the glass) are removed
MIN_TISSUE = 0.5        # share of the patch that must be tissue
MAX_INK = 0.05          # share of the patch that may be ink

KEEP, BACKGROUND, INK = 0, 1, 2


def read_lowres(slide, target_mpp=LOW_MPP):
    """RGB array of the pyramid level closest to target_mpp, and its µm per pixel."""
    mpp0 = float(slide.properties["tiffslide.mpp-x"])
    level = int(np.argmin([abs(mpp0 * d - target_mpp) for d in slide.level_downsamples]))
    rgb = slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB")
    return np.asarray(rgb), mpp0 * slide.level_downsamples[level]


def _hsv(rgb):
    x = rgb.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return hue, sat, mx


def _disk(radius):
    r = max(int(round(radius)), 1)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def tissue_and_ink(rgb, mpp):
    """Boolean maps (tissue, ink) at the resolution of `rgb`."""
    hue, sat, val = _hsv(rgb)

    green = (hue > 60) & (hue < 200) & (sat > 0.12)              # H&E is never green
    blue = (hue >= 180) & (hue < 235) & (sat > 0.25)              # haematoxylin is more purple (~250-300)
    black = val < 0.3
    ink = _drop_small(green | blue | black, MIN_INK_MM2, mpp)     # margin ink forms long bands, not specks
    ink = ndimage.binary_dilation(ink, _disk(2))

    # glass is ~0.01 saturation, pale stroma ~0.05-0.1
    tissue = (sat > STAINED_SAT) & ~ink
    tissue = ndimage.binary_opening(tissue, _disk(OPENING_UM / 2 / mpp))
    tissue = ndimage.binary_closing(tissue, _disk(3))
    tissue = ndimage.binary_fill_holes(tissue)  # gland lumens inside a piece belong to it

    return _drop_small(tissue, MIN_PIECE_MM2, mpp), ink


def _drop_small(mask, min_mm2, mpp):
    labels, n = ndimage.label(mask)
    if not n:
        return mask
    areas = ndimage.sum(mask, labels, index=np.arange(1, n + 1)) * (mpp / 1000) ** 2
    return np.isin(labels, np.flatnonzero(areas >= min_mm2) + 1)


def _fraction(mask, coords, size0, scale):
    """Share of each patch footprint (level-0 coords, size0) covered by `mask` (at `scale` px per level-0 px)."""
    h, w = mask.shape
    integral = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    x0 = np.clip(np.floor(coords[:, 0] * scale).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(coords[:, 1] * scale).astype(int), 0, h - 1)
    x1 = np.clip(np.ceil((coords[:, 0] + size0) * scale).astype(int), x0 + 1, w)
    y1 = np.clip(np.ceil((coords[:, 1] + size0) * scale).astype(int), y0 + 1, h)
    inside = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    return inside / ((x1 - x0) * (y1 - y0))


def patch_reasons(slide, coords, size0):
    """For each patch: KEEP, BACKGROUND or INK. Also returns the low-res image for previews."""
    rgb, mpp = read_lowres(slide)
    tissue, ink = tissue_and_ink(rgb, mpp)
    scale = rgb.shape[1] / slide.dimensions[0]
    reasons = np.full(len(coords), KEEP, dtype=np.int8)
    reasons[_fraction(tissue, coords, size0, scale) < MIN_TISSUE] = BACKGROUND
    reasons[_fraction(ink, coords, size0, scale) > MAX_INK] = INK
    return reasons, rgb, scale
