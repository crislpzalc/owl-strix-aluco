import json
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = (".tif", ".tiff", ".mha")
RISK_GROUPS = ("low", "medium", "high")

SURVIVAL_JSON = "overall-survival-years.json"
RISK_JSON = "prostate-cancer-risk-classification.json"
REPORT_PDF = "pathology-report.pdf"
HEATMAP_DIR = "images/prostatectomy-overall-survival-attribution-heatmap"


def find_image(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"no image in {folder}")
    return files[0]


def describe_wsi(path):
    """Size, levels and mpp without reading pixels."""
    path = Path(path)
    if path.suffix.lower() == ".mha":
        import SimpleITK as sitk

        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
        spacing = reader.GetSpacing()
        return {"dimensions": [tuple(reader.GetSize()[:2])], "mpp": (spacing[0] * 1000, spacing[1] * 1000)}

    import tiffslide

    with tiffslide.TiffSlide(str(path)) as slide:
        mpp = (slide.properties.get("tiffslide.mpp-x"), slide.properties.get("tiffslide.mpp-y"))
        return {"dimensions": list(slide.level_dimensions), "mpp": mpp}


def load_mask(path):
    """Single-band pyvips image, keeps the file resolution (px/mm)."""
    import pyvips

    path = Path(path)
    if path.suffix.lower() == ".mha":
        # only the starter kit test case uses mha, small enough to load
        import SimpleITK as sitk

        itk = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(itk)
        if itk.GetNumberOfComponentsPerPixel() > 1:
            arr = arr[..., 0]
        while arr.ndim > 2:
            arr = arr[0]
        sx, sy = itk.GetSpacing()[:2]
        mask = pyvips.Image.new_from_array(np.ascontiguousarray((arr > 0).astype(np.uint8)))
        return mask.copy(xres=1.0 / sx, yres=1.0 / sy)

    mask = pyvips.Image.new_from_file(str(path))
    return mask[0] if mask.bands > 1 else mask


def write_attribution_heatmap(output_dir, attribution, mask, cell_px=None, path=None):
    """attribution: 2D array in [0, 1] on a grid starting at the top-left corner of the slide.
    cell_px: size of one grid cell in mask pixels (one patch); if None the grid is stretched over
    the whole mask. Saved as 8-bit pyramidal tiff, same size and spacing as the mask, 0 outside tissue,
    in the container's output folder or at `path`."""
    import pyvips

    values = np.clip(np.nan_to_num(np.asarray(attribution, dtype=np.float32)), 0, 1)
    grid = pyvips.Image.new_from_array(np.ascontiguousarray(np.round(values * 255).astype(np.uint8)))

    if cell_px is None:
        heat = grid.resize(mask.width / grid.width, vscale=mask.height / grid.height, kernel="nearest")
        heat = heat.embed(0, 0, mask.width, mask.height, extend="copy")  # resize can be off by one pixel
    else:
        heat = grid.resize(cell_px, kernel="nearest").embed(0, 0, mask.width, mask.height, extend="black")
    heat = (mask > 0).ifthenelse(heat, 0).cast("uchar")

    path = Path(path) if path else Path(output_dir) / HEATMAP_DIR / "output.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    tile = max(16, min(256, mask.width, mask.height) // 16 * 16)  # vips can't read tiles bigger than the image
    heat.tiffsave(str(path), tile=True, tile_width=tile, tile_height=tile, pyramid=True,
                  compression="deflate", bigtiff=True, xres=mask.xres, yres=mask.yres, resunit="cm")
    return path


def write_survival_years(output_dir, years):
    years = float(years)
    if not np.isfinite(years) or years < 0:
        raise ValueError(f"predicted years must be a finite number >= 0, got {years}")
    _write_json(Path(output_dir) / SURVIVAL_JSON, years)


def write_risk_group(output_dir, group):
    if group not in RISK_GROUPS:
        raise ValueError(f"unknown risk group {group!r}")
    _write_json(Path(output_dir) / RISK_JSON, group)


def write_report(output_dir, pdf_bytes):
    path = Path(output_dir) / REPORT_PDF
    path.write_bytes(pdf_bytes)
    return path


def _write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=4, allow_nan=False))
