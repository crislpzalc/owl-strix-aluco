import csv
from pathlib import Path

SLIDE_SUFFIXES = (".tif", ".tiff")
MASK_SUFFIX = "_tissue"


def case_id_of(name):
    """case_radboud_0596.tif -> case_radboud_0596 (the labels CSV keeps the extension)."""
    for suffix in SLIDE_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def find_case_file(folder, case_id):
    """The .tif in `folder` (or its subfolders) named <case_id>.tif or <case_id>_<suffix>.tif."""
    case_id = case_id_of(case_id)
    matches = sorted(p for p in Path(folder).rglob(f"{case_id}*") if p.suffix.lower() in SLIDE_SUFFIXES
                     and (p.stem == case_id or p.stem.startswith(case_id + "_")))
    return matches[0] if matches else None


def list_slides(folder):
    """All slide .tif files in folder and its subfolders, leaving out tissue masks (<case>_tissue.tif)."""
    return sorted((p for p in Path(folder).rglob("*")
                   if p.suffix.lower() in SLIDE_SUFFIXES and not p.stem.endswith(MASK_SUFFIX)),
                  key=lambda p: p.name)


def load_labels(path):
    """{case_id: (follow_up_years, event)}"""
    with open(path, newline="") as f:
        return {case_id_of(r["case_id"]): (float(r["follow_up_years"]), int(r["event"]))
                for r in csv.DictReader(f)}
