"""Pure-python helpers (no torch needed)."""
import re
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_condition(path):
    """Return the capture/lighting tag encoded in an MVTec AD 2 file name.

    Mask names in this project look like ``000_overexposed_mask.png``,
    ``000_regular_mask.png`` and ``000_shift_1_mask.png``; the tag is whatever
    follows the leading index.  Images that do not follow this pattern are
    labelled ``unknown`` -- inspect ``condition_counts.csv`` before trusting
    any per-condition number.
    """
    stem = Path(path).stem
    if stem.endswith("_mask"):
        stem = stem[: -len("_mask")]
    m = re.match(r"^\d+_(.+)$", stem)
    return m.group(1) if m else "unknown"


def image_files(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def category_root(data_root, category):
    data_root = Path(data_root)
    for cand in (data_root / category / category, data_root / category):
        if (cand / "train").is_dir() and (cand / "test_public").is_dir():
            return cand
    raise FileNotFoundError(f"train/test_public not found for {category} under {data_root}")
