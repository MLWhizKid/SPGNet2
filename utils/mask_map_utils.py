from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_mask_map(mask_map_text: str) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for pair in str(mask_map_text).split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            raise ValueError(f"Invalid mask_map entry '{pair}', expected src:dst")
        src, dst = pair.split(":", 1)
        mapping[int(src.strip())] = int(dst.strip())
    if not mapping:
        raise ValueError("mask_map cannot be empty")
    return mapping


def _iter_mask_files(mask_dir: Path) -> list[Path]:
    paths = []
    for p in sorted(Path(mask_dir).glob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            paths.append(p)
    return paths


def collect_raw_unique(mask_dir: Path, sample_n: int = 20) -> tuple[list[int], int]:
    mask_files = _iter_mask_files(mask_dir)
    if not mask_files:
        raise FileNotFoundError(f"No mask files found under {mask_dir}")
    n_take = min(max(int(sample_n), 1), len(mask_files))
    uniq = set()
    for p in mask_files[:n_take]:
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        uniq.update(int(v) for v in np.unique(arr).tolist())
    return sorted(uniq), n_take


def infer_mask_map(mask_dir: Path, n_classes: int, sample_n: int = 20) -> tuple[dict[int, int], list[int], int]:
    raw_unique, n_take = collect_raw_unique(mask_dir, sample_n=sample_n)
    if len(raw_unique) != int(n_classes):
        raise ValueError(
            f"mask_map auto inference failed: found raw unique values {raw_unique} "
            f"from {n_take} masks under {mask_dir}, but n_classes={n_classes}. "
            "Please pass --mask_map explicitly."
        )
    mapping = {raw: idx for idx, raw in enumerate(raw_unique)}
    return mapping, raw_unique, n_take


def resolve_mask_map(
    mask_map_text: str,
    mask_dir: Path,
    n_classes: int,
    sample_n: int = 20,
) -> tuple[dict[int, int], list[int], int]:
    text = str(mask_map_text).strip().lower()
    if text == "auto":
        return infer_mask_map(mask_dir=mask_dir, n_classes=n_classes, sample_n=sample_n)
    mapping = parse_mask_map(mask_map_text)
    raw_unique, n_take = collect_raw_unique(mask_dir=mask_dir, sample_n=sample_n)
    return mapping, raw_unique, n_take

