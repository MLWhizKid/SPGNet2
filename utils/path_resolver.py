from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    train_name: str = "train"
    val_name: str = "val"
    img_dir: str = "imgs"
    mask_dir: str = "masks"
    lmk_dir: str = "lmks"
    lmk_ext: str = ".npy"


@dataclass(frozen=True)
class ResolvedDirs:
    split_root: Path
    images_dir: Path
    masks_dir: Path
    lmks_dir: Path


def _normalize_split(split: str) -> str:
    s = str(split).strip().lower()
    if s in {"train", "tr"}:
        return "train"
    if s in {"val", "valid", "validation"}:
        return "val"
    raise ValueError(f"Unsupported split '{split}', expected train/val")


def detect_root_mode(data_root: Path, layout: Layout = Layout()) -> str:
    root = Path(data_root)
    dataset_root = (root / layout.train_name).exists() and (root / layout.val_name).exists()
    split_root = (root / layout.img_dir).exists() and (root / layout.mask_dir).exists()
    if dataset_root:
        return "dataset_root"
    if split_root:
        return "split_root"
    raise FileNotFoundError(
        "Cannot detect root mode. Expected either:\n"
        f"1) dataset-root with '{layout.train_name}/' and '{layout.val_name}/'\n"
        f"2) split-root with '{layout.img_dir}/' and '{layout.mask_dir}/'\n"
        f"Got: {root}"
    )


def resolve_split_root(data_root: Path, split: str, layout: Layout = Layout()) -> Path:
    root = Path(data_root)
    split_norm = _normalize_split(split)
    mode = detect_root_mode(root, layout)
    if mode == "dataset_root":
        target_name = layout.train_name if split_norm == "train" else layout.val_name
        split_root = root / target_name
        if not split_root.exists():
            raise FileNotFoundError(f"Missing split directory: {split_root}")
        return split_root
    return root


def resolve_dirs(split_root: Path, layout: Layout = Layout()) -> ResolvedDirs:
    root = Path(split_root)
    return ResolvedDirs(
        split_root=root,
        images_dir=root / layout.img_dir,
        masks_dir=root / layout.mask_dir,
        lmks_dir=root / layout.lmk_dir,
    )


def print_resolved(data_root: Path, split: str, layout: Layout = Layout()) -> str:
    split_root = resolve_split_root(data_root, split, layout)
    dirs = resolve_dirs(split_root, layout)
    mode = detect_root_mode(data_root, layout)
    return (
        f"[PathResolver] mode={mode} split={split} "
        f"split_root={dirs.split_root} imgs={dirs.images_dir} "
        f"masks={dirs.masks_dir} lmks={dirs.lmks_dir}"
    )

