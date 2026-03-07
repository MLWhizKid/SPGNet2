from __future__ import annotations

from pathlib import Path

import numpy as np

from utils.read_write_pts import read_pts_file


def _ensure_ext(ext: str) -> str:
    s = str(ext).strip()
    if not s:
        return ".npy"
    if not s.startswith("."):
        s = "." + s
    return s


def resolve_landmark_path(stem: str, lmks_dir: Path, lmk_format: str = "auto", lmk_ext: str = ".npy") -> Path:
    fmt = str(lmk_format).strip().lower()
    lmks_dir = Path(lmks_dir)
    ext = _ensure_ext(lmk_ext)

    npy_candidates = [lmks_dir / f"{stem}{ext}", lmks_dir / f"{stem}.npy"]
    pts_candidates = [lmks_dir / f"{stem}_lmk.pts", lmks_dir / f"{stem}.pts"]

    candidates: list[Path]
    if fmt == "npy":
        candidates = npy_candidates
    elif fmt == "pts":
        candidates = pts_candidates
    elif fmt == "auto":
        candidates = npy_candidates + pts_candidates
    else:
        raise ValueError(f"Unsupported landmark format '{lmk_format}', expected auto/npy/pts")

    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Missing landmark for stem='{stem}' under {lmks_dir}. "
        f"Tried: {[str(c) for c in candidates]}"
    )


def _read_npy(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Landmark must be Nx2, got {arr.shape} from {path}")
    return arr


def _read_pts_normalized(path: Path) -> np.ndarray:
    points, _, width, height = read_pts_file(str(path))
    width = float(width)
    height = float(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid pts width/height in {path}: width={width}, height={height}")
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"PTS landmark must be Nx2, got {arr.shape} from {path}")
    arr[:, 0] = arr[:, 0] / width
    arr[:, 1] = arr[:, 1] / height
    return arr


def read_landmark(stem: str, lmks_dir: Path, lmk_format: str = "auto", lmk_ext: str = ".npy") -> tuple[np.ndarray, Path]:
    path = resolve_landmark_path(stem=stem, lmks_dir=lmks_dir, lmk_format=lmk_format, lmk_ext=lmk_ext)
    if path.suffix.lower() == ".npy":
        arr = _read_npy(path)
    elif path.suffix.lower() == ".pts":
        arr = _read_pts_normalized(path)
    else:
        raise ValueError(f"Unsupported landmark extension '{path.suffix}' at {path}")
    return arr, path

