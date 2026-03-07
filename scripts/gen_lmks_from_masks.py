import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.path_resolver import Layout, print_resolved, resolve_dirs, resolve_split_root


def sample_points_from_mask(mask: np.ndarray, n_points: int) -> np.ndarray:
    fg = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((n_points, 2), dtype=np.float32)

    pts = np.concatenate([c.reshape(-1, 2) for c in contours], axis=0)
    if pts.shape[0] == 0:
        return np.zeros((n_points, 2), dtype=np.float32)

    if pts.shape[0] >= n_points:
        idx = np.linspace(0, pts.shape[0] - 1, n_points).astype(int)
        sel = pts[idx]
    else:
        rep = np.random.choice(pts.shape[0], size=n_points, replace=True)
        sel = pts[rep]

    return sel.astype(np.float32)


def _normalize_ext(ext: str) -> str:
    s = str(ext).strip()
    if not s:
        return ".npy"
    if not s.startswith("."):
        s = "." + s
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True, help="dataset-root or split-root")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val"])
    ap.add_argument("--n_points", type=int, default=128)
    ap.add_argument("--train_name", type=str, default="train")
    ap.add_argument("--val_name", type=str, default="val")
    ap.add_argument("--img_dir", type=str, default="imgs")
    ap.add_argument("--mask_dir", type=str, default="masks")
    ap.add_argument("--lmk_dir", type=str, default="lmks")
    ap.add_argument("--lmk_ext", type=str, default=".npy")
    args = ap.parse_args()

    layout = Layout(
        train_name=args.train_name,
        val_name=args.val_name,
        img_dir=args.img_dir,
        mask_dir=args.mask_dir,
        lmk_dir=args.lmk_dir,
        lmk_ext=_normalize_ext(args.lmk_ext),
    )
    data_root = Path(args.data_root)
    split_root = resolve_split_root(data_root, args.split, layout=layout)
    dirs = resolve_dirs(split_root, layout=layout)
    print(print_resolved(data_root, args.split, layout=layout))

    mask_dir = dirs.masks_dir
    out_dir = dirs.lmks_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ext = _normalize_ext(layout.lmk_ext)

    masks = sorted(p for p in mask_dir.glob("*") if p.is_file())
    if not masks:
        raise FileNotFoundError(f"No masks found under {mask_dir}")

    n_ok = 0
    for p in masks:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        h, w = m.shape[:2]
        pts = sample_points_from_mask(m, args.n_points)
        pts[:, 0] = pts[:, 0] / max(w - 1, 1)
        pts[:, 1] = pts[:, 1] / max(h - 1, 1)
        out_path = out_dir / f"{p.stem}{out_ext}"
        with out_path.open("wb") as f:
            np.save(f, pts)
        n_ok += 1

    print(f"Generated landmarks: {n_ok}")
    ex = next(out_dir.glob(f"*{out_ext}"))
    arr = np.load(str(ex))
    print("Example:", ex.name, "shape=", arr.shape, "min=", float(arr.min()), "max=", float(arr.max()))


if __name__ == "__main__":
    main()
