import argparse
from pathlib import Path
import numpy as np
import cv2

def sample_points_from_mask(mask: np.ndarray, n_points: int) -> np.ndarray:
    # union foreground
    fg = (mask > 0).astype(np.uint8) * 255
    # find contours
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((n_points, 2), dtype=np.float32)

    pts = np.concatenate([c.reshape(-1, 2) for c in contours], axis=0)  # (K,2) in (x,y)
    if pts.shape[0] == 0:
        return np.zeros((n_points, 2), dtype=np.float32)

    # sample with replacement if needed
    if pts.shape[0] >= n_points:
        idx = np.linspace(0, pts.shape[0] - 1, n_points).astype(int)
        sel = pts[idx]
    else:
        rep = np.random.choice(pts.shape[0], size=n_points, replace=True)
        sel = pts[rep]

    return sel.astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True, help="folder containing imgs/ and masks/")
    ap.add_argument("--n_points", type=int, default=128)
    args = ap.parse_args()

    root = Path(args.data_root)
    mask_dir = root / "masks"
    out_dir = root / "lmks"
    out_dir.mkdir(parents=True, exist_ok=True)

    masks = sorted(mask_dir.glob("*"))
    if not masks:
        raise FileNotFoundError(f"No masks found under {mask_dir}")

    n_ok = 0
    for p in masks:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        H, W = m.shape[:2]
        pts = sample_points_from_mask(m, args.n_points)  # (N,2) x,y in pixels
        # normalize to [0,1]
        pts[:, 0] = pts[:, 0] / max(W - 1, 1)
        pts[:, 1] = pts[:, 1] / max(H - 1, 1)
        np.save(out_dir / f"{p.stem}.npy", pts)
        n_ok += 1

    print(f"Generated landmarks: {n_ok}")
    # quick sanity print
    ex = next(out_dir.glob('*.npy'))
    arr = np.load(ex)
    print("Example:", ex.name, "shape=", arr.shape, "min=", arr.min(), "max=", arr.max())

if __name__ == "__main__":
    main()
