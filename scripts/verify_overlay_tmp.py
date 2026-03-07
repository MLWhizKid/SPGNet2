import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.path_resolver import Layout, print_resolved, resolve_dirs, resolve_split_root


IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def find_mask(mask_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = mask_dir / f"{stem}{ext}"
        if p.exists():
            return p
    cands = sorted(mask_dir.glob(stem + ".*"))
    return cands[0] if cands else None


def overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask > 0
    ov = img.copy()
    ov[m, 2] = np.clip(0.6 * ov[m, 2] + 80, 0, 255)
    return ov


def run_split(data_root: Path, split: str, out_dir: Path, layout: Layout, max_samples: int):
    split_root = resolve_split_root(data_root, split, layout=layout)
    dirs = resolve_dirs(split_root, layout=layout)
    print(print_resolved(data_root, split, layout=layout))

    img_dir = dirs.images_dir
    mask_dir = dirs.masks_dir
    imgs = sorted(p for p in img_dir.glob("*") if p.is_file())
    if not imgs:
        print("[WARN] no images in", img_dir)
        return

    n = min(max_samples, len(imgs))
    idxs = random.sample(range(len(imgs)), n)

    for i in idxs:
        img_p = imgs[i]
        msk_p = find_mask(mask_dir, img_p.stem)
        if msk_p is None:
            print("[WARN] mask not found for", split, img_p.name)
            continue

        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)

        if img is None or msk is None:
            print("[WARN] read failed", split, img_p.name)
            continue

        if img.shape[:2] != msk.shape[:2]:
            print("[MISMATCH] size", split, img_p.name, "img", img.shape, "msk", msk.shape)
            continue

        u = np.unique(msk)
        print(split, img_p.name, "mask_unique(head)=", u[:10], "count=", len(u))

        ov = overlay(img, msk)
        panel = np.concatenate([img, ov], axis=1)
        cv2.imwrite(str(out_dir / f"{split}_{img_p.stem}.png"), panel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True, help="dataset-root or split-root")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--split", type=str, default="both", choices=["train", "val", "both"])
    ap.add_argument("--max_samples", type=int, default=8)
    ap.add_argument("--train_name", type=str, default="train")
    ap.add_argument("--val_name", type=str, default="val")
    ap.add_argument("--img_dir", type=str, default="imgs")
    ap.add_argument("--mask_dir", type=str, default="masks")
    ap.add_argument("--lmk_dir", type=str, default="lmks")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layout = Layout(
        train_name=args.train_name,
        val_name=args.val_name,
        img_dir=args.img_dir,
        mask_dir=args.mask_dir,
        lmk_dir=args.lmk_dir,
    )

    splits = [args.split] if args.split in {"train", "val"} else ["train", "val"]
    for sp in splits:
        run_split(data_root, sp, out_dir, layout=layout, max_samples=max(int(args.max_samples), 1))

    print("Saved overlays to:", out_dir)


if __name__ == "__main__":
    main()
