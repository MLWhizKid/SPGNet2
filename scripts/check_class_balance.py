import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.path_resolver import Layout, print_resolved, resolve_dirs, resolve_split_root


def stats_for_split(data_root: Path, split: str, layout: Layout, values: list[int]):
    split_root = resolve_split_root(data_root, split, layout=layout)
    dirs = resolve_dirs(split_root, layout=layout)
    print(print_resolved(data_root, split, layout=layout))

    mdir = dirs.masks_dir
    masks = sorted(p for p in mdir.glob("*") if p.is_file())
    pix = {v: 0 for v in values}
    has_max = 0
    total = 0

    for p in masks:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        total += 1
        u = set(np.unique(m).tolist())
        if values and values[-1] in u:
            has_max += 1
        for v in values:
            pix[v] += int((m == v).sum())

    s = sum(pix.values())
    frac = {v: (pix[v] / s if s > 0 else 0.0) for v in values}
    print(f"[{split}] n={total} has{values[-1] if values else 'NA'}={has_max}/{max(total,1)} ({has_max/max(total,1):.1%}) pixel_frac={frac}")


def parse_vals(text: str) -> list[int]:
    vals = []
    for x in str(text).split(","):
        x = x.strip()
        if x:
            vals.append(int(x))
    if not vals:
        raise ValueError("--values cannot be empty")
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True, help="dataset-root or split-root")
    ap.add_argument("--split", type=str, default="both", choices=["train", "val", "both"])
    ap.add_argument("--values", type=str, default="0,120,240", help="raw mask values, comma-separated")
    ap.add_argument("--train_name", type=str, default="train")
    ap.add_argument("--val_name", type=str, default="val")
    ap.add_argument("--img_dir", type=str, default="imgs")
    ap.add_argument("--mask_dir", type=str, default="masks")
    ap.add_argument("--lmk_dir", type=str, default="lmks")
    args = ap.parse_args()

    layout = Layout(
        train_name=args.train_name,
        val_name=args.val_name,
        img_dir=args.img_dir,
        mask_dir=args.mask_dir,
        lmk_dir=args.lmk_dir,
    )
    values = parse_vals(args.values)
    splits = [args.split] if args.split in {"train", "val"} else ["train", "val"]

    data_root = Path(args.data_root)
    for sp in splits:
        stats_for_split(data_root, sp, layout=layout, values=values)


if __name__ == "__main__":
    main()
