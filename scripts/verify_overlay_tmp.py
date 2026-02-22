import random
from pathlib import Path
import numpy as np
import cv2

root = Path(r"d:\Courseworks\SPGNet2\_tmp\pitsurg_fold1_xlsx_smoke_run_repro")
out  = Path(r"d:\Courseworks\SPGNet2\_tmp\pitsurg_check_vis")
out.mkdir(parents=True, exist_ok=True)

def find_mask(mask_dir: Path, stem: str) -> Path | None:
    # prefer png, else any extension
    p = mask_dir / f"{stem}.png"
    if p.exists():
        return p
    cands = sorted(mask_dir.glob(stem + ".*"))
    return cands[0] if cands else None

def overlay(img, mask):
    m = (mask > 0)
    ov = img.copy()
    ov[m, 2] = np.clip(0.6 * ov[m, 2] + 80, 0, 255)  # red-ish overlay
    return ov

for split in ["train", "val"]:
    img_dir  = root / split / "imgs"
    mask_dir = root / split / "masks"
    imgs = sorted(img_dir.glob("*"))
    if not imgs:
        print("[WARN] no images in", img_dir)
        continue

    n = min(8, len(imgs))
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
        cv2.imwrite(str(out / f"{split}_{img_p.stem}.png"), panel)

print("Saved overlays to:", out)
