from pathlib import Path
import numpy as np
import cv2

root = Path(r"d:\Courseworks\SPGNet2\_tmp\pitsurg_fold1_xlsx_smoke_run_repro")
vals = [0,120,240]

def stats(split):
    mdir = root/split/"masks"
    masks = sorted(mdir.glob("*"))
    pix = {v:0 for v in vals}
    has240 = 0
    total = 0
    for p in masks:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None: 
            continue
        total += 1
        u = set(np.unique(m).tolist())
        if 240 in u: has240 += 1
        for v in vals:
            pix[v] += int((m==v).sum())
    s = sum(pix.values())
    frac = {v: (pix[v]/s if s>0 else 0) for v in vals}
    print(f"[{split}] n={total}  has240={has240}/{total} ({has240/max(total,1):.1%})  pixel_frac={frac}")

stats("train")
stats("val")
