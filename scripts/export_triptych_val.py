import argparse, random, csv
import sys
from pathlib import Path

import numpy as np
import cv2
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.mask_map_utils import resolve_mask_map
from utils.path_resolver import Layout, print_resolved, resolve_dirs, resolve_split_root

def map_mask_raw_to_mapped(msk_raw: np.ndarray, mp: dict):
    # msk_raw: grayscale raw values (e.g., 0/120/240)
    if not mp:
        return msk_raw.astype(np.int64)
    out = np.zeros_like(msk_raw, dtype=np.int64)
    for raw, mid in mp.items():
        out[msk_raw == raw] = mid
    return out

def dice_for_class(pred, gt, c: int):
    p = (pred == c)
    g = (gt == c)
    inter = np.logical_and(p,g).sum()
    den = p.sum() + g.sum()
    return float((2.0*inter + 1e-8) / (den + 1e-8))

def hmean(d1, d2):
    return float((2*d1*d2) / (d1 + d2 + 1e-8))

def find_logits(output):
    # SPGNet sometimes returns tuple/list; pick first 4D tensor as logits
    if torch.is_tensor(output):
        return output
    if isinstance(output, (list, tuple)):
        for t in output:
            if torch.is_tensor(t) and t.dim() == 4:
                return t
    if isinstance(output, dict):
        for _, t in output.items():
            if torch.is_tensor(t) and t.dim() == 4:
                return t
    raise RuntimeError("Cannot find logits tensor in model output.")

def build_model(in_channels, n_classes, img_size, number_point):
    from fusion_net.net import SPGNet
    # try common kw names
    tries = [
        dict(in_channels=in_channels, n_classes=n_classes, img_size=img_size, number_point=number_point),
        dict(in_channels=in_channels, n_classes=n_classes, img_size=img_size, num_points=number_point),
        dict(n_channels=in_channels, n_classes=n_classes, img_size=img_size, number_point=number_point),
        dict(n_channels=in_channels, n_classes=n_classes, img_size=img_size, num_points=number_point),
    ]
    last_err = None
    for kw in tries:
        try:
            return SPGNet(**kw)
        except Exception as e:
            last_err = e
    raise last_err

def colorize_mask(mask_mapped: np.ndarray):
    # 0=bg, 1=class1, 2=class2
    h,w = mask_mapped.shape
    col = np.zeros((h,w,3), dtype=np.uint8)
    col[mask_mapped==1] = (255, 120, 0)   # orange
    col[mask_mapped==2] = (0, 220, 0)     # green
    return col

def overlay_pred(img_rgb: np.ndarray, pred_mapped: np.ndarray, alpha=0.45):
    col = colorize_mask(pred_mapped)
    ov = img_rgb.copy()
    m = (pred_mapped > 0)
    ov[m] = (ov[m].astype(np.float32)*(1-alpha) + col[m].astype(np.float32)*alpha).astype(np.uint8)
    # draw contours for clarity
    for c, color in [(1,(0,120,255)), (2,(255,255,0))]:
        cc = (pred_mapped==c).astype(np.uint8)*255
        cnts,_ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, color, 2)
    return ov

def read_img_rgb(p: Path, img_size: int):
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    bgr = cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def read_mask_gray(p: Path, img_size: int):
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    m = cv2.resize(m, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    return m

def load_ckpt(path: Path):
    obj = torch.load(str(path), map_location="cpu")
    if isinstance(obj, dict):
        for k in ["model_state", "model_state_dict", "state_dict"]:
            if k in obj and isinstance(obj[k], dict):
                return obj[k], obj
        # maybe it's already a state_dict
        return obj, obj
    raise RuntimeError(f"Unexpected ckpt type: {type(obj)}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="dataset-root or split-root")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mask_map", default="auto", help="mapping like 0:0,120:1,240:2 or auto")
    ap.add_argument("--mask_auto_samples", type=int, default=20)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--in_channels", type=int, default=3)
    ap.add_argument("--n_classes", type=int, default=3)
    ap.add_argument("--number_point", type=int, default=128)
    ap.add_argument("--num_best", type=int, default=4)
    ap.add_argument("--num_worst", type=int, default=4)
    ap.add_argument("--num_rand", type=int, default=4)
    ap.add_argument("--train_name", type=str, default="train")
    ap.add_argument("--val_name", type=str, default="val")
    ap.add_argument("--img_dir", type=str, default="imgs")
    ap.add_argument("--mask_dir", type=str, default="masks")
    ap.add_argument("--lmk_dir", type=str, default="lmks")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    layout = Layout(
        train_name=args.train_name,
        val_name=args.val_name,
        img_dir=args.img_dir,
        mask_dir=args.mask_dir,
        lmk_dir=args.lmk_dir,
    )
    split_root = resolve_split_root(Path(args.data_root), args.split, layout=layout)
    dirs = resolve_dirs(split_root, layout=layout)
    print(print_resolved(Path(args.data_root), args.split, layout=layout))
    img_dir = dirs.images_dir
    msk_dir = dirs.masks_dir
    assert img_dir.exists(), f"Missing: {img_dir}"
    assert msk_dir.exists(), f"Missing: {msk_dir}"
    mp, raw_unique, n_auto = resolve_mask_map(
        args.mask_map,
        msk_dir,
        n_classes=args.n_classes,
        sample_n=int(args.mask_auto_samples),
    )
    map_src = "auto" if str(args.mask_map).strip().lower() == "auto" else "explicit"
    print(f"[mask_map] source={map_src} sampled_masks={n_auto} raw_unique={raw_unique} mapping={mp}")

    # collect ids by images
    imgs = sorted([p for p in img_dir.glob("*") if p.is_file()])
    if len(imgs) == 0:
        raise RuntimeError(f"No images in {img_dir}")

    # build model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(args.in_channels, args.n_classes, args.img_size, args.number_point).to(device)
    state, meta = load_ckpt(Path(args.ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Load] missing={len(missing)} unexpected={len(unexpected)} device={device}")
    model.eval()

    rows = []
    with torch.no_grad():
        for img_p in imgs:
            stem = img_p.stem
            # try common mask ext
            cand = [msk_dir/(stem+e) for e in [".png",".jpg",".jpeg",".bmp"]]
            msk_p = next((c for c in cand if c.exists()), None)
            if msk_p is None:
                continue

            img = read_img_rgb(img_p, args.img_size)
            msk_raw = read_mask_gray(msk_p, args.img_size)
            if img is None or msk_raw is None:
                continue

            gt = map_mask_raw_to_mapped(msk_raw, mp)

            x = (img.astype(np.float32)/255.0)
            x = torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(device)

            out = model(x)
            logits = find_logits(out)
            pred = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.int64)

            d1 = dice_for_class(pred, gt, 1)
            d2 = dice_for_class(pred, gt, 2)
            hm = hmean(d1,d2)

            rows.append(dict(id=stem, img=str(img_p), mask=str(msk_p), d1=d1, d2=d2, hmean=hm))

    if len(rows) == 0:
        raise RuntimeError("No valid (img,mask) pairs found.")

    # sort and pick
    rows_sorted = sorted(rows, key=lambda r: r["hmean"], reverse=True)
    best = rows_sorted[:args.num_best]
    worst = list(reversed(rows_sorted[-args.num_worst:]))
    mid = rows_sorted[len(rows_sorted)//2]
    rand_pool = rows_sorted[args.num_best:-args.num_worst] if len(rows_sorted) > (args.num_best+args.num_worst) else rows_sorted
    rand = random.sample(rand_pool, k=min(args.num_rand, len(rand_pool)))

    picks = [("best", r) for r in best] + [("worst", r) for r in worst] + [("rand", r) for r in rand] + [("median", mid)]

    # export
    for tag, r in picks:
        img = read_img_rgb(Path(r["img"]), args.img_size)
        msk_raw = read_mask_gray(Path(r["mask"]), args.img_size)
        gt = map_mask_raw_to_mapped(msk_raw, mp)

        # run pred again for consistent viz
        x = (img.astype(np.float32)/255.0)
        x = torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x)
            logits = find_logits(out)
            pred = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.int64)

        ov = overlay_pred(img, pred, alpha=0.45)
        gt_col = colorize_mask(gt)

        panel = np.concatenate([img, ov, gt_col], axis=1)  # RGB
        # save as BGR for cv2
        bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
        fn = f"{tag}_{r['id']}_h{r['hmean']:.3f}_d1{r['d1']:.3f}_d2{r['d2']:.3f}.png"
        cv2.imwrite(str(out_dir / fn), bgr)

    # write csv summary
    csv_path = out_dir / "val_per_image_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id","d1","d2","hmean","img","mask"])
        w.writeheader()
        for r in rows_sorted:
            w.writerow(r)

    # print overall
    d1m = np.mean([r["d1"] for r in rows_sorted])
    d2m = np.mean([r["d2"] for r in rows_sorted])
    hmm = np.mean([r["hmean"] for r in rows_sorted])
    print(f"[VAL mean] d1={d1m:.4f} d2={d2m:.4f} hmean={hmm:.4f}  n={len(rows_sorted)}")
    print(f"[TOP]  {rows_sorted[0]['id']} h={rows_sorted[0]['hmean']:.4f} d1={rows_sorted[0]['d1']:.4f} d2={rows_sorted[0]['d2']:.4f}")
    print(f"[MID]  {mid['id']} h={mid['hmean']:.4f} d1={mid['d1']:.4f} d2={mid['d2']:.4f}")
    print(f"[WORST]{rows_sorted[-1]['id']} h={rows_sorted[-1]['hmean']:.4f} d1={rows_sorted[-1]['d1']:.4f} d2={rows_sorted[-1]['d2']:.4f}")
    print("Saved triptychs to:", out_dir)

if __name__ == "__main__":
    main()
