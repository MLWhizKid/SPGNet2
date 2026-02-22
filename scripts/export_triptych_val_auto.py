import argparse, random, csv, inspect
from pathlib import Path

import numpy as np
import cv2
import torch

def parse_mask_map(s: str):
    mp = {}
    if not s:
        return mp
    for item in s.split(","):
        k,v = item.split(":")
        mp[int(k.strip())] = int(v.strip())
    return mp

def map_mask_raw_to_mapped(msk_raw: np.ndarray, mp: dict):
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
    raise RuntimeError("Cannot find logits tensor (4D) in model output.")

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

def colorize_mask(mask_mapped: np.ndarray):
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
    for c, color in [(1,(0,120,255)), (2,(255,255,0))]:
        cc = (pred_mapped==c).astype(np.uint8)*255
        cnts,_ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, color, 2)
    return ov

def load_ckpt(path: Path):
    obj = torch.load(str(path), map_location="cpu")
    sd = obj.get("model_state", obj) if isinstance(obj, dict) else obj
    if not isinstance(sd, dict):
        raise RuntimeError(f"Unexpected ckpt content type: {type(sd)}")
    return sd, obj

def infer_cfg_from_ckpt(sd: dict, fallback_points: int):
    # segmentation out channels
    seg_key = "decoder.final_seg.weight"
    if seg_key not in sd:
        raise RuntimeError(f"Checkpoint missing key: {seg_key}")
    seg_out = int(sd[seg_key].shape[0])

    # shape cluster head out channels
    shape_key = "extrator_classification.fc.weight"
    shape_k = int(sd[shape_key].shape[0]) if shape_key in sd else 1

    # infer number of contour points (best-effort)
    n_points = None
    for k, v in sd.items():
        if "position_embedding" in k and torch.is_tensor(v) and v.dim() == 3:
            n_points = int(v.shape[1])
            break
    if n_points is None:
        tail_key = "shapenet._model.shapenet_tail.4.weight"
        if tail_key in sd and torch.is_tensor(sd[tail_key]) and sd[tail_key].dim() == 4:
            # heuristic: often tail_out == n_points/4
            n_points = int(sd[tail_key].shape[0] * 4)
    if n_points is None:
        n_points = int(fallback_points)

    return seg_out, shape_k, n_points

def build_spgnet_best_match(sd_ckpt: dict, in_channels: int, img_size: int, seg_out: int, shape_k: int, n_points_guess: int):
    from fusion_net.net import SPGNet

    sig = inspect.signature(SPGNet.__init__)
    pnames = set(sig.parameters.keys())
    pnames.discard("self")

    def pick(cands):
        for c in cands:
            if c in pnames:
                return c
        return None

    in_name  = pick(["in_channels","n_channels","input_channels","channels"])
    size_name= pick(["img_size","image_size","size"])
    pts_name = pick(["number_point","number_points","num_points","n_points","n_point"])

    seg_param_cands   = [n for n in ["num_classes","seg_classes","n_seg_classes","num_labels","nlabels","classes"] if n in pnames]
    shape_param_cands = [n for n in ["shape_nclasses","shape_classes","num_clusters","n_clusters","k","fixed_k"] if n in pnames]

    # ambiguous but commonly present
    if "n_classes" in pnames:
        seg_param_cands.append("n_classes")
        shape_param_cands.append("n_classes")

    # try multiple possible n_points values (cheap search)
    pts_try = []
    for v in [n_points_guess, 128, 64, 32, 24]:
        if v not in pts_try and v is not None:
            pts_try.append(int(v))

    # keys we care most about matching
    keys_critical = [
        "decoder.final_seg.weight","decoder.final_seg.bias",
        "extrator_classification.fc.weight","extrator_classification.fc.bias",
        "shapenet._model.shapenet_tail.4.weight","shapenet._model.shapenet_tail.4.bias",
        "shapenet._out_layer._indices_shape_params",
    ]

    def score_model(m):
        msd = m.state_dict()
        score = 0
        for k in keys_critical:
            if k in sd_ckpt and k in msd:
                if sd_ckpt[k].shape != msd[k].shape:
                    # heavily penalize seg head mismatch
                    score += 1000 if "final_seg" in k else 10
        return score

    best = None

    # generate candidates
    for pts in (pts_try if pts_name else [None]):
        for seg_p in (seg_param_cands if seg_param_cands else [None]):
            for shape_p in (shape_param_cands if shape_param_cands else [None]):
                base = {}
                if in_name:   base[in_name]   = in_channels
                if size_name: base[size_name] = img_size
                if pts_name:  base[pts_name]  = pts

                # case 1: seg and shape use different params
                kw = dict(base)
                if seg_p and seg_p != shape_p:
                    kw[seg_p] = seg_out
                if shape_p and shape_p != seg_p:
                    kw[shape_p] = shape_k

                # case 2: ambiguous param same -> try seg_out OR shape_k
                cand_list = []
                if seg_p and shape_p and seg_p == shape_p:
                    kw1 = dict(base); kw1[seg_p] = seg_out
                    kw2 = dict(base); kw2[seg_p] = shape_k
                    cand_list = [kw1, kw2]
                else:
                    cand_list = [kw]

                for ckw in cand_list:
                    # remove None entries
                    ckw = {k:v for k,v in ckw.items() if v is not None}
                    try:
                        m = SPGNet(**ckw)
                    except Exception:
                        continue
                    sc = score_model(m)
                    if best is None or sc < best[0]:
                        best = (sc, m, ckw)

                        # perfect match early stop
                        if sc == 0:
                            return best[1], best[2], best[0]

    if best is None:
        raise RuntimeError("Failed to instantiate SPGNet with any candidate kwargs. Print SPGNet signature and adjust candidates.")
    return best[1], best[2], best[0]

def load_forgiving(model, sd_ckpt: dict):
    msd = model.state_dict()
    filtered = {}
    skipped = []
    for k,v in sd_ckpt.items():
        if k in msd and msd[k].shape == v.shape:
            filtered[k] = v
        elif k in msd:
            skipped.append(k)

    missing, unexpected = model.load_state_dict(filtered, strict=False)

    # ensure seg head loaded, otherwise visualization is meaningless
    if "decoder.final_seg.weight" in sd_ckpt and "decoder.final_seg.weight" not in filtered:
        raise RuntimeError("Segmentation head did NOT match; cannot load decoder.final_seg.*. Need correct constructor args.")
    return filtered, skipped, missing, unexpected

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help=".../val OR root containing val/")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mask_map", default="0:0,120:1,240:2")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--in_channels", type=int, default=3)
    ap.add_argument("--number_point", type=int, default=128)  # fallback only
    ap.add_argument("--num_best", type=int, default=4)
    ap.add_argument("--num_worst", type=int, default=4)
    ap.add_argument("--num_rand", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    mp = parse_mask_map(args.mask_map)

    root = Path(args.data_root)
    val_root = root if (root / "imgs").exists() else (root / "val")
    img_dir = val_root / "imgs"
    msk_dir = val_root / "masks"
    assert img_dir.exists(), f"Missing: {img_dir}"
    assert msk_dir.exists(), f"Missing: {msk_dir}"

    imgs = sorted([p for p in img_dir.glob("*") if p.is_file()])
    if len(imgs) == 0:
        raise RuntimeError(f"No images in {img_dir}")

    sd_ckpt, meta = load_ckpt(Path(args.ckpt))
    seg_out, shape_k, n_points = infer_cfg_from_ckpt(sd_ckpt, args.number_point)
    print(f"[Infer] seg_out={seg_out} shape_k={shape_k} n_points_guess={n_points}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, used_kwargs, score = build_spgnet_best_match(sd_ckpt, args.in_channels, args.img_size, seg_out, shape_k, n_points)
    model = model.to(device).eval()
    print(f"[Build] used_kwargs={used_kwargs} match_score={score} device={device}")

    filtered, skipped, missing, unexpected = load_forgiving(model, sd_ckpt)
    print(f"[Load] loaded={len(filtered)} skipped_shape_mismatch={len(skipped)} missing={len(missing)} unexpected={len(unexpected)}")
    if skipped:
        print("[Load] first skipped:", skipped[:10])

    rows = []
    with torch.no_grad():
        for img_p in imgs:
            stem = img_p.stem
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

    rows_sorted = sorted(rows, key=lambda r: r["hmean"], reverse=True)
    best = rows_sorted[:args.num_best]
    worst = list(reversed(rows_sorted[-args.num_worst:]))
    mid = rows_sorted[len(rows_sorted)//2]
    rand_pool = rows_sorted[args.num_best:-args.num_worst] if len(rows_sorted) > (args.num_best+args.num_worst) else rows_sorted
    rand = random.sample(rand_pool, k=min(args.num_rand, len(rand_pool)))

    picks = [("best", r) for r in best] + [("worst", r) for r in worst] + [("rand", r) for r in rand] + [("median", mid)]

    for tag, r in picks:
        img = read_img_rgb(Path(r["img"]), args.img_size)
        msk_raw = read_mask_gray(Path(r["mask"]), args.img_size)
        gt = map_mask_raw_to_mapped(msk_raw, mp)

        x = (img.astype(np.float32)/255.0)
        x = torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x)
            logits = find_logits(out)
            pred = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.int64)

        ov = overlay_pred(img, pred, alpha=0.45)
        gt_col = colorize_mask(gt)

        panel = np.concatenate([img, ov, gt_col], axis=1)  # RGB
        bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
        fn = f"{tag}_{r['id']}_h{r['hmean']:.3f}_d1{r['d1']:.3f}_d2{r['d2']:.3f}.png"
        cv2.imwrite(str(out_dir / fn), bgr)

    csv_path = out_dir / "val_per_image_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id","d1","d2","hmean","img","mask"])
        w.writeheader()
        for r in rows_sorted:
            w.writerow(r)

    d1m = np.mean([r["d1"] for r in rows_sorted])
    d2m = np.mean([r["d2"] for r in rows_sorted])
    hmm = np.mean([r["hmean"] for r in rows_sorted])
    print(f"[VAL mean] d1={d1m:.4f} d2={d2m:.4f} hmean={hmm:.4f} n={len(rows_sorted)}")
    print(f"[TOP]  {rows_sorted[0]['id']} h={rows_sorted[0]['hmean']:.4f} d1={rows_sorted[0]['d1']:.4f} d2={rows_sorted[0]['d2']:.4f}")
    print(f"[MID]  {mid['id']} h={mid['hmean']:.4f} d1={mid['d1']:.4f} d2={mid['d2']:.4f}")
    print(f"[WORST]{rows_sorted[-1]['id']} h={rows_sorted[-1]['hmean']:.4f} d1={rows_sorted[-1]['d1']:.4f} d2={rows_sorted[-1]['d2']:.4f}")
    print("Saved triptychs to:", out_dir)

if __name__ == "__main__":
    main()
