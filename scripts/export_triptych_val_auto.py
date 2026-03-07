import argparse, random, csv, inspect, os
from pathlib import Path

import numpy as np
import cv2
import torch
import itertools
import torch.nn as nn
import sys
import types

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.mask_map_utils import resolve_mask_map
from utils.path_resolver import Layout, print_resolved, resolve_dirs, resolve_split_root

def _patch_wandb_core_path_for_windows(wandb, out_dir: Path):
    if os.name != "nt":
        return None
    try:
        core_path = Path(str(wandb.util.get_core_path()))
    except Exception:
        return None
    if not core_path.exists():
        return None

    target = core_path
    if core_path.suffix.lower() != ".exe":
        preferred = core_path.with_suffix(".exe")
        candidates = [preferred, out_dir / "wandb-core.exe"]
        target = None
        for dst in candidates:
            try:
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(core_path.read_bytes())
                target = dst
                break
            except Exception:
                continue
        if target is None:
            return None

    patched = str(target)
    try:
        wandb.util.get_core_path = (lambda p=patched: p)
    except Exception:
        pass
    try:
        from wandb.sdk.lib.service import service_process as _wb_service_process  # type: ignore
        _wb_service_process.get_core_path = (lambda p=patched: p)
    except Exception:
        pass
    return patched


def init_wandb_run(args, out_dir: Path, extra_config: dict):
    if not bool(int(args.use_wandb)):
        return None, None
    try:
        import wandb  # type: ignore
    except Exception as e:
        raise ImportError("W&B is enabled but 'wandb' is not installed. Install with: pip install wandb") from e

    if not hasattr(wandb, "init"):
        wb_file = getattr(wandb, "__file__", None)
        wb_path = str(wb_file) if wb_file is not None else "<namespace/no __file__>"
        hint = (
            "Imported module 'wandb' is not the official SDK "
            f"(module_path={wb_path}). "
            "This often happens when the current env has no wandb package and the local './wandb' run folder "
            "is imported as a namespace package. "
            "Fix in current env:\n"
            "  python -m pip install -U wandb\n"
            "  python -m wandb login"
        )
        raise ImportError(hint)

    tags = [t.strip() for t in str(args.wandb_tags).split(",") if t.strip()]
    run_name = str(args.wandb_name).strip() or out_dir.name
    wb_kwargs = {
        "project": args.wandb_project,
        "name": run_name,
        "mode": args.wandb_mode,
        "config": extra_config,
        "tags": tags,
        "job_type": "export",
    }
    entity = str(args.wandb_entity).strip()
    if entity:
        wb_kwargs["entity"] = entity

    patched_core = _patch_wandb_core_path_for_windows(wandb, out_dir=out_dir)
    if patched_core:
        print(f"W&B core path patched for Windows: {patched_core}")
    print("W&B export will reuse existing local credentials if already logged in (no relogin needed).")
    run = wandb.init(**wb_kwargs)
    return run, wandb


def _is_wandb_auth_error(err: Exception) -> bool:
    msg = str(err).lower()
    return (
        ("401" in msg)
        or ("permission_error" in msg)
        or ("not logged in" in msg)
        or ("unauthorized" in msg)
        or ("api key" in msg)
    )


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

def ensure_delira_stub():
    try:
        from delira.models import AbstractPyTorchNetwork  # noqa: F401
        return
    except Exception:
        pass

    if "delira.models" in sys.modules:
        return

    delira_mod = types.ModuleType("delira")
    models_mod = types.ModuleType("delira.models")

    class AbstractPyTorchNetwork(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    models_mod.AbstractPyTorchNetwork = AbstractPyTorchNetwork
    delira_mod.models = models_mod
    sys.modules["delira"] = delira_mod
    sys.modules["delira.models"] = models_mod
    print("[Compat] delira not found; using local stub for delira.models.AbstractPyTorchNetwork")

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

def _namespace_or_dict_to_dict(x):
    if x is None:
        return {}
    if isinstance(x, dict):
        return dict(x)
    if hasattr(x, "__dict__"):
        return dict(vars(x))
    return {}

def print_ckpt_key_shapes(sd: dict):
    keys = [
        "decoder.final_seg.weight",
        "decoder.final_seg.bias",
        "extrator_classification.fc.weight",
        "extrator_classification.fc.bias",
        "shapenet._model.shapenet_tail.4.weight",
        "shapenet._model.shapenet_tail.4.bias",
        "shapenet._out_layer._indices_shape_params",
    ]
    print("[CKPT Shapes]")
    for k in keys:
        if k in sd and torch.is_tensor(sd[k]):
            print(f"  - {k}: {tuple(sd[k].shape)}")
        else:
            print(f"  - {k}: <missing>")

def infer_n_evecs_from_ckpt(sd: dict, default_n_evecs: int = 28):
    tail_key = "shapenet._model.shapenet_tail.4.weight"
    if tail_key in sd and torch.is_tensor(sd[tail_key]) and sd[tail_key].dim() >= 1:
        tail_out = int(sd[tail_key].shape[0])
        if tail_out >= 4:
            return int(tail_out - 4)
    idx_key = "shapenet._out_layer._indices_shape_params"
    if idx_key in sd and torch.is_tensor(sd[idx_key]):
        return int(sd[idx_key].numel())
    return int(default_n_evecs)

def make_dummy_shape_prior(n_evecs: int, n_points: int, shape_k: int):
    n_evecs = max(int(n_evecs), 1)
    n_points = max(int(n_points), 4)
    shape_k = max(int(shape_k), 1)
    prior = np.zeros((n_evecs, n_points, 2, shape_k), dtype=np.float32)
    t = np.linspace(0, 2 * np.pi, n_points, endpoint=False, dtype=np.float32)
    circle = np.stack([(np.cos(t) + 1.0) / 2.0, (np.sin(t) + 1.0) / 2.0], axis=1)  # [N,2]
    prior[0] = circle[:, :, None]
    return torch.from_numpy(prior)

def print_spgnet_signature_and_controls():
    ensure_delira_stub()
    from fusion_net.net import SPGNet

    sig = inspect.signature(SPGNet.__init__)
    print(f"[SPGNet.__init__] {sig}")
    src = inspect.getsource(SPGNet.__init__)
    if "Decoder(" in src and "num_classes=2" in src:
        seg_ctrl = "decoder final_seg output is hard-coded to 2 via Decoder(..., num_classes=2)"
    else:
        seg_ctrl = "decoder final_seg output appears constructor-controlled"
    if "resnet18(num_classes = shape_nclasses)" in src or "resnet18(num_classes=shape_nclasses)" in src:
        shape_ctrl = "shape branch class/cluster output is controlled by shape_nclasses"
    else:
        shape_ctrl = "shape branch class/cluster control not confidently identified"
    print(f"[SPGNet Controls] seg_head={seg_ctrl}")
    print(f"[SPGNet Controls] shape_branch={shape_ctrl}")
    return sig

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

    n_evecs = infer_n_evecs_from_ckpt(sd, default_n_evecs=28)
    return seg_out, shape_k, n_points, n_evecs

def _shape_of(sd: dict, key: str):
    if key in sd and torch.is_tensor(sd[key]):
        return tuple(sd[key].shape)
    return None

def ensure_final_seg_alignment(model, sd_ckpt: dict):
    w_key, b_key = "decoder.final_seg.weight", "decoder.final_seg.bias"
    if w_key not in sd_ckpt or not hasattr(model, "decoder") or not hasattr(model.decoder, "final_seg"):
        return
    ck_w = sd_ckpt[w_key]
    if not torch.is_tensor(ck_w) or ck_w.dim() != 4:
        return
    ck_b = sd_ckpt.get(b_key, None)
    layer = model.decoder.final_seg
    if tuple(layer.weight.shape) == tuple(ck_w.shape):
        return
    out_c, in_c, kh, kw = map(int, ck_w.shape)
    new_layer = nn.Conv2d(
        in_channels=in_c,
        out_channels=out_c,
        kernel_size=(kh, kw),
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=layer.groups,
        bias=(ck_b is not None),
        padding_mode=layer.padding_mode,
    )
    model.decoder.final_seg = new_layer

def _score_model(sd_ckpt: dict, model_sd: dict):
    keys_critical = [
        "decoder.final_seg.weight","decoder.final_seg.bias",
        "extrator_classification.fc.weight","extrator_classification.fc.bias",
        "shapenet._model.shapenet_tail.4.weight","shapenet._model.shapenet_tail.4.bias",
        "shapenet._out_layer._indices_shape_params",
    ]
    score = 0
    for k in keys_critical:
        s_ck = _shape_of(sd_ckpt, k)
        s_md = _shape_of(model_sd, k)
        if s_ck is not None and s_md is not None and s_ck != s_md:
            score += 100 if "final_seg" in k else 10
    return score

def _kwargs_from_meta_args(meta_args: dict, pnames: set):
    if not meta_args:
        return {}
    mapping = {
        "in_channels": ["in_channels", "n_channels", "input_channels", "channels"],
        "img_size": ["img_size", "image_size", "size"],
        "n_classes": ["n_classes", "num_classes", "seg_classes", "classes"],
        "shape_nclasses": ["shape_nclasses", "shape_classes", "num_clusters", "n_clusters", "k", "fixed_k"],
        "n_evecs": ["n_evecs"],
        "number_point": ["number_point", "number_points", "num_points", "n_points", "n_point"],
    }
    out = {}
    for dst, srcs in mapping.items():
        if dst not in pnames:
            continue
        for s in srcs:
            if s in meta_args and meta_args[s] is not None:
                out[dst] = meta_args[s]
                break
    return out

def build_spgnet_best_match(
    sd_ckpt: dict,
    in_channels: int,
    img_size: int,
    seg_out: int,
    shape_k: int,
    n_points_guess: int,
    n_evecs_guess: int,
    prior_inject: bool = False,
    alpha_init: float = 0.0,
    meta_args: dict | None = None,
):
    ensure_delira_stub()
    from fusion_net.net import SPGNet

    sig = inspect.signature(SPGNet.__init__)
    pnames = set(sig.parameters.keys())
    pnames.discard("self")

    def inject_shape_prior(kw: dict):
        if "shape_prior" not in pnames or "shape_prior" in kw:
            return kw
        n_evecs = int(kw.get("n_evecs", n_evecs_guess))
        n_points = int(kw.get("number_point", n_points_guess))
        k = int(kw.get("shape_nclasses", shape_k))
        kw = dict(kw)
        kw["shape_prior"] = make_dummy_shape_prior(n_evecs, n_points, k)
        return kw

    def try_candidate(kw: dict, source: str, best_holder):
        kw = inject_shape_prior(dict(kw))
        try:
            m = SPGNet(**kw)
        except Exception:
            return best_holder
        ensure_final_seg_alignment(m, sd_ckpt)
        msd = m.state_dict()
        seg_ok = _shape_of(msd, "decoder.final_seg.weight") == _shape_of(sd_ckpt, "decoder.final_seg.weight")
        if not seg_ok:
            return best_holder
        sc = _score_model(sd_ckpt, msd)
        if best_holder is None or sc < best_holder[0]:
            return (sc, m, kw, source)
        return best_holder

    best = None

    # 1) Try ckpt args first (if present)
    kwargs_from_args = _kwargs_from_meta_args(meta_args or {}, pnames)
    for k, v in {
        "in_channels": in_channels,
        "img_size": img_size,
        "n_classes": seg_out,
        "shape_nclasses": shape_k,
        "n_evecs": n_evecs_guess,
        "number_point": n_points_guess,
        "prior_inject": int(prior_inject),
        "alpha_init": float(alpha_init),
    }.items():
        if k in pnames and k not in kwargs_from_args:
            kwargs_from_args[k] = v
    if kwargs_from_args:
        best = try_candidate(kwargs_from_args, "args", best)

    # 2) Fallback search
    candidates = []
    in_list = [in_channels, 3, 1] if "in_channels" in pnames else [None]
    size_list = [img_size, 256, 512] if "img_size" in pnames else [None]
    cls_list = [seg_out, shape_k, 2, 3] if "n_classes" in pnames else [None]
    shapek_list = [shape_k, 1, 3] if "shape_nclasses" in pnames else [None]
    evec_list = [n_evecs_guess, 28, 16, 32, 1, 2] if "n_evecs" in pnames else [None]
    pts_list = [n_points_guess, 128, 64] if "number_point" in pnames else [None]

    for vals in itertools.product(in_list, size_list, cls_list, shapek_list, evec_list, pts_list):
        kw = {}
        if "in_channels" in pnames and vals[0] is not None:
            kw["in_channels"] = int(vals[0])
        if "img_size" in pnames and vals[1] is not None:
            kw["img_size"] = int(vals[1])
        if "n_classes" in pnames and vals[2] is not None:
            kw["n_classes"] = int(vals[2])
        if "shape_nclasses" in pnames and vals[3] is not None:
            kw["shape_nclasses"] = int(vals[3])
        if "n_evecs" in pnames and vals[4] is not None:
            kw["n_evecs"] = int(vals[4])
        if "number_point" in pnames and vals[5] is not None:
            kw["number_point"] = int(vals[5])
        candidates.append(kw)

    seen = set()
    for kw in candidates:
        ksig = tuple(sorted(kw.items()))
        if ksig in seen:
            continue
        seen.add(ksig)
        best = try_candidate(kw, "search", best)
        if best is not None and best[0] == 0:
            break

    if best is None:
        raise RuntimeError("Failed to instantiate SPGNet with decoder.final_seg shape matching checkpoint.")
    return best[1], best[2], best[0], best[3]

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
    needed = ["decoder.final_seg.weight", "decoder.final_seg.bias"]
    for k in needed:
        if k in sd_ckpt and k not in filtered:
            raise RuntimeError(f"Segmentation head key did NOT match and was not loaded: {k}")
    return filtered, skipped, missing, unexpected

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="dataset-root or split-root")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val"])
    ap.add_argument("--seg_only", type=int, default=0, help="1 uses segmentation-only forward path.")
    ap.add_argument("--prior_forward", type=int, default=1, help="1 enables prior forward path when seg_only=0; 0 bypasses prior/lmk branch.")
    ap.add_argument(
        "--prior_mix_mode",
        type=str,
        default="sigmoid",
        choices=["sigmoid", "softmax", "uniform"],
        help="Prior mixture mode for SPGNet forward when seg_only=0.",
    )
    ap.add_argument("--prior_inject", type=int, default=0, help="1 enables explicit prior->seg logit bias injection.")
    ap.add_argument("--alpha_init", type=float, default=0.0, help="Init alpha used only when building a model that lacks this param.")
    ap.add_argument(
        "--prior_bias_mode",
        type=str,
        default="split_halves",
        choices=["split_halves", "all_fg_shared"],
        help="Prior logit-bias map mode used by SPGNet forward when prior_inject=1.",
    )
    ap.add_argument(
        "--prior_bias_use_refined",
        type=int,
        default=1,
        help="1 uses corse2fine_lmks[-1] for prior bias; 0 uses coarse lmks.",
    )
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mask_map", default="auto", help="mapping like 0:0,120:1,240:2 or auto")
    ap.add_argument("--mask_auto_samples", type=int, default=20)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--in_channels", type=int, default=3)
    ap.add_argument("--number_point", type=int, default=128)  # fallback only
    ap.add_argument("--num_best", type=int, default=4)
    ap.add_argument("--num_worst", type=int, default=4)
    ap.add_argument("--num_rand", type=int, default=4)
    ap.add_argument("--train_name", type=str, default="train")
    ap.add_argument("--val_name", type=str, default="val")
    ap.add_argument("--img_dir", type=str, default="imgs")
    ap.add_argument("--mask_dir", type=str, default="masks")
    ap.add_argument("--lmk_dir", type=str, default="lmks")
    ap.add_argument("--use_wandb", type=int, default=0, help="1 enables Weights & Biases logging.")
    ap.add_argument("--wandb_project", type=str, default="spgnet2-export", help="W&B project name.")
    ap.add_argument("--wandb_entity", type=str, default="", help="W&B entity/team (optional).")
    ap.add_argument("--wandb_name", type=str, default="", help="W&B run name (default: out_dir basename).")
    ap.add_argument("--wandb_tags", type=str, default="", help="Comma-separated W&B tags.")
    ap.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"], help="W&B mode.")
    args = ap.parse_args()
    seg_only = bool(int(args.seg_only))
    prior_forward = bool(int(args.prior_forward))
    prior_mix_mode = str(args.prior_mix_mode).strip().lower()
    prior_inject = bool(int(args.prior_inject))
    alpha_init = float(args.alpha_init)
    prior_bias_mode = str(args.prior_bias_mode).strip().lower()
    prior_bias_use_refined = bool(int(args.prior_bias_use_refined))

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    wandb_run = None
    wandb_mod = None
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

    imgs = sorted([p for p in img_dir.glob("*") if p.is_file()])
    if len(imgs) == 0:
        raise RuntimeError(f"No images in {img_dir}")

    sd_ckpt, meta = load_ckpt(Path(args.ckpt))
    meta_args = _namespace_or_dict_to_dict(meta.get("args")) if isinstance(meta, dict) else {}
    print_ckpt_key_shapes(sd_ckpt)
    print_spgnet_signature_and_controls()
    seg_out, shape_k, n_points, n_evecs = infer_cfg_from_ckpt(sd_ckpt, args.number_point)
    print(f"[Infer] seg_out={seg_out} shape_k={shape_k} n_points_guess={n_points} n_evecs_guess={n_evecs}")
    mp, raw_unique, n_auto = resolve_mask_map(
        args.mask_map,
        msk_dir,
        n_classes=int(seg_out),
        sample_n=int(args.mask_auto_samples),
    )
    map_src = "auto" if str(args.mask_map).strip().lower() == "auto" else "explicit"
    print(f"[mask_map] source={map_src} sampled_masks={n_auto} raw_unique={raw_unique} mapping={mp}")

    wandb_cfg = {
        "script": "scripts/export_triptych_val_auto.py",
        "data_root": str(Path(args.data_root)),
        "split": str(args.split),
        "split_root": str(split_root),
        "img_dir": str(img_dir),
        "mask_dir": str(msk_dir),
        "ckpt": str(Path(args.ckpt)),
        "out_dir": str(out_dir),
        "seg_only": int(seg_only),
        "prior_forward": int(prior_forward),
        "prior_mix_mode": prior_mix_mode,
        "prior_inject": int(prior_inject),
        "alpha_init": float(alpha_init),
        "prior_bias_mode": prior_bias_mode,
        "prior_bias_use_refined": int(prior_bias_use_refined),
        "img_size": int(args.img_size),
        "in_channels": int(args.in_channels),
        "n_classes": int(seg_out),
        "shape_k": int(shape_k),
        "n_points_guess": int(n_points),
        "n_evecs_guess": int(n_evecs),
        "mask_map": ",".join([f"{k}:{v}" for k, v in sorted(mp.items())]),
        "mask_map_source": map_src,
        "mask_raw_unique_auto": raw_unique,
        "mask_auto_samples": int(n_auto),
        "num_images": int(len(imgs)),
    }
    try:
        wandb_run, wandb_mod = init_wandb_run(args, out_dir=out_dir, extra_config=wandb_cfg)
        if wandb_run is not None:
            print(f"[W&B] enabled: project={args.wandb_project}, run={wandb_run.name}, mode={args.wandb_mode}")
    except Exception as e:
        wandb_run = None
        wandb_mod = None
        if str(args.wandb_mode).strip().lower() == "online" and _is_wandb_auth_error(e):
            print("WARNING: W&B online auth failed; retrying in offline mode. Fix auth with: python -m wandb login --relogin")
            old_mode = args.wandb_mode
            args.wandb_mode = "offline"
            try:
                wandb_run, wandb_mod = init_wandb_run(args, out_dir=out_dir, extra_config=wandb_cfg)
                if wandb_run is not None:
                    print(f"[W&B] fallback enabled: project={args.wandb_project}, run={wandb_run.name}, mode=offline")
            except Exception as e2:
                wandb_run = None
                wandb_mod = None
                print(f"WARNING: W&B offline fallback failed, continue without W&B. error={e2}")
            finally:
                args.wandb_mode = old_mode
        if wandb_run is None:
            print(f"WARNING: W&B init failed, continue without W&B. error={e}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, used_kwargs, score, build_source = build_spgnet_best_match(
        sd_ckpt=sd_ckpt,
        in_channels=args.in_channels,
        img_size=args.img_size,
        seg_out=seg_out,
        shape_k=shape_k,
        n_points_guess=n_points,
        n_evecs_guess=n_evecs,
        prior_inject=prior_inject,
        alpha_init=alpha_init,
        meta_args=meta_args,
    )
    model = model.to(device).eval()
    used_kwargs_log = dict(used_kwargs)
    if "shape_prior" in used_kwargs_log and torch.is_tensor(used_kwargs_log["shape_prior"]):
        used_kwargs_log["shape_prior"] = f"tensor(shape={tuple(used_kwargs_log['shape_prior'].shape)})"
    print(f"[Build] source={build_source} used_kwargs={used_kwargs_log} match_score={score} device={device} seg_only={int(seg_only)}")
    model_sd = model.state_dict()
    print("[Build Shapes]")
    for k in [
        "decoder.final_seg.weight",
        "decoder.final_seg.bias",
        "extrator_classification.fc.weight",
        "extrator_classification.fc.bias",
        "shapenet._model.shapenet_tail.4.weight",
        "shapenet._model.shapenet_tail.4.bias",
        "shapenet._out_layer._indices_shape_params",
    ]:
        if k in model_sd and torch.is_tensor(model_sd[k]):
            print(f"  - {k}: {tuple(model_sd[k].shape)}")
        else:
            print(f"  - {k}: <missing>")

    filtered, skipped, missing, unexpected = load_forgiving(model, sd_ckpt)
    print(f"[Load] loaded={len(filtered)} skipped_shape_mismatch={len(skipped)} missing={len(missing)} unexpected={len(unexpected)}")
    if skipped:
        print("[Load] first skipped:", skipped[:10])
    print(f"[Load] decoder.final_seg.weight loaded={('decoder.final_seg.weight' in filtered)}")
    print(f"[Load] decoder.final_seg.bias loaded={('decoder.final_seg.bias' in filtered)}")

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

            if seg_only:
                out = model(x, seg_only=True)
                logits = out if (torch.is_tensor(out) and out.dim() == 4) else find_logits(out)
            else:
                out = model(
                    x,
                    prior_forward=prior_forward,
                    prior_mix_mode=prior_mix_mode,
                    prior_inject=prior_inject,
                    prior_bias_mode=prior_bias_mode,
                    prior_bias_use_refined=prior_bias_use_refined,
                )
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

    wandb_triptychs = []
    for tag, r in picks:
        img = read_img_rgb(Path(r["img"]), args.img_size)
        msk_raw = read_mask_gray(Path(r["mask"]), args.img_size)
        gt = map_mask_raw_to_mapped(msk_raw, mp)

        x = (img.astype(np.float32)/255.0)
        x = torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(device)
        with torch.no_grad():
            if seg_only:
                out = model(x, seg_only=True)
                logits = out if (torch.is_tensor(out) and out.dim() == 4) else find_logits(out)
            else:
                out = model(
                    x,
                    prior_forward=prior_forward,
                    prior_mix_mode=prior_mix_mode,
                    prior_inject=prior_inject,
                    prior_bias_mode=prior_bias_mode,
                    prior_bias_use_refined=prior_bias_use_refined,
                )
                logits = find_logits(out)
            pred = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.int64)

        ov = overlay_pred(img, pred, alpha=0.45)
        gt_col = colorize_mask(gt)

        panel = np.concatenate([img, ov, gt_col], axis=1)  # RGB
        bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
        fn = f"{tag}_{r['id']}_h{r['hmean']:.3f}_d1{r['d1']:.3f}_d2{r['d2']:.3f}.png"
        cv2.imwrite(str(out_dir / fn), bgr)
        if wandb_run is not None and wandb_mod is not None:
            caption = f"{tag} | id={r['id']} | h={r['hmean']:.4f} d1={r['d1']:.4f} d2={r['d2']:.4f}"
            wandb_triptychs.append(wandb_mod.Image(panel, caption=caption))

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

    if wandb_run is not None and wandb_mod is not None:
        try:
            summary_log = {
                "val/mean_d1": float(d1m),
                "val/mean_d2": float(d2m),
                "val/mean_hmean": float(hmm),
                "val/n_images": int(len(rows_sorted)),
            }
            if rows_sorted:
                summary_log["val/top_hmean"] = float(rows_sorted[0]["hmean"])
                summary_log["val/worst_hmean"] = float(rows_sorted[-1]["hmean"])
            wandb_run.log(summary_log)

            table = wandb_mod.Table(columns=["id", "d1", "d2", "hmean", "img", "mask"])
            for r in rows_sorted:
                table.add_data(
                    str(r["id"]),
                    float(r["d1"]),
                    float(r["d2"]),
                    float(r["hmean"]),
                    str(r["img"]),
                    str(r["mask"]),
                )
            wandb_run.log({"export/per_image_scores": table})
            if wandb_triptychs:
                wandb_run.log({"export/triptychs": wandb_triptychs})

            wandb_run.summary["top_id"] = str(rows_sorted[0]["id"])
            wandb_run.summary["mid_id"] = str(mid["id"])
            wandb_run.summary["worst_id"] = str(rows_sorted[-1]["id"])
            wandb_run.summary["csv_path"] = str(csv_path)
            wandb_run.summary["triptych_dir"] = str(out_dir)
            print("[W&B] logged summary/table/triptychs")
        except Exception as e:
            print(f"WARNING: W&B logging failed (continue). error={e}")
        finally:
            try:
                wandb_run.finish()
            except Exception as e:
                print(f"WARNING: W&B finish failed. error={e}")

if __name__ == "__main__":
    main()
