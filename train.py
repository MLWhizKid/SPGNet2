import warnings
warnings.filterwarnings("ignore",category=DeprecationWarning)
import argparse
import atexit
import json
import os
import random
import sys
import types
import numpy as np
import torch
from torch import optim
import torch.nn as nn
from Active_shape_model import *
from utils.data_loading import BasicDataset
from utils.landmark_io import read_landmark, resolve_landmark_path
from utils.mask_map_utils import parse_mask_map as parse_mask_map_text, resolve_mask_map
from utils.path_resolver import Layout, detect_root_mode, print_resolved, resolve_dirs, resolve_split_root
from pathlib import Path
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import logging
from tqdm import tqdm
from torch import Tensor
import torch.nn.functional as F
from sklearn.metrics import pairwise_distances
from utils.cluster import custom_distance,total_procrustes_analysis
from sklearn.cluster import AgglomerativeClustering
import re
from PIL import Image

try:
    from fusion_net.net import SPGNet
    SPGNET_IMPORT_ERROR = None
except Exception as _spgnet_error:
    SPGNet = None
    SPGNET_IMPORT_ERROR = _spgnet_error


def import_spgnet_with_compat():
    global SPGNet, SPGNET_IMPORT_ERROR
    if SPGNet is not None:
        return SPGNet, None

    try:
        from delira.models import AbstractPyTorchNetwork  # noqa: F401
    except Exception:
        if "delira.models" not in sys.modules:
            delira_mod = types.ModuleType("delira")
            models_mod = types.ModuleType("delira.models")

            class AbstractPyTorchNetwork(nn.Module):
                def __init__(self, *args, **kwargs):
                    super().__init__()

            models_mod.AbstractPyTorchNetwork = AbstractPyTorchNetwork
            delira_mod.models = models_mod
            sys.modules["delira"] = delira_mod
            sys.modules["delira.models"] = models_mod

    try:
        from fusion_net.net import SPGNet as _SPGNet
        SPGNet = _SPGNet
        SPGNET_IMPORT_ERROR = None
        return SPGNet, None
    except Exception as e:
        return None, e

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_RUN_LOG_FH = None
_GLOBAL_SEED = 0
_GLOBAL_DETERMINISTIC = 1


def set_run_log_file(log_path: Path | None):
    global _RUN_LOG_FH
    if _RUN_LOG_FH is not None:
        try:
            _RUN_LOG_FH.close()
        except Exception:
            pass
        _RUN_LOG_FH = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _RUN_LOG_FH = log_path.open("w", encoding="utf-8")


def close_run_log_file():
    global _RUN_LOG_FH
    if _RUN_LOG_FH is not None:
        try:
            _RUN_LOG_FH.close()
        except Exception:
            pass
        _RUN_LOG_FH = None


atexit.register(close_run_log_file)


def parse_mask_map(mask_map_text: str) -> dict[int, int]:
    return parse_mask_map_text(mask_map_text)


def parse_ce_weights(ce_weights_text: str, n_classes: int) -> list[float] | None:
    text = (ce_weights_text or "").strip()
    if not text:
        return None
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if len(vals) != n_classes:
        raise ValueError(f"--ce_weights expects {n_classes} values, got {len(vals)}: {vals}")
    return vals


def parse_step_milestones(step_milestones_text: str, epochs: int) -> list[int]:
    text = (step_milestones_text or "").strip()
    if not text or epochs <= 1:
        return []
    vals: list[int] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        pct = float(tok)
        if pct < 0.0 or pct > 100.0:
            raise ValueError(f"--step_milestones percent must be in [0,100], got: {pct}")
        ep = int(round(epochs * pct / 100.0))
        ep = max(1, min(epochs - 1, ep))
        vals.append(ep)
    return sorted(set(vals))


def log_line(msg: str, use_pbar: bool):
    text = str(msg)
    if use_pbar:
        tqdm.write(text)
    else:
        print(text)
    if _RUN_LOG_FH is not None:
        _RUN_LOG_FH.write(text.rstrip("\n") + "\n")
        _RUN_LOG_FH.flush()


def setup_reproducibility(seed: int, deterministic: int, use_pbar: bool = False):
    global _GLOBAL_SEED, _GLOBAL_DETERMINISTIC
    seed_i = int(seed)
    det_i = int(deterministic)
    _GLOBAL_SEED = seed_i
    _GLOBAL_DETERMINISTIC = det_i

    os.environ["PYTHONHASHSEED"] = str(seed_i)
    random.seed(seed_i)
    np.random.seed(seed_i)
    torch.manual_seed(seed_i)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_i)

    if bool(det_i):
        # Required by cuBLAS for deterministic behavior on CUDA>=10.2.
        if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["SPGNET_DETERMINISTIC_INTERP"] = "1"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
            det_algo_mode = "strict"
            log_line(
                f"Reproducibility: seed={seed_i}, deterministic={det_i}, "
                f"cudnn.deterministic=1, cudnn.benchmark=0, "
                f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}, "
                f"use_deterministic_algorithms=1({det_algo_mode})",
                use_pbar=use_pbar,
            )
        except Exception as e:
            log_line(
                f"Reproducibility: seed={seed_i}, deterministic={det_i}, "
                f"cudnn.deterministic=1, cudnn.benchmark=0, "
                f"use_deterministic_algorithms unavailable: {e}",
                use_pbar=use_pbar,
            )
    else:
        os.environ["SPGNET_DETERMINISTIC_INTERP"] = "0"
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass
        log_line(
            f"Reproducibility: seed={seed_i}, deterministic={det_i}, "
            f"cudnn.deterministic=0, cudnn.benchmark=1",
            use_pbar=use_pbar,
        )


def make_dataloader_seed_tools(seed: int):
    base_seed = int(seed)

    dl_generator = torch.Generator()
    dl_generator.manual_seed(base_seed)

    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(base_seed + 9973)

    def _worker_init_fn(worker_id: int):
        worker_seed = int(base_seed + worker_id)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return dl_generator, sampler_generator, _worker_init_fn


def compute_ce_loss(
    criterion_segmap: nn.CrossEntropyLoss,
    seg_logits: torch.Tensor,
    true_masks: torch.Tensor,
    deterministic: int,
) -> torch.Tensor:
    # Torch 1.13 CUDA nll_loss2d has no deterministic kernel. In deterministic mode,
    # compute CE on CPU so runs are still reproducible.
    if bool(int(deterministic)) and seg_logits.is_cuda:
        weight_cpu = None
        if getattr(criterion_segmap, "weight", None) is not None:
            weight_cpu = criterion_segmap.weight.detach().cpu()
        return F.cross_entropy(
            seg_logits.float().cpu(),
            true_masks.cpu(),
            weight=weight_cpu,
            ignore_index=criterion_segmap.ignore_index,
            reduction=criterion_segmap.reduction,
            label_smoothing=float(getattr(criterion_segmap, "label_smoothing", 0.0)),
        ).to(seg_logits.device)
    return criterion_segmap(seg_logits, true_masks)


def _patch_wandb_core_path_for_windows(wandb, out_dir: Path) -> str | None:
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
        return None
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
    }
    entity = str(args.wandb_entity).strip()
    if entity:
        wb_kwargs["entity"] = entity

    patched_core = _patch_wandb_core_path_for_windows(wandb, out_dir=out_dir)
    if patched_core:
        print(f"W&B core path patched for Windows: {patched_core}")
    print("W&B will reuse existing local credentials if already logged in (no relogin needed).")

    run = wandb.init(**wb_kwargs)
    if run is not None:
        wandb.define_metric("epoch")
        wandb.define_metric("step")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        wandb.define_metric("best/*", step_metric="epoch")
        wandb.define_metric("curves/*", step_metric="epoch")
    return run


def _is_wandb_auth_error(err: Exception) -> bool:
    msg = str(err).lower()
    return (
        ("401" in msg)
        or ("permission_error" in msg)
        or ("not logged in" in msg)
        or ("unauthorized" in msg)
        or ("api key" in msg)
    )


def extract_seg_logits(model_out):
    if torch.is_tensor(model_out):
        if model_out.dim() == 4:
            return model_out
        raise RuntimeError(f"Expected 4D logits tensor, got tensor with shape {tuple(model_out.shape)}")
    if isinstance(model_out, (list, tuple)):
        for t in model_out:
            if torch.is_tensor(t) and t.dim() == 4:
                return t
    if isinstance(model_out, dict):
        for _, t in model_out.items():
            if torch.is_tensor(t) and t.dim() == 4:
                return t
    raise RuntimeError("Cannot find segmentation logits tensor (4D) in model output.")


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def build_has_target_sampler(
    train_set,
    mask_map: dict[int, int],
    sampler_target: int,
    sampler_alpha: float,
    sampler_generator: torch.Generator | None = None,
):
    target_raw_values = sorted([raw for raw, mapped in mask_map.items() if mapped == sampler_target])
    has_target_flags = []
    weights = []

    for sample in train_set.samples:
        raw_mask = np.asarray(Image.open(sample["mask_path"]).convert("L"), dtype=np.uint8)
        if target_raw_values:
            has_target = bool(np.isin(raw_mask, target_raw_values).any())
        else:
            mapped_mask = np.full(raw_mask.shape, fill_value=-1, dtype=np.int64)
            for raw, mapped in mask_map.items():
                mapped_mask[raw_mask == raw] = mapped
            has_target = bool((mapped_mask == sampler_target).any())

        has_target_flags.append(has_target)
        weights.append(1.0 + sampler_alpha if has_target else 1.0)

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
        generator=sampler_generator,
    )
    n_has_target = int(sum(has_target_flags))
    return sampler, n_has_target, len(weights), target_raw_values


class SmokePitDataset(Dataset):
    def __init__(
        self,
        split_root: Path,
        in_channels: int,
        mask_map: dict[int, int],
        image_size: int = 256,
        resolved_dirs=None,
        lmk_format: str = "auto",
        lmk_ext: str = ".npy",
        allow_mask_fallback_png: bool = False,
        require_lmks: bool = True,
        number_points_hint: int = 128,
    ):
        self.split_root = Path(split_root)
        if resolved_dirs is None:
            self.images_dir = self.split_root / "imgs"
            self.masks_dir = self.split_root / "masks"
            self.lmks_dir = self.split_root / "lmks"
        else:
            self.images_dir = Path(resolved_dirs.images_dir)
            self.masks_dir = Path(resolved_dirs.masks_dir)
            self.lmks_dir = Path(resolved_dirs.lmks_dir)
            self.split_root = Path(resolved_dirs.split_root)
        self.in_channels = in_channels
        self.mask_map = mask_map
        self.image_size = image_size
        self.lmk_format = str(lmk_format).strip().lower()
        self.lmk_ext = str(lmk_ext).strip() if str(lmk_ext).strip() else ".npy"
        if not self.lmk_ext.startswith("."):
            self.lmk_ext = "." + self.lmk_ext
        self.allow_mask_fallback_png = bool(allow_mask_fallback_png)
        self.require_lmks = bool(require_lmks)
        self.number_points_hint = int(number_points_hint) if int(number_points_hint) > 0 else 128

        must_exist = [self.images_dir, self.masks_dir]
        if self.require_lmks:
            must_exist.append(self.lmks_dir)
        for p in must_exist:
            if not p.exists():
                raise FileNotFoundError(f"Missing required directory: {p}")

        self.samples = []
        for img_path in sorted(self.images_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            stem = img_path.stem
            mask_path = self._resolve_file(self.masks_dir, stem)
            lmk = None
            lmk_path = None
            if self.require_lmks:
                lmk, lmk_path = read_landmark(
                    stem=stem,
                    lmks_dir=self.lmks_dir,
                    lmk_format=self.lmk_format,
                    lmk_ext=self.lmk_ext,
                )
            m = re.findall(r"\d+", stem)
            id_number = int("".join(m)) if m else 0
            sample = {
                "id": stem,
                "id_number": id_number,
                "img_path": img_path,
                "mask_path": mask_path,
            }
            if self.require_lmks:
                sample["lmk_path"] = lmk_path
                sample["lmk"] = lmk.astype(np.float32)
            self.samples.append(sample)

        if not self.samples:
            raise RuntimeError(f"No images found under {self.images_dir}")

        if self.require_lmks:
            sample_lmk = self.samples[0]["lmk"]
            if sample_lmk.ndim != 2 or sample_lmk.shape[1] != 2:
                raise ValueError(f"Landmark must be Nx2, got {sample_lmk.shape} from {self.samples[0]['lmk_path']}")
            self.number_points = int(sample_lmk.shape[0])
            for sample in self.samples:
                lmk = sample["lmk"]
                if lmk.shape != (self.number_points, 2):
                    raise ValueError(
                        f"Landmark shape mismatch for {sample['id']}: expected {(self.number_points, 2)}, got {lmk.shape}"
                    )
        else:
            self.number_points = self.number_points_hint

        logging.info(f"Smoke dataset '{self.split_root.name}': {len(self.samples)} samples")

    def _resolve_file(self, folder: Path, stem: str) -> Path:
        tried = []
        for ext in IMG_EXTS:
            p = folder / f"{stem}{ext}"
            tried.append(str(p))
            if p.exists():
                return p
        fallback = folder / f"{stem}.png"
        if self.allow_mask_fallback_png:
            if fallback.exists():
                logging.warning(f"mask fallback enabled, using fallback candidate: {fallback}")
                return fallback
            raise FileNotFoundError(
                f"Missing file for stem '{stem}' under {folder}. "
                f"Tried candidates: {tried + [str(fallback)]}"
            )
        raise FileNotFoundError(
            f"Missing file for stem '{stem}' under {folder}. "
            f"Tried candidates: {tried}. "
            "Set --allow_mask_fallback_png 1 to allow legacy .png fallback behavior."
        )

    def __len__(self):
        return len(self.samples)

    def _load_raw_mask(self, mask_path: Path) -> np.ndarray:
        mask = Image.open(mask_path).convert("L")
        mask = mask.resize((self.image_size, self.image_size), resample=Image.NEAREST)
        return np.asarray(mask, dtype=np.uint8)

    def _map_mask(self, raw_mask: np.ndarray, sample_id: str) -> np.ndarray:
        mapped = np.full(raw_mask.shape, fill_value=-1, dtype=np.int64)
        for src, dst in self.mask_map.items():
            mapped[raw_mask == src] = dst
        unknown = np.unique(raw_mask[mapped < 0])
        if unknown.size > 0:
            raise ValueError(
                f"Mask has unmapped values for sample {sample_id}: {unknown.tolist()}, mask_map={self.mask_map}"
            )
        return mapped

    def inspect_mapping(self, idx: int = 0) -> tuple[list[int], list[int]]:
        sample = self.samples[idx]
        raw = self._load_raw_mask(sample["mask_path"])
        mapped = self._map_mask(raw, sample["id"])
        return sorted(np.unique(raw).tolist()), sorted(np.unique(mapped).tolist())

    def load_all_landmarks(self) -> np.ndarray:
        if not self.require_lmks:
            raise RuntimeError("Landmarks are not loaded in this dataset (require_lmks=False).")
        return np.stack([s["lmk"] for s in self.samples], axis=0).astype(np.float32)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = Image.open(sample["img_path"]).convert("RGB")
        img = img.resize((self.image_size, self.image_size), resample=Image.BILINEAR)
        img_np = np.asarray(img, dtype=np.float32) / 255.0
        if self.in_channels == 1:
            img_np = img_np[..., :1]
        elif self.in_channels == 3:
            pass
        else:
            raise ValueError(f"Only in_channels=1 or 3 are supported in smoke mode, got {self.in_channels}")
        img_np = img_np.transpose(2, 0, 1)

        raw_mask = self._load_raw_mask(sample["mask_path"])
        mapped_mask = self._map_mask(raw_mask, sample["id"])

        if not self.require_lmks:
            return {
                "id": sample["id"],
                "image": torch.as_tensor(img_np.copy()).float().contiguous(),
                "mask": torch.as_tensor(mapped_mask.copy()).long().contiguous(),
            }

        lmk = sample["lmk"].astype(np.float32)
        if lmk.shape != (self.number_points, 2):
            raise ValueError(
                f"Landmark shape mismatch for {sample['id']}: expected {(self.number_points, 2)}, got {lmk.shape}"
            )

        return {
            "id": sample["id"],
            "id_number": sample["id_number"],
            "image": torch.as_tensor(img_np.copy()).float().contiguous(),
            "mask": torch.as_tensor(mapped_mask.copy()).long().contiguous(),
            "lmk": torch.as_tensor(lmk.copy()).float().contiguous(),
            "height": self.image_size,
            "width": self.image_size,
        }


def build_smoke_shape_prior(train_set: SmokePitDataset, device: torch.device) -> torch.Tensor:
    lmks = train_set.load_all_landmarks()
    mean = lmks.mean(axis=0)
    zeros = np.zeros_like(mean, dtype=np.float32)
    # [n_evecs, n_points, 2, shape_nclasses] with one shape class for smoke
    shape_prior = np.stack([mean, zeros], axis=0)[..., np.newaxis]
    return torch.from_numpy(shape_prior).to(device=device)


def build_smoke_cluster_shape_prior(
    train_set: SmokePitDataset,
    device: torch.device,
    number_points: int,
    prior_k: int,
) -> tuple[torch.Tensor, list[np.ndarray], int]:
    # Reuse the original project clustering pipeline on smoke/resolved paths.
    lmk_name_list = [str(s["lmk_path"]) for s in train_set.samples]
    points, idlist = load_landmarks(lmk_name_list, number_points=number_points)
    points = points.reshape(points.shape[0], -1)
    data = points[:, : (number_points * 2)]
    procrustes_distance_matrix = pairwise_distances(data, metric=custom_distance)

    if int(prior_k) > 1:
        k = int(prior_k)
    else:
        # Fall back to original auto-k selector (can be expensive but faithful).
        globals()["data"] = data
        k = int(select_best_k(procrustes_distance_matrix))

    shapes, shapes_id = generate_shapes(
        k,
        data,
        points,
        idlist,
        procrustes_distance_matrix,
        number_point=number_points,
    )
    # shapes: [shape_nclasses, n_evecs, n_points, 2] -> [n_evecs, n_points, 2, shape_nclasses]
    shape_prior = torch.from_numpy(shapes).permute(1, 2, 3, 0).float().to(device=device)
    return shape_prior, shapes_id, k


def build_shape_class_lookup(shapes_id: list[np.ndarray]) -> dict[int, list[int]]:
    id_to_classes: dict[int, list[int]] = {}
    for cls_idx, cls_ids in enumerate(shapes_id):
        flat_ids = np.asarray(cls_ids).reshape(-1)
        for id_val in flat_ids:
            key = int(id_val)
            if key not in id_to_classes:
                id_to_classes[key] = [cls_idx]
            elif cls_idx not in id_to_classes[key]:
                id_to_classes[key].append(cls_idx)
    return id_to_classes


def compute_mean_fg_dice(pred: torch.Tensor, target: torch.Tensor, n_classes: int, eps: float = 1e-6) -> float:
    class_scores = []
    for cls in range(1, n_classes):
        pred_c = (pred == cls).float()
        target_c = (target == cls).float()
        inter = (pred_c * target_c).sum(dim=(1, 2))
        denom = pred_c.sum(dim=(1, 2)) + target_c.sum(dim=(1, 2))
        valid = denom > 0
        if valid.any():
            dice = (2.0 * inter[valid] + eps) / (denom[valid] + eps)
            class_scores.append(float(dice.mean().item()))
    if not class_scores:
        return 1.0
    return float(np.mean(class_scores))


def evaluate_smoke(
    net,
    dataloader,
    device,
    n_classes: int,
    max_val_batches: int,
    seg_only: bool = False,
    prior_forward: bool = True,
    prior_mix_mode: str = "sigmoid",
    prior_inject: bool = False,
    prior_bias_mode: str = "split_halves",
    prior_bias_use_refined: bool = True,
):
    net.eval()
    intersections = np.zeros(n_classes, dtype=np.float64)
    unions = np.zeros(n_classes, dtype=np.float64)
    tp_counts = np.zeros(n_classes, dtype=np.float64)
    fp_counts = np.zeros(n_classes, dtype=np.float64)
    pred_unique = set()
    fg_pixels = 0.0
    gt_fg_pixels = 0.0
    total_pixels = 0.0
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if max_val_batches > 0 and i >= max_val_batches:
                break
            images = batch["image"].to(device=device, dtype=torch.float32)
            true_masks = batch["mask"].to(device=device, dtype=torch.long)
            if seg_only:
                segmap = net(images, seg_only=True)
            else:
                segmap = extract_seg_logits(
                    net(
                        images,
                        prior_forward=prior_forward,
                        prior_mix_mode=prior_mix_mode,
                        prior_inject=prior_inject,
                        prior_bias_mode=prior_bias_mode,
                        prior_bias_use_refined=prior_bias_use_refined,
                    )
                )
            pred = segmap.argmax(dim=1)
            pred_unique.update(int(v) for v in pred.unique().detach().cpu().tolist())
            fg_pixels += float((pred > 0).sum().item())
            gt_fg_pixels += float((true_masks > 0).sum().item())
            total_pixels += float(pred.numel())

            for cls in range(n_classes):
                pred_c = (pred == cls)
                true_c = (true_masks == cls)
                intersections[cls] += float((pred_c & true_c).sum().item())
                unions[cls] += float(pred_c.sum().item() + true_c.sum().item())
                if cls >= 1:
                    tp_counts[cls] += float((pred_c & true_c).sum().item())
                    fp_counts[cls] += float((pred_c & (~true_c)).sum().item())

    net.train()
    per_class_dice = {}
    per_class_iou = {}
    per_class_precision = {}
    fg_dices = []
    fg_ious = []
    fg_precisions = []
    for cls in range(1, n_classes):
        if unions[cls] > 0:
            dice_cls = (2.0 * intersections[cls] + 1e-6) / (unions[cls] + 1e-6)
            fg_dices.append(dice_cls)
        else:
            dice_cls = 0.0
        per_class_dice[f"dice_{cls}"] = float(dice_cls)

        iou_denom = unions[cls] - intersections[cls]
        if iou_denom > 0:
            iou_cls = (intersections[cls] + 1e-6) / (iou_denom + 1e-6)
            fg_ious.append(iou_cls)
        else:
            iou_cls = 0.0
        per_class_iou[f"iou_{cls}"] = float(iou_cls)

        precision_cls = tp_counts[cls] / (tp_counts[cls] + fp_counts[cls] + 1e-8)
        per_class_precision[f"precision_{cls}"] = float(precision_cls)
        fg_precisions.append(precision_cls)

    mean_fg_dice = float(np.mean(fg_dices)) if fg_dices else 0.0
    mean_fg_iou = float(np.mean(fg_ious)) if fg_ious else 0.0
    mean_fg_precision = float(np.mean(fg_precisions)) if fg_precisions else 0.0
    p1 = float(per_class_precision.get("precision_1", 0.0))
    p2 = float(per_class_precision.get("precision_2", 0.0))
    hmean_precision = (2.0 * p1 * p2) / (p1 + p2 + 1e-8)
    pred_fg_ratio = float(fg_pixels / total_pixels) if total_pixels > 0 else 0.0
    gt_fg_ratio = float(gt_fg_pixels / total_pixels) if total_pixels > 0 else 0.0
    return (
        per_class_dice,
        per_class_iou,
        per_class_precision,
        mean_fg_dice,
        mean_fg_iou,
        mean_fg_precision,
        hmean_precision,
        sorted(pred_unique),
        pred_fg_ratio,
        gt_fg_ratio,
    )


class SmokeFallbackNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        shape_nclasses: int,
        number_points: int,
        shape_prior: torch.Tensor,
        prior_inject: bool = False,
        alpha_init: float = 0.0,
    ):
        super().__init__()
        self.number_points = number_points
        self.n_classes = int(n_classes)
        self.prior_inject = bool(prior_inject)
        self.register_buffer("shape_prior_mean", shape_prior[0, :, :, 0].float())
        fg_classes = max(self.n_classes - 1, 1)
        self.prior_alpha = nn.Parameter(torch.full((fg_classes,), float(alpha_init), dtype=torch.float32))
        self._last_prior_bias_abs_mean = None
        self._last_prior_bias_abs_max = None
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.class_head = nn.Linear(64, shape_nclasses)
        self.lmk_head = nn.Linear(64, number_points * 2)
        self.seg_head = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(
        self,
        x,
        seg_only: bool = False,
        prior_forward: bool = True,
        prior_mix_mode: str = "sigmoid",
        prior_inject=None,
        prior_bias_mode: str = "split_halves",
        prior_bias_use_refined: bool = True,
        inject_scale: float = 1.0,
    ):
        self._last_prior_bias_abs_mean = None
        self._last_prior_bias_abs_max = None
        feat = self.encoder(x)
        pooled = self.pool(feat).flatten(1)
        shape_class = torch.sigmoid(self.class_head(pooled))
        lmks_delta = torch.tanh(self.lmk_head(pooled).view(-1, self.number_points, 2)) * 0.1
        lmks = torch.clamp(self.shape_prior_mean.unsqueeze(0) + lmks_delta, 0.0, 1.0)
        fine_lmks = [lmks, lmks, lmks]
        segmap = self.seg_head(feat)
        use_prior_inject = self.prior_inject if prior_inject is None else bool(prior_inject)
        if use_prior_inject and self.n_classes > 1:
            use_lmks = lmks
            if bool(prior_bias_use_refined) and isinstance(fine_lmks, (list, tuple)) and len(fine_lmks) > 0:
                use_lmks = fine_lmks[-1]
            use_lmks = torch.clamp(use_lmks, 0.0, 1.0)
            bs, h, w = segmap.size(0), segmap.size(2), segmap.size(3)
            fg = self.n_classes - 1
            mode = str(prior_bias_mode).strip().lower()
            if mode == "all_fg_shared":
                pts = use_lmks
                xs = torch.round(pts[..., 0] * float(w - 1)).long()
                ys = torch.round(pts[..., 1] * float(h - 1)).long()
                idx = ys * w + xs
                flat = torch.zeros((bs, h * w), device=segmap.device, dtype=segmap.dtype)
                flat.scatter_add_(1, idx, torch.ones_like(idx, dtype=segmap.dtype))
                heat = flat.view(bs, 1, h, w)
                heat = F.avg_pool2d(heat, kernel_size=5, stride=1, padding=2)
                den = heat.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
                fg_map = heat / den
                fg_maps = fg_map.repeat(1, fg, 1, 1)
            elif mode == "split_halves":
                chunks = torch.chunk(use_lmks, fg, dim=1)
                maps = []
                for chunk in chunks:
                    if chunk.size(1) == 0:
                        maps.append(torch.zeros((bs, 1, h, w), device=segmap.device, dtype=segmap.dtype))
                        continue
                    pts = torch.clamp(chunk, 0.0, 1.0)
                    xs = torch.round(pts[..., 0] * float(w - 1)).long()
                    ys = torch.round(pts[..., 1] * float(h - 1)).long()
                    idx = ys * w + xs
                    flat = torch.zeros((bs, h * w), device=segmap.device, dtype=segmap.dtype)
                    flat.scatter_add_(1, idx, torch.ones_like(idx, dtype=segmap.dtype))
                    heat = flat.view(bs, 1, h, w)
                    heat = F.avg_pool2d(heat, kernel_size=5, stride=1, padding=2)
                    den = heat.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
                    maps.append(heat / den)
                fg_maps = torch.cat(maps, dim=1)
            else:
                raise ValueError(
                    f"Unsupported prior_bias_mode='{prior_bias_mode}'. Expected one of: split_halves, all_fg_shared."
                )
            alpha = self.prior_alpha[:fg].to(device=segmap.device, dtype=segmap.dtype).view(1, fg, 1, 1)
            fg_bias = fg_maps * alpha
            bg_bias = torch.zeros((bs, 1, h, w), device=segmap.device, dtype=segmap.dtype)
            prior_bias = torch.cat([bg_bias, fg_bias], dim=1)
            segmap = segmap + float(inject_scale) * prior_bias
            self._last_prior_bias_abs_mean = prior_bias[:, 1:, ...].abs().mean().detach()
            self._last_prior_bias_abs_max = prior_bias[:, 1:, ...].abs().max().detach()
        return shape_class, lmks, fine_lmks, segmap


def dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon=1e-6):
    # Average of Dice coefficient for all batches, or for a single mask
    assert input.size() == target.size()
    if input.dim() == 2 and reduce_batch_first:
        raise ValueError(f'Dice: asked to reduce batch but got tensor without batch dimension (shape {input.shape})')

    if input.dim() == 2 or reduce_batch_first:
        inter = torch.dot(input.reshape(-1), target.reshape(-1))
        sets_sum = torch.sum(input) + torch.sum(target)
        if sets_sum.item() == 0:
            sets_sum = 2 * inter

        return (2 * inter + epsilon) / (sets_sum + epsilon)
    else:
        # compute and average metric for each batch element
        dice = 0
        for i in range(input.shape[0]):  #  每个batch   h,w
            dice += dice_coeff(input[i, ...], target[i, ...])
        return dice / input.shape[0]

def multiclass_dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon=1e-6):
    # Average of Dice coefficient for all classes
    assert input.size() == target.size()
    dice = 0
    for channel in range(input.shape[1]):
        dice += dice_coeff(input[:, channel, ...], target[:, channel, ...], reduce_batch_first, epsilon)   # input[:, channel, ...].shape:   bs,h,w

    return dice / input.shape[1]

def dice_loss(input: Tensor, target: Tensor, multiclass: bool = False):
    # Dice loss (objective to minimize) between 0 and 1
    assert input.size() == target.size()
    fn = multiclass_dice_coeff if multiclass else dice_coeff
    return 1 - fn(input, target, reduce_batch_first=True)

def load_landmarks(lmk_name_list, number_points): 
    if number_points == 128:
        inputList = np.empty([len(lmk_name_list), 129, 2])
    elif number_points == 64:
        inputList = np.empty([len(lmk_name_list), 65, 2])
    i = 0
    idlist = np.empty([len(lmk_name_list)])
    # Use slicing to extract the content between 'a' and 'b'
    for inputName in lmk_name_list:
        p = Path(inputName)
        stem = p.stem.replace("_lmk", "")
        if p.suffix.lower() == ".pts":
            points, _, width, height = read_pts_file(str(p))
            arr = np.asarray(points, dtype=np.float32)
            width = float(width)
            height = float(height)
            if width <= 0 or height <= 0:
                raise ValueError(f"Invalid pts size metadata at {p}: width={width}, height={height}")
        elif p.suffix.lower() == ".npy":
            arr = np.load(str(p)).astype(np.float32)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError(f"Landmark must be Nx2, got {arr.shape} from {p}")
            # npy landmarks are assumed normalized, keep compatibility with downstream
            # PointsReader_cluster by using width/height=1.
            width = 1.0
            height = 1.0
        else:
            raise ValueError(f"Unsupported landmark extension '{p.suffix}' at {p}")

        if arr.shape[0] != number_points:
            raise ValueError(f"Landmark point count mismatch at {p}: expected {number_points}, got {arr.shape[0]}")

        points_with_size = np.vstack([arr, np.array([[width, height]], dtype=np.float32)])
        inputList[i] = points_with_size
        m = re.findall(r"\d+", stem)
        idlist[i] = int("".join(m)) if m else 0
        i += 1

    idlist = idlist.astype(int)
    return inputList, idlist

def select_best_k(procrustes_distance_matrix):
    
    max_var = 0
    k = 0
    for i in range(100):
        agg_clustering = AgglomerativeClustering(n_clusters=i+2, affinity='precomputed', linkage='complete', distance_threshold=None, compute_full_tree=True)
        cluster_labels = agg_clustering.fit_predict(procrustes_distance_matrix)
        
        # Calculate the center point of each cluster
        unique_labels = np.unique(cluster_labels)
        cluster_centers = []
        for label in unique_labels:
            if label == -1:  # Skip noise points
                continue
            cluster_points = data[cluster_labels == label]
            # print(cluster_points.shape)
            cluster_points = total_procrustes_analysis(cluster_points)  # Align and standardize the cluster
            center = np.mean(cluster_points, axis=0)
            cluster_centers.append(center)
        cluster_centers = np.array(cluster_centers)
        
        shapes = cluster_centers
        distances = []
        for i in range(len(shapes)):
            for j in range(i+1, len(shapes)):
                distance = custom_distance(shapes[i], shapes[j])
                distances.append(distance)
        
        # Calculate the variance of Procrustes distances
        distance_variance = np.var(distances)
        print("k ="+str(i+2)+':'+str(distance_variance))
            
        if distance_variance >= max_var:
            max_var = distance_variance
            k = i+2
    print("k = "+str(k)+" has max variance:"+str(max_var))
    return k

def generate_shapes(k, data, points, idlist, procrustes_distance_matrix, number_point):
    agg_clustering = AgglomerativeClustering(n_clusters=k, affinity='precomputed', linkage='complete', distance_threshold=None, compute_full_tree=True)

    # Perform clustering
    cluster_labels = agg_clustering.fit_predict(procrustes_distance_matrix)
    
    # Calculate the center point of each cluster
    unique_labels = np.unique(cluster_labels)
    cluster_centers = []

    for label in unique_labels:
        if label == -1:  # Skip noise points
            continue
        cluster_points = data[cluster_labels == label]

        cluster_points = total_procrustes_analysis(cluster_points)  # Align and standardize the cluster
        center = np.mean(cluster_points, axis=0)
        cluster_centers.append(center)

    cluster_centers = np.array(cluster_centers)
    shape_list = []
    shape_id_list = []
    max_t = 0
    
    # Calculate the maximum t
    for label in unique_labels:
        if label == -1:
            continue
        cluster_data = points[cluster_labels == label]  # cluster_num, 258 including two size data
        cluster_id = idlist[cluster_labels == label]
        #print(cluster_data.shape)
        #print(cluster_id.shape)
        shapes = PointsReader_cluster.read_points(cluster_data, number_point)
        asm_model = ActiveShapeModel(shapes, t_max=0, padding=False)
        mean_shape = asm_model.mean.reshape(1, -1, 2)
        evec = asm_model.evecs.transpose(1, 0).reshape(asm_model.modes, -1, 2)
        if asm_model.modes > max_t:
            max_t = asm_model.modes
    
    # Assign the actual maximum t
    for label in unique_labels:
        if label == -1:
            continue
        cluster_data = points[cluster_labels == label]  # cluster_num, 258 including two size data
        cluster_id = idlist[cluster_labels == label]
        shapes = PointsReader_cluster.read_points(cluster_data, number_point)
        asm_model = ActiveShapeModel(shapes, t_max=max_t, padding=True)
        mean_shape = asm_model.mean.reshape(1, -1, 2)
        evec = asm_model.evecs.transpose(1, 0).reshape(asm_model.modes, -1, 2)
        shape = np.concatenate((mean_shape, evec), axis=0)
        shape_list.append(shape)
        shape_id_list.append(cluster_id)

    shape_list = np.array(shape_list)

    return shape_list, shape_id_list

def find_max_numbered_file(folder_path):
    folder = Path(folder_path)
    max_number = float("-inf")
    max_numbered_file_path = None

    for file_path in folder.iterdir():
        if not file_path.is_file():
            continue
        match = re.search(r"(\d+)", file_path.name)
        if match:
            current_number = int(match.group())
            if current_number > max_number:
                max_number = current_number
                max_numbered_file_path = file_path

    return str(max_numbered_file_path) if max_numbered_file_path is not None else None

def train(train_set,val_set,shapes,shapes_id,number_points):
    from evaluate import evaluate1
    if SPGNet is None:
        raise ImportError(f"SPGNet import failed: {SPGNET_IMPORT_ERROR}")

    batch_size = 16
    epochs = 150
    learning_rate = 1e-4
    save_checkpoint = True
    max_dice = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dir_checkpoint = Path('./checkpoint')

    # Create dataloaders
    dl_generator, _, worker_init_fn = make_dataloader_seed_tools(_GLOBAL_SEED)
    loader_args = dict(
        batch_size=batch_size,
        num_workers=32,
        pin_memory=True,
        generator=dl_generator,
        worker_init_fn=worker_init_fn,
    )
    loader_args_val = dict(
        batch_size=1,
        num_workers=32,
        pin_memory=True,
        generator=dl_generator,
        worker_init_fn=worker_init_fn,
    )
    train_loader = DataLoader(train_set, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_args_val)
    
    n_train = len(train_loader)
    n_val = len(val_loader)
    
    logging.info(f'''Starting training:
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {learning_rate}
        Training size:   {n_train}
        Validation size: {n_val}
        Checkpoints:     {save_checkpoint}
        Device:          {device.type}
        Images scaling:  {1}
    ''')
    
    # Create Network
    
    shapes = torch.from_numpy(shapes).permute(1,2,3,0).to(device=device)   
    shape_prior = shapes.detach()    #.requires_grad_(False)
     
    net = SPGNet(in_channels = 3,n_classes = 2,img_size=256,shape_nclasses = shapes.size(3),n_evecs=shapes.size(0),shape_prior = shape_prior,number_point = number_points)
    net.to(device=device)
    
    # Set up the optimizer, the loss, the learning rate scheduler
    optimizer = optim.AdamW(net.parameters(), lr=learning_rate, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-6, amsgrad=False)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.9)

    criterion_lmks = nn.L1Loss()
    criterion_lmks_fine = nn.L1Loss()
    criterion_class = nn.BCELoss()
    criterion_segmap = nn.CrossEntropyLoss()
    
    lambda1 = 1
    lambda2 = 1
    lambda3 = 1
    lambda4 = 1
    lambda5 = 1
    lambda6 = 1
    global_step = 0
    
    # Begin training
    for epoch in range(1, epochs+1):
        net.train()
        epoch_loss = 0
        with tqdm(total=len(train_loader), desc=f'Epoch {epoch}/{epochs}', unit='atch') as pbar:
            for batch in train_loader:
                
                images = batch['image']
                true_masks = batch['mask']
                true_lmks = batch['lmk']
                numbers = batch['id_number']
                
                
                shape_class = torch.zeros(len(numbers), len(shapes_id))

                for bs in range(len(numbers)):
                    for i in range(len(shapes_id)):
                        if numbers[bs] in shapes_id[i]:
                            shape_class[bs][i] = 1


                true_shape_class = shape_class.float()

                images = images.to(device=device, dtype=torch.float32)
                true_lmks = true_lmks.to(device=device, dtype=torch.float32)
                true_masks = true_masks.to(device=device, dtype=torch.long)
                true_shape_class = true_shape_class.to(device=device, dtype=torch.float32)

                shape_class_pred,lmks_pred,fine_lmks,segmap= net(images)
                loss1 = lambda1*criterion_class(shape_class_pred,true_shape_class)
                loss2 = lambda2*criterion_lmks(lmks_pred,true_lmks) 
                loss3 = lambda3*criterion_lmks_fine(fine_lmks[-3],true_lmks)
                loss4 = lambda4*criterion_lmks_fine(fine_lmks[-2],true_lmks)
                loss5 = lambda5*criterion_lmks_fine(fine_lmks[-1],true_lmks)
                seg_ce = compute_ce_loss(criterion_segmap, segmap, true_masks, deterministic=_GLOBAL_DETERMINISTIC)
                loss6 = lambda6 * (
                    seg_ce
                    + dice_loss(
                        F.softmax(segmap, dim=1).float(),
                        F.one_hot(true_masks, 2).permute(0, 3, 1, 2).float(),
                        multiclass=True,
                    )
                )
                loss = loss1+loss2+loss3+loss4+loss5+loss6
                
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                pbar.update(1)
                global_step += 1
                epoch_loss += loss.item()

                pbar.set_postfix(**{'loss (batch)': loss.item()})
                division_step = len(train_loader)

                if global_step % division_step == 0:
                    fine_mean_dice_score = 0
                    segmap_mean_dice_score,fine_mean_dice_score = evaluate1(net, val_loader, device)
                    logging.info('Validation fine Dice score: {}'.format(fine_mean_dice_score))
                           
        if save_checkpoint and fine_mean_dice_score>max_dice: 
            max_dice =  fine_mean_dice_score 
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), str(dir_checkpoint / 'checkpoint_epoch{}.pth'.format(epoch)))
            logging.info(f'Checkpoint {epoch} saved!')

        scheduler.step()
    print("max_dice = "+str(max_dice))         


def train_smoke(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seg_only = bool(int(args.seg_only))
    seed = int(args.seed)
    deterministic = int(args.deterministic)
    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"

    smoke_epochs = int(args.epochs) if args.epochs and args.epochs > 0 else 1
    smoke_batch_size = int(args.batch_size) if args.batch_size and args.batch_size > 0 else 2
    smoke_num_workers = int(args.num_workers) if args.num_workers is not None and args.num_workers >= 0 else 0
    max_steps = int(args.max_steps) if args.max_steps and args.max_steps > 0 else 0
    max_val_batches = int(args.max_val_batches) if args.max_val_batches and args.max_val_batches > 0 else 0
    use_dice_loss = bool(int(args.use_dice_loss))
    dice_include_background = bool(int(args.dice_include_background))
    dice_lambda = float(args.dice_lambda)
    image_size = int(args.img_size) if args.img_size and args.img_size > 0 else 256
    learning_rate = float(args.lr)
    scheduler_name = str(args.scheduler).strip().lower()
    min_lr = float(args.min_lr)
    step_milestones_text = str(args.step_milestones)
    gamma = float(args.gamma)
    prior_forward = bool(int(args.prior_forward))
    seg_loss_only = bool(int(args.seg_loss_only))
    prior_mode = str(args.prior_mode).strip().lower()
    shape_class_target_mode = str(args.shape_class_target).strip().lower()
    prior_mix_mode = str(args.prior_mix_mode).strip().lower()
    prior_inject = bool(int(args.prior_inject))
    alpha_init = float(args.alpha_init)
    prior_bias_mode = str(args.prior_bias_mode).strip().lower()
    prior_bias_use_refined = bool(int(args.prior_bias_use_refined))
    inject_warmup_epochs = int(args.inject_warmup_epochs) if args.inject_warmup_epochs is not None else 0
    inject_warmup_start = float(args.inject_warmup_start)
    inject_warmup_mode = str(args.inject_warmup_mode).strip().lower()
    if prior_mix_mode not in {"sigmoid", "softmax", "uniform"}:
        raise ValueError(
            f"Invalid --prior_mix_mode='{args.prior_mix_mode}'. "
            "Expected one of: sigmoid, softmax, uniform."
        )
    if prior_bias_mode not in {"split_halves", "all_fg_shared"}:
        raise ValueError(
            f"Invalid --prior_bias_mode='{args.prior_bias_mode}'. "
            "Expected one of: split_halves, all_fg_shared."
        )
    if inject_warmup_mode not in {"linear"}:
        raise ValueError(
            f"Invalid --inject_warmup_mode='{args.inject_warmup_mode}'. "
            "Expected one of: linear."
        )
    best_metric_name = str(args.best_metric).strip().lower()
    if best_metric_name == "mean_fg":
        best_metric_name = "mean_dice"
    log_every_steps = int(args.log_every_steps) if args.log_every_steps and args.log_every_steps > 0 else 0
    auto_heartbeat_steps = 50 if log_every_steps <= 0 else 0
    effective_log_every_steps = log_every_steps if log_every_steps > 0 else auto_heartbeat_steps
    wandb_log_step = int(args.wandb_log_step) if args.wandb_log_step and args.wandb_log_step > 0 else 0
    use_pbar = not args.no_pbar
    allow_mask_fallback_png = bool(int(args.allow_mask_fallback_png))
    if seg_only and seg_loss_only:
        log_line("NOTE: --seg_loss_only has no extra effect when --seg_only=1.", use_pbar=use_pbar)
    if (not seg_only) and (not prior_forward) and (not seg_loss_only):
        raise ValueError(
            "Invalid combo: seg_only=0 + prior_forward=0 + seg_loss_only=0. "
            "When prior_forward=0, use seg_loss_only=1 (no shape/lmk losses)."
        )
    if prior_inject and (seg_only or (not prior_forward)):
        log_line(
            "NOTE: --prior_inject=1 has no effect when seg_only=1 or prior_forward=0.",
            use_pbar=use_pbar,
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_log_path = out_dir / "train.log"
    set_run_log_file(run_log_path)
    log_line(f"Saving smoke log to: {run_log_path}", use_pbar=use_pbar)
    setup_reproducibility(seed=seed, deterministic=deterministic, use_pbar=use_pbar)
    log_line(f"Run reproducibility flags: seed={seed}, deterministic={deterministic}", use_pbar=use_pbar)
    log_line(
        f"Runtime device: {device} ({device_name}), torch={torch.__version__}, cuda_available={cuda_ok}",
        use_pbar=use_pbar,
    )
    wandb_run = None

    data_root = Path(args.data_root)
    layout = Layout(
        train_name=args.train_name,
        val_name=args.val_name,
        img_dir=args.img_dir,
        mask_dir=args.mask_dir,
        lmk_dir=args.lmk_dir,
        lmk_ext=args.lmk_ext,
    )
    root_mode = detect_root_mode(data_root, layout=layout)
    if root_mode == "split_root":
        log_line(
            "[PathResolver] data_root is split-root; train/val will resolve to the same split root.",
            use_pbar=use_pbar,
        )

    train_root = resolve_split_root(data_root, "train", layout=layout)
    val_root = resolve_split_root(data_root, "val", layout=layout)
    train_dirs = resolve_dirs(train_root, layout=layout)
    val_dirs = resolve_dirs(val_root, layout=layout)
    log_line(print_resolved(data_root, "train", layout=layout), use_pbar=use_pbar)
    log_line(print_resolved(data_root, "val", layout=layout), use_pbar=use_pbar)

    mask_map, raw_unique_auto, n_mask_auto = resolve_mask_map(
        args.mask_map,
        train_dirs.masks_dir,
        n_classes=args.n_classes,
        sample_n=int(args.mask_auto_samples),
    )
    ce_weights_vals = parse_ce_weights(args.ce_weights, args.n_classes)
    for src, dst in mask_map.items():
        if dst < 0 or dst >= args.n_classes:
            raise ValueError(f"mask_map value {src}:{dst} is outside [0, {args.n_classes - 1}]")
    if best_metric_name not in {"mean_dice", "hmean", "min", "mean_iou", "hmean_iou"}:
        raise ValueError(f"Unsupported --best_metric: {best_metric_name}")

    root_logger = logging.getLogger()
    prev_log_level = root_logger.level
    root_logger.setLevel(logging.WARNING)
    train_set = SmokePitDataset(
        train_root,
        in_channels=args.in_channels,
        mask_map=mask_map,
        image_size=image_size,
        resolved_dirs=train_dirs,
        lmk_format=args.lmk_format,
        lmk_ext=args.lmk_ext,
        allow_mask_fallback_png=allow_mask_fallback_png,
        require_lmks=(not seg_only) and prior_forward,
        number_points_hint=int(args.number_point),
    )
    val_set = SmokePitDataset(
        val_root,
        in_channels=args.in_channels,
        mask_map=mask_map,
        image_size=image_size,
        resolved_dirs=val_dirs,
        lmk_format=args.lmk_format,
        lmk_ext=args.lmk_ext,
        allow_mask_fallback_png=allow_mask_fallback_png,
        require_lmks=(not seg_only) and prior_forward,
        number_points_hint=int(args.number_point),
    )
    root_logger.setLevel(prev_log_level)

    map_src = "auto" if str(args.mask_map).strip().lower() == "auto" else "explicit"
    log_line(
        f"mask_map source={map_src}, sampled_masks={n_mask_auto}, raw_unique={raw_unique_auto}, mapping={mask_map}",
        use_pbar=use_pbar,
    )
    raw_unique, mapped_unique = train_set.inspect_mapping(0)
    log_line(f"mask unique raw->mapped (sample0): {raw_unique} -> {mapped_unique}", use_pbar=use_pbar)

    shapes_id_smoke: list[np.ndarray] = []
    id_to_shape_classes: dict[int, list[int]] = {}
    effective_shape_target_mode = "ones"
    prior_cluster_k = 0

    if seg_only:
        number_points = int(args.number_point) if int(args.number_point) > 0 else 128
        shape_nclasses = 1
        n_evecs = 2
        shape_prior = torch.zeros((n_evecs, number_points, 2, shape_nclasses), dtype=torch.float32)
    else:
        if not prior_forward:
            number_points = int(args.number_point) if int(args.number_point) > 0 else 128
            shape_nclasses = 1
            n_evecs = 2
            shape_prior = torch.zeros((n_evecs, number_points, 2, shape_nclasses), dtype=torch.float32)
            effective_shape_target_mode = "ones"
            log_line(
                f"Prior forward disabled: using placeholder shape_prior with shape="
                f"{tuple(shape_prior.shape)}; number_points={number_points}",
                use_pbar=use_pbar,
            )
        else:
            number_points = train_set.number_points
            if prior_mode == "cluster":
                shape_prior, shapes_id_smoke, prior_cluster_k = build_smoke_cluster_shape_prior(
                    train_set=train_set,
                    device=device,
                    number_points=number_points,
                    prior_k=int(args.prior_k),
                )
                id_to_shape_classes = build_shape_class_lookup(shapes_id_smoke)
            else:
                shape_prior = build_smoke_shape_prior(train_set, device=device)

            if shape_class_target_mode == "auto":
                effective_shape_target_mode = "cluster" if prior_mode == "cluster" else "ones"
            else:
                effective_shape_target_mode = shape_class_target_mode

            if effective_shape_target_mode == "cluster" and not id_to_shape_classes:
                log_line(
                    "WARNING: shape_class_target=cluster requested but no cluster lookup is available; falling back to ones.",
                    use_pbar=use_pbar,
                )
                effective_shape_target_mode = "ones"

            shape_nclasses = int(shape_prior.size(3))
            n_evecs = int(shape_prior.size(0))

            log_line(
                f"Shape prior mode: {prior_mode}; shape_nclasses={shape_nclasses}; n_evecs={n_evecs}; "
                f"number_points={number_points}; shape_class_target={effective_shape_target_mode}"
                + (f"; cluster_k={prior_cluster_k}" if prior_mode == "cluster" else ""),
                use_pbar=use_pbar,
            )

    spgnet_cls = SPGNet
    if seg_only and spgnet_cls is None:
        spgnet_cls, compat_err = import_spgnet_with_compat()
        if spgnet_cls is None:
            raise ImportError(
                "seg_only=1 requires SPGNet to be importable (encoder+decoder baseline). "
                f"Current import error: {compat_err}"
            )

    if spgnet_cls is None:
        log_line(f"WARNING: SPGNet import failed, using smoke fallback net: {SPGNET_IMPORT_ERROR}", use_pbar=use_pbar)
        net = SmokeFallbackNet(
            in_channels=args.in_channels,
            n_classes=args.n_classes,
            shape_nclasses=shape_nclasses,
            number_points=number_points,
            shape_prior=shape_prior,
            prior_inject=prior_inject,
            alpha_init=alpha_init,
        )
    else:
        net = spgnet_cls(
            in_channels=args.in_channels,
            n_classes=args.n_classes,
            img_size=image_size,
            shape_nclasses=shape_nclasses,
            n_evecs=n_evecs,
            shape_prior=shape_prior,
            number_point=number_points,
            prior_inject=prior_inject,
            alpha_init=alpha_init,
        )
        if net.decoder.final_seg.out_channels != args.n_classes:
            in_ch = net.decoder.final_seg.in_channels
            kernel_size = net.decoder.final_seg.kernel_size
            padding = net.decoder.final_seg.padding
            net.decoder.final_seg = nn.Conv2d(in_ch, args.n_classes, kernel_size=kernel_size, padding=padding)
    net.to(device=device)

    optimizer = optim.AdamW(
        net.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.999),
        eps=1e-08,
        weight_decay=1e-6,
        amsgrad=False,
    )
    scheduler = None
    step_milestones_epochs: list[int] = []
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, smoke_epochs),
            eta_min=min_lr,
        )
    elif scheduler_name == "step":
        step_milestones_epochs = parse_step_milestones(step_milestones_text, smoke_epochs)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=step_milestones_epochs,
            gamma=gamma,
        )
    criterion_lmks = nn.L1Loss()
    criterion_lmks_fine = nn.L1Loss()
    criterion_class = nn.BCELoss()
    ce_weights = None
    if ce_weights_vals is not None:
        ce_weights = torch.tensor(ce_weights_vals, dtype=torch.float32, device=device)
    criterion_segmap = nn.CrossEntropyLoss(weight=ce_weights)

    train_sampler = None
    n_has_target = None
    n_total = len(train_set)
    target_raw_values = []
    dl_generator, sampler_generator, worker_init_fn = make_dataloader_seed_tools(seed)
    if args.sampler_mode == "has2":
        train_sampler, n_has_target, n_total, target_raw_values = build_has_target_sampler(
            train_set=train_set,
            mask_map=mask_map,
            sampler_target=args.sampler_target,
            sampler_alpha=float(args.sampler_alpha),
            sampler_generator=sampler_generator,
        )
        log_line(
            f"Sampler(has2): n_has_target={n_has_target}/{n_total}, alpha={float(args.sampler_alpha)}, "
            f"target={args.sampler_target}, raw_values={target_raw_values}",
            use_pbar=use_pbar,
        )

    train_loader = DataLoader(
        train_set,
        batch_size=smoke_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=False,
        num_workers=smoke_num_workers,
        pin_memory=False,
        generator=dl_generator,
        worker_init_fn=worker_init_fn if smoke_num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=smoke_num_workers,
        pin_memory=False,
        generator=dl_generator,
        worker_init_fn=worker_init_fn if smoke_num_workers > 0 else None,
    )

    best_ckpt = out_dir / "best.pth"
    last_ckpt = out_dir / "last.pth"
    summary_path = out_dir / "summary.json"
    run_name = str(args.wandb_name).strip() if str(args.wandb_name).strip() else out_dir.name
    best_score = -1.0
    best_epoch = 0
    best_snapshot = {
        "d1": 0.0,
        "d2": 0.0,
        "i1": 0.0,
        "i2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "mean_dice": 0.0,
        "hmean": 0.0,
        "mean_iou": 0.0,
        "hmean_iou": 0.0,
        "mean_precision": 0.0,
        "hmean_precision": 0.0,
    }

    log_line(
        f"Smoke mode: epochs={smoke_epochs}, batch_size={smoke_batch_size}, "
        f"num_workers={smoke_num_workers}, max_steps={max_steps if max_steps > 0 else 'all'}, "
        f"max_val_batches={max_val_batches if max_val_batches > 0 else 'all'}, "
        f"log_every_steps={log_every_steps if log_every_steps > 0 else f'auto({effective_log_every_steps})'}, "
        f"img_size={image_size}, seg_only={int(seg_only)}, "
        f"prior_forward={int(prior_forward)}, seg_loss_only={int(seg_loss_only)}, "
        f"prior_mix_mode={prior_mix_mode}, prior_inject={int(prior_inject)}, alpha_init={alpha_init}, "
        f"prior_bias_mode={prior_bias_mode}, prior_bias_use_refined={int(prior_bias_use_refined)}, "
        f"inject_warmup_epochs={inject_warmup_epochs}, inject_warmup_start={inject_warmup_start}, "
        f"inject_warmup_mode={inject_warmup_mode}",
        use_pbar=use_pbar,
    )
    log_line(f"Using ce_weights: {ce_weights_vals if ce_weights_vals is not None else 'None'}", use_pbar=use_pbar)
    log_line(
        f"Using dice_loss: {int(use_dice_loss)}, include_background: {int(dice_include_background)}, "
        f"dice_lambda: {dice_lambda}",
        use_pbar=use_pbar,
    )
    log_line(
        f"Optimizer: AdamW lr={learning_rate:.8f}; scheduler={scheduler_name}"
        + (
            f" min_lr={min_lr:.8f}"
            if scheduler_name == "cosine"
            else f" milestones={step_milestones_epochs} gamma={gamma}"
            if scheduler_name == "step"
            else ""
        ),
        use_pbar=use_pbar,
    )
    log_line(
        "Segmentation contract: CrossEntropyLoss consumes raw decoder logits (no sigmoid/softmax before CE).",
        use_pbar=use_pbar,
    )
    if bool(deterministic) and cuda_ok:
        log_line(
            "Deterministic CUDA compatibility: CE/NLL part is computed on CPU in deterministic mode.",
            use_pbar=use_pbar,
        )

    wandb_cfg = {
        "seg_only": int(seg_only),
        "prior_forward": int(prior_forward),
        "seg_loss_only": int(seg_loss_only),
        "prior_mix_mode": prior_mix_mode,
        "prior_inject": int(prior_inject),
        "alpha_init": float(alpha_init),
        "prior_bias_mode": prior_bias_mode,
        "prior_bias_use_refined": int(prior_bias_use_refined),
        "inject_warmup_epochs": int(inject_warmup_epochs),
        "inject_warmup_start": float(inject_warmup_start),
        "inject_warmup_mode": inject_warmup_mode,
        "epochs": smoke_epochs,
        "batch_size": smoke_batch_size,
        "num_workers": smoke_num_workers,
        "max_steps": max_steps,
        "max_val_batches": max_val_batches,
        "img_size": image_size,
        "n_classes": int(args.n_classes),
        "in_channels": int(args.in_channels),
        "best_metric": best_metric_name,
        "mask_map": ",".join([f"{k}:{v}" for k, v in sorted(mask_map.items())]),
        "mask_map_source": map_src,
        "mask_raw_unique_auto": raw_unique_auto,
        "mask_auto_samples": int(n_mask_auto),
        "ce_weights": ce_weights_vals if ce_weights_vals is not None else [],
        "use_dice_loss": int(use_dice_loss),
        "dice_include_background": int(dice_include_background),
        "dice_lambda": float(dice_lambda),
        "lr": float(learning_rate),
        "scheduler": scheduler_name,
        "min_lr": float(min_lr),
        "step_milestones": step_milestones_text,
        "gamma": float(gamma),
        "prior_mode": prior_mode,
        "prior_k": int(args.prior_k),
        "prior_cluster_k": int(prior_cluster_k),
        "shape_class_target": effective_shape_target_mode,
        "sampler_mode": str(args.sampler_mode),
        "sampler_alpha": float(args.sampler_alpha),
        "sampler_target": int(args.sampler_target),
        "sampler_target_raw_values": target_raw_values,
        "sampler_n_has_target": n_has_target if n_has_target is not None else -1,
        "sampler_n_total": int(n_total),
        "train_size": len(train_set),
        "val_size": len(val_set),
        "out_dir": str(out_dir),
        "wandb_log_step": int(wandb_log_step),
        "seed": int(seed),
        "deterministic": int(deterministic),
    }
    try:
        wandb_run = init_wandb_run(args, out_dir=out_dir, extra_config=wandb_cfg)
        if wandb_run is not None:
            try:
                import wandb  # type: ignore
                wandb.config.update(
                    {"seed": int(seed), "deterministic": int(deterministic)},
                    allow_val_change=True,
                )
            except Exception as e:
                log_line(f"WARNING: W&B seed config update failed: {e}", use_pbar=use_pbar)
            log_line(f"W&B enabled: project={args.wandb_project}, run={wandb_run.name}", use_pbar=use_pbar)
    except Exception as e:
        wandb_run = None
        if str(args.wandb_mode).strip().lower() == "online" and _is_wandb_auth_error(e):
            log_line(
                "WARNING: W&B online auth failed; retrying in offline mode. "
                "To fix online auth in this env: `python -m wandb login --relogin`",
                use_pbar=use_pbar,
            )
            old_mode = args.wandb_mode
            args.wandb_mode = "offline"
            try:
                wandb_run = init_wandb_run(args, out_dir=out_dir, extra_config=wandb_cfg)
                if wandb_run is not None:
                    log_line(
                        f"W&B fallback enabled: mode=offline, project={args.wandb_project}, run={wandb_run.name}",
                        use_pbar=use_pbar,
                    )
            except Exception as e2:
                wandb_run = None
                log_line(f"WARNING: W&B offline fallback also failed, continue without W&B. error={e2}", use_pbar=use_pbar)
            finally:
                args.wandb_mode = old_mode
        if wandb_run is None:
            log_line(f"WARNING: W&B init failed, continue without W&B. error={e}", use_pbar=use_pbar)

    collapse_bg_epochs = 0
    epoch_pbar = tqdm(
        total=smoke_epochs,
        desc="Epochs",
        unit="epoch",
        dynamic_ncols=True,
        disable=not use_pbar,
        file=sys.stdout,
    )
    global_step = 0
    curve_history = []
    missing_shape_class_ids: set[int] = set()
    try:
        for epoch in range(1, smoke_epochs + 1):
            net.train()
            epoch_loss = 0.0
            epoch_steps = 0
            seg_ce_sum = 0.0
            seg_dice_sum = 0.0
            if inject_warmup_epochs <= 0:
                inject_scale = 1.0
            else:
                if inject_warmup_mode == "linear":
                    t = float(epoch) / float(max(inject_warmup_epochs, 1))
                    t = max(0.0, min(1.0, t))
                    inject_scale = float(inject_warmup_start + (1.0 - inject_warmup_start) * t)
                else:
                    raise ValueError(
                        f"Unsupported inject_warmup_mode='{inject_warmup_mode}'. Expected one of: linear."
                    )
            if seg_only or seg_loss_only:
                class_sum = lmk_sum = refine1_sum = refine2_sum = refine3_sum = 0.0
            else:
                class_sum = 0.0
                lmk_sum = 0.0
                refine1_sum = 0.0
                refine2_sum = 0.0
                refine3_sum = 0.0
            prior_bias_abs_sum = 0.0
            prior_bias_max_sum = 0.0
            prior_bias_steps = 0
            for step, batch in enumerate(train_loader, start=1):
                if max_steps > 0 and step > max_steps:
                    break

                images = batch["image"].to(device=device, dtype=torch.float32)
                true_masks = batch["mask"].to(device=device, dtype=torch.long)
                if seg_only:
                    segmap = net(images, seg_only=True)
                    seg_ce = compute_ce_loss(criterion_segmap, segmap, true_masks, deterministic=deterministic)
                    seg_dice = torch.tensor(0.0, device=device)
                    if use_dice_loss:
                        seg_prob = F.softmax(segmap, dim=1).float()
                        seg_target = F.one_hot(true_masks, args.n_classes).permute(0, 3, 1, 2).float()
                        if not dice_include_background and seg_prob.size(1) > 1:
                            seg_prob = seg_prob[:, 1:, ...]
                            seg_target = seg_target[:, 1:, ...]
                        seg_dice = dice_loss(seg_prob, seg_target, multiclass=True)
                    loss = seg_ce + dice_lambda * seg_dice
                elif seg_loss_only:
                    segmap = extract_seg_logits(
                        net(
                            images,
                            prior_forward=prior_forward,
                            prior_mix_mode=prior_mix_mode,
                            prior_inject=prior_inject,
                            prior_bias_mode=prior_bias_mode,
                            prior_bias_use_refined=prior_bias_use_refined,
                            inject_scale=inject_scale,
                        )
                    )
                    seg_ce = compute_ce_loss(criterion_segmap, segmap, true_masks, deterministic=deterministic)
                    seg_dice = torch.tensor(0.0, device=device)
                    if use_dice_loss:
                        seg_prob = F.softmax(segmap, dim=1).float()
                        seg_target = F.one_hot(true_masks, args.n_classes).permute(0, 3, 1, 2).float()
                        if not dice_include_background and seg_prob.size(1) > 1:
                            seg_prob = seg_prob[:, 1:, ...]
                            seg_target = seg_target[:, 1:, ...]
                        seg_dice = dice_loss(seg_prob, seg_target, multiclass=True)
                    loss = seg_ce + dice_lambda * seg_dice
                else:
                    true_lmks = batch["lmk"].to(device=device, dtype=torch.float32)
                    shape_class_pred, lmks_pred, fine_lmks, segmap = net(
                        images,
                        prior_forward=prior_forward,
                        prior_mix_mode=prior_mix_mode,
                        prior_inject=prior_inject,
                        prior_bias_mode=prior_bias_mode,
                        prior_bias_use_refined=prior_bias_use_refined,
                        inject_scale=inject_scale,
                    )
                    if effective_shape_target_mode == "cluster":
                        true_shape_class = torch.zeros(
                            (images.size(0), shape_class_pred.size(1)),
                            device=device,
                            dtype=torch.float32,
                        )
                        batch_ids_obj = batch.get("id_number", [])
                        if torch.is_tensor(batch_ids_obj):
                            batch_ids = [int(v) for v in batch_ids_obj.detach().cpu().tolist()]
                        else:
                            batch_ids = [int(v) for v in batch_ids_obj]
                        for bs_idx, sample_id in enumerate(batch_ids):
                            cls_list = id_to_shape_classes.get(int(sample_id), [])
                            if cls_list:
                                true_shape_class[bs_idx, cls_list] = 1.0
                            else:
                                # Keep training robust when a sample is missing in clustering map.
                                true_shape_class[bs_idx, :] = 1.0
                                missing_shape_class_ids.add(int(sample_id))
                    else:
                        true_shape_class = torch.ones(
                            (images.size(0), shape_class_pred.size(1)),
                            device=device,
                            dtype=torch.float32,
                        )

                    loss1 = criterion_class(shape_class_pred, true_shape_class)
                    loss2 = criterion_lmks(lmks_pred, true_lmks)
                    loss3 = criterion_lmks_fine(fine_lmks[-3], true_lmks)
                    loss4 = criterion_lmks_fine(fine_lmks[-2], true_lmks)
                    loss5 = criterion_lmks_fine(fine_lmks[-1], true_lmks)
                    seg_ce = compute_ce_loss(criterion_segmap, segmap, true_masks, deterministic=deterministic)
                    seg_dice = torch.tensor(0.0, device=device)
                    if use_dice_loss:
                        seg_prob = F.softmax(segmap, dim=1).float()
                        seg_target = F.one_hot(true_masks, args.n_classes).permute(0, 3, 1, 2).float()
                        if not dice_include_background and seg_prob.size(1) > 1:
                            seg_prob = seg_prob[:, 1:, ...]
                            seg_target = seg_target[:, 1:, ...]
                        seg_dice = dice_loss(seg_prob, seg_target, multiclass=True)
                    loss6 = seg_ce + dice_lambda * seg_dice
                    loss = loss1 + loss2 + loss3 + loss4 + loss5 + loss6

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                epoch_steps += 1
                global_step += 1
                seg_ce_sum += float(seg_ce.item())
                seg_dice_sum += float(seg_dice.item())
                if (not seg_only) and (not seg_loss_only):
                    class_sum += float(loss1.item())
                    lmk_sum += float(loss2.item())
                    refine1_sum += float(loss3.item())
                    refine2_sum += float(loss4.item())
                    refine3_sum += float(loss5.item())
                if prior_inject and (not seg_only) and prior_forward:
                    model_ref = unwrap_model(net)
                    pb_mean = getattr(model_ref, "_last_prior_bias_abs_mean", None)
                    pb_max = getattr(model_ref, "_last_prior_bias_abs_max", None)
                    if pb_mean is not None:
                        prior_bias_abs_sum += float(pb_mean.item() if torch.is_tensor(pb_mean) else pb_mean)
                        prior_bias_steps += 1
                    if pb_max is not None:
                        prior_bias_max_sum += float(pb_max.item() if torch.is_tensor(pb_max) else pb_max)

                if wandb_run is not None and wandb_log_step > 0 and (step % wandb_log_step == 0):
                    step_log = {
                        "step": global_step,
                        "train_step/loss_total": float(loss.item()),
                        "train_step/loss_seg_ce": float(seg_ce.item()),
                        "train_step/loss_seg_dice": float(seg_dice.item()),
                    }
                    if seg_only or seg_loss_only:
                        step_log["train_step/loss_seg_total"] = float(loss.item())
                    else:
                        step_log["train_step/loss_class"] = float(loss1.item())
                        step_log["train_step/loss_lmk"] = float(loss2.item())
                        step_log["train_step/loss_refine1"] = float(loss3.item())
                        step_log["train_step/loss_refine2"] = float(loss4.item())
                        step_log["train_step/loss_refine3"] = float(loss5.item())
                        step_log["train_step/loss_shape_total"] = float(
                            loss1.item() + loss2.item() + loss3.item() + loss4.item() + loss5.item()
                        )
                        step_log["train_step/loss_seg_total"] = float(loss6.item())
                    wandb_run.log(step_log)

                if effective_log_every_steps > 0 and step % effective_log_every_steps == 0:
                    step_total = max_steps if max_steps > 0 else len(train_loader)
                    log_line(
                        f"epoch {epoch}/{smoke_epochs} step {step}/{step_total} loss={loss.item():.6f}",
                        use_pbar=use_pbar,
                    )

            (
                per_class_dice,
                per_class_iou,
                per_class_precision,
                mean_fg_dice,
                mean_fg_iou,
                mean_fg_precision,
                hmean_precision,
                pred_unique,
                pred_fg_ratio,
                gt_fg_ratio,
            ) = evaluate_smoke(
                net,
                val_loader,
                device=device,
                n_classes=args.n_classes,
                max_val_batches=max_val_batches,
                seg_only=seg_only,
                prior_forward=prior_forward,
                prior_mix_mode=prior_mix_mode,
                prior_inject=prior_inject,
                prior_bias_mode=prior_bias_mode,
                prior_bias_use_refined=prior_bias_use_refined,
            )
            if pred_fg_ratio < 1e-4:
                collapse_bg_epochs += 1
            else:
                collapse_bg_epochs = 0
            collapse_flag = collapse_bg_epochs >= 2

            avg_loss = (epoch_loss / epoch_steps) if epoch_steps > 0 else 0.0
            d1 = float(per_class_dice.get("dice_1", 0.0))
            d2 = float(per_class_dice.get("dice_2", 0.0))
            mean_dice = float(mean_fg_dice)
            hmean = (2.0 * d1 * d2) / (d1 + d2 + 1e-8)
            i1 = float(per_class_iou.get("iou_1", 0.0))
            i2 = float(per_class_iou.get("iou_2", 0.0))
            p1 = float(per_class_precision.get("precision_1", 0.0))
            p2 = float(per_class_precision.get("precision_2", 0.0))
            mean_iou = float(mean_fg_iou)
            hmean_iou = (2.0 * i1 * i2) / (i1 + i2 + 1e-8)
            min12 = min(d1, d2)
            prior_bias_abs_mean = float(prior_bias_abs_sum / prior_bias_steps) if prior_bias_steps > 0 else 0.0
            prior_bias_abs_max = float(prior_bias_max_sum / prior_bias_steps) if prior_bias_steps > 0 else 0.0
            model_ref = unwrap_model(net)
            fg_classes = max(int(args.n_classes) - 1, 0)
            prior_alpha_vals = []
            if hasattr(model_ref, "prior_alpha") and fg_classes > 0:
                alpha_tensor = getattr(model_ref, "prior_alpha").detach().cpu().view(-1)
                prior_alpha_vals = [float(v) for v in alpha_tensor[:fg_classes].tolist()]

            if best_metric_name == "mean_dice":
                current_score = mean_dice
            elif best_metric_name == "hmean":
                current_score = hmean
            elif best_metric_name == "mean_iou":
                current_score = mean_iou
            elif best_metric_name == "hmean_iou":
                current_score = hmean_iou
            else:
                current_score = min12

            is_new_best = current_score >= best_score
            if is_new_best:
                best_score = current_score
                best_epoch = epoch
                torch.save(net.state_dict(), str(best_ckpt))
                best_snapshot = {
                    "d1": d1,
                    "d2": d2,
                    "i1": i1,
                    "i2": i2,
                    "p1": p1,
                    "p2": p2,
                    "mean_dice": mean_dice,
                    "hmean": hmean,
                    "mean_iou": mean_iou,
                    "hmean_iou": hmean_iou,
                    "mean_precision": mean_fg_precision,
                    "hmean_precision": hmean_precision,
                }

            current_lr = float(optimizer.param_groups[0]["lr"])
            summary = (
                f"epoch {epoch}/{smoke_epochs} lr={current_lr:.8f} avg_loss={avg_loss:.6f} "
                f"d1={d1:.6f} d2={d2:.6f} i1={i1:.6f} i2={i2:.6f} "
                f"p1={p1:.6f} p2={p2:.6f} mp={mean_fg_precision:.6f} hp={hmean_precision:.6f} "
                f"mean_dice={mean_dice:.6f} hmean={hmean:.6f} "
                f"mean_iou={mean_iou:.6f} hmean_iou={hmean_iou:.6f} "
                f"pred_fg_ratio={pred_fg_ratio:.6f} gt_fg_ratio={gt_fg_ratio:.6f} "
                f"best_metric={best_metric_name} best_score={best_score:.6f} best_epoch={best_epoch} "
                f"inject_scale={inject_scale:.6f}"
            )
            if prior_inject and prior_forward and (not seg_only):
                summary += (
                    f" prior_bias_abs_mean={prior_bias_abs_mean:.6f} "
                    f"prior_bias_abs_max={prior_bias_abs_max:.6f} alpha={prior_alpha_vals}"
                )
            summary += (
                f" prior_bias_mode={prior_bias_mode} "
                f"prior_bias_use_refined={int(prior_bias_use_refined)}"
            )
            if collapse_flag:
                summary += " warning=collapse_to_background"

            if use_pbar:
                epoch_pbar.set_postfix(
                    {
                        "loss": f"{avg_loss:.4f}",
                        "d1": f"{d1:.4f}",
                        "d2": f"{d2:.4f}",
                        "i1": f"{i1:.4f}",
                        "i2": f"{i2:.4f}",
                        "mdc": f"{mean_dice:.4f}",
                        "miu": f"{mean_iou:.4f}",
                        "hmg": f"{hmean:.4f}",
                        "pfg": f"{pred_fg_ratio:.4f}",
                        "best": f"{best_score:.4f}",
                    }
                )
                epoch_pbar.update(1)

            if wandb_run is not None:
                epoch_log = {
                    "epoch": epoch,
                    "train/loss_total": float(avg_loss),
                    "train/loss_seg_ce": float(seg_ce_sum / max(epoch_steps, 1)),
                    "train/loss_seg_dice": float(seg_dice_sum / max(epoch_steps, 1)),
                    "train/lr": float(optimizer.param_groups[0]["lr"]),
                    "train/inject_scale": float(inject_scale),
                    "val/mean_dice": float(mean_dice),
                    "val/hmean_dice": float(hmean),
                    "val/mean_iou": float(mean_iou),
                    "val/hmean_iou": float(hmean_iou),
                    "val/mean_precision": float(mean_fg_precision),
                    "val/hmean_precision": float(hmean_precision),
                    "val/pred_fg_ratio": float(pred_fg_ratio),
                    "val/gt_fg_ratio": float(gt_fg_ratio),
                    "val/collapse_flag": int(collapse_flag),
                    "best/score": float(best_score),
                    "best/epoch": int(best_epoch),
                    "best/is_best_epoch": int(is_new_best),
                    # Requested single-metric curves
                    "curves/avg_loss": float(avg_loss),
                    "curves/dice1_sella": float(d1),
                    "curves/dice2_clival_recess": float(d2),
                    "curves/dice2_Cliva_recess": float(d2),
                    "curves/iou1_sella": float(i1),
                    "curves/iou2_clival_recess": float(i2),
                    "curves/iou2_Cliva_recess": float(i2),
                    "curves/hmean_dice": float(hmean),
                    "curves/hmean_iou": float(hmean_iou),
                    "curves/pred_fg_ratio": float(pred_fg_ratio),
                    "curves/gt_fg_ratio": float(gt_fg_ratio),
                    # Alias under val/* for easier dashboard filtering
                    "val/dice1_sella": float(d1),
                    "val/dice2_clival_recess": float(d2),
                    "val/iou1_sella": float(i1),
                    "val/iou2_clival_recess": float(i2),
                    "val/precision_sella": float(p1),
                    "val/precision_clival": float(p2),
                }
                if seg_only or seg_loss_only:
                    epoch_log["train/loss_seg_total"] = float(avg_loss)
                else:
                    epoch_log["train/loss_class"] = float(class_sum / max(epoch_steps, 1))
                    epoch_log["train/loss_lmk"] = float(lmk_sum / max(epoch_steps, 1))
                    epoch_log["train/loss_refine1"] = float(refine1_sum / max(epoch_steps, 1))
                    epoch_log["train/loss_refine2"] = float(refine2_sum / max(epoch_steps, 1))
                    epoch_log["train/loss_refine3"] = float(refine3_sum / max(epoch_steps, 1))
                    epoch_log["train/loss_shape_total"] = float(
                        epoch_log["train/loss_class"]
                        + epoch_log["train/loss_lmk"]
                        + epoch_log["train/loss_refine1"]
                        + epoch_log["train/loss_refine2"]
                        + epoch_log["train/loss_refine3"]
                    )
                    epoch_log["train/loss_seg_total"] = float(
                        epoch_log["train/loss_seg_ce"] + dice_lambda * epoch_log["train/loss_seg_dice"]
                    )
                for k, v in per_class_dice.items():
                    epoch_log[f"val/{k}"] = float(v)
                for k, v in per_class_iou.items():
                    epoch_log[f"val/{k}"] = float(v)
                for k, v in per_class_precision.items():
                    epoch_log[f"val/{k}"] = float(v)
                if prior_inject and prior_forward and (not seg_only):
                    epoch_log["train/prior_bias_abs_mean"] = float(prior_bias_abs_mean)
                    epoch_log["train/prior_bias_abs_max"] = float(prior_bias_abs_max)
                    for idx, val in enumerate(prior_alpha_vals, start=1):
                        epoch_log[f"model/prior_alpha_fg{idx}"] = float(val)
                wandb_run.log(epoch_log)
                curve_history.append(
                    {
                        "epoch": int(epoch),
                        "pred_fg_ratio": float(pred_fg_ratio),
                        "gt_fg_ratio": float(gt_fg_ratio),
                    }
                )
            log_line(summary, use_pbar=use_pbar)
            if (not seg_only) and (not seg_loss_only) and effective_shape_target_mode == "cluster" and missing_shape_class_ids:
                miss_preview = sorted(missing_shape_class_ids)[:10]
                log_line(
                    f"WARNING: {len(missing_shape_class_ids)} samples missing cluster shape labels; "
                    f"falling back to all-ones target for those ids (preview={miss_preview})",
                    use_pbar=use_pbar,
                )
            if scheduler is not None:
                scheduler.step()
    finally:
        epoch_pbar.close()

    torch.save(net.state_dict(), str(last_ckpt))
    log_line(f"Saved last checkpoint: {last_ckpt}", use_pbar=use_pbar)
    if not best_ckpt.exists():
        torch.save(net.state_dict(), str(best_ckpt))
        log_line(f"Saved fallback best checkpoint: {best_ckpt}", use_pbar=use_pbar)
    try:
        summary_obj = {
            "run_name": run_name,
            "epochs": int(smoke_epochs),
            "lr": float(learning_rate),
            "scheduler": scheduler_name,
            "prior_forward": int(prior_forward),
            "seg_loss_only": int(seg_loss_only),
            "prior_mix_mode": prior_mix_mode,
            "prior_inject": int(prior_inject),
            "alpha_init": float(alpha_init),
            "prior_bias_mode": prior_bias_mode,
            "prior_bias_use_refined": int(prior_bias_use_refined),
            "inject_warmup_epochs": int(inject_warmup_epochs),
            "inject_warmup_start": float(inject_warmup_start),
            "inject_warmup_mode": inject_warmup_mode,
            "prior_mode": prior_mode,
            "prior_k": int(args.prior_k),
            "prior_cluster_k": int(prior_cluster_k),
            "shape_class_target": effective_shape_target_mode,
            "seed": int(seed),
            "deterministic": int(deterministic),
            "best_metric": best_metric_name,
            "best_score": float(best_score),
            "best_epoch": int(best_epoch),
            "best_d1": float(best_snapshot["d1"]),
            "best_d2": float(best_snapshot["d2"]),
            "best_i1": float(best_snapshot["i1"]),
            "best_i2": float(best_snapshot["i2"]),
            "best_precision_sella": float(best_snapshot["p1"]),
            "best_precision_clival": float(best_snapshot["p2"]),
            "best_mean_dice": float(best_snapshot["mean_dice"]),
            "best_hmean": float(best_snapshot["hmean"]),
            "best_mean_iou": float(best_snapshot["mean_iou"]),
            "best_hmean_iou": float(best_snapshot["hmean_iou"]),
            "best_mean_precision": float(best_snapshot["mean_precision"]),
            "best_hmean_precision": float(best_snapshot["hmean_precision"]),
            "final_prior_alpha": [float(v) for v in prior_alpha_vals],
        }
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary_obj, f, ensure_ascii=False, indent=2)
        log_line(f"Saved summary: {summary_path}", use_pbar=use_pbar)
    except Exception as e:
        log_line(f"WARNING: Failed to save summary.json: {e}", use_pbar=use_pbar)
    if wandb_run is not None:
        try:
            if curve_history:
                try:
                    import wandb  # type: ignore
                    xs = [r["epoch"] for r in curve_history]
                    pred_vals = [r["pred_fg_ratio"] for r in curve_history]
                    gt_vals = [r["gt_fg_ratio"] for r in curve_history]
                    fg_ratio_chart = wandb.plot.line_series(
                        xs=xs,
                        ys=[pred_vals, gt_vals],
                        keys=["pred_fg_ratio", "gt_fg_ratio"],
                        title="Foreground Ratio (Pred vs GT)",
                        xname="epoch",
                    )
                    wandb_run.log({"charts/fg_ratio_pred_vs_gt": fg_ratio_chart})
                except Exception as e:
                    log_line(f"WARNING: W&B fg-ratio chart logging failed: {e}", use_pbar=use_pbar)
            wandb_run.finish()
        except Exception as e:
            log_line(f"WARNING: W&B finish failed: {e}", use_pbar=use_pbar)
    close_run_log_file()


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run minimal smoke training on prepared data_root")
    ap.add_argument("--seg_only", type=int, default=0, help="1 runs segmentation-only baseline path (no shape/lmk dependency).")
    ap.add_argument("--prior_forward", type=int, default=1, help="1 enables prior forward path when seg_only=0; 0 bypasses prior/lmk branch.")
    ap.add_argument("--seg_loss_only", type=int, default=0, help="1 uses only segmentation loss (CE+Dice) in seg_only=0 mode.")
    ap.add_argument(
        "--prior_mix_mode",
        type=str,
        default="sigmoid",
        choices=["sigmoid", "softmax", "uniform"],
        help="How cluster prior weights are mixed in forward when prior_forward=1: sigmoid(legacy), softmax, or uniform.",
    )
    ap.add_argument("--prior_inject", type=int, default=0, help="1 enables explicit prior->seg logit bias injection in forward.")
    ap.add_argument("--alpha_init", type=float, default=0.0, help="Initial value for learnable foreground prior-injection alpha scalars.")
    ap.add_argument(
        "--prior_bias_mode",
        type=str,
        default="split_halves",
        choices=["split_halves", "all_fg_shared"],
        help="Prior logit-bias map mode: split landmarks per foreground class or share one foreground map across all fg classes.",
    )
    ap.add_argument(
        "--prior_bias_use_refined",
        type=int,
        default=1,
        help="1 uses corse2fine_lmks[-1] for prior bias; 0 uses coarse lmks.",
    )
    ap.add_argument(
        "--inject_warmup_epochs",
        type=int,
        default=0,
        help="Epochs for warmup scaling of prior injection (0 disables warmup).",
    )
    ap.add_argument(
        "--inject_warmup_start",
        type=float,
        default=0.0,
        help="Initial warmup scale at epoch 1 when inject_warmup_epochs>0.",
    )
    ap.add_argument(
        "--inject_warmup_mode",
        type=str,
        default="linear",
        choices=["linear"],
        help="Warmup mode for prior injection scale.",
    )
    ap.add_argument("--data_root", type=str, default="./dataset", help="Dataset root (contains train/val) or split root (contains imgs/masks).")
    ap.add_argument("--n_classes", type=int, default=2)
    ap.add_argument("--in_channels", type=int, default=3)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--mask_map", type=str, default="auto", help="Mapping like 0:0,120:1,240:2 or 'auto'.")
    ap.add_argument("--mask_auto_samples", type=int, default=20, help="Number of masks sampled when --mask_map auto.")
    ap.add_argument("--ce_weights", type=str, default="", help="Comma-separated CE class weights, e.g. 0.1,1.0,2.0")
    ap.add_argument("--use_dice_loss", type=int, default=1, help="1 to use multiclass Dice with CE, 0 to disable")
    ap.add_argument("--dice_include_background", type=int, default=0, help="1 to include bg class in Dice")
    ap.add_argument("--dice_lambda", type=float, default=1.0, help="Dice loss weight")
    ap.add_argument(
        "--prior_mode",
        type=str,
        default="mean",
        choices=["mean", "cluster"],
        help="Shape prior construction in smoke seg_only=0: mean uses [mean,zeros], cluster uses offline ASM clustering priors.",
    )
    ap.add_argument(
        "--prior_k",
        type=int,
        default=0,
        help="Number of shape prior clusters when --prior_mode cluster. <=1 means auto-select k.",
    )
    ap.add_argument(
        "--shape_class_target",
        type=str,
        default="auto",
        choices=["auto", "ones", "cluster"],
        help="Target mode for shape classification head in smoke seg_only=0. auto=cluster when prior_mode=cluster else ones.",
    )
    ap.add_argument("--seed", type=int, default=0, help="Global random seed for python/numpy/torch and dataloader.")
    ap.add_argument("--deterministic", type=int, default=1, help="1 enables deterministic mode, 0 enables faster nondeterministic mode.")
    ap.add_argument("--lr", type=float, default=1e-4, help="Learning rate for smoke optimizer.")
    ap.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine", "step"], help="LR scheduler for smoke training.")
    ap.add_argument("--min_lr", type=float, default=1e-6, help="Minimum LR for cosine scheduler.")
    ap.add_argument("--step_milestones", type=str, default="60,85", help="Milestones as percentages for step scheduler, e.g. 60,85.")
    ap.add_argument("--gamma", type=float, default=0.1, help="Gamma for step scheduler.")
    ap.add_argument(
        "--best_metric",
        type=str,
        default="mean_dice",
        choices=["mean_dice", "hmean", "min", "mean_iou", "hmean_iou", "mean_fg"],
        help="Checkpoint selection metric. mean_fg is kept as a backward-compatible alias for mean_dice.",
    )
    ap.add_argument("--sampler_mode", type=str, default="none", choices=["none", "has2"])
    ap.add_argument("--sampler_alpha", type=float, default=3.0)
    ap.add_argument("--sampler_target", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--log_every_steps", type=int, default=0, help="0 disables step logs")
    ap.add_argument("--no_pbar", action="store_true", help="Disable tqdm progress bar")
    ap.add_argument("--max_steps", type=int, default=0, help="0 means no limit per epoch")
    ap.add_argument("--max_val_batches", type=int, default=0, help="0 means no limit for validation")
    ap.add_argument("--out_dir", type=str, default="./checkpoint")
    ap.add_argument("--use_wandb", type=int, default=0, help="1 enables Weights & Biases logging.")
    ap.add_argument("--wandb_project", type=str, default="spgnet2", help="W&B project name.")
    ap.add_argument("--wandb_entity", type=str, default="", help="W&B entity/team (optional).")
    ap.add_argument("--wandb_name", type=str, default="", help="W&B run name (default: out_dir basename).")
    ap.add_argument("--wandb_tags", type=str, default="", help="Comma-separated W&B tags.")
    ap.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"], help="W&B mode.")
    ap.add_argument("--wandb_log_step", type=int, default=0, help="If >0, log train_step/* metrics every N train steps.")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--allow_mask_fallback_png", type=int, default=0, help="1 enables legacy .png fallback in smoke mask resolver.")
    ap.add_argument("--lmk_format", type=str, default="auto", choices=["auto", "npy", "pts"], help="Landmark format for smoke/non-smoke path probing.")
    ap.add_argument("--lmk_ext", type=str, default=".npy", help="Canonical landmark extension when lmk_format includes npy.")
    ap.add_argument("--number_point", type=int, default=128, help="Number of points for SPGNet shape modules (used as hint in seg_only mode).")
    ap.add_argument("--train_name", type=str, default="train")
    ap.add_argument("--val_name", type=str, default="val")
    ap.add_argument("--img_dir", type=str, default="imgs")
    ap.add_argument("--mask_dir", type=str, default="masks")
    ap.add_argument("--lmk_dir", type=str, default="lmks")
    ap.add_argument("--legacy_mask_suffix", type=str, default="_mask")
    ap.add_argument("--legacy_lmk_suffix", type=str, default="_lmk")
    return ap
                      
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    args = build_arg_parser().parse_args()
    setup_reproducibility(seed=int(args.seed), deterministic=int(args.deterministic), use_pbar=False)
    if args.smoke:
        train_smoke(args)
    else:
        number_points = 128
        layout = Layout(
            train_name=args.train_name,
            val_name=args.val_name,
            img_dir=args.img_dir,
            mask_dir=args.mask_dir,
            lmk_dir=args.lmk_dir,
            lmk_ext=args.lmk_ext,
        )
        data_root = Path(args.data_root)
        root_mode = detect_root_mode(data_root, layout=layout)
        if root_mode == "split_root":
            logging.warning("data_root resolved as split-root in non-smoke mode; train/val will point to same root.")

        train_root = resolve_split_root(data_root, "train", layout=layout)
        val_root = resolve_split_root(data_root, "val", layout=layout)
        train_dirs = resolve_dirs(train_root, layout=layout)
        val_dirs = resolve_dirs(val_root, layout=layout)
        logging.info(print_resolved(data_root, "train", layout=layout))
        logging.info(print_resolved(data_root, "val", layout=layout))

        train_set = BasicDataset(
            str(train_dirs.images_dir),
            str(train_dirs.masks_dir),
            str(train_dirs.lmks_dir),
            1,
            shapes_id=None,
            mask_suffix=args.legacy_mask_suffix,
            lmk_suffix=args.legacy_lmk_suffix,
        )
        val_set = BasicDataset(
            str(val_dirs.images_dir),
            str(val_dirs.masks_dir),
            str(val_dirs.lmks_dir),
            1,
            shapes_id=None,
            mask_suffix=args.legacy_mask_suffix,
            lmk_suffix=args.legacy_lmk_suffix,
        )

        lmk_dir_name = []
        for stem in train_set.ids:
            lmk_path = resolve_landmark_path(
                stem=stem,
                lmks_dir=train_dirs.lmks_dir,
                lmk_format=args.lmk_format,
                lmk_ext=args.lmk_ext,
            )
            lmk_dir_name.append(str(lmk_path))
        points, idlist = load_landmarks(lmk_dir_name, number_points=number_points)
        points = points.reshape(points.shape[0], -1)
        if number_points == 64:
            data = points[:, :128]
        elif number_points == 128:
            data = points[:, :256]

        procrustes_distance_matrix = pairwise_distances(data, metric=custom_distance)
        k = select_best_k(procrustes_distance_matrix)
        shapes,shapes_id = generate_shapes(k,data,points,idlist,procrustes_distance_matrix,number_point=number_points)
        train(train_set,val_set,shapes,shapes_id,number_points)
      
