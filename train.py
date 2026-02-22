import warnings
warnings.filterwarnings("ignore",category=DeprecationWarning)
import argparse
import os
import sys
import numpy as np
import torch
from torch import optim
import torch.nn as nn
from Active_shape_model import *
from utils.data_loading import BasicDataset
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
    

train_dir_img = Path('./dataset/train/imgs/')
train_dir_mask = Path('./dataset/train/masks/')
train_dir_lmk = Path('./dataset/train/lmks/')

val_dir_img = Path('./dataset/train/imgs/')
val_dir_mask = Path('./dataset/train/masks/')
val_dir_lmk = Path('./dataset/train/lmks/')

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_mask_map(mask_map_text: str) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for pair in mask_map_text.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            raise ValueError(f"Invalid mask_map entry '{pair}', expected src:dst")
        src, dst = pair.split(":", 1)
        mapping[int(src.strip())] = int(dst.strip())
    if not mapping:
        raise ValueError("mask_map cannot be empty")
    return mapping


def parse_ce_weights(ce_weights_text: str, n_classes: int) -> list[float] | None:
    text = (ce_weights_text or "").strip()
    if not text:
        return None
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if len(vals) != n_classes:
        raise ValueError(f"--ce_weights expects {n_classes} values, got {len(vals)}: {vals}")
    return vals


def log_line(msg: str, use_pbar: bool):
    if use_pbar:
        tqdm.write(msg)
    else:
        print(msg)


def build_has_target_sampler(
    train_set,
    mask_map: dict[int, int],
    sampler_target: int,
    sampler_alpha: float,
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
    ):
        self.split_root = Path(split_root)
        self.images_dir = self.split_root / "imgs"
        self.masks_dir = self.split_root / "masks"
        self.lmks_dir = self.split_root / "lmks"
        self.in_channels = in_channels
        self.mask_map = mask_map
        self.image_size = image_size

        for p in [self.images_dir, self.masks_dir, self.lmks_dir]:
            if not p.exists():
                raise FileNotFoundError(f"Missing required directory: {p}")

        self.samples = []
        for img_path in sorted(self.images_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            stem = img_path.stem
            mask_path = self._resolve_file(self.masks_dir, stem)
            lmk_path = self.lmks_dir / f"{stem}.npy"
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing mask for {stem} under {self.masks_dir}")
            if not lmk_path.exists():
                raise FileNotFoundError(f"Missing landmark for {stem}: {lmk_path}")
            m = re.findall(r"\d+", stem)
            id_number = int("".join(m)) if m else 0
            self.samples.append(
                {
                    "id": stem,
                    "id_number": id_number,
                    "img_path": img_path,
                    "mask_path": mask_path,
                    "lmk_path": lmk_path,
                }
            )

        if not self.samples:
            raise RuntimeError(f"No images found under {self.images_dir}")

        sample_lmk = np.load(self.samples[0]["lmk_path"])
        if sample_lmk.ndim != 2 or sample_lmk.shape[1] != 2:
            raise ValueError(f"Landmark must be Nx2, got {sample_lmk.shape} from {self.samples[0]['lmk_path']}")
        self.number_points = int(sample_lmk.shape[0])

        logging.info(f"Smoke dataset '{self.split_root.name}': {len(self.samples)} samples")

    @staticmethod
    def _resolve_file(folder: Path, stem: str) -> Path:
        for ext in IMG_EXTS:
            p = folder / f"{stem}{ext}"
            if p.exists():
                return p
        return folder / f"{stem}.png"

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
        lmks = []
        for sample in self.samples:
            lmk = np.load(sample["lmk_path"]).astype(np.float32)
            if lmk.ndim != 2 or lmk.shape[1] != 2:
                raise ValueError(f"Landmark must be Nx2, got {lmk.shape} from {sample['lmk_path']}")
            lmks.append(lmk)
        return np.stack(lmks, axis=0)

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

        lmk = np.load(sample["lmk_path"]).astype(np.float32)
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


def evaluate_smoke(net, dataloader, device, n_classes: int, max_val_batches: int):
    net.eval()
    intersections = np.zeros(n_classes, dtype=np.float64)
    unions = np.zeros(n_classes, dtype=np.float64)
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
            _, _, _, segmap = net(images)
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

    net.train()
    per_class_dice = {}
    fg_dices = []
    for cls in range(1, n_classes):
        if unions[cls] > 0:
            dice_cls = (2.0 * intersections[cls] + 1e-6) / (unions[cls] + 1e-6)
            fg_dices.append(dice_cls)
        else:
            dice_cls = 0.0
        per_class_dice[f"dice_{cls}"] = float(dice_cls)

    mean_fg_dice = float(np.mean(fg_dices)) if fg_dices else 0.0
    pred_fg_ratio = float(fg_pixels / total_pixels) if total_pixels > 0 else 0.0
    gt_fg_ratio = float(gt_fg_pixels / total_pixels) if total_pixels > 0 else 0.0
    return per_class_dice, mean_fg_dice, sorted(pred_unique), pred_fg_ratio, gt_fg_ratio


class SmokeFallbackNet(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, shape_nclasses: int, number_points: int, shape_prior: torch.Tensor):
        super().__init__()
        self.number_points = number_points
        self.register_buffer("shape_prior_mean", shape_prior[0, :, :, 0].float())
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

    def forward(self, x):
        feat = self.encoder(x)
        pooled = self.pool(feat).flatten(1)
        shape_class = torch.sigmoid(self.class_head(pooled))
        lmks_delta = torch.tanh(self.lmk_head(pooled).view(-1, self.number_points, 2)) * 0.1
        lmks = torch.clamp(self.shape_prior_mean.unsqueeze(0) + lmks_delta, 0.0, 1.0)
        fine_lmks = [lmks, lmks, lmks]
        segmap = self.seg_head(feat)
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
        # print(inputName)
        file_name = os.path.basename(inputName)
        parts = file_name.split('.pts')
        id = parts[0]
        points, num_pts, width, height = read_pts_file(inputName)
        points.append([width, height])
        # print(id)
        # print(len(points))
        inputList[i] = points
        idlist[i] =  "".join(list(filter(str.isdigit, id)))
        i += 1
        # print(inputList.shape)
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
    max_number = float('-inf')  # Initially set to negative infinity
    max_numbered_file_path = None

    # Traverse all files in the folder
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        # Use regular expression to extract the number part from the filename
        match = re.search(r'(\d+)', filename)
        
        # If a number is found, compare it
        if match:
            current_number = int(match.group())
            if current_number > max_number:
                max_number = current_number
                max_numbered_file_path = file_path

    return max_numbered_file_path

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
    loader_args = dict(batch_size=batch_size, num_workers=32, pin_memory=True)
    loader_args_val = dict(batch_size=1, num_workers=32, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True,drop_last=False, **loader_args)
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
                loss6 = lambda6*(criterion_segmap(segmap,true_masks) + dice_loss(F.softmax(segmap, dim=1).float(),F.one_hot(true_masks, 2).permute(0, 3, 1, 2).float(),multiclass=True) )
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

    smoke_epochs = int(args.epochs) if args.epochs and args.epochs > 0 else 1
    smoke_batch_size = int(args.batch_size) if args.batch_size and args.batch_size > 0 else 2
    smoke_num_workers = int(args.num_workers) if args.num_workers is not None and args.num_workers >= 0 else 0
    max_steps = int(args.max_steps) if args.max_steps and args.max_steps > 0 else 0
    max_val_batches = int(args.max_val_batches) if args.max_val_batches and args.max_val_batches > 0 else 0
    use_dice_loss = bool(int(args.use_dice_loss))
    dice_include_background = bool(int(args.dice_include_background))
    dice_lambda = float(args.dice_lambda)
    image_size = int(args.img_size) if args.img_size and args.img_size > 0 else 256
    best_metric_name = args.best_metric
    log_every_steps = int(args.log_every_steps) if args.log_every_steps and args.log_every_steps > 0 else 0
    use_pbar = not args.no_pbar

    data_root = Path(args.data_root)
    train_root = data_root / "train"
    val_root = data_root / "val"

    mask_map = parse_mask_map(args.mask_map)
    ce_weights_vals = parse_ce_weights(args.ce_weights, args.n_classes)
    for src, dst in mask_map.items():
        if dst < 0 or dst >= args.n_classes:
            raise ValueError(f"mask_map value {src}:{dst} is outside [0, {args.n_classes - 1}]")
    if best_metric_name not in {"mean_fg", "hmean", "min"}:
        raise ValueError(f"Unsupported --best_metric: {best_metric_name}")

    root_logger = logging.getLogger()
    prev_log_level = root_logger.level
    root_logger.setLevel(logging.WARNING)
    train_set = SmokePitDataset(train_root, in_channels=args.in_channels, mask_map=mask_map, image_size=image_size)
    val_set = SmokePitDataset(val_root, in_channels=args.in_channels, mask_map=mask_map, image_size=image_size)
    root_logger.setLevel(prev_log_level)

    raw_unique, mapped_unique = train_set.inspect_mapping(0)
    log_line(f"mask unique raw->mapped (sample0): {raw_unique} -> {mapped_unique}", use_pbar=use_pbar)

    shape_prior = build_smoke_shape_prior(train_set, device=device)
    shape_nclasses = int(shape_prior.size(3))
    n_evecs = int(shape_prior.size(0))
    number_points = train_set.number_points

    if SPGNet is None:
        log_line(f"WARNING: SPGNet import failed, using smoke fallback net: {SPGNET_IMPORT_ERROR}", use_pbar=use_pbar)
        net = SmokeFallbackNet(
            in_channels=args.in_channels,
            n_classes=args.n_classes,
            shape_nclasses=shape_nclasses,
            number_points=number_points,
            shape_prior=shape_prior,
        )
    else:
        net = SPGNet(
            in_channels=args.in_channels,
            n_classes=args.n_classes,
            img_size=image_size,
            shape_nclasses=shape_nclasses,
            n_evecs=n_evecs,
            shape_prior=shape_prior,
            number_point=number_points,
        )
        if net.decoder.final_seg.out_channels != args.n_classes:
            in_ch = net.decoder.final_seg.in_channels
            kernel_size = net.decoder.final_seg.kernel_size
            padding = net.decoder.final_seg.padding
            net.decoder.final_seg = nn.Conv2d(in_ch, args.n_classes, kernel_size=kernel_size, padding=padding)
    net.to(device=device)

    optimizer = optim.AdamW(net.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-6, amsgrad=False)
    criterion_lmks = nn.L1Loss()
    criterion_lmks_fine = nn.L1Loss()
    criterion_class = nn.BCELoss()
    ce_weights = None
    if ce_weights_vals is not None:
        ce_weights = torch.tensor(ce_weights_vals, dtype=torch.float32, device=device)
    criterion_segmap = nn.CrossEntropyLoss(weight=ce_weights)

    train_sampler = None
    if args.sampler_mode == "has2":
        train_sampler, n_has_target, n_total, target_raw_values = build_has_target_sampler(
            train_set=train_set,
            mask_map=mask_map,
            sampler_target=args.sampler_target,
            sampler_alpha=float(args.sampler_alpha),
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
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=smoke_num_workers,
        pin_memory=False,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best.pth"
    last_ckpt = out_dir / "last.pth"
    best_score = -1.0
    best_epoch = 0

    log_line(
        f"Smoke mode: epochs={smoke_epochs}, batch_size={smoke_batch_size}, "
        f"num_workers={smoke_num_workers}, max_steps={max_steps if max_steps > 0 else 'all'}, "
        f"max_val_batches={max_val_batches if max_val_batches > 0 else 'all'}, "
        f"log_every_steps={log_every_steps}, img_size={image_size}",
        use_pbar=use_pbar,
    )
    log_line(f"Using ce_weights: {ce_weights_vals if ce_weights_vals is not None else 'None'}", use_pbar=use_pbar)
    log_line(
        f"Using dice_loss: {int(use_dice_loss)}, include_background: {int(dice_include_background)}, "
        f"dice_lambda: {dice_lambda}",
        use_pbar=use_pbar,
    )

    collapse_bg_epochs = 0
    epoch_pbar = tqdm(
        total=smoke_epochs,
        desc="Epochs",
        unit="epoch",
        dynamic_ncols=True,
        disable=not use_pbar,
        file=sys.stdout,
    )
    try:
        for epoch in range(1, smoke_epochs + 1):
            net.train()
            epoch_loss = 0.0
            epoch_steps = 0
            for step, batch in enumerate(train_loader, start=1):
                if max_steps > 0 and step > max_steps:
                    break

                images = batch["image"].to(device=device, dtype=torch.float32)
                true_masks = batch["mask"].to(device=device, dtype=torch.long)
                true_lmks = batch["lmk"].to(device=device, dtype=torch.float32)

                shape_class_pred, lmks_pred, fine_lmks, segmap = net(images)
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
                seg_ce = criterion_segmap(segmap, true_masks)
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
                if log_every_steps > 0 and step % log_every_steps == 0:
                    step_total = max_steps if max_steps > 0 else len(train_loader)
                    log_line(
                        f"epoch {epoch}/{smoke_epochs} step {step}/{step_total} loss={loss.item():.6f}",
                        use_pbar=use_pbar,
                    )

            per_class_dice, mean_fg_dice, pred_unique, pred_fg_ratio, gt_fg_ratio = evaluate_smoke(
                net,
                val_loader,
                device=device,
                n_classes=args.n_classes,
                max_val_batches=max_val_batches,
            )
            if pred_fg_ratio < 1e-4:
                collapse_bg_epochs += 1
            else:
                collapse_bg_epochs = 0
            collapse_flag = collapse_bg_epochs >= 2

            avg_loss = (epoch_loss / epoch_steps) if epoch_steps > 0 else 0.0
            d1 = float(per_class_dice.get("dice_1", 0.0))
            d2 = float(per_class_dice.get("dice_2", 0.0))
            mean_fg = (d1 + d2) / 2.0
            hmean = (2.0 * d1 * d2) / (d1 + d2 + 1e-8)
            min12 = min(d1, d2)

            if best_metric_name == "mean_fg":
                current_score = mean_fg
            elif best_metric_name == "hmean":
                current_score = hmean
            else:
                current_score = min12

            if current_score >= best_score:
                best_score = current_score
                best_epoch = epoch
                torch.save(net.state_dict(), str(best_ckpt))

            summary = (
                f"epoch {epoch}/{smoke_epochs} avg_loss={avg_loss:.6f} "
                f"d1={d1:.6f} d2={d2:.6f} mean_fg={mean_fg:.6f} hmean={hmean:.6f} min12={min12:.6f} "
                f"pred_fg_ratio={pred_fg_ratio:.6f} gt_fg_ratio={gt_fg_ratio:.6f} "
                f"best_metric={best_metric_name} best_score={best_score:.6f} best_epoch={best_epoch}"
            )
            if collapse_flag:
                summary += " warning=collapse_to_background"

            if use_pbar:
                epoch_pbar.set_postfix(
                    {
                        "loss": f"{avg_loss:.4f}",
                        "mfg": f"{mean_fg:.4f}",
                        "hmg": f"{hmean:.4f}",
                        "pfg": f"{pred_fg_ratio:.4f}",
                        "best": f"{best_score:.4f}",
                    }
                )
                epoch_pbar.update(1)
            log_line(summary, use_pbar=use_pbar)
    finally:
        epoch_pbar.close()

    torch.save(net.state_dict(), str(last_ckpt))
    log_line(f"Saved last checkpoint: {last_ckpt}", use_pbar=use_pbar)
    if not best_ckpt.exists():
        torch.save(net.state_dict(), str(best_ckpt))
        log_line(f"Saved fallback best checkpoint: {best_ckpt}", use_pbar=use_pbar)


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run minimal smoke training on prepared data_root")
    ap.add_argument("--data_root", type=str, default="", help="Prepared data root containing train/ and val/")
    ap.add_argument("--n_classes", type=int, default=2)
    ap.add_argument("--in_channels", type=int, default=3)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--mask_map", type=str, default="0:0,255:1")
    ap.add_argument("--ce_weights", type=str, default="", help="Comma-separated CE class weights, e.g. 0.1,1.0,2.0")
    ap.add_argument("--use_dice_loss", type=int, default=1, help="1 to use multiclass Dice with CE, 0 to disable")
    ap.add_argument("--dice_include_background", type=int, default=0, help="1 to include bg class in Dice")
    ap.add_argument("--dice_lambda", type=float, default=1.0, help="Dice loss weight")
    ap.add_argument("--best_metric", type=str, default="mean_fg", choices=["mean_fg", "hmean", "min"])
    ap.add_argument("--sampler_mode", type=str, default="none", choices=["none", "has2"])
    ap.add_argument("--sampler_alpha", type=float, default=3.0)
    ap.add_argument("--sampler_target", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--log_every_steps", type=int, default=0, help="0 disables step logs")
    ap.add_argument("--no_pbar", action="store_true", help="Disable tqdm progress bar")
    ap.add_argument("--max_steps", type=int, default=0, help="0 means no limit per epoch")
    ap.add_argument("--max_val_batches", type=int, default=0, help="0 means no limit for validation")
    ap.add_argument("--out_dir", type=str, default="./checkpoint")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=32)
    return ap
                      
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    args = build_arg_parser().parse_args()
    if args.smoke:
        if not args.data_root:
            raise ValueError("--data_root is required when --smoke is set")
        train_smoke(args)
    else:
        number_points = 128

        train_set = BasicDataset(train_dir_img, train_dir_mask,train_dir_lmk, 1, shapes_id = None)
        val_set = BasicDataset(val_dir_img, val_dir_mask,val_dir_lmk, 1, shapes_id = None)
        lmk_dir = str(train_dir_lmk)

        lmk_dir_name = []
        for i in range(len(train_set)):
            lmk_name = str(lmk_dir)+'/'+train_set[i]['id']+'_lmk.pts'
            lmk_dir_name.append(lmk_name)
        points,idlist = load_landmarks(lmk_dir_name,number_points=number_points)
        points = points.reshape(points.shape[0], -1)
        if number_points == 64:
            data = points[:, :128]
        elif number_points == 128:
            data = points[:, :256]

        procrustes_distance_matrix = pairwise_distances(data, metric=custom_distance)
        k = select_best_k(procrustes_distance_matrix)
        shapes,shapes_id = generate_shapes(k,data,points,idlist,procrustes_distance_matrix,number_point=number_points)
        train(train_set,val_set,shapes,shapes_id,number_points)
      
