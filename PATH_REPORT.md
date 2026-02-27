# PATH_REPORT.md

## 0. Scope And Method
- Scope: repository-wide path/data-IO audit with focus on `train.py`, `dataset/*`, CLI args parsing, and checkpoint/log outputs.
- Files inspected: `train.py`, `utils/data_loading.py`, `dataset/prepare_pitsurg.py`, `dataset/LMK_dataset.py`, `dataset/split_masks.py`, `scripts/*.py` (path-bearing scripts), `README.md`.
- Search commands executed:
```bash
rg -n "data_root|mask_map|output_dir|exp_dir|SmokePitDataset|split|npy|landmark|mask|png|ckpt|log" train.py dataset scripts utils evaluate.py README.md -S
rg -n "os\.path\.join|Path\(|glob\(|rglob\(|iterdir\(|listdir\(|mkdir\(|exists\(" train.py dataset scripts utils -S
rg -n "add_argument\(" train.py dataset/prepare_pitsurg.py scripts/gen_lmks_from_masks.py scripts/export_triptych_val.py scripts/export_triptych_val_auto.py -S
```

## 1. Path-Related CLI Parameters (With Defaults)

### 1.1 `train.py` (smoke pipeline)
| arg | default | required | definition | path/data impact |
|---|---:|---:|---|---|
| `--smoke` | `False` | no | `train.py:881` | switch to smoke loader/layout.
| `--data_root` | `""` | yes when smoke | `train.py:882`, checked at `910-912` | root for `train/` and `val/`.
| `--mask_map` | `"0:0,255:1"` | no | `train.py:886` | remap raw mask values to class ids.
| `--out_dir` | `"./checkpoint"` | no | `train.py:900` | save `best.pth`/`last.pth`.
| `--img_size` | `256` | no | `train.py:885` | image/mask resize IO behavior.
| `--sampler_mode` | `"none"` | no | `train.py:892` | controls mask file reads in weighted sampler.
| `--sampler_target` | `2` | no | `train.py:894` | target class used by sampler on masks.

### 1.2 `dataset/prepare_pitsurg.py`
| arg | default | required | definition | path/data impact |
|---|---:|---:|---|---|
| `--splits_dir` | - | yes | `dataset/prepare_pitsurg.py:273` | source split lists (`fold{n}` + txt/csv/xlsx).
| `--images_dir` | - | yes | `dataset/prepare_pitsurg.py:274` | source image root.
| `--masks_dir` | - | yes | `dataset/prepare_pitsurg.py:275` | source mask root.
| `--dst` | - | yes | `dataset/prepare_pitsurg.py:276` | output root for copied dataset.
| `--fold` | - | yes | `dataset/prepare_pitsurg.py:277` | picks `fold{fold}`.
| `--train_list` | `""` | no | `dataset/prepare_pitsurg.py:280` | optional explicit train split list file.
| `--val_list` | `""` | no | `dataset/prepare_pitsurg.py:281` | optional explicit val split list file.

### 1.3 Utility scripts
| script | arg | default | definition |
|---|---|---:|---|
| `scripts/gen_lmks_from_masks.py` | `--data_root` | required | `scripts/gen_lmks_from_masks.py:30` |
| `scripts/export_triptych_val.py` | `--data_root` `--ckpt` `--out_dir` `--mask_map` | required, required, required, `0:0,120:1,240:2` | `scripts/export_triptych_val.py:114-117` |
| `scripts/export_triptych_val_auto.py` | `--data_root` `--ckpt` `--out_dir` `--mask_map` | required, required, required, `0:0,120:1,240:2` | `scripts/export_triptych_val_auto.py:395-398` |

### 1.4 Absent names
- No CLI parameters named `--output_dir` or `--exp_dir` were found.

Code evidence (<=10 lines):
```python
# train.py:881-900
ap.add_argument("--smoke", action="store_true", help="Run minimal smoke training on prepared data_root")
ap.add_argument("--data_root", type=str, default="", help="Prepared data root containing train/ and val/")
ap.add_argument("--mask_map", type=str, default="0:0,255:1")
ap.add_argument("--out_dir", type=str, default="./checkpoint")
```

## 2. Current Data Directory Assumptions

### 2.1 Smoke training (`--smoke`) expected layout
```
<data_root>/
  train/
    imgs/   (image files with any IMG_EXTS)
    masks/  (same stem as image)
    lmks/   (<stem>.npy, Nx2 normalized landmarks)
  val/
    imgs/
    masks/
    lmks/
```

Reader/naming assumptions:
- Images discovered from `train/val/*/imgs/*` filtered by extension set `IMG_EXTS` (`.png/.jpg/.jpeg/.bmp/.tif/.tiff`): `train.py:40`, `128-130`.
- Mask path resolved by same image stem in `masks/`; fallback hardcoded `.png` if no known ext match: `train.py:132`, `160-166`.
- Landmark path is strict `<stem>.npy` under `lmks/`: `train.py:133`.
- Any raw mask value not covered by `mask_map` raises error: `train.py:176-184`.

Code evidence (<=10 lines):
```python
# train.py:116-118,132-133
self.images_dir = self.split_root / "imgs"
self.masks_dir = self.split_root / "masks"
self.lmks_dir = self.split_root / "lmks"
mask_path = self._resolve_file(self.masks_dir, stem)
lmk_path = self.lmks_dir / f"{stem}.npy"
```

### 2.2 Legacy non-smoke training expected layout
- Hardcoded roots in code:
  - `./dataset/train/imgs/`, `./dataset/train/masks/`, `./dataset/train/lmks/` for both train and val (`train.py:32-38`).
- `BasicDataset` naming contract:
  - mask file: `<id>_mask.*`
  - landmark file: `<id>_lmk.*` (typically `.pts`)
  - code: `utils/data_loading.py:14`, `67-69`.

Code evidence (<=10 lines):
```python
# train.py:32-38
train_dir_img = Path('./dataset/train/imgs/')
train_dir_mask = Path('./dataset/train/masks/')
train_dir_lmk = Path('./dataset/train/lmks/')
val_dir_img = Path('./dataset/train/imgs/')
val_dir_mask = Path('./dataset/train/masks/')
val_dir_lmk = Path('./dataset/train/lmks/')
```

### 2.3 Data preparation outputs
`dataset/prepare_pitsurg.py` writes:
```
<dst>/train/imgs
<dst>/train/masks
<dst>/val/imgs
<dst>/val/masks
<dst>/mapping.csv
```
(landmarks are not produced here; must be generated separately)

Code evidence (<=10 lines):
```python
# dataset/prepare_pitsurg.py:206-214
out_train_imgs = dst / "train" / "imgs"
out_train_masks = dst / "train" / "masks"
out_val_imgs = dst / "val" / "imgs"
out_val_masks = dst / "val" / "masks"
mapping_path = dst / "mapping.csv"
```

## 3. Path Join Inventory (Input / Output / Intermediate)

| category | file | line | variable | example join | risk |
|---|---|---:|---|---|---|
| input_data | `train.py` | 32 | `train_dir_img` | `Path('./dataset/train/imgs/')` | hardcoded relative path.
| input_data | `train.py` | 643-645 | `data_root/train_root/val_root` | `train_root = data_root / "train"` | fixed split names (`train`,`val`).
| input_data | `train.py` | 116-118 | `images_dir/masks_dir/lmks_dir` | `split_root / "imgs"` | fixed subdir names.
| input_data | `train.py` | 133 | `lmk_path` | `lmks_dir / f"{stem}.npy"` | strict `.npy` landmark format.
| input_data | `train.py` | 166 | `_resolve_file fallback` | `folder / f"{stem}.png"` | silent `.png` assumption.
| input_data | `utils/data_loading.py` | 67-69 | `mask_file/lmk_file` | `glob(name + '_mask.*')` | suffix coupling (`_mask`,`_lmk`).
| input_data | `dataset/prepare_pitsurg.py` | 192 | `fold_dir` | `splits_dir / f"fold{fold}"` | split-folder naming locked to `fold{n}`.
| input_data | `dataset/prepare_pitsurg.py` | 151-156 | auto split scanning | `fold_dir.rglob('*.txt/csv/xlsx')` | heuristic can pick wrong list.
| input_data | `scripts/export_triptych_val.py` | 131 | `val_root` | `root if root/'imgs' else root/'val'` | implicit two layouts only.
| input_data | `scripts/export_triptych_val.py` | 155 | mask candidate list | `[msk_dir/(stem+e) for e in ...]` | limited ext list.
| output_data | `train.py` | 517 | `dir_checkpoint` | `Path('./checkpoint')` | hardcoded default in non-smoke.
| output_data | `train.py` | 620 | epoch ckpt | `dir_checkpoint / 'checkpoint_epoch{}.pth'` | no run namespace; overwrite risk.
| output_data | `train.py` | 737-740 | `out_dir,best_ckpt,last_ckpt` | `out_dir / 'best.pth'` | requires caller to isolate run dirs.
| output_data | `dataset/prepare_pitsurg.py` | 206-209 | output folders | `dst / 'train' / 'imgs'` | fixed output schema.
| output_data | `dataset/prepare_pitsurg.py` | 213 | `mapping_path` | `dst / 'mapping.csv'` | single filename, overwrite risk.
| output_data | `scripts/gen_lmks_from_masks.py` | 36,53 | `out_dir` | `root/'lmks'`, `np.save(out_dir/f'{stem}.npy')` | fixed `lmks` dirname and `.npy` format.
| output_data | `scripts/export_triptych_val.py` | 127,217 | `out_dir,csv_path` | `out_dir/'val_per_image_scores.csv'` | overwrite risk if reused out_dir.
| intermediate_cache | `scripts/verify_overlay_tmp.py` | 6-7 | `root,out` | `Path(r'd:\Courseworks\...')` | absolute Windows-only path.
| intermediate_cache | `scripts/check_class_balance.py` | 5 | `root` | `Path(r'd:\Courseworks\...')` | absolute Windows-only path.
| intermediate_cache | `utils/cluster.py` | 5 | `sys.path.append(...)` | `"/home/songzhx6/.../SPGNet"` | absolute Linux path contamination.

## 4. Strong-Coupling Points That Break On Path Changes

1. Hardcoded legacy train/val roots in `train.py`.
- Location: `train.py:32-38`.
- Breakage: relocating dataset without mirroring `./dataset/train/...` fails in non-smoke mode.
- Fix target: derive from `data_root` + resolver for both smoke and non-smoke.

2. Fixed subdir and file naming contracts in smoke loader.
- Location: `train.py:116-118`, `133`, `166`.
- Breakage: layouts not using `imgs/masks/lmks` or landmarks not named `<stem>.npy` fail.
- Fix target: layout object (`img_dirname`, `mask_dirname`, `lmk_dirname`, `lmk_ext`, fallback policy).

3. Fixed suffix convention in `BasicDataset`.
- Location: `utils/data_loading.py:14`, `67-69`.
- Breakage: masks without `_mask` / landmarks without `_lmk` fail matching.
- Fix target: pass suffixes/extensions from resolver config instead of implicit defaults.

4. Hardcoded absolute dev-machine helper paths.
- Location: `scripts/verify_overlay_tmp.py:6-7`, `scripts/check_class_balance.py:5`, `utils/cluster.py:5`.
- Breakage: non-portable on other machines/OS.
- Fix target: convert to CLI args and remove absolute `sys.path.append`.

Code evidence (<=10 lines):
```python
# train.py:160-166
for ext in IMG_EXTS:
    p = folder / f"{stem}{ext}"
    if p.exists():
        return p
return folder / f"{stem}.png"
```

## 5. Minimal Change Plan: Central Path Resolver

### 5.1 Add resolver (single source of truth)
Create `utils/path_resolver.py`:
```python
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Layout:
    train_name: str = "train"; val_name: str = "val"
    img_dir: str = "imgs"; mask_dir: str = "masks"; lmk_dir: str = "lmks"
    lmk_ext: str = ".npy"; mask_suffix: str = ""; lmk_suffix: str = ""

def build_dataset_paths(data_root: Path, split: str, layout: Layout):
    root = Path(data_root) / (layout.train_name if split == "train" else layout.val_name)
    return dict(images=root / layout.img_dir, masks=root / layout.mask_dir, lmks=root / layout.lmk_dir)
```

### 5.2 Functions to modify (minimal surface)
- `train.py`
  - `build_arg_parser()` add layout args (dir names + landmark ext/suffixes).
  - `train_smoke(args)` call `build_dataset_paths(...)`.
  - `SmokePitDataset.__init__` accept resolved dirs instead of fixed `split_root / "imgs|masks|lmks"`.
  - non-smoke branch in `__main__` replace hardcoded `train_dir_*` with resolver output.
- `utils/data_loading.py`
  - accept explicit resolved paths and suffix config from caller.
- `scripts/gen_lmks_from_masks.py`, `scripts/export_triptych_val*.py`
  - replace local `root if root/'imgs' else root/'val'` logic with resolver.
- `dataset/LMK_dataset.py`
  - add CLI `--data_root --mask_dirname --lmk_dirname --mask_suffix --lmk_suffix`.

### 5.3 Why this is minimal
- No model changes.
- No loss/training semantics change.
- Only path derivation and filename matching become configurable.

## 6. Validation Checklist (After Refactor)

1. Prepare data to a non-default location and non-default names:
```bash
python dataset/prepare_pitsurg.py --splits_dir D:/data/splits --images_dir D:/data/imgs --masks_dir D:/data/msks --dst D:/runs/pitsurg_a --fold 1
```

2. Generate landmarks for both splits:
```bash
python scripts/gen_lmks_from_masks.py --data_root D:/runs/pitsurg_a/train --n_points 128
python scripts/gen_lmks_from_masks.py --data_root D:/runs/pitsurg_a/val   --n_points 128
```

3. Smoke train with explicit `data_root` and `out_dir`:
```bash
python train.py --smoke --data_root D:/runs/pitsurg_a --out_dir D:/runs/expA_ckpt --n_classes 3 --mask_map 0:0,120:1,240:2
```

4. Check output artifacts:
- `D:/runs/expA_ckpt/best.pth`
- `D:/runs/expA_ckpt/last.pth`

5. Eval/visualization read from relocated paths:
```bash
python scripts/export_triptych_val.py --data_root D:/runs/pitsurg_a --ckpt D:/runs/expA_ckpt/best.pth --out_dir D:/runs/expA_eval --mask_map 0:0,120:1,240:2
```

6. Relocation test (path decoupling proof):
- Move dataset root from `D:/runs/pitsurg_a` to `E:/tmp/new_root` and rerun steps 3/5 by changing only `--data_root` and output args.

## 7. Requested `rg` Results (file+line)

Command:
```bash
rg -n "data_root|mask_map|output_dir|exp_dir|SmokePitDataset|split|npy|landmark|mask|png|ckpt|log" train.py dataset scripts utils evaluate.py README.md -S
```

Representative hits:
```text
train.py:882: ap.add_argument("--data_root", type=str, default="", ...)
train.py:886: ap.add_argument("--mask_map", type=str, default="0:0,255:1")
train.py:900: ap.add_argument("--out_dir", type=str, default="./checkpoint")
train.py:107: class SmokePitDataset(Dataset):
train.py:133: lmk_path = self.lmks_dir / f"{stem}.npy"
train.py:739: best_ckpt = out_dir / "best.pth"
scripts/export_triptych_val.py:114: ap.add_argument("--data_root", required=True, ...)
scripts/export_triptych_val.py:115: ap.add_argument("--ckpt", required=True)
scripts/export_triptych_val_auto.py:397: ap.add_argument("--out_dir", required=True)
```

Additional path-join scan command:
```bash
rg -n "os\.path\.join|Path\(|glob\(|rglob\(|iterdir\(|listdir\(|mkdir\(|exists\(" train.py dataset scripts utils -S
```

Representative hits:
```text
train.py:643: data_root = Path(args.data_root)
train.py:644: train_root = data_root / "train"
dataset/prepare_pitsurg.py:192: fold_dir = splits_dir / f"fold{fold}"
dataset/split_masks.py:17: input_filepath = os.path.join(input_folder, filename)
scripts/verify_overlay_tmp.py:6: root = Path(r"d:\Courseworks\SPGNet2\_tmp\...")
utils/cluster.py:5: sys.path.append("/home/songzhx6/space_sda1/projects/SPGNet")
```
