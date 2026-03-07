# PATH_FIX_NOTES

基线：`path-baseline`（annotated tag）
范围：仅路径推导、数据读取、默认参数、脚本参数化、错误提示、日志输出；未改网络结构/forward/loss 语义。

## 1) smoke / legacy 两套路径契约并存
- 问题：`train.py` 里 smoke 走 `--data_root`，legacy 分支仍依赖旧硬编码与固定目录习惯，且 train/val 推导容易不一致。
- 修复思路：引入集中式 resolver，train 与 legacy 统一通过同一套 split 解析。
- 实现过程：
  - 新增 `utils/path_resolver.py`：`Layout`、`detect_root_mode`、`resolve_split_root`、`resolve_dirs`、`print_resolved`。
  - `train.py` 的 smoke/legacy 分支都改为先构建 `Layout`，再解析 `train/val` 与 `imgs/masks/lmks`。
  - 移除 legacy 分支对旧固定目录的直接依赖；`--data_root` 默认改为 `./dataset`。
- 改后行为：
  - `--data_root` 既可传 dataset-root（含 `train/val`），也可传 split-root（含 `imgs/masks`）。
  - 启动时会打印 resolver 结果，便于排错。
- 涉及文件：
  - `utils/path_resolver.py`
  - `train.py`

## 2) landmark `.npy` / `.pts` 不统一
- 问题：smoke 倾向 `.npy`，legacy/旧工具倾向 `.pts`，格式不一致会触发 Missing landmark 或读错语义。
- 修复思路：定义 canonical `.npy`，同时在读取侧保留 `.pts` 兼容（auto）。
- 实现过程：
  - 新增 `utils/landmark_io.py`：
    - `resolve_landmark_path(stem, lmks_dir, lmk_format=auto)`
    - `read_landmark(...)`，优先 `.npy`，否则读 `.pts` 并按 pts 的 `width/height` 归一化到 `[0,1]`。
  - `SmokePitDataset` 改为统一走 `read_landmark`。
  - `train.py` 的离线形状建模入口 `load_landmarks` 支持 `.npy` 与 `.pts`。
  - `dataset/LMK_dataset.py` 改为参数化：`--data_root --split --out_ext(.npy/.pts)`。
- 改后行为：
  - smoke 与 legacy 可以在同一仓库共存 `.npy/.pts`，通过 `--lmk_format auto|npy|pts` 控制读取策略。
  - `LMK_dataset.py` 可直接生成 `.npy`（默认）或 `.pts`。
- 涉及文件：
  - `utils/landmark_io.py`
  - `train.py`
  - `dataset/LMK_dataset.py`

## 3) train 与 export 的 `mask_map` 默认不一致
- 问题：训练和导出脚本默认映射不同，易导致“训练/评估不一致”。
- 修复思路：默认统一为 `auto`，必要时允许显式传入固定映射。
- 实现过程：
  - 新增 `utils/mask_map_utils.py`：
    - `parse_mask_map`
    - `resolve_mask_map(mask_map_text, mask_dir, n_classes, sample_n)`
    - `auto` 模式采样 mask unique 值并推导映射。
  - `train.py`、`scripts/export_triptych_val.py`、`scripts/export_triptych_val_auto.py` 默认 `--mask_map auto`，并打印 `raw_unique -> mapping`。
- 改后行为：
  - 默认不再分叉；若 auto 无法与 `n_classes` 匹配，会报清晰错误并要求显式 `--mask_map`。
- 涉及文件：
  - `utils/mask_map_utils.py`
  - `train.py`
  - `scripts/export_triptych_val.py`
  - `scripts/export_triptych_val_auto.py`

## 4) export 对 `data_root` 的“猜测逻辑”易误判
- 问题：旧逻辑用 `root/imgs` 是否存在来猜 split，容易把 dataset-root 与 split-root 混淆。
- 修复思路：删除猜测，统一 resolver。
- 实现过程：
  - `scripts/export_triptych_val.py` 与 `scripts/export_triptych_val_auto.py` 引入 resolver。
  - 新增 `--split`（默认 `val`），`--data_root` 明确支持 dataset-root/split-root。
- 改后行为：
  - export 不再猜测目录，路径解析过程可见且可控。
- 涉及文件：
  - `scripts/export_triptych_val.py`
  - `scripts/export_triptych_val_auto.py`

## 5) mask 文件解析存在静默 fallback
- 问题：找不到 mask 时静默退回 `.png`，容易隐藏路径/命名错误。
- 修复思路：默认严格报错，仅在显式开关开启时保留兼容 fallback。
- 实现过程：
  - `SmokePitDataset._resolve_file` 改为按扩展候选严格查找。
  - 默认找不到即 `FileNotFoundError`，并输出“尝试过的候选列表”。
  - 增加 `--allow_mask_fallback_png`（默认 0），仅开启时允许 legacy `.png` fallback。
- 改后行为：
  - 路径错误会在解析阶段立即暴露；如需旧行为可显式开开关。
- 涉及文件：
  - `train.py`

## 6) 脚本残留绝对路径导致不可复现
- 问题：`verify_overlay_tmp.py`、`check_class_balance.py` 写死开发机路径。
- 修复思路：全部改为 argparse + resolver。
- 实现过程：
  - `scripts/verify_overlay_tmp.py`：新增 `--data_root --out_dir --split`。
  - `scripts/check_class_balance.py`：新增 `--data_root --split`（和 `--values`）。
  - 两脚本都统一支持 dataset-root/split-root。
  - `scripts/*.py` 中新增 repo-root `sys.path` 引导，确保 `python scripts/xxx.py` 可直接导入 `utils.*`。
- 改后行为：
  - 脚本在任意机器可复现，不依赖本地盘符。
- 涉及文件：
  - `scripts/verify_overlay_tmp.py`
  - `scripts/check_class_balance.py`

## 统一验证清单（最小命令）
1. smoke train 路径解析 + `mask_map auto`（仅做快速 smoke）
```bash
python train.py --smoke --data_root ./dataset --epochs 1 --max_steps 1 --max_val_batches 1 --mask_map auto --mask_auto_samples 5 --out_dir ./_tmp/smoke_path_fix
```

2. export 在 dataset-root 与 split-root 两种 data_root 下均可解析 val
```bash
python scripts/export_triptych_val_auto.py --data_root ./dataset --split val --ckpt ./_tmp/smoke_path_fix/best.pth --out_dir ./_tmp/exp_dataset_root --mask_map auto
python scripts/export_triptych_val_auto.py --data_root ./dataset/val --split val --ckpt ./_tmp/smoke_path_fix/best.pth --out_dir ./_tmp/exp_split_root --mask_map auto
```

3. 生成 landmark（`.npy`）并可被 train 读取
```bash
python scripts/gen_lmks_from_masks.py --data_root ./dataset --split train --n_points 128 --lmk_ext .npy
python dataset/LMK_dataset.py --data_root ./dataset --split val --out_ext .npy --n_points 128
python train.py --smoke --data_root ./dataset --epochs 1 --max_steps 1 --max_val_batches 1 --lmk_format auto --lmk_ext .npy
```

## 静态检查
```bash
python -m py_compile train.py utils/path_resolver.py utils/mask_map_utils.py utils/landmark_io.py scripts/export_triptych_val.py scripts/export_triptych_val_auto.py scripts/gen_lmks_from_masks.py scripts/verify_overlay_tmp.py scripts/check_class_balance.py dataset/LMK_dataset.py
```
