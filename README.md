# SPGNet
This is the official code for the paper "SPGNet: A Shape-Prior Guided Network for Medical Image Segmentation" (https://www.ijcai.org/proceedings/2024/0140.pdf).

Our paper has been accepted to IJCAI 2024.

## 1. Prepare Dataset
You should download the datasets mentioned in the paper from the following links:

(1) BUSI: [Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset/data)

(2) miniJSRT(Segmentation02): [Japanese Society of Radiological Technology Database](http://imgcom.jsrt.or.jp/minijsrtdb/)

If necessary, run the code in ./dataset/split_masks.py to pre-separate the connected components.

Supported data layouts:
```text
dataset-root:
  <data_root>/
    train/{imgs,masks,lmks}
    val/{imgs,masks,lmks}

split-root:
  <data_root>/{imgs,masks,lmks}
```

Recommended landmark generation (`.npy`, normalized to [0,1]):
```text
python scripts/gen_lmks_from_masks.py --data_root ./dataset --split train --n_points 128 --lmk_ext .npy
python scripts/gen_lmks_from_masks.py --data_root ./dataset --split val   --n_points 128 --lmk_ext .npy
```

Legacy-compatible generator (supports `.npy` or `.pts`):
```text
python dataset/LMK_dataset.py --data_root ./dataset --split train --out_ext .npy --n_points 128
```

## 2. Environment
```text
pip install -r requirements.txt
```

## 3. Training
Smoke training (path-resolved):
```text
python train.py --smoke --data_root ./dataset --mask_map auto --epochs 1 --max_steps 1 --max_val_batches 1 --out_dir ./_tmp/smoke_run
```

Legacy/non-smoke path is also wired to `--data_root` and resolver layout args:
```text
python train.py --data_root ./dataset
```

Export validation triptych (same resolver contract):
```text
python scripts/export_triptych_val_auto.py --data_root ./dataset --split val --ckpt ./_tmp/smoke_run/best.pth --out_dir ./_tmp/triptych --mask_map auto
```

Key options:
- `--mask_map auto` (recommended) or explicit mapping (e.g. `0:0,120:1,240:2`)
- `--lmk_format auto|npy|pts` (default `auto`)
- `--allow_mask_fallback_png 1` only when you need legacy fallback behavior

## 4. Citation
```text
@inproceedings{song2024spgnet,
  title={SPGNet: a shape-prior guided network for medical image segmentation},
  author={Song, Zhengxuan and Liu, Xun and Zhang, Wenhao and Gong, Yongyi and Hao, Tianyong and Zeng, Kun},
  booktitle={Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence},
  pages={1263--1271},
  year={2024}
}
```
