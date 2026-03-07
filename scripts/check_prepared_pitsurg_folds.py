import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from openpyxl import load_workbook


REQUIRED_SUBDIRS = [
    "train/imgs",
    "train/masks",
    "train/lmks",
    "val/imgs",
    "val/masks",
    "val/lmks",
]


def read_xlsx_ids(path: Path) -> list[str]:
    wb = load_workbook(filename=path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    if not rows:
        return []
    header = [("" if c is None else str(c).strip().lower()) for c in rows[0]]
    image_idx = 1
    for i, name in enumerate(header):
        if any(k in name for k in ("image", "img", "file", "filename", "name", "frame", "path")):
            image_idx = i
            break
    ids = []
    for row in rows[1:]:
        if row is None or len(row) <= image_idx:
            continue
        cell = row[image_idx]
        if cell is None:
            continue
        ids.append(Path(str(cell).strip()).stem)
    return ids


def load_mapping(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def collect_stems(path: Path) -> list[str]:
    return sorted(p.stem for p in path.glob("*") if p.is_file())


def sample_items(items: list[Path], n: int, rng: random.Random) -> list[Path]:
    if len(items) <= n:
        return sorted(items)
    return sorted(rng.sample(items, n), key=lambda p: p.name)


def inspect_lmk(path: Path) -> dict:
    arr = np.load(str(path))
    return {
        "path": str(path),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "min": float(arr.min()) if arr.size else 0.0,
        "max": float(arr.max()) if arr.size else 0.0,
    }


def inspect_mask_unique(path: Path) -> list[int]:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return []
    return [int(v) for v in np.unique(m).tolist()]


def fold_report(
    fold: int,
    dataset_root: Path,
    split_root: Path,
    fold1_root: Path,
    rng: random.Random,
) -> dict:
    train_xlsx = split_root / f"Annotation_centroid_4structure_V3_train_fold{fold}.xlsx"
    val_xlsx = split_root / f"Annotation_centroid_4structure_V3_val_fold{fold}.xlsx"
    train_ids = read_xlsx_ids(train_xlsx)
    val_ids = read_xlsx_ids(val_xlsx)

    mapping_path = dataset_root / "mapping.csv"
    mapping_rows = load_mapping(mapping_path)
    train_mapping = [r for r in mapping_rows if r["split"] == "train"]
    val_mapping = [r for r in mapping_rows if r["split"] == "val"]

    train_img_dir = dataset_root / "train" / "imgs"
    train_mask_dir = dataset_root / "train" / "masks"
    train_lmk_dir = dataset_root / "train" / "lmks"
    val_img_dir = dataset_root / "val" / "imgs"
    val_mask_dir = dataset_root / "val" / "masks"
    val_lmk_dir = dataset_root / "val" / "lmks"

    train_img_stems = collect_stems(train_img_dir)
    train_mask_stems = collect_stems(train_mask_dir)
    train_lmk_stems = collect_stems(train_lmk_dir)
    val_img_stems = collect_stems(val_img_dir)
    val_mask_stems = collect_stems(val_mask_dir)
    val_lmk_stems = collect_stems(val_lmk_dir)

    train_orig_from_mapping = [r["original_id"] for r in train_mapping]
    val_orig_from_mapping = [r["original_id"] for r in val_mapping]

    fold1_train_lmks = sorted((fold1_root / "train" / "lmks").glob("*.npy"))
    fold1_val_lmks = sorted((fold1_root / "val" / "lmks").glob("*.npy"))
    fold_train_lmks = sorted(train_lmk_dir.glob("*.npy"))
    fold_val_lmks = sorted(val_lmk_dir.glob("*.npy"))

    train_lmk_samples = sample_items(fold_train_lmks, 2, rng)
    val_lmk_samples = sample_items(fold_val_lmks, 2, rng)
    fold1_train_samples = sample_items(fold1_train_lmks, 2, rng)
    fold1_val_samples = sample_items(fold1_val_lmks, 2, rng)

    train_img_files = sorted(train_img_dir.glob("*"))
    val_img_files = sorted(val_img_dir.glob("*"))
    sample_train_imgs = sample_items(train_img_files, 2, rng)
    sample_val_imgs = sample_items(val_img_files, 2, rng)

    sample_paths = []
    for img_path in sample_train_imgs + sample_val_imgs:
        split = "train" if img_path.parent.parent.name == "train" else "val"
        mask_path = dataset_root / split / "masks" / f"{img_path.stem}.png"
        lmk_path = dataset_root / split / "lmks" / f"{img_path.stem}.npy"
        sample_paths.append(
            {
                "split": split,
                "image_path": str(img_path),
                "mask_path": str(mask_path),
                "lmk_path": str(lmk_path),
                "all_exist": img_path.exists() and mask_path.exists() and lmk_path.exists(),
            }
        )

    mask_unique_checks = []
    for mask_path in sample_items(sorted(train_mask_dir.glob("*")) + sorted(val_mask_dir.glob("*")), 2, rng):
        mask_unique_checks.append(
            {
                "path": str(mask_path),
                "unique_values": inspect_mask_unique(mask_path),
            }
        )

    mapping_header_ok = False
    mapping_content_ok = False
    with mapping_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if rows:
        mapping_header_ok = rows[0] == ["new_id", "split", "src_image_path", "src_mask_path", "original_id"]
        mapping_content_ok = any("images\\labeled_images" in ",".join(r) or "images/labeled_images" in ",".join(r) for r in rows[1:]) and any(
            "masks_sella_clival_recess" in ",".join(r) for r in rows[1:]
        )

    return {
        "fold": fold,
        "dataset_root": str(dataset_root),
        "directory_check": {subdir: (dataset_root / subdir).exists() for subdir in REQUIRED_SUBDIRS},
        "counts": {
            "xlsx_train_ids": len(train_ids),
            "xlsx_val_ids": len(val_ids),
            "train_images": len(train_img_stems),
            "val_images": len(val_img_stems),
            "train_masks": len(train_mask_stems),
            "val_masks": len(val_mask_stems),
            "train_lmks": len(train_lmk_stems),
            "val_lmks": len(val_lmk_stems),
            "train_missing_from_copy": len(train_ids) - len(train_img_stems),
            "val_missing_from_copy": len(val_ids) - len(val_img_stems),
        },
        "consistency": {
            "train_val_original_id_overlap": len(set(train_ids) & set(val_ids)),
            "train_mapping_matches_xlsx": sorted(train_ids) == sorted(train_orig_from_mapping),
            "val_mapping_matches_xlsx": sorted(val_ids) == sorted(val_orig_from_mapping),
            "train_stems_match": train_img_stems == train_mask_stems == train_lmk_stems,
            "val_stems_match": val_img_stems == val_mask_stems == val_lmk_stems,
            "mapping_csv_exists": mapping_path.exists(),
            "mapping_header_ok": mapping_header_ok,
            "mapping_content_matches_fold1_style": mapping_content_ok,
        },
        "landmark_format": {
            "fold_train_samples": [inspect_lmk(p) for p in train_lmk_samples],
            "fold_val_samples": [inspect_lmk(p) for p in val_lmk_samples],
            "fold1_train_reference": [inspect_lmk(p) for p in fold1_train_samples],
            "fold1_val_reference": [inspect_lmk(p) for p in fold1_val_samples],
        },
        "sample_paths": sample_paths,
        "mask_unique_checks": mask_unique_checks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp_root", type=str, default="_tmp")
    ap.add_argument("--splits_root", type=str, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--fold1_root", type=str, default="_tmp/pitsurg_fold1_full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tmp_root = Path(args.tmp_root)
    splits_root = Path(args.splits_root)
    fold1_root = Path(args.fold1_root)

    reports = []
    for fold in args.folds:
        dataset_root = tmp_root / f"pitsurg_fold{fold}_full"
        split_root = splits_root / f"fold{fold}"
        reports.append(fold_report(fold, dataset_root, split_root, fold1_root, rng))

    obj = {"folds": reports}
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
