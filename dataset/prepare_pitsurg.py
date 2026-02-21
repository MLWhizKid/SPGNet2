import argparse
import csv
import re
import shutil
from pathlib import Path

IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

def _clean_item(s: str) -> str:
    s = str(s).strip().strip('"').strip("'")
    # drop extra columns if someone saved txt as csv-like
    if "," in s and not any(s.lower().endswith(ext) for ext in IMG_EXTS):
        s = s.split(",")[0].strip()
    s = s.replace("\\", "/")
    # keep only basename
    s = s.split("/")[-1]
    return s

def _read_list_file(p: Path) -> list[str]:
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() == ".txt":
        items = []
        for ln in p.read_text(errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            items.append(_clean_item(ln))
        return items

    if p.suffix.lower() == ".csv":
        rows = []
        with open(p, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.reader(f)
            for r in reader:
                if not r:
                    continue
                rows.append([c.strip() for c in r])

        if not rows:
            return []

        first = rows[0]
        first_has_filelike = any(Path(x).suffix.lower() in IMG_EXTS for x in first)

        header = None
        start = 0
        if (not first_has_filelike) and any(re.search(r"[A-Za-z_]", x) for x in first):
            header = [x.lower() for x in first]
            start = 1

        idx = 0
        if header is not None:
            for i, h in enumerate(header):
                if any(k in h for k in ["image", "img", "file", "filename", "name", "frame"]):
                    idx = i
                    break

        items = []
        for r in rows[start:]:
            if len(r) <= idx:
                continue
            v = _clean_item(r[idx])
            if v and v.lower() != "nan":
                items.append(v)
        return items

    if p.suffix.lower() == ".xlsx":
        try:
            from openpyxl import load_workbook
        except Exception as e:
            raise ImportError(
                "Reading .xlsx split lists requires openpyxl. "
                "Install it with: pip install openpyxl"
            ) from e

        wb = load_workbook(filename=p, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        rows = []
        for r in ws.iter_rows(values_only=True):
            rows.append([("" if c is None else str(c).strip()) for c in r])
        wb.close()

        if not rows:
            return []

        first = rows[0]
        first_has_filelike = any(Path(x).suffix.lower() in IMG_EXTS for x in first if x)
        first_has_alpha = any(re.search(r"[A-Za-z_]", x) for x in first if x)

        header = None
        start = 0
        if (not first_has_filelike) and first_has_alpha:
            header = [x.lower() for x in first]
            start = 1

        idx = 0
        if header is not None:
            for i, h in enumerate(header):
                if any(k in h for k in ["image", "img", "file", "filename", "name", "frame", "path"]):
                    idx = i
                    break

        print(f"[DEBUG] xlsx header ({p}): {first}")
        print(f"[DEBUG] xlsx selected column index ({p}): {idx}")

        items = []
        for r in rows[start:]:
            if len(r) <= idx:
                continue
            cell = r[idx]
            if not cell:
                continue
            v = _clean_item(cell)
            if v and v.lower() not in {"nan", "none"}:
                items.append(v)
        return items

    raise ValueError(f"Unsupported list file type: {p}")

def _resolve_file(root: Path, item: str) -> Path:
    item = _clean_item(item)
    p = Path(item)
    # if item already has extension, try direct match by basename
    if p.suffix:
        cand = root / p.name
        if cand.exists():
            return cand
    else:
        # try common extensions
        for ext in IMG_EXTS:
            cand = root / (item + ext)
            if cand.exists():
                return cand
    # fallback glob by stem
    stem = p.stem if p.suffix else item
    matches = []
    for ext in IMG_EXTS:
        matches.extend(root.glob(stem + ext))
    if matches:
        return sorted(matches)[0]
    # last resort: any file starting with stem
    any_matches = sorted(root.glob(stem + ".*"))
    if any_matches:
        return any_matches[0]
    raise FileNotFoundError(f"Cannot resolve file for '{item}' under {root}")

def _auto_pick_list(fold_dir: Path, kind: str) -> Path:
    # kind: 'train' or 'val'
    pats = []
    for p in fold_dir.rglob("*.txt"):
        pats.append(p)
    for p in fold_dir.rglob("*.csv"):
        pats.append(p)
    for p in fold_dir.rglob("*.xlsx"):
        pats.append(p)

    def is_kind(p: Path) -> bool:
        s = p.as_posix().lower()
        if "test" in s:
            return False
        if kind == "train":
            return ("train" in s) and ("val" not in s) and ("valid" not in s)
        else:
            return ("val" in s) or ("valid" in s)

    cands = [p for p in pats if is_kind(p)]
    if not cands:
        raise FileNotFoundError(
            f"Cannot auto-detect {kind} list under {fold_dir}. "
            f"Please pass --train_list/--val_list explicitly."
        )

    # prefer shorter paths (closer to fold dir) and filenames containing kind strongly
    def score(p: Path) -> tuple[int, int]:
        s = p.as_posix().lower()
        return (len(p.parts), 0 if kind in p.stem.lower() else 1)

    return sorted(cands, key=score)[0]

def prepare(
    splits_dir: Path,
    images_dir: Path,
    masks_dir: Path,
    dst: Path,
    fold: int,
    copy_only: bool = True,
    max_samples: int = 0,
    train_list: Path | None = None,
    val_list: Path | None = None,
):
    fold_dir = splits_dir / f"fold{fold}"
    if not fold_dir.exists():
        raise FileNotFoundError(f"Fold dir not found: {fold_dir}")

    train_list = train_list or _auto_pick_list(fold_dir, "train")
    val_list   = val_list   or _auto_pick_list(fold_dir, "val")

    train_items = _read_list_file(train_list)
    val_items   = _read_list_file(val_list)

    if max_samples and max_samples > 0:
        train_items = train_items[:max_samples]
        val_items   = val_items[:max_samples]

    out_train_imgs = dst / "train" / "imgs"
    out_train_masks = dst / "train" / "masks"
    out_val_imgs = dst / "val" / "imgs"
    out_val_masks = dst / "val" / "masks"
    for p in [out_train_imgs, out_train_masks, out_val_imgs, out_val_masks]:
        p.mkdir(parents=True, exist_ok=True)

    mapping_path = dst / "mapping.csv"
    mapping_path.parent.mkdir(parents=True, exist_ok=True)

    def do_split(split_name: str, items: list[str], out_imgs: Path, out_masks: Path):
        copied_i = 0
        copied_m = 0
        skipped = 0
        rows = []
        for i, it in enumerate(items, start=1):
            stem = Path(_clean_item(it)).stem
            try:
                src_img = _resolve_file(images_dir, it)
                src_msk = _resolve_file(masks_dir, stem)  # masks usually match stem
            except Exception:
                skipped += 1
                continue

            new_stem = f"case{i:06d}"
            img_dst = out_imgs / f"{new_stem}{src_img.suffix.lower()}"
            msk_dst = out_masks / f"{new_stem}{src_msk.suffix.lower()}"

            if copy_only:
                shutil.copy2(src_img, img_dst)
                shutil.copy2(src_msk, msk_dst)
            else:
                shutil.copy2(src_img, img_dst)
                shutil.copy2(src_msk, msk_dst)

            copied_i += 1
            copied_m += 1
            rows.append([new_stem, split_name, str(src_img), str(src_msk), stem])

        return copied_i, copied_m, skipped, rows

    train_ci, train_cm, train_sk, train_rows = do_split("train", train_items, out_train_imgs, out_train_masks)
    val_ci,   val_cm,   val_sk,   val_rows   = do_split("val",   val_items,   out_val_imgs,   out_val_masks)

    with open(mapping_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["new_id", "split", "src_image_path", "src_mask_path", "original_id"])
        for r in train_rows + val_rows:
            w.writerow(r)

    one_to_one = (train_ci == train_cm) and (val_ci == val_cm)

    print("=== PitSurg Prepare Summary ===")
    print(f"Source splits: {splits_dir}")
    print(f"Fold dir: {fold_dir}")
    print(f"Train list: {train_list}")
    print(f"Val list:   {val_list}")
    print(f"Images dir: {images_dir}")
    print(f"Masks dir:  {masks_dir}")
    print(f"Destination: {dst}")
    print(f"Copied train images: {train_ci}, train masks: {train_cm}, skipped: {train_sk}")
    print(f"Copied val   images: {val_ci}, val   masks: {val_cm}, skipped: {val_sk}")
    print(f"One-to-one: {one_to_one}")
    print(f"Mapping file: {mapping_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir", type=str, required=True)
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--masks_dir", type=str, required=True)
    ap.add_argument("--dst", type=str, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--copy_only", action="store_true")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--train_list", type=str, default="")
    ap.add_argument("--val_list", type=str, default="")
    args = ap.parse_args()

    prepare(
        splits_dir=Path(args.splits_dir),
        images_dir=Path(args.images_dir),
        masks_dir=Path(args.masks_dir),
        dst=Path(args.dst),
        fold=args.fold,
        copy_only=args.copy_only,
        max_samples=args.max_samples,
        train_list=Path(args.train_list) if args.train_list else None,
        val_list=Path(args.val_list) if args.val_list else None,
    )

if __name__ == "__main__":
    main()
