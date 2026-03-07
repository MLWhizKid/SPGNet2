import argparse
import csv
import json
import math
import re
from pathlib import Path


METRIC_SPECS = [
    ("best_i1", "best_i1"),
    ("best_i2", "best_i2"),
    ("best_hmean_iou", "best_hmean_iou"),
    ("best_precision_sella", "best_p1"),
    ("best_precision_clival", "best_p2"),
    ("best_hmean_precision", "best_hmean_precision"),
]


def _sort_key(path: Path):
    name = path.parent.name.lower()
    match = re.search(r"fold[_-]?(\d+)", name)
    fold_idx = int(match.group(1)) if match else 10**9
    return (fold_idx, name, str(path.parent))


def _find_summary_paths(runs_root: Path):
    paths = [p for p in runs_root.rglob("summary.json") if p.is_file()]
    return sorted(paths, key=_sort_key)


def _fold_label(path: Path) -> str:
    name = path.parent.name
    match = re.search(r"(fold[_-]?\d+)", name, flags=re.IGNORECASE)
    return match.group(1) if match else name


def _as_float(obj, key: str):
    value = obj.get(key)
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _mean_std(values):
    valid = [float(v) for v in values if not math.isnan(float(v))]
    if not valid:
        return math.nan, math.nan
    mean = sum(valid) / len(valid)
    if len(valid) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in valid) / (len(valid) - 1)
    return mean, math.sqrt(var)


def _fmt_metric(value, scale: float, decimals: int = 4) -> str:
    if math.isnan(float(value)):
        return ""
    return f"{float(value) * scale:.{decimals}f}"


def _fmt_epoch(value) -> str:
    if math.isnan(float(value)):
        return ""
    return str(int(round(float(value))))


def _write_csv(out_csv: Path, headers, rows):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_markdown(out_md: Path, headers, rows):
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", required=True, help="Root directory containing fold subdirs or run subdirs with summary.json.")
    ap.add_argument("--out_csv", default="", help="Optional output CSV path. Defaults to <runs_root>/CV_TABLE.csv")
    ap.add_argument("--out_md", default="", help="Optional output Markdown path. Defaults to <runs_root>/CV_TABLE.md")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply metric columns by this factor, e.g. 100 for percentages.")
    args = ap.parse_args()

    runs_root = Path(args.runs_root)
    if not runs_root.exists():
        raise FileNotFoundError(f"runs_root does not exist: {runs_root}")

    summary_paths = _find_summary_paths(runs_root)
    if not summary_paths:
        raise FileNotFoundError(f"No summary.json found under: {runs_root}")

    headers = ["Fold"] + [label for _, label in METRIC_SPECS] + ["best_epoch"]
    csv_rows = []
    metric_columns = {label: [] for _, label in METRIC_SPECS}
    epoch_values = []

    for summary_path in summary_paths:
        with summary_path.open("r", encoding="utf-8") as f:
            summary_obj = json.load(f)
        row = [_fold_label(summary_path)]
        for key, label in METRIC_SPECS:
            value = _as_float(summary_obj, key)
            metric_columns[label].append(value)
            row.append(_fmt_metric(value, scale=float(args.scale)))
        best_epoch = _as_float(summary_obj, "best_epoch")
        epoch_values.append(best_epoch)
        row.append(_fmt_epoch(best_epoch))
        csv_rows.append(row)

    mean_row = ["mean"]
    std_row = ["std"]
    for _, label in METRIC_SPECS:
        mean_val, std_val = _mean_std(metric_columns[label])
        mean_row.append(_fmt_metric(mean_val, scale=float(args.scale)))
        std_row.append(_fmt_metric(std_val, scale=float(args.scale)))
    epoch_mean, epoch_std = _mean_std(epoch_values)
    mean_row.append(_fmt_epoch(epoch_mean))
    std_row.append(f"{epoch_std:.4f}" if not math.isnan(epoch_std) else "")

    out_csv = Path(args.out_csv) if str(args.out_csv).strip() else runs_root / "CV_TABLE.csv"
    out_md = Path(args.out_md) if str(args.out_md).strip() else runs_root / "CV_TABLE.md"
    final_rows = csv_rows + [mean_row, std_row]
    _write_csv(out_csv, headers, final_rows)
    _write_markdown(out_md, headers, final_rows)

    print(f"Found {len(summary_paths)} summary files under {runs_root}")
    print(f"Wrote CSV: {out_csv}")
    print(f"Wrote Markdown: {out_md}")


if __name__ == "__main__":
    main()
