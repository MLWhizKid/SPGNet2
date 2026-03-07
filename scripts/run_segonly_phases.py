import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def _safe_print_line(line: str) -> None:
    try:
        print(line, end="")
    except UnicodeEncodeError:
        # Windows terminal may use a non-UTF8 code page; replace unencodable chars.
        sys.stdout.buffer.write(line.encode("utf-8", errors="replace"))
        sys.stdout.buffer.flush()


def _lr_tag(lr: float) -> str:
    return str(lr).replace(".", "p").replace("-", "m")


def _build_cmd(
    data_root: str,
    out_dir: Path,
    epochs: int,
    lr: float,
    scheduler: str,
    min_lr: float,
    step_milestones: str,
    gamma: float,
    seed: int,
    deterministic: int,
    use_wandb: int,
    wandb_project: str,
    wandb_entity: str,
    wandb_mode: str,
    wandb_log_step: int,
    wandb_name: str,
    wandb_tags: str,
) -> list[str]:
    # Keep every fixed condition explicit in command line.
    cmd = [
        sys.executable,
        "train.py",
        "--smoke",
        "--seg_only",
        "1",
        "--data_root",
        data_root,
        "--out_dir",
        str(out_dir),
        "--epochs",
        str(epochs),
        "--batch_size",
        "4",
        "--num_workers",
        "0",
        "--img_size",
        "256",
        "--n_classes",
        "3",
        "--mask_map",
        "0:0,120:1,240:2",
        "--best_metric",
        "hmean_iou",
        "--sampler_mode",
        "has2",
        "--sampler_alpha",
        "3.0",
        "--sampler_target",
        "2",
        "--ce_weights",
        "0.2,1.0,2.5",
        "--use_dice_loss",
        "1",
        "--dice_include_background",
        "0",
        "--dice_lambda",
        "1.25",
        "--seed",
        str(int(seed)),
        "--deterministic",
        str(int(deterministic)),
        "--lr",
        str(lr),
        "--scheduler",
        scheduler,
        "--min_lr",
        str(min_lr),
        "--step_milestones",
        step_milestones,
        "--gamma",
        str(gamma),
        "--use_wandb",
        str(int(use_wandb)),
        "--wandb_project",
        wandb_project,
        "--wandb_entity",
        wandb_entity,
        "--wandb_name",
        wandb_name,
        "--wandb_tags",
        wandb_tags,
        "--wandb_mode",
        wandb_mode,
        "--wandb_log_step",
        str(int(wandb_log_step)),
    ]
    return cmd


def _run_one(run_cfg: dict, repo_root: Path, resume_existing: bool = True) -> dict:
    out_dir = Path(run_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    summary_path = out_dir / "summary.json"

    if resume_existing and summary_path.exists():
        try:
            with summary_path.open("r", encoding="utf-8") as f:
                summary_obj = json.load(f)
            result = {
                "phase": run_cfg["phase"],
                "run_name": run_cfg["run_name"],
                "out_dir": str(out_dir),
                "return_code": 0,
                "summary_path": str(summary_path),
                "resumed_existing": 1,
                "seed": run_cfg.get("seed"),
                "deterministic": run_cfg.get("deterministic"),
            }
            result.update(summary_obj)
            print(f"\n=== SKIP {run_cfg['run_name']} (reuse existing summary.json) ===")
            return result
        except Exception:
            # Fall back to rerun if existing summary is unreadable.
            pass

    print(f"\n=== RUN {run_cfg['run_name']} ===")
    print("CMD:", " ".join(run_cfg["cmd"]))

    captured_lines: list[str] = []
    with subprocess.Popen(
        run_cfg["cmd"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            _safe_print_line(line)
            captured_lines.append(line)
        return_code = proc.wait()

    # Ensure stdout/stderr are persisted into out_dir/train.log.
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n[runner captured stdout+stderr]\n")
        f.writelines(captured_lines)
        f.write("[/runner captured stdout+stderr]\n")

    result = {
        "phase": run_cfg["phase"],
        "run_name": run_cfg["run_name"],
        "out_dir": str(out_dir),
        "return_code": int(return_code),
        "summary_path": str(summary_path),
        "seed": run_cfg.get("seed"),
        "deterministic": run_cfg.get("deterministic"),
    }

    if summary_path.exists():
        try:
            with summary_path.open("r", encoding="utf-8") as f:
                summary_obj = json.load(f)
            result.update(summary_obj)
        except Exception as e:
            result["summary_error"] = str(e)
    else:
        result["summary_error"] = "summary.json not found"

    return result


def _select_best(rows: list[dict]) -> dict:
    valid = [r for r in rows if "best_score" in r]
    if not valid:
        raise RuntimeError("No valid runs with best_score found.")
    return max(valid, key=lambda r: float(r["best_score"]))


def _write_csv(rows: list[dict], path: Path) -> None:
    keys = set()
    for r in rows:
        keys.update(r.keys())
    columns = [
        "phase",
        "run_name",
        "out_dir",
        "return_code",
        "epochs",
        "seed",
        "deterministic",
        "lr",
        "scheduler",
        "best_metric",
        "best_score",
        "best_epoch",
        "best_d1",
        "best_d2",
        "best_i1",
        "best_i2",
        "best_mean_dice",
        "best_hmean",
        "best_mean_iou",
        "best_hmean_iou",
        "summary_path",
        "summary_error",
    ]
    # Preserve preferred order then append any extras.
    rest = sorted([k for k in keys if k not in columns])
    header = columns + rest
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default=r".\_tmp\pitsurg_fold1_full")
    ap.add_argument("--out_root", type=str, default=r"runs\segonly_phases")
    ap.add_argument("--use_wandb", type=int, default=1)
    ap.add_argument("--wandb_project", type=str, default="spgnet2")
    ap.add_argument("--wandb_entity", type=str, default="zczqhd3-university-college-london-ucl-")
    ap.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--wandb_log_step", type=int, default=0)
    ap.add_argument("--resume_existing", type=int, default=1)
    ap.add_argument("--seed_base", type=int, default=0, help="Base seed; each run uses seed_base + run_index.")
    ap.add_argument("--deterministic", type=int, default=1, help="Pass through to train.py --deterministic.")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_root = (repo_root / Path(args.out_root)).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    min_lr = 1e-6
    step_milestones = "60,85"
    gamma = 0.1
    all_rows: list[dict] = []
    run_index = 0

    def make_run(phase: str, run_name: str, epochs: int, lr: float, scheduler: str, tags: str) -> dict:
        nonlocal run_index
        run_seed = int(args.seed_base) + int(run_index)
        run_index += 1
        out_dir = out_root / run_name
        cmd = _build_cmd(
            data_root=args.data_root,
            out_dir=out_dir,
            epochs=epochs,
            lr=lr,
            scheduler=scheduler,
            min_lr=min_lr,
            step_milestones=step_milestones,
            gamma=gamma,
            seed=run_seed,
            deterministic=int(args.deterministic),
            use_wandb=int(args.use_wandb),
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_mode=args.wandb_mode,
            wandb_log_step=int(args.wandb_log_step),
            wandb_name=run_name,
            wandb_tags=tags,
        )
        return {
            "phase": phase,
            "run_name": run_name,
            "out_dir": str(out_dir),
            "cmd": cmd,
            "seed": run_seed,
            "deterministic": int(args.deterministic),
        }

    # Phase0: Base-100.
    phase0_cfg = make_run(
        phase="Phase0",
        run_name="phase0_base100_lr1e-4_none",
        epochs=100,
        lr=1e-4,
        scheduler="none",
        tags="seg_only,phase0,base100,lr1e-4,scheduler_none",
    )
    phase0_row = _run_one(phase0_cfg, repo_root, resume_existing=bool(args.resume_existing))
    all_rows.append(phase0_row)

    # Phase1: LR grid, 30e.
    phase1_rows: list[dict] = []
    for lr in [5e-5, 1e-4, 2e-4]:
        run_name = f"phase1_lr{_lr_tag(lr)}_e30_none"
        cfg = make_run(
            phase="Phase1",
            run_name=run_name,
            epochs=30,
            lr=lr,
            scheduler="none",
            tags=f"seg_only,phase1,lr_grid,e30,scheduler_none,lr={lr}",
        )
        row = _run_one(cfg, repo_root, resume_existing=bool(args.resume_existing))
        all_rows.append(row)
        phase1_rows.append(row)

    phase1_best = _select_best(phase1_rows)
    best_lr = float(phase1_best["lr"])

    # Phase2: Scheduler grid, 30e, best LR from Phase1.
    phase2_rows: list[dict] = []
    # Keep phase1 best none as scheduler=none control without rerun.
    phase1_none_control = dict(phase1_best)
    phase1_none_control["phase"] = "Phase2"
    phase1_none_control["run_name"] = f"{phase1_none_control['run_name']}_as_none_control"
    phase1_none_control["scheduler"] = "none"
    phase1_none_control["seed"] = phase1_best.get("seed")
    phase1_none_control["deterministic"] = phase1_best.get("deterministic", int(args.deterministic))
    all_rows.append(phase1_none_control)
    phase2_rows.append(phase1_none_control)

    for scheduler in ["cosine", "step"]:
        run_name = f"phase2_lr{_lr_tag(best_lr)}_e30_{scheduler}"
        cfg = make_run(
            phase="Phase2",
            run_name=run_name,
            epochs=30,
            lr=best_lr,
            scheduler=scheduler,
            tags=f"seg_only,phase2,scheduler_grid,e30,lr={best_lr},scheduler={scheduler}",
        )
        row = _run_one(cfg, repo_root, resume_existing=bool(args.resume_existing))
        all_rows.append(row)
        phase2_rows.append(row)

    phase2_best = _select_best(phase2_rows)
    best_scheduler = str(phase2_best["scheduler"])

    # Phase3: Best-100.
    phase3_name = f"phase3_best100_lr{_lr_tag(best_lr)}_{best_scheduler}"
    phase3_cfg = make_run(
        phase="Phase3",
        run_name=phase3_name,
        epochs=100,
        lr=best_lr,
        scheduler=best_scheduler,
        tags=f"seg_only,phase3,best100,lr={best_lr},scheduler={best_scheduler}",
    )
    phase3_row = _run_one(phase3_cfg, repo_root, resume_existing=bool(args.resume_existing))
    all_rows.append(phase3_row)

    csv_path = out_root / "PHASES_SUMMARY.csv"
    _write_csv(all_rows, csv_path)

    final_pick = {
        "best_lr": best_lr,
        "best_scheduler": best_scheduler,
        "phase1_best_run": phase1_best.get("run_name"),
        "phase1_best_score": phase1_best.get("best_score"),
        "phase2_best_run": phase2_best.get("run_name"),
        "phase2_best_score": phase2_best.get("best_score"),
        "best100_out_dir": phase3_row.get("out_dir"),
        "best100_run_name": phase3_row.get("run_name"),
        "best100_best_score": phase3_row.get("best_score"),
        "best100_best_epoch": phase3_row.get("best_epoch"),
        "best100_best_hmean_iou": phase3_row.get("best_hmean_iou"),
        "best100_best_i1": phase3_row.get("best_i1"),
        "best100_best_i2": phase3_row.get("best_i2"),
    }
    final_pick_path = out_root / "FINAL_PICK.json"
    with final_pick_path.open("w", encoding="utf-8") as f:
        json.dump(final_pick, f, ensure_ascii=False, indent=2)

    print("\n=== DONE ===")
    print(f"PHASES_SUMMARY: {csv_path}")
    print(f"FINAL_PICK: {final_pick_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
