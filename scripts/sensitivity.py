"""Run and summarize the seed-42 U-Net ResNet34 hyperparameter study.

Run on Kaggle GPU: python scripts/sensitivity.py --run
Confirm the best variant: python scripts/sensitivity.py --confirm-best
Summarize imported results locally: python scripts/sensitivity.py
"""

import argparse
import csv
import importlib.util
import subprocess
import sys
from statistics import mean, stdev
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results.csv"
REPORT = ROOT / "outputs" / "sensitivity.md"
BASE_NAME = "unet_resnet34_bce_dice_s42_256"
BASE = ("baseline", "unet_resnet34_bce_dice.yaml", BASE_NAME, "3e-4", "8", "cosine")
EXPERIMENTS = (
    ("lr1e4", "unet_resnet34_bce_dice_lr1e4.yaml", BASE_NAME + "_lr1e4", "1e-4", "8", "cosine"),
    ("lr5e4", "unet_resnet34_bce_dice_lr5e4.yaml", BASE_NAME + "_lr5e4", "5e-4", "8", "cosine"),
    ("bs4", "unet_resnet34_bce_dice_bs4.yaml", BASE_NAME + "_bs4", "3e-4", "4", "cosine"),
    ("bs16", "unet_resnet34_bce_dice_bs16.yaml", BASE_NAME + "_bs16", "3e-4", "16", "cosine"),
    ("plateau", "unet_resnet34_bce_dice_plateau.yaml", BASE_NAME + "_plateau", "3e-4", "8", "plateau"),
    ("none", "unet_resnet34_bce_dice_none.yaml", BASE_NAME + "_none", "3e-4", "8", "none"),
)


def load_rows():
    if not RESULTS.exists():
        return {}
    with RESULTS.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        results = {}
        for row in rows:
            if row.get("split") != "val":
                continue
            if row["run_name"] in results:
                raise ValueError(f"Duplicate validation result: {row['run_name']}")
            results[row["run_name"]] = row
        return results


def confirmation_jobs(rows):
    """Select on seed 42 only; confirmation seeds never change this choice."""
    experiments = (BASE, *EXPERIMENTS)
    missing = [item[2] for item in experiments if item[2] not in rows]
    if missing:
        raise ValueError("Complete the seed-42 study first. Missing: " + ", ".join(missing))
    best = max(experiments, key=lambda item: float(rows[item[2]]["dice_mean"]))
    delta = float(rows[best[2]]["dice_mean"]) - float(rows[BASE_NAME]["dice_mean"])
    if delta <= 0.01:
        return best, []
    label, config, _, _, _, _ = best
    jobs = [
        (config, f"unet_resnet34_bce_dice_s{seed}_256_{label}", seed)
        for seed in (100, 2026)
    ]
    return best, jobs


def format_report(rows):
    lines = [
        "# Độ nhạy siêu tham số U-Net ResNet34",
        "",
        "Cùng seed 42, Kvasir-SEG validation 100 ảnh, BCE+Dice và augmentation bật. "
        "Mỗi biến thể chỉ thay đổi một siêu tham số so với baseline.",
        "",
        "| Cấu hình | Learning rate | Batch size | Scheduler | Val Dice | Val IoU | Train (phút) | Trạng thái |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    complete = []
    for label, _, name, lr, batch, scheduler in (BASE, *EXPERIMENTS):
        row = rows.get(name)
        if row:
            complete.append((label, row))
            cells = (row["dice_mean"], row["iou_mean"], row["train_time_min"], "xong")
        else:
            cells = ("—", "—", "—", "chờ chạy")
        lines.append(f"| {label} | {lr} | {batch} | {scheduler} | " + " | ".join(cells) + " |")
    lines.append("")
    if len(complete) == 1 + len(EXPERIMENTS):
        best_label, best_row = max(complete, key=lambda item: float(item[1]["dice_mean"]))
        baseline_dice = float(rows[BASE_NAME]["dice_mean"])
        delta = float(best_row["dice_mean"]) - baseline_dice
        lines.append(f"Dice cao nhất ở **{best_label}**: {best_row['dice_mean']} (chênh {delta:+.4f} so với baseline seed 42).")
        if delta > 0.01:
            _, jobs = confirmation_jobs(rows)
            lines.extend(["", "## Xác nhận cấu hình được chọn", "",
                          "| Seed | Baseline Dice | Tuned Dice | Baseline IoU | Tuned IoU |",
                          "|---:|---:|---:|---:|---:|"])
            base_rows, tuned_rows = [], []
            for seed, name in [(42, best_row["run_name"])] + [(job[2], job[1]) for job in jobs]:
                baseline = rows.get(f"unet_resnet34_bce_dice_s{seed}_256")
                tuned = rows.get(name)
                def score(row, metric):
                    return row[metric] if row else "chờ kết quả"
                lines.append(f"| {seed} | {score(baseline, 'dice_mean')} | {score(tuned, 'dice_mean')} | {score(baseline, 'iou_mean')} | {score(tuned, 'iou_mean')} |")
                if baseline and tuned:
                    base_rows.append(baseline)
                    tuned_rows.append(tuned)
            if len(tuned_rows) == 3:
                lines.append("")
                for metric in ("dice_mean", "iou_mean"):
                    a = [float(r[metric]) for r in base_rows]
                    b = [float(r[metric]) for r in tuned_rows]
                    lines.append(f"{metric} của baseline đạt {mean(a):.4f} ± {stdev(a):.4f}, "
                                 f"{best_label} đạt {mean(b):.4f} ± {stdev(b):.4f}, Δ = {mean(b)-mean(a):+.4f} "
                                 f"({100 * (mean(b)-mean(a)):+.2f} điểm phần trăm).")
                lines.extend(["", "Độ lệch chuẩn được tính giữa 3 seed (ddof=1). Chưa có kiểm định ý nghĩa thống kê."])
                lines.extend(["", "### Nhận xét xác nhận ba seed", ""])
                for baseline, tuned in zip(base_rows, tuned_rows):
                    delta_dice = float(tuned["dice_mean"]) - float(baseline["dice_mean"])
                    delta_iou = float(tuned["iou_mean"]) - float(baseline["iou_mean"])
                    seed = tuned.get("seed") or tuned["run_name"].split("_s")[-1].split("_")[0]
                    lines.append(f"Seed {seed} có Δ Dice {delta_dice:+.4f} và Δ IoU {delta_iou:+.4f} so với baseline cùng seed.")
                    if tuned.get("best_epoch") and tuned.get("epochs_run"):
                        lines.append(f"Run tinh chỉnh seed {seed} đạt checkpoint tốt nhất ở epoch {tuned['best_epoch']}, "
                                     f"chạy tổng cộng {tuned['epochs_run']} epoch, train {tuned['train_time_min']} phút.")
                    lines.append("")
                lines.extend(["", "Mức tăng trong khảo sát seed 42 và mức tăng trung bình ba seed có phạm vi đánh giá khác nhau. "
                              "Các chênh lệch giữa seed cần được trình bày cùng kết quả trung bình khi đối chiếu cấu hình."])
            else:
                lines.extend(["", "Cần đủ seed 100 và 2026 trước khi kết luận cải thiện trên nhiều seed.",
                              "Lệnh chạy trên Kaggle GPU: `python scripts/sensitivity.py --confirm-best`."])
        else:
            lines.append("Chưa có biến thể nào cải thiện trên 1 điểm phần trăm Dice so với baseline seed 42; kết quả chỉ phản ánh seed này.")
    else:
        lines.append(f"Đã có {len(complete)}/{1 + len(EXPERIMENTS)} cấu hình. Chưa chọn cấu hình tốt nhất khi còn thiếu kết quả.")
    lines.append("")
    return "\n".join(lines)


def render_report(rows):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(format_report(rows), encoding="utf-8")
    complete = [item for item in (BASE, *EXPERIMENTS) if item[2] in rows]
    print(f"Updated {REPORT.relative_to(ROOT)} ({len(complete)}/{1 + len(EXPERIMENTS)} configs).")


def run_jobs(rows, jobs, dry_run=False):
    pending = [job for job in jobs if job[1] not in rows]
    if not pending:
        print("All requested runs already have validation results.")
        return
    if dry_run:
        for config, name, seed in pending:
            print(" ".join(training_command(config, name, seed)))
        return
    if importlib.util.find_spec("torch") is None:
        raise SystemExit("PyTorch is unavailable. Run with --run on Kaggle GPU after installing requirements.txt.")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is unavailable; refusing a long CPU training run.")
    for config, name, seed in pending:
        log = ROOT / "outputs" / "logs" / f"{name}.csv"
        if log.exists():
            raise SystemExit(f"{log} exists without a result row. Inspect this run before retrying.")
        command = training_command(config, name, seed)
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        rows = load_rows()
        if name not in rows:
            raise SystemExit(f"Training {name} finished without a result row in results.csv.")
        render_report(rows)


def training_command(config, name, seed):
    return [sys.executable, "scripts/train.py", "--config", f"configs/{config}",
            "--seed", str(seed), "--run-name", name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--run", action="store_true", help="Huấn luyện các cấu hình seed 42 còn thiếu trên CUDA GPU.")
    actions.add_argument("--confirm-best", action="store_true", help="Chạy seed 100 và 2026 cho cấu hình tốt nhất từ seed 42 nếu tăng Dice > 0.01.")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in lệnh huấn luyện, không chạy GPU.")
    parser.add_argument("--only", nargs="*", choices=[item[0] for item in EXPERIMENTS], help="Chỉ chạy những biến thể được chọn.")
    args = parser.parse_args()
    if args.only and not args.run:
        parser.error("--only requires --run")
    if args.dry_run and not (args.run or args.confirm_best):
        parser.error("--dry-run requires --run or --confirm-best")
    rows = load_rows()
    if args.run or args.confirm_best:
        if args.confirm_best:
            _, jobs = confirmation_jobs(rows)
        else:
            jobs = [(item[1], item[2], 42) for item in EXPERIMENTS
                    if not args.only or item[0] in args.only]
        run_jobs(rows, jobs, args.dry_run)
        rows = load_rows()
    render_report(rows)


if __name__ == "__main__":
    main()
