"""Run and summarize the seed-42 U-Net ResNet34 hyperparameter study.

Run on Kaggle GPU: python scripts/sensitivity.py --run
Summarize imported results locally: python scripts/sensitivity.py
"""

import argparse
import csv
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results.csv"
REPORT = ROOT / "outputs" / "feat021_sensitivity.md"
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
        return {row["run_name"]: row for row in rows if row.get("split") == "val"}


def render_report(rows):
    lines = [
        "# feat-021: Độ nhạy siêu tham số U-Net ResNet34",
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
            lines.append("Cần chạy thêm seed 100 và 2026 cho cấu hình này trước khi kết luận cải thiện trên nhiều seed.")
        else:
            lines.append("Chưa có biến thể nào cải thiện trên 1 điểm phần trăm Dice so với baseline seed 42; kết quả chỉ phản ánh seed này.")
    else:
        lines.append(f"Đã có {len(complete)}/{1 + len(EXPERIMENTS)} cấu hình. Chưa chọn cấu hình tốt nhất khi còn thiếu kết quả.")
    lines.append("")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Updated {REPORT.relative_to(ROOT)} ({len(complete)}/{1 + len(EXPERIMENTS)} configs).")


def run_experiments(rows, only):
    if importlib.util.find_spec("torch") is None:
        raise SystemExit("PyTorch is unavailable. Run with --run on Kaggle GPU after installing requirements.txt.")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is unavailable; refusing a long CPU training run.")
    for label, config, name, _, _, _ in EXPERIMENTS:
        if only and label not in only:
            continue
        if name in rows:
            print(f"Skipping {label}: results.csv already contains {name}.")
            continue
        log = ROOT / "outputs" / "logs" / f"{name}.csv"
        if log.exists():
            raise SystemExit(f"{log} exists without a result row. Inspect this run before retrying.")
        command = [sys.executable, "scripts/train.py", "--config", f"configs/{config}", "--seed", "42", "--run-name", name]
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        rows = load_rows()
        if name not in rows:
            raise SystemExit(f"Training {label} finished without a result row in results.csv.")
        render_report(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Huấn luyện các cấu hình còn thiếu trên CUDA GPU.")
    parser.add_argument("--only", nargs="*", choices=[item[0] for item in EXPERIMENTS], help="Chỉ chạy những biến thể được chọn.")
    args = parser.parse_args()
    rows = load_rows()
    if args.run:
        run_experiments(rows, set(args.only or ()))
        rows = load_rows()
    render_report(rows)


if __name__ == "__main__":
    main()
