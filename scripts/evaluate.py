import argparse
import csv
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.datasets.kvasir import build_dataloader
from src.engine import evaluate
from src.models import build_model, count_parameters
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config

PER_IMAGE_COLUMNS = [
    "run_name",
    "id",
    "dice",
    "iou",
    "size_category",
    "polyp_ratio",
    "num_polyps",
]

CLINICAL_COLUMNS = [
    "precision",
    "recall",
    "hd95",
    "boundary_f1",
]

def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá mô hình phân đoạn tổn thương Kvasir-SEG.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Đường dẫn tới file checkpoint .pth cần đánh giá.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "train"],
        help="Tập dữ liệu cần đánh giá (mặc định: val).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Đường dẫn file cấu hình YAML (nếu bỏ trống sẽ lấy từ checkpoint hoặc base.yaml).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Ngưỡng nhị phân hóa xác suất sau sigmoid (mặc định: 0.5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị chạy đánh giá ('cuda' hoặc 'cpu').",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Đường dẫn file lưu điểm từng ảnh. Nếu không truyền sẽ tự tạo trong outputs/predictions/.",
    )
    parser.add_argument(
        "--clinical-metrics",
        action="store_true",
        help="Tính thêm 4 metric lâm sàng: precision, recall, hd95 (px) và boundary_f1.",
    )
    parser.add_argument(
        "--boundary-tol",
        type=int,
        default=2,
        help="Ngưỡng dung sai pixel cho Boundary F1 (mặc định: 2).",
    )
    return parser.parse_args()

def compute_group_stats(values: List[float]):
    if not values:
        return 0.0, 0.0
    mean_val = float(np.mean(values))
    std_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return mean_val, std_val


def main():
    args = parse_args()
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: '{args.checkpoint}'")

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 75)
    print(f"BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP: {args.split.upper()}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Thiết bị  : {device}")
    print("=" * 75)

    checkpoint = load_checkpoint(args.checkpoint, device=device)

    if args.config and os.path.exists(args.config):
        cfg = load_config(args.config)
    elif "config" in checkpoint and checkpoint["config"]:
        cfg = checkpoint["config"]
    else:
        cfg = load_config("configs/base.yaml")
    run_name = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
    if not run_name or run_name in ["checkpoints", "."]:
        run_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model=model, device=device)
    model.eval()

    n_params = count_parameters(model)
    print(f"Mô hình    : {cfg.get('model', {}).get('name', 'unet_scratch')} ({n_params:,} tham số)")
    print(f"Khởi tạo DataLoader cho tập: '{args.split}'...")
    loader = build_dataloader(args.split, cfg, shuffle=False, drop_last=False)
    print(f"  -> Tổng số mẫu: {len(loader.dataset)} ảnh")
    t_start = time.time()
    eval_res = evaluate(
        model=model,
        dataloader=loader,
        criterion=None,
        device=device,
        threshold=args.threshold,
        compute_clinical=args.clinical_metrics,
        boundary_tol=args.boundary_tol,
    )
    total_eval_time = time.time() - t_start
    ms_per_image = round((total_eval_time / len(loader.dataset)) * 1000.0, 2)
    meta_path = os.path.join(cfg.get("data", {}).get("split_dir", "./splits"), "metadata.csv")
    meta_lookup: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                meta_lookup[row["id"]] = row
    pred_dir = cfg.get("eval", {}).get("pred_dir", "./outputs/predictions")
    os.makedirs(pred_dir, exist_ok=True)
    output_csv = args.output_csv or os.path.join(pred_dir, f"{run_name}_{args.split}_per_image.csv")
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)

    rows = []
    group_data: Dict[str, Dict[str, List[float]]] = {
        "small": {"dice": [], "iou": [], "precision": [], "recall": [], "hd95": [], "boundary_f1": []},
        "medium": {"dice": [], "iou": [], "precision": [], "recall": [], "hd95": [], "boundary_f1": []},
        "large": {"dice": [], "iou": [], "precision": [], "recall": [], "hd95": [], "boundary_f1": []},
        "unknown": {"dice": [], "iou": [], "precision": [], "recall": [], "hd95": [], "boundary_f1": []},
    }
    for record in eval_res["records"]:
        stem = record["id"]
        dice = float(record["dice"])
        iou = float(record["iou"])

        meta = meta_lookup.get(stem, {})
        size_cat = meta.get("size_category", "unknown")
        polyp_ratio = float(meta.get("polyp_ratio", 0.0)) if meta.get("polyp_ratio") else 0.0
        num_polyps = int(meta.get("num_polyps", 1)) if meta.get("num_polyps") else 1

        row_dict: Dict[str, Any] = {
            "run_name": run_name,
            "id": stem,
            "dice": round(dice, 4),
            "iou": round(iou, 4),
            "size_category": size_cat,
            "polyp_ratio": round(polyp_ratio, 6),
            "num_polyps": num_polyps,
        }
        target_group = group_data[size_cat] if size_cat in group_data else group_data["unknown"]
        target_group["dice"].append(dice)
        target_group["iou"].append(iou)

        if args.clinical_metrics:
            prec = float(record["precision"])
            rec = float(record["recall"])
            hd95 = float(record["hd95"])
            bf1 = float(record["boundary_f1"])
            row_dict["precision"] = round(prec, 4)
            row_dict["recall"] = round(rec, 4)
            row_dict["hd95"] = "" if math.isnan(hd95) else round(hd95, 4)
            row_dict["boundary_f1"] = round(bf1, 4)
            target_group["precision"].append(prec)
            target_group["recall"].append(rec)
            target_group["hd95"].append(hd95)
            target_group["boundary_f1"].append(bf1)

        rows.append(row_dict)

    fieldnames = PER_IMAGE_COLUMNS + (CLINICAL_COLUMNS if args.clinical_metrics else [])
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[OK] Đã xuất file điểm chi tiết từng ảnh vào: {os.path.abspath(output_csv)}")

    print("\n" + "-" * 75)
    print("BẢNG ĐỐI SÁNH HIỆU NĂNG THEO PHÂN TẦNG KÍCH THƯỚC POLYP (Macro Score):")
    print("-" * 75)
    print(f"{'Phân nhóm Polyp':<20} | {'Số mẫu':<8} | {'Dice (mean ± std)':<22} | {'IoU (mean ± std)':<22}")
    print("-" * 75)

    display_groups = [
        ("small", "Small (< 5%)"),
        ("medium", "Medium (5% - 20%)"),
        ("large", "Large (>= 20%)"),
    ]

    for cat_key, cat_name in display_groups:
        dices = group_data[cat_key]["dice"]
        ious = group_data[cat_key]["iou"]
        count = len(dices)
        d_mean, d_std = compute_group_stats(dices)
        u_mean, u_std = compute_group_stats(ious)
        print(f"{cat_name:<20} | {count:<8} | {d_mean:.4f} ± {d_std:.4f}        | {u_mean:.4f} ± {u_std:.4f}")

    print("-" * 75)
    print(
        f"{'TOÀN BỘ (Overall)':<20} | {eval_res['count']:<8} | "
        f"{eval_res['dice_mean']:.4f} ± {eval_res['dice_std']:.4f}        | "
        f"{eval_res['iou_mean']:.4f} ± {eval_res['iou_std']:.4f}"
    )
    print("-" * 75)
    print(f"Thời gian suy luận trung bình: {ms_per_image:.2f} ms/ảnh | Tổng thời gian: {total_eval_time:.2f}s")

    if args.clinical_metrics:
        print("\n" + "-" * 92)
        print(f"BẢNG METRIC LÂM SÀNG (boundary_tol={args.boundary_tol} px):")
        print("-" * 92)
        print(f"{'Phân nhóm Polyp':<20} | {'Precision':<10} | {'Recall':<10} | {'BF1':<10} | {'HD95 (px)':<14} | {'Empty'}")
        print("-" * 92)
        for cat_key, cat_name in display_groups:
            gd = group_data[cat_key]
            if not gd["precision"]:
                continue
            p_m = float(np.mean(gd["precision"]))
            r_m = float(np.mean(gd["recall"]))
            b_m = float(np.mean(gd["boundary_f1"]))
            h_valid = [v for v in gd["hd95"] if not math.isnan(v)]
            n_emp = sum(1 for v in gd["hd95"] if math.isnan(v))
            h_str = f"{np.mean(h_valid):.2f}" if h_valid else "NaN"
            print(f"{cat_name:<20} | {p_m:<10.4f} | {r_m:<10.4f} | {b_m:<10.4f} | {h_str:<14} | {n_emp}")
        print("-" * 92)
        h_all = eval_res.get("hd95_mean", float("nan"))
        h_all_str = f"{h_all:.2f}" if not math.isnan(h_all) else "NaN"
        print(
            f"{'TOÀN BỘ (Overall)':<20} | {eval_res.get('precision_mean', 0.0):<10.4f} | "
            f"{eval_res.get('recall_mean', 0.0):<10.4f} | {eval_res.get('boundary_f1_mean', 0.0):<10.4f} | "
            f"{h_all_str:<14} | {eval_res.get('n_empty_pred', 0)}"
        )

    print("=" * 75)

if __name__ == "__main__":
    main()

