"""Script tự động đọc và tổng hợp kết quả thí nghiệm qua các seed.

Chức năng:
- Đọc `outputs/results.csv` (danh sách các lần chạy với 20 cột chuẩn).
- Nhóm validation theo mô hình, loss, pretrained, augmentation, kích thước và biến thể siêu tham số.
- Tính trung bình và độ lệch chuẩn across-seeds:
  + Val Macro Dice (Mean ± Std)
  + Val Macro IoU (Mean ± Std)
  + Thời gian huấn luyện (phút) và Tốc độ suy luận (ms/ảnh, FPS)
  + Epoch hội tụ tối ưu (best_epoch)
- Đọc các file `outputs/predictions/*_val_per_image.csv` để tổng hợp hiệu năng phân tầng
  theo kích thước polyp (small: <5%, medium: 5%-20%, large: >=20%).
- Xuất bảng định dạng Markdown (chuẩn bị đưa vào báo cáo và slide) và file CSV tổng hợp.
"""

import argparse
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __package__:
    from . import advanced_analysis, sensitivity
    from .result_csv import read_rows, validation_runs
else:
    import advanced_analysis
    import sensitivity
    from result_csv import read_rows, validation_runs


def calculate_mean_std(values: List[float]) -> Tuple[float, float]:
    """Tính trung bình (mean) và độ lệch chuẩn mẫu (sample std, ddof=1)."""
    if not values:
        return 0.0, 0.0
    n = len(values)
    mean_val = sum(values) / n
    if n <= 1:
        return mean_val, 0.0
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    std_val = math.sqrt(variance)
    return mean_val, std_val


def load_results_csv(path: str) -> List[Dict[str, str]]:
    """Đọc toàn bộ các dòng từ file results.csv."""
    if not os.path.exists(path):
        return []
    return [row for row in read_rows(path) if row.get("run_name")]


def experiment_variant(run_name: str) -> str:
    """Read the experiment suffix from the shared model_loss_s<seed>_<size> convention."""
    match = re.search(r"_s\d+_\d+(?:_(.+))?$", run_name)
    suffix = match.group(1) if match else None
    parts = [part for part in (suffix or "").split("_") if part and part != "noaug"]
    return "_".join(parts) or "baseline"


def group_results_by_model(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, Any]]:
    """Group validation runs with matching configuration and distinct seeds."""
    grouped = defaultdict(lambda: {
        "seeds": [],
        "run_names": [],
        "dice_scores": [],
        "iou_scores": [],
        "train_times": [],
        "infer_times": [],
        "best_epochs": [],
        "epochs_run": [],
        "n_params": None,
        "model": None,
        "loss": None,
        "encoder_pretrained": None,
        "image_size": None,
        "wandb_urls": [],
    })

    for r in rows:
        if r.get("split", "val") != "val":
            continue
        model = r.get("model", "unknown")
        loss = r.get("loss", "bce_dice")
        pretrained = r.get("encoder_pretrained", "False")
        img_size = r.get("image_size", "256")
        use_aug = r.get("use_augmentation", "True")
        variant = experiment_variant(r.get("run_name", ""))
        group_key = f"{model}_{loss}_pre{pretrained}_aug{use_aug}_{img_size}"
        if variant != "baseline":
            group_key += f"_{variant}"

        g = grouped[group_key]
        if r.get("run_name") in g["run_names"] or (r.get("seed") and r["seed"] in g["seeds"]):
            raise ValueError(f"Repeated validation run or seed in {group_key}: {r.get('run_name')}")
        g["model"] = model
        g["loss"] = loss
        g["encoder_pretrained"] = pretrained
        g["image_size"] = img_size
        g["use_augmentation"] = use_aug
        g["variant"] = variant
        if g["n_params"] is None and r.get("n_params"):
            try:
                g["n_params"] = int(r["n_params"])
            except ValueError:
                g["n_params"] = r["n_params"]

        g["run_names"].append(r.get("run_name", ""))
        if r.get("seed"):
            g["seeds"].append(r["seed"])
        if r.get("dice_mean"):
            g["dice_scores"].append(float(r["dice_mean"]))
        if r.get("iou_mean"):
            g["iou_scores"].append(float(r["iou_mean"]))
        if r.get("train_time_min"):
            g["train_times"].append(float(r["train_time_min"]))
        if r.get("infer_ms_per_img"):
            g["infer_times"].append(float(r["infer_ms_per_img"]))
        if r.get("best_epoch"):
            g["best_epochs"].append(float(r["best_epoch"]))
        if r.get("epochs_run"):
            g["epochs_run"].append(float(r["epochs_run"]))
        if r.get("wandb_url"):
            g["wandb_urls"].append(r["wandb_url"])

    return dict(grouped)


def load_stratified_per_image(pred_dir: str) -> Dict[str, Dict[str, Dict[str, List[float]]]]:
    """Đọc tất cả các file per-image CSV và phân nhóm theo mô hình và kích thước polyp.
    
    Trả về cấu trúc:
    {
        model_name: {
            'small': {'dice': [...], 'iou': [...]},
            'medium': {'dice': [...], 'iou': [...]},
            'large': {'dice': [...], 'iou': [...]}
        }
    }
    """
    if not os.path.isdir(pred_dir):
        return {}

    stratified = defaultdict(lambda: {
        "small": {"dice": [], "iou": []},
        "medium": {"dice": [], "iou": []},
        "large": {"dice": [], "iou": []},
    })

    csv_files = glob.glob(os.path.join(pred_dir, "*_val_per_image.csv"))
    for file_path in csv_files:
        filename = os.path.basename(file_path)
        is_noaug = "_noaug" in filename
        # Suy ra loại mô hình và hàm loss từ tiền tố file name
        if "unet_scratch" in filename:
            if "_focal_" in filename:
                m_key = "unet_scratch_focal_noaug" if is_noaug else "unet_scratch_focal"
            elif "_tversky_" in filename:
                m_key = "unet_scratch_tversky_noaug" if is_noaug else "unet_scratch_tversky"
            elif "_dice_s" in filename and "_bce_dice_" not in filename:
                m_key = "unet_scratch_dice_noaug" if is_noaug else "unet_scratch_dice"
            else:
                m_key = "unet_scratch_noaug" if is_noaug else "unet_scratch"
        elif "unet_resnet34" in filename:
            if "_focal_" in filename:
                m_key = "unet_resnet34_focal_noaug" if is_noaug else "unet_resnet34_focal"
            elif "_tversky_" in filename:
                m_key = "unet_resnet34_tversky_noaug" if is_noaug else "unet_resnet34_tversky"
            elif "_dice_s" in filename and "_bce_dice_" not in filename:
                m_key = "unet_resnet34_dice_noaug" if is_noaug else "unet_resnet34_dice"
            else:
                m_key = "unet_resnet34_noaug" if is_noaug else "unet_resnet34"
        elif "segformer" in filename:
            m_key = "segformer_noaug" if is_noaug else "segformer"
        elif "sam" in filename:
            m_key = "sam"
        else:
            m_key = filename.split("_val_per_image")[0]

        variant = experiment_variant(filename.removesuffix("_val_per_image.csv"))
        if variant != "baseline":
            m_key += f"_{variant}"
        size_match = re.search(r"_s\d+_(\d+)(?:_|$)", filename)
        if size_match and size_match.group(1) != "256":
            m_key += f"_{size_match.group(1)}"

        for row in read_rows(file_path):
            cat = row.get("size_category", "").lower().strip()
            if cat in ("small", "medium", "large"):
                try:
                    d = float(row.get("dice", 0.0))
                    iou = float(row.get("iou", 0.0))
                except ValueError:
                    continue
                stratified[m_key][cat]["dice"].append(d)
                stratified[m_key][cat]["iou"].append(iou)

    return dict(stratified)


def format_table_1(grouped: Dict[str, Dict[str, Any]]) -> str:
    """Tạo Bảng 1: Kết quả chính (Mean ± Std qua các seed)."""
    headers = [
        "Mô hình",
        "Pretrained",
        "Augmentation",
        "Loss",
        "Biến thể",
        "Ảnh",
        "Số Seed",
        "Tham số",
        "Val Macro Dice (Mean ± Std)",
        "Val Macro IoU (Mean ± Std)",
        "Huấn luyện (phút)",
        "Suy luận (ms/ảnh / FPS)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---", ":---:", ":---:", ":---:", ":---:", "---:", ":---:", "---:", "---:", "---:", "---:", "---:"]) + " |",
    ]

    for key, data in grouped.items():
        n_seeds = len(data["seeds"])
        dice_m, dice_s = calculate_mean_std(data["dice_scores"])
        iou_m, iou_s = calculate_mean_std(data["iou_scores"])
        time_m, _ = calculate_mean_std(data["train_times"])
        infer_m, _ = calculate_mean_std(data["infer_times"])
        fps = round(1000.0 / infer_m, 1) if infer_m > 0 else 0.0

        n_params_str = f"{data['n_params']:,}" if isinstance(data["n_params"], int) else str(data["n_params"])
        pretrained_badge = "✅ Có (ImageNet)" if str(data["encoder_pretrained"]).lower() == "true" else "❌ Không (Scratch)"
        aug_badge = "✅ Bật" if str(data.get("use_augmentation", "True")).lower() == "true" else "❌ Tắt (NoAug)"

        if n_seeds > 1:
            dice_str = f"**{dice_m:.4f} ± {dice_s:.4f}**"
            iou_str = f"**{iou_m:.4f} ± {iou_s:.4f}**"
        else:
            dice_str = f"**{dice_m:.4f}** (s{data['seeds'][0]})" if n_seeds == 1 else "Chưa có"
            iou_str = f"**{iou_m:.4f}** (s{data['seeds'][0]})" if n_seeds == 1 else "Chưa có"

        row = [
            f"`{data['model']}`",
            pretrained_badge,
            aug_badge,
            f"`{data['loss']}`",
            data.get("variant", "baseline"),
            str(data["image_size"]),
            f"{n_seeds} ({', '.join(map(str, data['seeds']))})",
            n_params_str,
            dice_str,
            iou_str,
            f"{time_m:.1f} min",
            f"{infer_m:.1f} ms (~{fps} FPS)",
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def format_table_ablation_aug(grouped: Dict[str, Dict[str, Any]]) -> str:
    """Tạo Bảng Ablation Study: So sánh đối đầu giữa Có và Không có Data Augmentation."""
    headers = [
        "Kiến trúc",
        "Có Augmentation (Dice)",
        "Tắt Augmentation (Dice)",
        "Δ Dice",
        "Có Aug (IoU)",
        "Tắt Aug (IoU)",
        "Δ IoU",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---", "---:", "---:", "---:", "---:", "---:", "---:"]) + " |",
    ]

    # Tìm các cặp (model, loss) có cả aug=True và aug=False
    models_checked = ["unet_scratch", "unet_resnet34", "segformer_b0"]
    has_ablation_data = False

    for m in models_checked:
        # Lọc cấu hình aug và noaug cho loss bce_dice
        aug_data = None
        noaug_data = None
        for k, v in grouped.items():
            if (v["model"] == m and v["loss"] == "bce_dice"
                    and v.get("variant", "baseline") == "baseline"
                    and str(v["image_size"]) == "256"):
                if str(v.get("use_augmentation", "True")).lower() == "true":
                    aug_data = v
                else:
                    noaug_data = v

        if aug_data and noaug_data:
            has_ablation_data = True
            aug_d_m, aug_d_s = calculate_mean_std(aug_data["dice_scores"])
            noaug_d_m, noaug_d_s = calculate_mean_std(noaug_data["dice_scores"])
            aug_i_m, aug_i_s = calculate_mean_std(aug_data["iou_scores"])
            noaug_i_m, noaug_i_s = calculate_mean_std(noaug_data["iou_scores"])

            delta_d = aug_d_m - noaug_d_m
            delta_i = aug_i_m - noaug_i_m

            row = [
                f"`{m}`",
                f"{aug_d_m:.4f} ± {aug_d_s:.4f}",
                f"{noaug_d_m:.4f} ± {noaug_d_s:.4f}",
                f"**{delta_d:+.4f}** ({delta_d*100:+.2f} điểm phần trăm)",
                f"{aug_i_m:.4f} ± {aug_i_s:.4f}",
                f"{noaug_i_m:.4f} ± {noaug_i_s:.4f}",
                f"**{delta_i:+.4f}** ({delta_i*100:+.2f} điểm phần trăm)",
            ]
            lines.append("| " + " | ".join(row) + " |")

    if not has_ablation_data:
        return "_(Chưa có đủ kết quả cả 2 chế độ Augmentation và NoAug trong results.csv)_"

    return "\n".join(lines)


def format_table_2(stratified: Dict[str, Dict[str, Dict[str, List[float]]]]) -> str:
    """Tạo Bảng 2: Phân tầng theo kích thước polyp (Small, Medium, Large)."""
    headers = [
        "Mô hình",
        "Small Dice (<5%)",
        "Medium Dice (5-20%)",
        "Large Dice (≥20%)",
        "Small IoU (<5%)",
        "Medium IoU (5-20%)",
        "Large IoU (≥20%)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---", "---:", "---:", "---:", "---:", "---:", "---:"]) + " |",
    ]

    for model_name, cats in stratified.items():
        s_d_m, s_d_s = calculate_mean_std(cats["small"]["dice"])
        m_d_m, m_d_s = calculate_mean_std(cats["medium"]["dice"])
        l_d_m, l_d_s = calculate_mean_std(cats["large"]["dice"])

        s_i_m, s_i_s = calculate_mean_std(cats["small"]["iou"])
        m_i_m, m_i_s = calculate_mean_std(cats["medium"]["iou"])
        l_i_m, l_i_s = calculate_mean_std(cats["large"]["iou"])

        row = [
            f"`{model_name}`",
            f"{s_d_m:.4f} ± {s_d_s:.4f} (n={len(cats['small']['dice'])})" if cats['small']['dice'] else "N/A",
            f"{m_d_m:.4f} ± {m_d_s:.4f} (n={len(cats['medium']['dice'])})" if cats['medium']['dice'] else "N/A",
            f"{l_d_m:.4f} ± {l_d_s:.4f} (n={len(cats['large']['dice'])})" if cats['large']['dice'] else "N/A",
            f"{s_i_m:.4f} ± {s_i_s:.4f}" if cats['small']['iou'] else "N/A",
            f"{m_i_m:.4f} ± {m_i_s:.4f}" if cats['medium']['iou'] else "N/A",
            f"{l_i_m:.4f} ± {l_i_s:.4f}" if cats['large']['iou'] else "N/A",
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def format_table_3(grouped: Dict[str, Dict[str, Any]]) -> str:
    """Tạo Bảng 3: Chi tiết tốc độ hội tụ (Best Epoch vs Epochs Run)."""
    headers = [
        "Mô hình",
        "Pretrained",
        "Augmentation",
        "Loss",
        "Biến thể",
        "Ảnh",
        "Best Epoch (Mean ± Std)",
        "Tổng Epoch Huấn Luyện",
        "Link Weights & Biases",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---", ":---:", ":---:", ":---:", ":---:", "---:", "---:", "---:", ":---"]) + " |",
    ]

    for key, data in grouped.items():
        best_m, best_s = calculate_mean_std(data["best_epochs"])
        epochs_m, _ = calculate_mean_std(data["epochs_run"])
        pretrained_badge = "Có" if str(data["encoder_pretrained"]).lower() == "true" else "Không"
        aug_badge = "✅ Bật" if str(data.get("use_augmentation", "True")).lower() == "true" else "❌ Tắt (NoAug)"
        wb_links = ", ".join([f"[Run]({url})" for url in data["wandb_urls"] if url]) or "N/A"

        best_str = f"Epoch {best_m:.1f} ± {best_s:.1f}" if len(data["best_epochs"]) > 1 else f"Epoch {int(best_m)}"
        row = [
            f"`{data['model']}`",
            pretrained_badge,
            aug_badge,
            f"`{data['loss']}`",
            data.get("variant", "baseline"),
            str(data["image_size"]),
            best_str,
            f"{epochs_m:.0f} epochs",
            wb_links,
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def format_table_loss_comparison(
    grouped: Dict[str, Dict[str, Any]],
    stratified: Dict[str, Dict[str, Dict[str, List[float]]]],
) -> str:
    """Tạo Bảng 5: So sánh đối đầu 4 hàm Loss (bce_dice, focal, tversky, dice) trên U-Net ResNet34 Pretrained."""
    headers = [
        "Hàm Mất Mát (Loss)",
        "Số Seed",
        "Val Macro Dice (Mean ± Std)",
        "Δ Dice (vs BCE+Dice)",
        "Val Macro IoU (Mean ± Std)",
        "Small Dice (<5%)",
        "Medium Dice (5-20%)",
        "Large Dice (≥20%)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---", ":---:", "---:", "---:", "---:", "---:", "---:", "---:"]) + " |",
    ]

    strat_key_map = {
        "bce_dice": "unet_resnet34",
        "focal": "unet_resnet34_focal",
        "tversky": "unet_resnet34_tversky",
        "dice": "unet_resnet34_dice",
    }

    # Tìm baseline bce_dice của unet_resnet34 (use_augmentation=True)
    base_dice = None
    loss_records = {}
    for k, v in grouped.items():
        if (v["model"] == "unet_resnet34"
                and str(v.get("use_augmentation", "True")).lower() == "true"
                and v.get("variant", "baseline") == "baseline"
                and str(v["image_size"]) == "256"):
            l_name = v["loss"]
            loss_records[l_name] = v
            if l_name == "bce_dice" and v["dice_scores"]:
                base_dice, _ = calculate_mean_std(v["dice_scores"])

    if len(loss_records) <= 1:
        return "_(Chưa có kết quả của các hàm loss bổ sung focal, tversky, dice trong results.csv)_"

    loss_order = sorted(loss_records, key=lambda name: calculate_mean_std(loss_records[name]["dice_scores"])[0], reverse=True)
    for l_name in loss_order:
        data = loss_records[l_name]
        n_seeds = len(data["seeds"])
        d_m, d_s = calculate_mean_std(data["dice_scores"])
        i_m, i_s = calculate_mean_std(data["iou_scores"])

        if l_name == "bce_dice" or base_dice is None:
            delta_str = "Mốc (Baseline)"
        else:
            diff = d_m - base_dice
            delta_str = f"**{diff:+.4f}** ({diff*100:+.2f} điểm phần trăm)"

        s_key = strat_key_map.get(l_name, f"unet_resnet34_{l_name}")
        cats = stratified.get(s_key, {})
        sm_m, sm_s = calculate_mean_std(cats.get("small", {}).get("dice", []))
        md_m, md_s = calculate_mean_std(cats.get("medium", {}).get("dice", []))
        lg_m, lg_s = calculate_mean_std(cats.get("large", {}).get("dice", []))

        sm_str = f"{sm_m:.4f} ± {sm_s:.4f}" if cats.get("small", {}).get("dice") else "N/A"
        md_str = f"{md_m:.4f} ± {md_s:.4f}" if cats.get("medium", {}).get("dice") else "N/A"
        lg_str = f"{lg_m:.4f} ± {lg_s:.4f}" if cats.get("large", {}).get("dice") else "N/A"

        row = [
            f"`{l_name}`",
            f"{n_seeds} ({', '.join(map(str, data['seeds']))})",
            f"**{d_m:.4f} ± {d_s:.4f}**",
            delta_str,
            f"**{i_m:.4f} ± {i_s:.4f}**",
            sm_str,
            md_str,
            lg_str,
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def export_aggregate_csv(grouped: Dict[str, Dict[str, Any]], output_path: str):
    """Xuất bảng tổng hợp ra file CSV phẳng."""
    fieldnames = [
        "model",
        "loss",
        "encoder_pretrained",
        "use_augmentation",
        "image_size",
        "variant",
        "n_seeds",
        "seeds",
        "n_params",
        "dice_mean",
        "dice_std",
        "iou_mean",
        "iou_std",
        "train_time_min_mean",
        "infer_ms_per_img_mean",
        "best_epoch_mean",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key, data in grouped.items():
            dice_m, dice_s = calculate_mean_std(data["dice_scores"])
            iou_m, iou_s = calculate_mean_std(data["iou_scores"])
            time_m, _ = calculate_mean_std(data["train_times"])
            infer_m, _ = calculate_mean_std(data["infer_times"])
            best_m, _ = calculate_mean_std(data["best_epochs"])

            writer.writerow({
                "model": data["model"],
                "loss": data["loss"],
                "encoder_pretrained": data["encoder_pretrained"],
                "use_augmentation": data.get("use_augmentation", "True"),
                "image_size": data["image_size"],
                "variant": data.get("variant", "baseline"),
                "n_seeds": len(data["seeds"]),
                "seeds": ";".join(map(str, data["seeds"])),
                "n_params": data["n_params"],
                "dice_mean": round(dice_m, 4),
                "dice_std": round(dice_s, 4) if len(data["seeds"]) > 1 else "",
                "iou_mean": round(iou_m, 4),
                "iou_std": round(iou_s, 4) if len(data["seeds"]) > 1 else "",
                "train_time_min_mean": round(time_m, 2),
                "infer_ms_per_img_mean": round(infer_m, 2),
                "best_epoch_mean": round(best_m, 1),
            })
    print(f"[Xuất file] Đã lưu CSV tổng hợp vào: {os.path.abspath(output_path)}")


def plot_stratified_comparison(
    stratified: Dict[str, Dict[str, Dict[str, List[float]]]],
    grouped: Dict[str, Dict[str, Any]],
    output_path: str,
    comparison_dir=None,
):
    """Vẽ biểu đồ so sánh phân tầng Macro Dice và số lượng tham số giữa U-Net Scratch và U-Net ResNet34."""
    try:
        import os
        import tempfile
        os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Cảnh báo] Không tìm thấy matplotlib, bỏ qua bước vẽ biểu đồ so sánh.")
        return

    categories = ["small", "medium", "large"]
    cat_labels = ["Small (<5%)", "Medium (5-20%)", "Large (>=20%)"]

    scratch_cats = stratified.get("unet_scratch", {})
    resnet_cats = stratified.get("unet_resnet34", {})

    s_means = [
        calculate_mean_std(scratch_cats.get(c, {}).get("dice", []))[0]
        for c in categories
    ]
    r_means = [
        calculate_mean_std(resnet_cats.get(c, {}).get("dice", []))[0]
        for c in categories
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Biểu đồ 1: Macro Dice theo phân tầng kích thước polyp
    x = [0, 1, 2]
    width = 0.35
    x_s = [i - width / 2 for i in x]
    x_r = [i + width / 2 for i in x]

    axes[0].bar(x_s, s_means, width, label="U-Net Scratch", color="#1f77b4", alpha=0.85)
    axes[0].bar(x_r, r_means, width, label="U-Net ResNet34", color="#2ca02c", alpha=0.85)
    axes[0].set_title("Macro Dice Theo Phân Tầng Kích Thước Polyp", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cat_labels, fontsize=10)
    axes[0].set_ylabel("Dice Trung Bình", fontsize=11)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, axis="y", alpha=0.3)

    for i in range(len(x)):
        axes[0].text(x_s[i], s_means[i] + 0.02, f"{s_means[i]:.3f}", ha="center", fontsize=9, fontweight="bold")
        axes[0].text(x_r[i], r_means[i] + 0.02, f"{r_means[i]:.3f}", ha="center", fontsize=9, fontweight="bold")

    # Biểu đồ 2: So sánh số tham số mô hình (Triệu tham số - M)
    scratch_param = 31.04
    resnet_param = 24.44
    for k, v in grouped.items():
        if v.get("model") == "unet_scratch" and v.get("n_params"):
            try:
                scratch_param = round(float(v["n_params"]) / 1e6, 2)
            except Exception:
                pass
        elif v.get("model") == "unet_resnet34" and v.get("n_params"):
            try:
                resnet_param = round(float(v["n_params"]) / 1e6, 2)
            except Exception:
                pass

    models = ["U-Net Scratch", "U-Net ResNet34"]
    params_m = [scratch_param, resnet_param]
    axes[1].bar(models, params_m, color=["#1f77b4", "#ff7f0e"], width=0.45, alpha=0.85)
    axes[1].set_title("So Sánh Số Tham Số Mô Hình (Triệu Tham Số)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Tham Số (Triệu - M)", fontsize=11)
    axes[1].set_ylim(0, 36)
    axes[1].grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(params_m):
        axes[1].text(i, v + 0.8, f"{v:.2f}M", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")

    # Lưu thêm vào thư mục outputs/ trực tiếp
    if comparison_dir is None:
        comparison_dir = os.path.dirname(os.path.dirname(output_path))
    alt_path = os.path.join(comparison_dir, "comparison_scratch_vs_resnet34.png")
    try:
        if os.path.abspath(alt_path) != os.path.abspath(output_path):
            plt.savefig(alt_path, dpi=200, bbox_inches="tight")
    except Exception:
        pass

    plt.close()
    print(f"[Xuất file] Đã lưu Biểu đồ so sánh vào: {os.path.abspath(output_path)}")
    print(f"[Xuất file] Đã cập nhật Biểu đồ đối chiếu: {os.path.abspath(alt_path)}")


def plot_week4_comparisons(grouped, output_dir):
    """Export loss error bars and the architecture/augmentation Dice heatmap."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Biểu đồ] Cần matplotlib để xuất biểu đồ Tuần 4.")
        return []

    baseline = [data for data in grouped.values()
                if data.get("variant", "baseline") == "baseline" and str(data["image_size"]) == "256"]
    losses = [data for data in baseline if data["model"] == "unet_resnet34"
              and str(data["use_augmentation"]).lower() == "true"
              and str(data["encoder_pretrained"]).lower() == "true"]
    losses.sort(key=lambda data: calculate_mean_std(data["dice_scores"])[0], reverse=True)
    os.makedirs(output_dir, exist_ok=True)
    charts = []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    if losses:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for axis, metric, title in zip(axes, ("dice_scores", "iou_scores"), ("Validation Dice", "Validation IoU")):
            scores = [calculate_mean_std(data[metric]) for data in losses]
            positions = list(range(len(losses)))
            axis.bar(positions, [score[0] for score in scores],
                     yerr=[score[1] for score in scores], capsize=5, color="#3d738f", alpha=0.9)
            axis.set_xticks(positions, [data["loss"] for data in losses])
            axis.set_ylim(0, 1.03)
            axis.set_title(title)
            axis.set_ylabel("Mean score")
            axis.grid(axis="y", alpha=0.2)
            for position, (average, deviation) in enumerate(scores):
                axis.text(position, average + deviation + 0.02, f"{average:.4f}", ha="center")
        fig.suptitle("U-Net ResNet34 · baseline hyperparameters · augmentation enabled")
        fig.supxlabel("Error bars show sample SD across seeds (ddof=1)")
        path = os.path.join(output_dir, "loss_comparison_charts.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[Xuất file] {path}")
        charts.append(("So sánh loss", path))

    models = [model for model in ("unet_scratch", "unet_resnet34")
              if any(data["model"] == model and data["loss"] == "bce_dice" for data in baseline)]
    if models:
        values, labels = [], []
        for model in models:
            row, row_labels = [], []
            for augmented in (False, True):
                data = next((item for item in baseline if item["model"] == model
                             and item["loss"] == "bce_dice"
                             and (str(item["use_augmentation"]).lower() == "true") == augmented), None)
                average, deviation = calculate_mean_std(data["dice_scores"]) if data else (math.nan, math.nan)
                row.append(average)
                row_labels.append(f"{average:.4f}\n± {deviation:.4f}\nn={len(data['seeds'])}" if data else "N/A")
            values.append(row)
            labels.append(row_labels)
        fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        heatmap = axis.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        axis.set_xticks([0, 1], ["Augmentation off", "Augmentation on"])
        axis.set_yticks(range(len(models)), [model.replace("_", " ") for model in models])
        axis.set_title("Validation Dice · BCE+Dice · baseline hyperparameters")
        for row in range(len(models)):
            for column in range(2):
                axis.text(column, row, labels[row][column], ha="center", va="center",
                          color="white" if values[row][column] > 0.6 else "black")
        fig.colorbar(heatmap, ax=axis, label="Mean Dice across seeds")
        fig.supxlabel("Mean ± sample SD across seeds (ddof=1)")
        path = os.path.join(output_dir, "augmentation_comparison_charts.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[Xuất file] {path}")
        charts.append(("Ảnh hưởng augmentation", path))
    return charts


def main():
    parser = argparse.ArgumentParser(description="Tổng hợp kết quả thí nghiệm qua các seed.")
    parser.add_argument("--results-csv", type=str, default="outputs/results.csv", help="Đường dẫn outputs/results.csv")
    parser.add_argument("--pred-dir", type=str, default="outputs/predictions", help="Thư mục chứa per-image CSV")
    parser.add_argument("--output-dir", type=Path, help="Thư mục gốc cho bảng và hình (mặc định: outputs)")
    parser.add_argument("--output-md", type=Path, help="Đường dẫn xuất file Markdown")
    parser.add_argument("--output-csv", type=Path, help="Đường dẫn xuất file CSV")
    parser.add_argument("--output-plot", type=Path, help="Đường dẫn xuất biểu đồ so sánh")
    parser.add_argument("--charts-dir", type=Path, help="Thư mục xuất biểu đồ và bảng ghép cặp")

    args = parser.parse_args()
    output_dir = args.output_dir or Path("outputs")
    args.output_md = args.output_md or output_dir / "aggregate_report.md"
    args.output_csv = args.output_csv or output_dir / "aggregate_summary.csv"
    args.charts_dir = args.charts_dir or output_dir / "predictions"
    args.output_plot = args.output_plot or output_dir / "predictions/scratch_vs_resnet34_stratified_comparison.png"
    if args.output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Đọc dữ liệu
    rows = load_results_csv(args.results_csv)
    if not rows:
        print(f"[Cảnh báo] File {args.results_csv} rỗng hoặc không tồn tại.")
        return

    study_rows = validation_runs(rows)
    rows = list(study_rows.values())
    grouped = group_results_by_model(rows)
    stratified = load_stratified_per_image(args.pred_dir)

    # 2. Xây dựng các bảng
    table1 = format_table_1(grouped)
    table2 = format_table_2(stratified) if stratified else "_(Chưa có file per-image CSV nào trong outputs/predictions)_"
    table3 = format_table_3(grouped)
    table4 = format_table_ablation_aug(grouped)
    table5 = format_table_loss_comparison(grouped, stratified)
    sensitivity_text = sensitivity.format_report(study_rows).split("\n", 1)[1]
    sensitivity_text = sensitivity_text.replace("\n### ", "\n##### ").replace("\n## ", "\n#### ")
    single_seed = sum(len(data["seeds"]) == 1 for data in grouped.values())
    charts = plot_week4_comparisons(grouped, args.charts_dir)
    paired_seeds, paired_images = advanced_analysis.paired_validation_images(rows, args.pred_dir)
    paired_table = advanced_analysis.format_paired_image_analysis(paired_seeds, paired_images)
    advanced_analysis.export_paired_images(paired_images, args.charts_dir)
    charts.extend(advanced_analysis.plot_advanced_comparisons(rows, grouped, paired_images, args.charts_dir))
    chart_links = []
    for title, path in charts:
        relative_path = os.path.relpath(path, os.path.dirname(os.path.abspath(args.output_md)))
        chart_links.append(f"![{title}]({relative_path.replace(os.sep, '/')})")
    charts_text = "\n\n".join(chart_links) or "Biểu đồ chưa được tạo. Kiểm tra dữ liệu đầu vào và thư viện matplotlib."

    report_content = f"""# Báo Cáo Tổng Hợp Kết Quả Thí Nghiệm (Across Seeds)

Tổng hợp {len(rows)} run validation thành {len(grouped)} nhóm cấu hình, gồm {single_seed} nhóm có một seed.
Biến thể siêu tham số được xác định từ hậu tố run_name theo quy ước của dự án, vì CSV gốc có 20 cột và chưa lưu riêng LR, batch size, scheduler.
Các giá trị ± ở bảng chính là độ lệch chuẩn mẫu giữa seed (ddof=1). Nhóm một seed được ghi kèm seed, cột std trong CSV tổng hợp để trống.

### 1. Bảng Hiệu Năng Chính (Val Macro Dice & IoU - Mean ± Std)

{table1}

### 2. Phân Tầng Hiệu Năng Theo Kích Thước Polyp (Validation Set)

Điểm trung bình và std bên dưới được tính trên các lượt ảnh trong per-image CSV hiện có. n là số lượt ảnh qua các seed.
Các biến thể tinh chỉnh hiện chưa có per-image CSV trong bộ dữ liệu được cung cấp. Bảng này phản ánh các cấu hình có dữ liệu chi tiết.

{table2}

### 3. Tốc Độ Hội Tụ & Đường Link Weights & Biases

{table3}

### 4. Ablation Study: Đánh Giá Ảnh Hưởng Của Data Augmentation

So sánh các cấu hình baseline ở ảnh 256×256. Chênh lệch được tính bằng điểm có augmentation trừ điểm tắt augmentation.

{table4}

### 5. So Sánh 4 Hàm Mất Mát (Loss Comparison) Trên U-Net ResNet34 Pretrained

Xếp hạng theo Dice trung bình với augmentation bật, siêu tham số baseline và ảnh 256×256.

{table5}

### 6. Khảo sát và xác nhận siêu tham số
{sensitivity_text}

### 7. Biểu đồ so sánh

{charts_text}

### 8. Phân tích ghép cặp Scratch và ResNet34 theo ảnh

{paired_table}

### 9. Diễn giải các biểu đồ nâng cao

Biểu đồ từng seed nối kết quả baseline và lr1e4 của cùng seed trên tập validation. Hướng đi của mỗi đường cho thấy mức thay đổi ở seed đó.
Biểu đồ từng ảnh dùng baseline BCE+Dice có augmentation, ảnh 256×256. Điểm phía trên đường chéo có Dice ResNet34 cao hơn Scratch trên cùng ảnh sau khi lấy trung bình qua các seed ghép cặp.

Biểu đồ hiệu năng–thời gian chỉ dùng các nhóm có ít nhất ba seed. Đường Pareto thể hiện ranh giới quan sát giữa thời gian train thấp và Dice cao.
Thời gian train phụ thuộc số epoch dừng sớm và điều kiện phần cứng của từng lần chạy. Mỗi điểm biểu diễn các số đo đã ghi trong CSV.
"""

    print("=" * 80)
    print(report_content)
    print("=" * 80)

    # 3. Ghi file
    os.makedirs(os.path.dirname(os.path.abspath(args.output_md)), exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"[Xuất file] Đã lưu Báo cáo Markdown vào: {os.path.abspath(args.output_md)}")

    export_aggregate_csv(grouped, args.output_csv)

    # 4. Vẽ và lưu biểu đồ so sánh (nếu có dữ liệu phân tầng)
    if stratified:
        plot_stratified_comparison(stratified, grouped, args.output_plot, comparison_dir=args.output_dir)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
