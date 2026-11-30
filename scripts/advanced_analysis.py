"""Paired validation comparisons and training-time plots for the CNN report."""

import csv
import math
import os
from pathlib import Path
from statistics import mean, median


def paired_validation_images(rows, prediction_dir):
    """Average matched image scores over shared scratch/ResNet34 baseline seeds."""
    indexed = {row["run_name"]: row for row in rows if row.get("split") == "val"}
    seeds = sorted({int(row["seed"]) for row in rows if row.get("seed")})
    matched = []
    common_ids = None
    image_records = {}
    for seed in seeds:
        models = {}
        for model in ("unet_scratch", "unet_resnet34"):
            name = f"{model}_bce_dice_s{seed}_256"
            path = Path(prediction_dir) / f"{name}_val_per_image.csv"
            if name not in indexed or not path.exists():
                continue
            records = {}
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    image_id = row["id"]
                    if image_id in records:
                        raise ValueError(f"Duplicate image ID {image_id} in {path}")
                    if row.get("run_name", name) != name:
                        raise ValueError(f"Unexpected run_name in {path}")
                    for metric in ("dice", "iou"):
                        score = float(row[metric])
                        if not math.isfinite(score) or not 0 <= score <= 1:
                            raise ValueError(f"Invalid {metric} for {image_id} in {path}")
                    records[image_id] = row
            models[model] = records
        if len(models) != 2:
            continue
        scratch, resnet = models["unet_scratch"], models["unet_resnet34"]
        if not scratch or scratch.keys() != resnet.keys():
            raise ValueError(f"Paired image IDs differ between baseline models for seed {seed}")
        if common_ids is not None and scratch.keys() != common_ids:
            raise ValueError("Validation image IDs differ across paired seeds")
        common_ids = scratch.keys()
        for image_id, left in scratch.items():
            right = resnet[image_id]
            category = left["size_category"]
            if category != right["size_category"]:
                raise ValueError(f"Polyp size category differs for {image_id}")
            record = image_records.setdefault(image_id, {"id": image_id, "size_category": category,
                                                         "scratch_dice": [], "resnet_dice": [],
                                                         "scratch_iou": [], "resnet_iou": []})
            if record["size_category"] != category:
                raise ValueError(f"Polyp size category differs across seeds for {image_id}")
            for metric in ("dice", "iou"):
                record[f"scratch_{metric}"].append(float(left[metric]))
                record[f"resnet_{metric}"].append(float(right[metric]))
        matched.append(seed)

    averaged = []
    for image_id in sorted(image_records):
        raw = image_records[image_id]
        record = {"id": image_id, "size_category": raw["size_category"], "n_seeds": len(matched)}
        for metric in ("dice", "iou"):
            record[f"scratch_{metric}"] = mean(raw[f"scratch_{metric}"])
            record[f"resnet_{metric}"] = mean(raw[f"resnet_{metric}"])
            record[f"delta_{metric}"] = record[f"resnet_{metric}"] - record[f"scratch_{metric}"]
        averaged.append(record)
    return matched, averaged


def format_paired_image_analysis(seeds, images):
    """Summarize changes per unique image after averaging its seed scores."""
    if not images:
        return "Chưa đủ per-image CSV ghép cặp cho baseline Scratch và ResNet34."
    lines = [
        f"Ghép cặp {len(images)} ảnh validation theo ID trên các seed {', '.join(map(str, seeds))}. "
        "Mỗi ảnh có điểm trung bình qua các seed ghép cặp, sau đó tính Δ = ResNet34 − Scratch.",
        "Mỗi ảnh xuất hiện một lần trong bảng này. Các con số mô tả mức thay đổi trên tập validation cố định.",
        "Điểm được đọc từ per-image CSV đã làm tròn bốn chữ số thập phân. Chênh lệch được tính trước khi làm tròn kết quả bảng. "
        "Do độ chính xác lưu trữ, chữ số cuối có thể lệch so với phép trừ từ results.csv.",
        "",
        "| Nhóm polyp | Số ảnh | Δ Dice trung bình | Δ Dice trung vị | Δ IoU trung bình | Tăng / Giảm / Bằng Dice |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category, label in ((None, "Toàn bộ"), ("small", "Small (<5%)"),
                            ("medium", "Medium (5–20%)"), ("large", "Large (≥20%)")):
        selected = [row for row in images if category is None or row["size_category"] == category]
        if not selected:
            continue
        dice = [row["delta_dice"] for row in selected]
        wins = sum(score > 1e-10 for score in dice)
        losses = sum(score < -1e-10 for score in dice)
        lines.append(f"| {label} | {len(selected)} | {mean(dice):+.4f} | {median(dice):+.4f} | "
                     f"{mean(row['delta_iou'] for row in selected):+.4f} | {wins} / {losses} / {len(dice)-wins-losses} |")
    lines.extend(["", "#### Năm ảnh có Δ Dice thấp nhất", "",
                  "Các ảnh được xếp theo Δ Dice tăng dần để phục vụ xem lại lỗi dự đoán.", "",
                  "| ID ảnh | Nhóm | Scratch Dice | ResNet34 Dice | Δ Dice |",
                  "|---|---|---:|---:|---:|"])
    for row in sorted(images, key=lambda item: item["delta_dice"])[:5]:
        lines.append(f"| {row['id']} | {row['size_category']} | {row['scratch_dice']:.4f} | "
                     f"{row['resnet_dice']:.4f} | {row['delta_dice']:+.4f} |")
    return "\n".join(lines)


def export_paired_images(images, output_dir):
    if not images:
        return
    path = Path(output_dir) / "scratch_vs_resnet34_paired.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(images[0]))
        writer.writeheader()
        writer.writerows(images)


def plot_advanced_comparisons(rows, grouped, images, output_dir):
    """Plot paired seeds, paired images and observed score/training-time tradeoffs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    charts = []
    indexed = {row["run_name"]: row for row in rows if row.get("split") == "val"}
    seed_pairs = []
    for row in indexed.values():
        name = row["run_name"]
        tuned = indexed.get(name + "_lr1e4")
        if name == f"unet_resnet34_bce_dice_s{row['seed']}_256" and tuned:
            seed_pairs.append((row, tuned))
    seed_pairs.sort(key=lambda pair: int(pair[0]["seed"]))
    if seed_pairs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        colors = plt.get_cmap("tab10")
        for axis, metric, title in zip(axes, ("dice_mean", "iou_mean"), ("Validation Dice", "Validation IoU")):
            for position, (baseline, tuned) in enumerate(seed_pairs):
                values = [float(baseline[metric]), float(tuned[metric])]
                delta = values[1] - values[0]
                axis.plot([0, 1], values, "o-", color=colors(position % 10),
                          label=f"Seed {baseline['seed']} (Δ {delta:+.4f})")
            axis.set_xticks([0, 1], ["Baseline (lr=3e-4)", "Tuned (lr=1e-4)"])
            axis.set_xlim(-0.15, 1.15)
            axis.set_ylabel(title)
            axis.grid(alpha=0.2)
            axis.legend(loc="best", fontsize=9)
        fig.suptitle("U-Net ResNet34 · matched-seed validation comparison")
        path = os.path.join(output_dir, "paired_seed_comparison.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        charts.append(("Thay đổi theo từng seed", path))

    if images:
        colors = {"small": "#c46d36", "medium": "#357e9b", "large": "#67904b"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for category, color in colors.items():
            selected = [row for row in images if row["size_category"] == category]
            if selected:
                axes[0].scatter([row["scratch_dice"] for row in selected],
                                [row["resnet_dice"] for row in selected],
                                label=f"{category} (n={len(selected)})", color=color, alpha=0.75, s=35)
        axes[0].plot([0, 1], [0, 1], "--", color="#777777", linewidth=1)
        axes[0].set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
                    xlabel="Scratch Dice", ylabel="ResNet34 Dice", title="Paired image scores")
        axes[0].set_aspect("equal")
        axes[0].legend(fontsize=9)
        deltas = [row["delta_dice"] for row in images]
        axes[1].hist(deltas, bins=20, color="#357e9b", edgecolor="white")
        axes[1].axvline(0, color="#555555", linestyle="--", label="Equal Dice")
        axes[1].axvline(mean(deltas), color="#c46d36", label=f"Mean Δ {mean(deltas):+.4f}")
        axes[1].set(xlabel="Δ Dice (ResNet34 − Scratch)", ylabel="Unique validation images",
                    title="Distribution of image-level changes")
        axes[1].legend(fontsize=9)
        fig.suptitle(f"Baseline models · {len(images)} unique images · each score averaged across {images[0]['n_seeds']} paired seeds")
        path = os.path.join(output_dir, "paired_image_comparison.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        charts.append(("So sánh ghép cặp theo ảnh", path))

    complete = [data for data in grouped.values() if len(data["seeds"]) >= 3 and data["train_times"]]
    if complete:
        fig, axis = plt.subplots(figsize=(11, 6), layout="constrained")
        positions = []
        for number, data in enumerate(complete, start=1):
            label = f"{data['model']} / {data['loss']} / {data['variant']}"
            if str(data["use_augmentation"]).lower() != "true":
                label += " / no aug"
            x = mean(data["train_times"])
            y = mean(data["dice_scores"])
            positions.append((x, y))
            axis.scatter(x, y, s=70, label=f"{number}. {label}")
            axis.annotate(str(number), (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)
        # Connect groups that are undominated on mean training time and mean Dice.
        frontier = sorted((x, y) for x, y in positions
                          if not any(a <= x and b >= y and (a < x or b > y) for a, b in positions))
        axis.plot([point[0] for point in frontier], [point[1] for point in frontier],
                  "--", color="#555555", linewidth=1, label="Observed Pareto frontier")
        axis.set(xlabel="Mean training time per seed (minutes)", ylabel="Mean validation Dice",
                 title="CNN groups with at least three seeds")
        axis.grid(alpha=0.2)
        axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
        fig.supxlabel("Training time includes early stopping and the recorded hardware conditions")
        path = os.path.join(output_dir, "training_time_tradeoff.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        charts.append(("Hiệu năng và thời gian huấn luyện", path))
    return charts
