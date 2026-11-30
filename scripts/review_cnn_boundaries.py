"""Render validation boundary comparisons from the two original baseline runs."""

import argparse
import csv
import hashlib
import sys
import zipfile
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.result_csv import read_by_id, read_rows, validation_runs
from src.datasets.transforms import get_val_transforms
from src.models import build_model


def select_cases(predictions, val_ids):
    paired = read_by_id(predictions / "scratch_vs_resnet34_paired.csv")
    if set(paired) != val_ids:
        raise ValueError("Paired scores must match the validation split.")
    small = read_by_id(predictions / "cnn_small_polyp_errors.csv")
    if set(small) != {i for i in paired if paired[i]["size_category"] == "small"}:
        raise ValueError("Small-polyp table differs from the paired baseline table.")
    cases = {i: "small: lowest 3 Dice / " + r["review_for"] for i, r in small.items() if r["review_for"]}
    for category in ("medium", "large"):
        group = [i for i in paired if paired[i]["size_category"] == category]
        for model in ("scratch", "resnet"):
            i = min(group, key=lambda i: (float(paired[i][model + "_dice"]), i))
            if i in cases:
                cases[i] += ", " + model
            else:
                cases[i] = category + ": lowest Dice / " + model
    return cases


def decode_image(archive, folder, image_id, mode):
    data = archive.read(f"Kvasir-SEG/{folder}/{image_id}.jpg")
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    if pixels is None:
        raise ValueError(f"Unreadable {folder} image: {image_id}")
    return pixels


def render_case(image_id, rgb, gt, predictions, rows, path):
    fig, axes = plt.subplots(2, 2, figsize=(8, 8.4))
    fig.suptitle(f"{image_id}   |   validation   |   seed {rows[0]['seed']}", fontsize=13)
    for ax in axes.flat:
        ax.axis("off")
        ax.imshow(rgb)
    axes[0, 0].set_title("Ảnh nội soi")
    axes[0, 1].contour(gt, levels=[0.5], colors=["#34e5ff"], linewidths=1)
    axes[0, 1].set_title("Viền mask thật")
    colors = np.array([[0.18, 0.84, 0.63], [1.0, 0.66, 0.05], [0.83, 0.22, 0.90]])
    for ax, pred, row in zip(axes[1], predictions, rows):
        overlay = np.zeros((*gt.shape, 4))
        for region, color in zip((gt & pred, gt & ~pred, ~gt & pred), colors):
            overlay[region] = [*color, 0.70]
        ax.imshow(overlay)
        ax.set_title(f"{row['model']}   Dice {row['dice']:.4f}", fontsize=11)
    fig.legend([Patch(color=c) for c in colors], ["Trùng mask thật", "Bỏ sót (FN)", "Lấn ra nền (FP)"],
               loc="lower center", ncol=3)
    fig.text(0.5, 0.049, "Dự đoán từ best checkpoint  •  " +
             "  |  ".join(f"{r['run_name']} (ep. {r['epoch']})" for r in rows),
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96), h_pad=1.5)
    fig.savefig(path, dpi=115)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-zip", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--resnet", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pred-dir", type=Path, default=Path("outputs/predictions"))
    parser.add_argument("--case-dir", type=Path, help="Thư mục chứa hai bảng chọn ca (mặc định: --pred-dir)")
    parser.add_argument("--val-list", type=Path, default=Path("splits/val.txt"))
    parser.add_argument("--results-csv", "--results", type=Path, default=Path("outputs/results.csv"))
    parser.add_argument("--notes", type=Path, default=Path("analysis/cnn_boundary_notes.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions"))
    args = parser.parse_args()
    torch.set_num_threads(min(6, torch.get_num_threads()))
    ids = set(args.val_list.read_text(encoding="utf-8-sig").splitlines())
    cases = select_cases(args.case_dir or args.pred_dir, ids)
    runs = validation_runs(read_rows(args.results_csv))
    images = {}
    with zipfile.ZipFile(args.dataset_zip) as archive:
        for i in cases:
            bgr = decode_image(archive, "images", i, cv2.IMREAD_COLOR)
            images[i] = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                         decode_image(archive, "masks", i, cv2.IMREAD_GRAYSCALE))

    rows = {i: [] for i in cases}
    masks = {i: [] for i in cases}
    truths = {}
    for name, path in (("unet_scratch", args.scratch), ("unet_resnet34", args.resnet)):
        run_name = f"{name}_bce_dice_s{args.seed}_256"
        run = runs[run_name]
        cp = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        cfg = cp["config"]
        if (cfg["model"]["name"] != name or cfg["seed"] != args.seed or
                cfg["train"]["loss"] != "bce_dice" or not cfg["data"]["use_augmentation"] or
                cfg["data"]["image_size"] != 256 or cp["epoch"] != int(run["best_epoch"]) or
                abs(cp["best_metric"] - float(run["dice_mean"])) > 0.000051):
            raise ValueError(f"Checkpoint does not match baseline {run_name}: {path}")
        model = build_model({**cfg["model"], "encoder_weights": None})
        model.load_state_dict(cp["model_state"], strict=True)
        model.eval()
        refs = read_by_id(args.pred_dir / f"{run_name}_val_per_image.csv")
        transform = get_val_transforms(256, cfg["data"]["mean"], cfg["data"]["std"])
        for i, (rgb, mask) in images.items():
            batch = transform(image=rgb, mask=mask)
            gt = batch["mask"].numpy() > 127
            with torch.inference_mode():
                pred = (model(batch["image"][None]).sigmoid()[0, 0] >= cfg["eval"]["threshold"]).numpy()
            tp, fn, fp = (int(region.sum()) for region in (gt & pred, gt & ~pred, pred & ~gt))
            dice = 2 * tp / (2 * tp + fn + fp)
            iou = tp / (tp + fn + fp)
            if refs[i]["run_name"] != run_name or max(abs(dice - float(refs[i]["dice"])),
                                                       abs(iou - float(refs[i]["iou"]))) > 0.0002:
                raise ValueError(f"Reconstructed scores differ from {run_name}, {i}")
            rows[i].append(dict(id=i, size_category=refs[i]["size_category"], selection=cases[i],
                                model=name, seed=args.seed, run_name=run_name, epoch=cp["epoch"],
                                checkpoint=str(path), dice=dice, iou=iou, tp_pixels=tp, fn_pixels=fn,
                                fp_pixels=fp, mask_sha256=hashlib.sha256(gt.tobytes()+pred.tobytes()).hexdigest(),
                                figure=f"cnn_boundary_examples/{i}_s{args.seed}.png",
                                boundary_visibility="", prediction_error=""))
            masks[i].append(pred)
            truths[i] = gt

    out = args.output_dir / "cnn_boundary_review.csv"
    # Attach observations only to the exact ground truth and prediction reviewed.
    notes = {(r["run_name"], r["id"], r["mask_sha256"]): r for r in read_rows(args.notes)}
    (args.output_dir / "cnn_boundary_examples").mkdir(parents=True, exist_ok=True)
    for i, records in rows.items():
        for r in records:
            prior = notes.get((r["run_name"], i, r["mask_sha256"]))
            for key in ("boundary_visibility", "prediction_error"):
                r[key] = prior[key] if prior else "Chưa có nhận xét trực quan cho cặp mask này."
        render_case(i, cv2.resize(images[i][0], (256, 256)), truths[i], masks[i],
                    records, args.output_dir / records[0]["figure"])
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(rows.values()))[0].keys())
        writer.writeheader()
        for records in rows.values():
            writer.writerows(records)
    print(f"{len(cases)} cases, {len(cases)*2} validated predictions: {out}")


if __name__ == "__main__":
    main()
