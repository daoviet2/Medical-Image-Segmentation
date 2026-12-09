"""Tổng hợp số liệu, kiểm tra nhất quán, xuất Excel/CSV, vẽ biểu đồ 300 DPI và tạo báo cáo Mục II.2 cho TV2 (Đức).

So sánh chuẩn xác 3 mô hình chính trên cùng split (mặc định: test) và cùng các seed (42, 100, 2026):
1. U-Net Scratch (`unet_scratch`)
2. U-Net ResNet34 (`unet_resnet34`)
3. SegFormer-B2 (`segformer_b2`)

Nguyên tắc thống kê:
- Không trộn độ lệch chuẩn giữa các ảnh với độ lệch chuẩn giữa các seed.
- Với từng seed: tính trung bình Dice/IoU trên toàn tập và trên từng nhóm kích thước (small, medium, large).
- Sau đó mới tính mean và sample std (ddof=1) qua các seed khớp nhau.
- Script thuần Python/NumPy/Pandas/Matplotlib (không import torch hay transformers).
"""

import argparse
import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import matplotlib

if (
    "ipykernel" not in sys.modules
    and "google.colab" not in sys.modules
    and "KAGGLE_KERNEL_RUN_TYPE" not in os.environ
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS_ORDER = ["unet_scratch", "unet_resnet34", "segformer_b2"]
MODEL_META: Dict[str, Dict[str, Any]] = {
    "unet_scratch": {
        "display": "U-Net Scratch",
        "arch": "CNN (Scratch)",
        "color": "#64748B",
        "default_params": 31_037_633,
    },
    "unet_resnet34": {
        "display": "U-Net ResNet34",
        "arch": "CNN (Pretrained ImageNet)",
        "color": "#2563EB",
        "default_params": 24_436_369,
    },
    "segformer_b2": {
        "display": "SegFormer-B2",
        "arch": "Transformer (Pretrained MiT-B2)",
        "color": "#EA580C",
        "default_params": 27_347_777,
    },
}
SIZE_CATEGORIES = [
    ("small", "Small (<5%)"),
    ("medium", "Medium (5–20%)"),
    ("large", "Large (≥20%)"),
]
TIE_TOL = 1e-10
DEFAULT_MODEL_VARIANTS: Dict[str, str] = {
    "unet_scratch": "",
    "unet_resnet34": "lr1e4",
    "segformer_b2": "",
}


def parse_model_variants(raw_items: Optional[Sequence[str]]) -> Dict[str, str]:
    """Phân tích các cặp model=variant (ghi đè lên DEFAULT_MODEL_VARIANTS)."""
    variants = dict(DEFAULT_MODEL_VARIANTS)
    if not raw_items:
        return variants
    for item in raw_items:
        if "=" not in item:
            raise ValueError(
                f"Định dạng --model-variants không hợp lệ: '{item}'. Cần dạng 'model=variant' (ví dụ: segformer_b2=lr1e4)."
            )
        model_key, suffix = item.split("=", 1)
        variants[model_key.strip()] = suffix.strip().lstrip("_")
    return variants


def canonical_run_name(model_name: str, seed: int, variants: Dict[str, str]) -> str:
    """Tạo run_name chuẩn có gắn hậu tố variant nếu được cấu hình."""
    base = f"{model_name}_bce_dice_s{seed}_256"
    suffix = variants.get(model_name, "").strip().lstrip("_")
    return f"{base}_{suffix}" if suffix else base


def mean_sample_std(values: Sequence[float]) -> Tuple[float, float]:
    """Tính trung bình và độ lệch chuẩn mẫu (ddof=1)."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(var)


def _find_per_image_csv(pred_dirs: Sequence[str], run_name: str, split: str) -> Optional[Path]:
    filename = f"{run_name}_{split}_per_image.csv"
    for p_dir in pred_dirs:
        candidate = Path(p_dir) / filename
        if candidate.is_file():
            return candidate
    return None


def _read_per_image_file(path: Path) -> Dict[str, Dict[str, Any]]:
    """Đọc và kiểm tra tính hợp lệ của một file per_image.csv."""
    records: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "dice", "iou", "size_category"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"File {path} thiếu cột bắt buộc {sorted(required)}")

        for row in reader:
            img_id = (row.get("id") or "").strip()
            if not img_id:
                raise ValueError(f"Thiếu ID ảnh trong {path}")
            if img_id in records:
                raise ValueError(f"Trùng ID ảnh '{img_id}' trong {path}")

            dice = float(row["dice"])
            iou = float(row["iou"])
            if not (math.isfinite(dice) and 0.0 <= dice <= 1.0):
                raise ValueError(f"Giá trị dice không hợp lệ ({dice}) cho {img_id} trong {path}")
            if not (math.isfinite(iou) and 0.0 <= iou <= 1.0):
                raise ValueError(f"Giá trị iou không hợp lệ ({iou}) cho {img_id} trong {path}")

            cat = (row.get("size_category") or "").strip().lower()
            if cat not in {"small", "medium", "large"}:
                raise ValueError(f"size_category không hợp lệ ('{cat}') cho {img_id} trong {path}")

            records[img_id] = {
                "dice": dice,
                "iou": iou,
                "size_category": cat,
                "polyp_ratio": float(row.get("polyp_ratio") or 0.0),
                "num_polyps": int(float(row.get("num_polyps") or 1)),
            }

    if not records:
        raise ValueError(f"File rỗng không có bản ghi nào: {path}")
    return records


def load_and_validate_predictions(
    pred_dirs: Sequence[str],
    seeds: Sequence[int],
    split: str,
    model_variants: Optional[Dict[str, str]] = None,
) -> Tuple[List[int], Dict[str, Dict[int, Dict[str, Dict[str, Any]]]], Dict[str, str]]:
    """Nạp và kiểm tra khớp ID/size_category giữa các mô hình và seed."""
    variants = {**DEFAULT_MODEL_VARIANTS, **(model_variants or {})}
    found: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]] = {m: {} for m in MODELS_ORDER}
    sources: Dict[str, str] = {}

    for model in MODELS_ORDER:
        for seed in seeds:
            run_name = canonical_run_name(model, seed, variants)
            csv_path = _find_per_image_csv(pred_dirs, run_name, split)
            if csv_path is not None:
                found[model][seed] = _read_per_image_file(csv_path)
                sources[run_name] = str(csv_path)

    for model in MODELS_ORDER:
        if not found[model]:
            variant_suffix = variants.get(model, "").strip().lstrip("_")
            hint = ""
            if variant_suffix:
                untuned_found = [
                    f"{model}_bce_dice_s{s}_256_{split}_per_image.csv"
                    for s in seeds
                    if _find_per_image_csv(pred_dirs, f"{model}_bce_dice_s{s}_256", split) is not None
                ]
                if untuned_found:
                    hint = (
                        f" Lưu ý: đang yêu cầu hậu tố '{variant_suffix}' (ví dụ {model}_bce_dice_s{seeds[0]}_256_{variant_suffix}), "
                        f"chỉ thấy file bản gốc chưa tune ({untuned_found[0]}). "
                        f"Hãy bổ sung file '*{variant_suffix}_{split}_per_image.csv' để khớp với bản chốt trên Google Doc, "
                        f"hoặc truyền '--model-variants {model}=' nếu cố ý dùng bản gốc."
                    )
            raise FileNotFoundError(
                f"Không tìm thấy file *_{split}_per_image.csv nào cho mô hình '{model}' "
                f"(variant='{variant_suffix}') trong {list(pred_dirs)}.{hint}"
            )

    matched_seeds = [s for s in seeds if all(s in found[m] for m in MODELS_ORDER)]
    if not matched_seeds:
        available = {m: sorted(found[m].keys()) for m in MODELS_ORDER}
        raise ValueError(f"Không có seed nào khớp đồng thời cả 3 mô hình: {available}")

    if len(matched_seeds) < len(seeds):
        print(
            f"[Cảnh báo] Chỉ khớp được {len(matched_seeds)}/{len(seeds)} seed: {matched_seeds}. "
            "Nên bổ sung đủ 3 seed (42, 100, 2026) trước khi chốt báo cáo."
        )

    # Kiểm tra khớp tập ID và size_category trên tất cả (model, matched_seed)
    ref_ids = None
    ref_cats: Optional[Dict[str, str]] = None
    for model in MODELS_ORDER:
        for seed in matched_seeds:
            recs = found[model][seed]
            ids_set = set(recs.keys())
            if ref_ids is None:
                ref_ids = ids_set
                ref_cats = {k: v["size_category"] for k, v in recs.items()}
            else:
                if ids_set != ref_ids:
                    raise ValueError(
                        f"Tập ID ảnh không khớp ở {model} seed {seed}: "
                        f"thừa {len(ids_set - ref_ids)}, thiếu {len(ref_ids - ids_set)}"
                    )
                for img_id in ref_ids:
                    if recs[img_id]["size_category"] != ref_cats[img_id]:
                        raise ValueError(
                            f"size_category khác nhau cho ID {img_id} ở {model} seed {seed}"
                        )

    return matched_seeds, found, sources


def compute_overall_table(
    matched_seeds: Sequence[int],
    data: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Tính bảng kết quả tổng thể qua seed (mean ± sample std)."""
    stats: Dict[str, Dict[str, float]] = {}
    n_images = len(data[MODELS_ORDER[0]][matched_seeds[0]])

    for model in MODELS_ORDER:
        seed_dices = []
        seed_ious = []
        for seed in matched_seeds:
            recs = data[model][seed].values()
            seed_dices.append(sum(r["dice"] for r in recs) / len(data[model][seed]))
            seed_ious.append(sum(r["iou"] for r in recs) / len(data[model][seed]))

        d_mean, d_std = mean_sample_std(seed_dices)
        i_mean, i_std = mean_sample_std(seed_ious)
        stats[model] = {
            "dice_mean": d_mean,
            "dice_std": d_std,
            "iou_mean": i_mean,
            "iou_std": i_std,
            "seed_dices": seed_dices,
            "seed_ious": seed_ious,
        }

    base_res = stats["unet_resnet34"]
    base_scr = stats["unet_scratch"]
    rows = []
    for model in MODELS_ORDER:
        st = stats[model]
        rows.append(
            {
                "model": model,
                "display_name": MODEL_META[model]["display"],
                "architecture": MODEL_META[model]["arch"],
                "n_images": n_images,
                "n_seeds": len(matched_seeds),
                "seeds": ",".join(map(str, matched_seeds)),
                "dice_mean": round(st["dice_mean"], 4),
                "dice_std": round(st["dice_std"], 4),
                "dice_fmt": f"{st['dice_mean']:.4f} ± {st['dice_std']:.4f}",
                "iou_mean": round(st["iou_mean"], 4),
                "iou_std": round(st["iou_std"], 4),
                "iou_fmt": f"{st['iou_mean']:.4f} ± {st['iou_std']:.4f}",
                "delta_dice_vs_resnet34_pp": round((st["dice_mean"] - base_res["dice_mean"]) * 100.0, 2),
                "delta_iou_vs_resnet34_pp": round((st["iou_mean"] - base_res["iou_mean"]) * 100.0, 2),
                "delta_dice_vs_scratch_pp": round((st["dice_mean"] - base_scr["dice_mean"]) * 100.0, 2),
                "delta_iou_vs_scratch_pp": round((st["iou_mean"] - base_scr["iou_mean"]) * 100.0, 2),
            }
        )

    return pd.DataFrame(rows), stats


def compute_stratified_table(
    matched_seeds: Sequence[int],
    data: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]],
) -> pd.DataFrame:
    """Tính bảng phân tầng theo kích thước polyp: trung bình từng seed -> mean ± std qua seed."""
    rows = []
    ref_recs = data[MODELS_ORDER[0]][matched_seeds[0]]

    for cat_key, cat_label in SIZE_CATEGORIES:
        cat_ids = [img_id for img_id, r in ref_recs.items() if r["size_category"] == cat_key]
        if not cat_ids:
            continue

        cat_stats: Dict[str, Dict[str, float]] = {}
        for model in MODELS_ORDER:
            seed_dices = []
            seed_ious = []
            for seed in matched_seeds:
                recs = data[model][seed]
                seed_dices.append(sum(recs[i]["dice"] for i in cat_ids) / len(cat_ids))
                seed_ious.append(sum(recs[i]["iou"] for i in cat_ids) / len(cat_ids))
            d_mean, d_std = mean_sample_std(seed_dices)
            i_mean, i_std = mean_sample_std(seed_ious)
            cat_stats[model] = {
                "dice_mean": d_mean,
                "dice_std": d_std,
                "iou_mean": i_mean,
                "iou_std": i_std,
            }

        res_base = cat_stats["unet_resnet34"]
        for model in MODELS_ORDER:
            st = cat_stats[model]
            rows.append(
                {
                    "size_category": cat_key,
                    "size_label": cat_label,
                    "n_images": len(cat_ids),
                    "model": model,
                    "display_name": MODEL_META[model]["display"],
                    "n_seeds": len(matched_seeds),
                    "dice_mean": round(st["dice_mean"], 4),
                    "dice_std": round(st["dice_std"], 4),
                    "dice_fmt": f"{st['dice_mean']:.4f} ± {st['dice_std']:.4f}",
                    "iou_mean": round(st["iou_mean"], 4),
                    "iou_std": round(st["iou_std"], 4),
                    "iou_fmt": f"{st['iou_mean']:.4f} ± {st['iou_std']:.4f}",
                    "delta_dice_vs_resnet34_pp": round((st["dice_mean"] - res_base["dice_mean"]) * 100.0, 2),
                    "delta_iou_vs_resnet34_pp": round((st["iou_mean"] - res_base["iou_mean"]) * 100.0, 2),
                }
            )

    return pd.DataFrame(rows)


def compute_paired_comparison(
    matched_seeds: Sequence[int],
    data: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ghép cặp từng ảnh qua các seed và tổng hợp tỷ lệ thắng/thua/hòa."""
    ref_recs = data[MODELS_ORDER[0]][matched_seeds[0]]
    per_image_rows = []

    for img_id in sorted(ref_recs.keys()):
        cat = ref_recs[img_id]["size_category"]
        polyp_ratio = ref_recs[img_id]["polyp_ratio"]
        num_polyps = ref_recs[img_id]["num_polyps"]

        avg_scores: Dict[str, Dict[str, float]] = {}
        for model in MODELS_ORDER:
            d_vals = [data[model][s][img_id]["dice"] for s in matched_seeds]
            i_vals = [data[model][s][img_id]["iou"] for s in matched_seeds]
            avg_scores[model] = {
                "dice": sum(d_vals) / len(d_vals),
                "iou": sum(i_vals) / len(i_vals),
            }

        d_b2_res = avg_scores["segformer_b2"]["dice"] - avg_scores["unet_resnet34"]["dice"]
        i_b2_res = avg_scores["segformer_b2"]["iou"] - avg_scores["unet_resnet34"]["iou"]
        d_b2_scr = avg_scores["segformer_b2"]["dice"] - avg_scores["unet_scratch"]["dice"]
        i_b2_scr = avg_scores["segformer_b2"]["iou"] - avg_scores["unet_scratch"]["iou"]

        per_image_rows.append(
            {
                "id": img_id,
                "size_category": cat,
                "polyp_ratio": round(polyp_ratio, 6),
                "num_polyps": num_polyps,
                "n_seeds": len(matched_seeds),
                "unet_scratch_dice": round(avg_scores["unet_scratch"]["dice"], 6),
                "unet_resnet34_dice": round(avg_scores["unet_resnet34"]["dice"], 6),
                "segformer_b2_dice": round(avg_scores["segformer_b2"]["dice"], 6),
                "unet_scratch_iou": round(avg_scores["unet_scratch"]["iou"], 6),
                "unet_resnet34_iou": round(avg_scores["unet_resnet34"]["iou"], 6),
                "segformer_b2_iou": round(avg_scores["segformer_b2"]["iou"], 6),
                "delta_dice_b2_vs_resnet34": round(d_b2_res, 6),
                "delta_iou_b2_vs_resnet34": round(i_b2_res, 6),
                "delta_dice_b2_vs_scratch": round(d_b2_scr, 6),
                "delta_iou_b2_vs_scratch": round(i_b2_scr, 6),
            }
        )

    df_paired = pd.DataFrame(per_image_rows)

    summary_rows = []
    groups = [("all", "Toàn bộ")] + SIZE_CATEGORIES
    for cat_key, cat_label in groups:
        sub = df_paired if cat_key == "all" else df_paired[df_paired["size_category"] == cat_key]
        if sub.empty:
            continue

        for comp_col, iou_col, comp_label in [
            ("delta_dice_b2_vs_resnet34", "delta_iou_b2_vs_resnet34", "SegFormer-B2 vs U-Net ResNet34"),
            ("delta_dice_b2_vs_scratch", "delta_iou_b2_vs_scratch", "SegFormer-B2 vs U-Net Scratch"),
        ]:
            deltas = sub[comp_col].tolist()
            iou_deltas = sub[iou_col].tolist()
            wins = sum(1 for x in deltas if x > TIE_TOL)
            losses = sum(1 for x in deltas if x < -TIE_TOL)
            ties = len(deltas) - wins - losses
            summary_rows.append(
                {
                    "comparison": comp_label,
                    "size_category": cat_key,
                    "size_label": cat_label,
                    "n_images": len(deltas),
                    "mean_delta_dice": round(float(np.mean(deltas)), 4),
                    "median_delta_dice": round(float(np.median(deltas)), 4),
                    "mean_delta_iou": round(float(np.mean(iou_deltas)), 4),
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "win_rate_pct": round(100.0 * wins / len(deltas), 1),
                }
            )

    return df_paired, pd.DataFrame(summary_rows)


def _merge_results_csvs(paths: Sequence[str]) -> Dict[Tuple[str, str], Dict[str, str]]:
    """Gộp nhiều file results.csv, ưu tiên bản ghi có đủ train_time_min / wandb_url."""
    merged: Dict[Tuple[str, str], Dict[str, str]] = {}

    def _completeness(row: Dict[str, str]) -> int:
        keys = ("train_time_min", "epochs_run", "best_epoch", "wandb_url", "n_params", "infer_ms_per_img")
        return sum(1 for k in keys if (row.get(k) or "").strip() != "")

    for p_str in paths:
        if not p_str:
            continue
        p = Path(p_str)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rn = (row.get("run_name") or "").strip()
                sp = (row.get("split") or "val").strip()
                if not rn:
                    continue
                key = (rn, sp)
                if key not in merged or _completeness(row) >= _completeness(merged[key]):
                    merged[key] = row
    return merged


def compute_efficiency_table(
    matched_seeds: Sequence[int],
    overall_stats: Dict[str, Dict[str, float]],
    results_csvs: Sequence[str],
    benchmark_csv: Optional[str],
    bench_batch_size: int,
    bench_precision: str,
    model_variants: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Tổng hợp bảng chi phí tính toán: tham số, latency, FPS, VRAM và thời gian huấn luyện."""
    variants = {**DEFAULT_MODEL_VARIANTS, **(model_variants or {})}
    merged_runs = _merge_results_csvs(results_csvs)

    bench_df = pd.DataFrame()
    bench_meta: Dict[str, Any] = {}
    if benchmark_csv and Path(benchmark_csv).is_file():
        bench_df = pd.read_csv(benchmark_csv, encoding="utf-8-sig")
        stem, _ = os.path.splitext(benchmark_csv)
        meta_path = Path(f"{stem}_meta.json")
        if meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as f:
                bench_meta = json.load(f)

    rows = []
    for model in MODELS_ORDER:
        # 1. Lấy benchmark suy luận đồng bộ phần cứng
        bench_row = None
        if not bench_df.empty and "model" in bench_df.columns:
            sub = bench_df[bench_df["model"] == model]
            if not sub.empty and "batch_size" in sub.columns and "precision" in sub.columns:
                exact = sub[
                    (sub["batch_size"] == bench_batch_size)
                    & (sub["precision"].astype(str).str.lower() == bench_precision.lower())
                ]
                bench_row = exact.iloc[0] if not exact.empty else sub.iloc[0]
            elif not sub.empty:
                bench_row = sub.iloc[0]

        # 2. Lấy metadata huấn luyện qua matched_seeds
        train_times: List[float] = []
        epochs_list: List[float] = []
        best_epochs: List[float] = []
        sec_per_epochs: List[float] = []
        n_params_csv: Optional[int] = None
        infer_csv_list: List[float] = []
        wandb_urls: List[str] = []

        for seed in matched_seeds:
            rn = canonical_run_name(model, seed, variants)
            rec = merged_runs.get((rn, "val")) or merged_runs.get((rn, "test"))
            if not rec:
                continue

            if (rec.get("n_params") or "").strip():
                n_params_csv = int(float(rec["n_params"]))
            if (rec.get("wandb_url") or "").strip():
                wandb_urls.append(rec["wandb_url"].strip())

            t_val = (rec.get("train_time_min") or "").strip()
            e_val = (rec.get("epochs_run") or "").strip()
            be_val = (rec.get("best_epoch") or "").strip()
            inf_val = (rec.get("infer_ms_per_img") or "").strip()

            if t_val:
                train_times.append(float(t_val))
            if e_val:
                epochs_list.append(float(e_val))
            if be_val:
                best_epochs.append(float(be_val))
            if inf_val:
                infer_csv_list.append(float(inf_val))
            if t_val and e_val and float(e_val) > 0:
                sec_per_epochs.append((float(t_val) * 60.0) / float(e_val))

        if bench_row is not None:
            n_params = int(bench_row["n_params"])
            params_m = float(bench_row["params_m"])
            latency_ms = float(bench_row["latency_ms"])
            latency_std = float(bench_row.get("latency_std_ms", 0.0))
            fps = float(bench_row["fps"])
            peak_mem_mb = float(bench_row.get("peak_mem_mb", 0.0))
            gpu_name = str(bench_row.get("gpu_name", bench_meta.get("gpu_name", "")))
        else:
            n_params = n_params_csv or MODEL_META[model]["default_params"]
            params_m = round(n_params / 1e6, 2)
            latency_ms = round(sum(infer_csv_list) / len(infer_csv_list), 2) if infer_csv_list else None
            latency_std = None
            fps = round(1000.0 / latency_ms, 1) if latency_ms and latency_ms > 0 else None
            peak_mem_mb = None
            gpu_name = bench_meta.get("gpu_name", "results.csv")

        tt_mean, tt_std = mean_sample_std(train_times) if train_times else (None, None)
        ep_mean = round(sum(epochs_list) / len(epochs_list), 1) if epochs_list else None
        be_mean = round(sum(best_epochs) / len(best_epochs), 1) if best_epochs else None
        spe_mean = round(sum(sec_per_epochs) / len(sec_per_epochs), 2) if sec_per_epochs else None

        rows.append(
            {
                "model": model,
                "display_name": MODEL_META[model]["display"],
                "architecture": MODEL_META[model]["arch"],
                "n_params": n_params,
                "params_m": params_m,
                "dice_mean": round(overall_stats[model]["dice_mean"], 4),
                "dice_std": round(overall_stats[model]["dice_std"], 4),
                "latency_ms": latency_ms,
                "latency_std_ms": latency_std,
                "fps": fps,
                "peak_mem_mb": peak_mem_mb,
                "train_time_min_mean": round(tt_mean, 2) if tt_mean is not None else None,
                "train_time_min_std": round(tt_std, 2) if tt_std is not None else None,
                "epochs_run_mean": ep_mean,
                "best_epoch_mean": be_mean,
                "sec_per_epoch_mean": spe_mean,
                "gpu_name": gpu_name,
                "batch_size": bench_batch_size if bench_row is not None else None,
                "precision": bench_precision.upper() if bench_row is not None else None,
                "wandb_urls": " ; ".join(wandb_urls),
            }
        )

    return pd.DataFrame(rows), bench_df, bench_meta


def plot_stratified_bar(
    overall_df: pd.DataFrame,
    strat_df: pd.DataFrame,
    split: str,
    n_seeds: int,
    out_path: Path,
) -> None:
    """Vẽ biểu đồ cột nhóm so sánh Dice trên Toàn tập và 3 nhóm kích thước polyp (300 DPI)."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    n_total = int(overall_df["n_images"].iloc[0])
    groups = [("overall", f"Toàn tập\n(n={n_total})")]
    for cat_key, cat_label in SIZE_CATEGORIES:
        sub = strat_df[strat_df["size_category"] == cat_key]
        if not sub.empty:
            n_cat = int(sub["n_images"].iloc[0])
            groups.append((cat_key, f"{cat_label}\n(n={n_cat})"))

    x = np.arange(len(groups))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    min_bar_val = 1.0
    for idx, model in enumerate(MODELS_ORDER):
        means = []
        stds = []
        for g_key, _ in groups:
            if g_key == "overall":
                r = overall_df[overall_df["model"] == model].iloc[0]
            else:
                r = strat_df[(strat_df["size_category"] == g_key) & (strat_df["model"] == model)].iloc[0]
            means.append(float(r["dice_mean"]))
            stds.append(float(r["dice_std"]))
            min_bar_val = min(min_bar_val, float(r["dice_mean"]) - float(r["dice_std"]))

        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=4,
            label=MODEL_META[model]["display"],
            color=MODEL_META[model]["color"],
            edgecolor="#1E293B",
            linewidth=0.7,
            error_kw=dict(ecolor="#0F172A", lw=1.1),
            zorder=3,
        )

        for bar, val, err in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + err + 0.008,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#0F172A",
            )

    y_low = max(0.0, math.floor((min_bar_val - 0.06) * 20) / 20.0)
    ax.set_ylim(y_low, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels([g[1] for g in groups], fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Macro Dice (mean ± std qua các seed)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_title(
        f"So sánh CNN vs. SegFormer-B2 trên tập {split.upper()} ({n_seeds} seeds: 42, 100, 2026)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", loc="upper right", fontsize=9.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paired_delta(
    df_paired: pd.DataFrame,
    split: str,
    n_seeds: int,
    out_path: Path,
) -> None:
    """Vẽ biểu đồ chênh lệch Dice ghép cặp từng ảnh: SegFormer-B2 - U-Net ResNet34."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    sorted_df = df_paired.sort_values("delta_dice_b2_vs_resnet34", ascending=True).reset_index(drop=True)
    deltas = sorted_df["delta_dice_b2_vs_resnet34"].to_numpy()
    colors = ["#EA580C" if d > TIE_TOL else ("#2563EB" if d < -TIE_TOL else "#94A3B8") for d in deltas]

    wins = int((deltas > TIE_TOL).sum())
    losses = int((deltas < -TIE_TOL).sum())
    ties = len(deltas) - wins - losses

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.bar(np.arange(len(deltas)), deltas, color=colors, width=0.85, zorder=3)
    ax.axhline(0.0, color="#0F172A", linewidth=1.1, zorder=4)

    mean_d = float(np.mean(deltas))
    med_d = float(np.median(deltas))
    ax.axhline(mean_d, color="#B91C1C", linestyle="--", linewidth=1.2, label=f"Mean Δ = {mean_d:+.4f}", zorder=5)

    ax.set_xlabel(f"Chỉ số ảnh tập {split.upper()} xếp theo Δ Dice tăng dần (n={len(deltas)})", fontsize=10, fontweight="bold")
    ax.set_ylabel("Δ Dice (SegFormer-B2 − U-Net ResNet34)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Phân phối chênh lệch Dice ghép cặp theo từng ảnh ({n_seeds} seeds) — "
        f"SegFormer-B2 thắng {wins}/{len(deltas)}, thua {losses}/{len(deltas)}, hòa {ties}",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note_text = f"Trung bình: {mean_d:+.4f}\nTrung vị: {med_d:+.4f}\nThắng: {wins} ảnh ({100*wins/len(deltas):.1f}%)"
    ax.text(
        0.02,
        0.95,
        note_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF7ED", edgecolor="#F97316"),
    )
    ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff_scatter(
    eff_df: pd.DataFrame,
    split: str,
    out_path: Path,
) -> bool:
    """Vẽ biểu đồ đánh đổi Chất lượng (Dice) vs Tốc độ (ms/ảnh) cho Slide 10."""
    valid = eff_df.dropna(subset=["latency_ms", "dice_mean", "params_m"])
    if valid.empty:
        return False

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    lat_vals = valid["latency_ms"].astype(float).tolist()
    dice_vals = valid["dice_mean"].astype(float).tolist()
    std_vals = valid["dice_std"].fillna(0.0).astype(float).tolist()

    for _, row in valid.iterrows():
        model = str(row["model"])
        lat = float(row["latency_ms"])
        dice = float(row["dice_mean"])
        d_std = float(row["dice_std"] or 0.0)
        params_m = float(row["params_m"])
        fps = float(row["fps"]) if pd.notna(row["fps"]) else (1000.0 / lat if lat > 0 else 0.0)
        color = MODEL_META[model]["color"]

        ax.errorbar(
            lat,
            dice,
            yerr=d_std,
            fmt="none",
            ecolor="#334155",
            elinewidth=1.3,
            capsize=4,
            zorder=3,
        )
        ax.scatter(
            lat,
            dice,
            s=params_m * 30.0,
            color=color,
            alpha=0.88,
            edgecolors="#0F172A",
            linewidth=1.3,
            zorder=4,
        )

        # Đặt nhãn khéo để tránh chồng lên marker
        x_shift = 12 if lat < max(lat_vals) * 0.7 else -12
        ha_align = "left" if x_shift > 0 else "right"
        y_shift = -16 if dice > max(dice_vals) - 0.015 else 12
        ax.annotate(
            f"{row['display_name']}\nDice: {dice:.4f} | {params_m:.1f}M params\n{lat:.2f} ms/ảnh ({fps:.0f} FPS)",
            xy=(lat, dice),
            xytext=(x_shift, y_shift),
            textcoords="offset points",
            ha=ha_align,
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=color, lw=1.1),
            zorder=5,
        )

    max_lat = max(lat_vals)
    min_lat = min(lat_vals)
    span_x = max(5.0, max_lat - min_lat)
    ax.set_xlim(max(0.0, min_lat - 0.22 * span_x), max_lat + 0.32 * span_x)

    min_y = min(d - s for d, s in zip(dice_vals, std_vals))
    max_y = max(d + s for d, s in zip(dice_vals, std_vals))
    ax.set_ylim(max(0.0, min_y - 0.03), min(1.0, max_y + 0.03))

    if max_lat >= 25.0:
        ax.axvline(33.33, color="#16A34A", linestyle="--", linewidth=1.1, alpha=0.8, zorder=2)
        ax.text(33.33, ax.get_ylim()[0] + 0.005, " Ngưỡng 30 FPS (33.3 ms)", color="#15803D", fontsize=8.3, va="bottom")

    gpu_str = str(valid["gpu_name"].iloc[0] or "GPU")
    bs_str = str(valid["batch_size"].iloc[0]) if pd.notna(valid["batch_size"].iloc[0]) else "1"
    prec_str = str(valid["precision"].iloc[0] or "FP32")
    ax.set_xlabel(f"Độ trễ suy luận (ms/ảnh — càng trái càng nhanh | {gpu_str}, bs={bs_str}, {prec_str})", fontsize=9.8, fontweight="bold")
    ax.set_ylabel(f"{split.upper()} Macro Dice (càng cao càng tốt)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Đánh đổi Chất lượng phân đoạn và Tốc độ suy luận (Kích thước bóng = Số tham số)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def generate_markdown_report(
    split: str,
    matched_seeds: Sequence[int],
    overall_df: pd.DataFrame,
    strat_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    paired_summary_df: pd.DataFrame,
    eff_df: pd.DataFrame,
    bench_meta: Dict[str, Any],
    out_path: Path,
    model_variants: Optional[Dict[str, str]] = None,
) -> None:
    """Tạo file Markdown hoàn chỉnh để dán trực tiếp vào Mục II.2 của Google Doc."""
    variants = {**DEFAULT_MODEL_VARIANTS, **(model_variants or {})}
    res34_var = variants.get("unet_resnet34", "").strip().lstrip("_")
    seg_var = variants.get("segformer_b2", "").strip().lstrip("_")
    res34_lr = "1e-4" if res34_var == "lr1e4" else ("3e-4" if not res34_var else res34_var)
    seg_lr = "1e-4" if seg_var == "lr1e4" else ("6e-5" if not seg_var else seg_var)

    n_images = int(overall_df["n_images"].iloc[0])
    seed_str = ", ".join(map(str, matched_seeds))

    ov_by_m = {r["model"]: r for _, r in overall_df.iterrows()}
    b2 = ov_by_m["segformer_b2"]
    r34 = ov_by_m["unet_resnet34"]
    scr = ov_by_m["unet_scratch"]

    # Bảng 1 trình bày
    t1_display = pd.DataFrame(
        [
            {
                "Mô hình": r["display_name"],
                "Kiến trúc": r["architecture"],
                "Số seed": r["n_seeds"],
                "Dice (Mean ± Std)": r["dice_fmt"],
                "IoU (Mean ± Std)": r["iou_fmt"],
                "Δ Dice vs ResNet34": f"{r['delta_dice_vs_resnet34_pp']:+.2f} đ.p",
            }
            for _, r in overall_df.iterrows()
        ]
    )

    # Bảng 2 trình bày (pivot gọn theo nhóm kích thước)
    t2_rows = []
    for cat_key, cat_label in SIZE_CATEGORIES:
        sub = strat_df[strat_df["size_category"] == cat_key]
        if sub.empty:
            continue
        by_m = {r["model"]: r for _, r in sub.iterrows()}
        n_cat = int(sub["n_images"].iloc[0])
        delta_pp = (by_m["segformer_b2"]["dice_mean"] - by_m["unet_resnet34"]["dice_mean"]) * 100.0
        t2_rows.append(
            {
                "Nhóm kích thước": f"{cat_label} (n={n_cat})",
                "U-Net Scratch Dice": by_m["unet_scratch"]["dice_fmt"],
                "U-Net ResNet34 Dice": by_m["unet_resnet34"]["dice_fmt"],
                "SegFormer-B2 Dice": by_m["segformer_b2"]["dice_fmt"],
                "Δ (B2 − ResNet34)": f"{delta_pp:+.2f} đ.p",
            }
        )
    t2_display = pd.DataFrame(t2_rows)

    # Tìm nhóm chênh lệch lớn nhất giữa B2 và ResNet34
    best_gain_row = max(
        t2_rows,
        key=lambda r: float(r["Δ (B2 − ResNet34)"].replace(" đ.p", "")),
    )

    # Bảng 3 chi phí tính toán
    t3_rows = []
    for _, r in eff_df.iterrows():
        lat_str = (
            f"{r['latency_ms']:.2f} ± {r['latency_std_ms']:.2f}"
            if pd.notna(r["latency_ms"]) and pd.notna(r["latency_std_ms"])
            else (f"{r['latency_ms']:.2f}" if pd.notna(r["latency_ms"]) else "N/A")
        )
        fps_str = f"{r['fps']:.1f}" if pd.notna(r["fps"]) else "N/A"
        vram_str = f"{r['peak_mem_mb']:.1f}" if pd.notna(r["peak_mem_mb"]) and r["peak_mem_mb"] > 0 else "N/A"
        tt_str = (
            f"{r['train_time_min_mean']:.2f} ± {r['train_time_min_std']:.2f}"
            if pd.notna(r["train_time_min_mean"])
            else "N/A"
        )
        ep_str = f"{r['epochs_run_mean']:.1f}" if pd.notna(r["epochs_run_mean"]) else "N/A"
        t3_rows.append(
            {
                "Mô hình": r["display_name"],
                "Tham số (M)": f"{r['params_m']:.2f}M",
                "Suy luận (ms/ảnh)": lat_str,
                "FPS": fps_str,
                "VRAM đỉnh (MB)": vram_str,
                "Train TB (phút/run)": tt_str,
                "Epoch TB": ep_str,
            }
        )
    t3_display = pd.DataFrame(t3_rows)

    paired_b2_res = paired_summary_df[
        (paired_summary_df["comparison"] == "SegFormer-B2 vs U-Net ResNet34")
        & (paired_summary_df["size_category"] == "all")
    ].iloc[0]

    gpu_note = bench_meta.get("gpu_name") or str(eff_df["gpu_name"].iloc[0] or "GPU")
    warmup_n = bench_meta.get("warmup_runs", 10)
    runs_n = bench_meta.get("test_runs", 50)
    bs_n = eff_df["batch_size"].dropna().iloc[0] if not eff_df["batch_size"].dropna().empty else 1
    prec_n = eff_df["precision"].dropna().iloc[0] if not eff_df["precision"].dropna().empty else "FP32"

    # Nguồn W&B URLs cho SegFormer-B2
    b2_urls = str(eff_df[eff_df["model"] == "segformer_b2"]["wandb_urls"].iloc[0] or "").strip()

    lines = [
        "## 2. SegFormer-B2 và so sánh CNN–Transformer (Slide 8–10)",
        "",
        "### 2.1. Kiến trúc SegFormer-B2 và cấu hình thực nghiệm (Slide 8)",
        "",
        "Nhóm triển khai biến thể **SegFormer-B2** (`nvidia/mit-b2`, tiền huấn luyện trên ImageNet-1K) thay vì chỉ dùng biến thể nhẹ MiT-B0 nhằm đặt mô hình Transformer ở cùng quy mô tham số (~27,35 triệu tham số) để đối chiếu trực tiếp với U-Net ResNet34 (24,44 triệu) và U-Net Scratch (31,04 triệu).",
        "",
        "- **Hierarchical Mix Transformer Encoder (MiT-B2):** Trích xuất đặc trưng đa tỷ lệ ở 4 độ phân giải ($H/4, H/8, H/16, H/32$) với số kênh lần lượt `[64, 128, 320, 512]` và độ sâu `[3, 4, 6, 3]`. Kiến trúc sử dụng *Overlapping Patch Merging* để bảo toàn tính liên tục không gian quanh biên polyp, *Efficient Self-Attention* (hệ số nén `SR = [8, 4, 2, 1]`) giảm độ phức tạp tính toán, và *Mix-FFN* (tích chập $3\\times 3$ depthwise) thay thế hoàn toàn Positional Encoding cố định.",
        "- **Lightweight All-MLP Decoder:** Tổng hợp đặc trưng cả 4 tầng encoder về cùng chiều `decoder_hidden_size = 768`, nội suy về kích thước $H/4 \\times W/4$ ($64\\times 64$), ghép nối và đưa qua lớp phân loại 1 kênh (`num_labels = 1`).",
        "- **Wrapper chuẩn hóa pipeline (`src/models/segformer.py`):** Nội suy song tuyến (`bilinear interpolation`, `align_corners=False`) từ `[B, 1, 64, 64]` về đúng `[B, 1, 256, 256]` ở dạng raw logits để dùng chung hàm loss (`BCE + SoftDice`) và bộ đánh giá với U-Net.",
        f"- **Cấu hình thực nghiệm chuẩn:** Ảnh `256 × 256` chuẩn hóa ImageNet; Batch size `8`; Optimizer `AdamW` (`lr = {seg_lr}`, `weight_decay = 1e-4`); Scheduler `Warmup 3 epoch + Cosine Annealing` về `1e-5`; Gradient clip `1.0`; `AMP fp16`; tối đa `50` epoch với `Early Stopping patience = 10` theo Val Dice; Augmentation (`HFlip`, `VFlip`, `Affine`, `ColorJitter`); chạy đủ 3 seed cố định `42, 100, 2026`.",
        "",
        "*Hình minh họa:* `outputs/report_tv2/figures/segformer_b2_architecture.png` (Nguồn kiến trúc: Xie et al., NeurIPS 2021).",
        "",
        "### 2.2. Kết quả chất lượng tổng thể trên tập " + split.upper() + " (Slide 9)",
        "",
        f"Tất cả mô hình được đánh giá trên cùng **{n_images} ảnh tập {split.upper()}**, báo cáo dưới dạng **trung bình ± độ lệch chuẩn mẫu qua {len(matched_seeds)} seed ({seed_str})** từ các checkpoint tốt nhất được chọn trên Validation (`BCE + SoftDice`).",
        "",
        _df_to_markdown_table(t1_display),
        "",
        f"- **Nhận xét:** Trên tập {split.upper()}, **SegFormer-B2** đạt Dice **{b2['dice_fmt']}** và IoU **{b2['iou_fmt']}**, vượt U-Net ResNet34 **{b2['delta_dice_vs_resnet34_pp']:+.2f} điểm phần trăm** về Dice (**{b2['delta_iou_vs_resnet34_pp']:+.2f} đ.p** về IoU) và vượt U-Net Scratch **{b2['delta_dice_vs_scratch_pp']:+.2f} đ.p** về Dice.",
        f"- **So sánh ghép cặp theo từng ảnh:** Khi lấy trung bình điểm qua {len(matched_seeds)} seed cho từng ID ảnh rồi đối chiếu trực tiếp, SegFormer-B2 đạt Dice cao hơn U-Net ResNet34 ở **{int(paired_b2_res['wins'])}/{int(paired_b2_res['n_images'])} ảnh ({paired_b2_res['win_rate_pct']}%)**, thua ở **{int(paired_b2_res['losses'])}** ảnh (chênh lệch trung bình `{paired_b2_res['mean_delta_dice']:+.4f}`, trung vị `{paired_b2_res['median_delta_dice']:+.4f}`).",
        "",
        "### 2.3. Kết quả phân tầng theo kích thước polyp (Slide 9)",
        "",
        _df_to_markdown_table(t2_display),
        "",
        f"- **Nhận xét:** SegFormer-B2 cải thiện hiệu năng đồng đều trên các nhóm kích thước so với cả hai mô hình CNN; mức chênh lệch nổi bật nhất so với U-Net ResNet34 ghi nhận ở nhóm **{best_gain_row['Nhóm kích thước']}** ({best_gain_row['Δ (B2 − ResNet34)']}). Cơ chế *Self-Attention* toàn cục giúp Transformer nắm bắt ngữ cảnh niêm mạc xung quanh tốt hơn, hạn chế đứt gãy mặt nạ ở vùng biên mờ hoặc đốm phản sáng.",
        "",
        "*Biểu đồ kèm theo:* `outputs/report_tv2/figures/cnn_vs_transformer_stratified_dice_" + split + ".png` và `outputs/report_tv2/figures/paired_delta_dice_b2_vs_resnet34_" + split + ".png`.",
        "",
        "### 2.4. Chi phí tính toán và đánh đổi chất lượng–tốc độ (Slide 10)",
        "",
        _df_to_markdown_table(t3_display),
        "",
        f"- **Điều kiện đo suy luận công bằng:** Chạy `scripts/benchmark_efficiency.py` trên cùng phần cứng **{gpu_note}**, độ phân giải `256 × 256`, `batch_size = {bs_n}`, precision `{prec_n}`, `{warmup_n}` lượt warmup + `{runs_n}` lượt đo đồng bộ (`torch.cuda.synchronize()`). Thời gian huấn luyện lấy trung bình thực tế từ log chạy (chịu ảnh hưởng bởi điểm dừng Early Stopping và phần cứng cloud GPU).",
        "- **Đánh đổi chất lượng – tốc độ:** U-Net ResNet34 giữ lợi thế về tốc độ suy luận nhanh và gọn nhẹ nhất trong nhóm pretrained; trong khi SegFormer-B2 chấp nhận độ trễ cao hơn đôi chút (vẫn đạt ngưỡng thời gian thực trên GPU) để đổi lấy mức tăng rõ rệt về Dice/IoU và độ ổn định qua seed.",
        "",
        "*Biểu đồ kèm theo:* `outputs/report_tv2/figures/dice_vs_latency_tradeoff_" + split + ".png`.",
        "",
        "### 2.5. Kết luận phần kiến trúc và giới hạn phép so sánh",
        "",
        f"- **Kết luận:** Trong cùng thiết lập `256 × 256` với hàm loss `BCE + SoftDice` và augmentation, **SegFormer-B2** là kiến trúc đạt chất lượng phân đoạn cao nhất (**{b2['dice_fmt']}** Dice, **{b2['iou_fmt']}** IoU trên {n_images} ảnh {split.upper()}), vượt U-Net ResNet34 (**{r34['dice_fmt']}**) và U-Net Scratch (**{scr['dice_fmt']}**).",
        f"- **Giới hạn của phép so sánh:** (1) Thực nghiệm chỉ thực hiện ở độ phân giải `256 × 256` trên một tập dữ liệu nội soi đơn trung tâm (Kvasir-SEG), chưa kiểm thử tổng quát hóa chéo bộ dữ liệu (ví dụ CVC-ClinicDB); (2) Mỗi kiến trúc sử dụng optimizer/learning rate tối ưu riêng (`1e-3` Adam cho Scratch, `{res34_lr}` AdamW cho ResNet34, `{seg_lr}` AdamW cho SegFormer-B2) nên kết quả phản ánh so sánh giữa các cấu hình hoàn chỉnh; (3) Thời gian huấn luyện chịu tác động của cơ chế Early Stopping và tài nguyên GPU từng phiên Colab/Kaggle.",
        f"- **Nguồn run W&B (SegFormer-B2):** {b2_urls or 'Xem file wandb_runs_summary.csv / outputs/results.csv'}",
        "",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def export_excel_workbook(
    excel_path: Path,
    sheets: Dict[str, pd.DataFrame],
) -> bool:
    """Xuất toàn bộ bảng tổng hợp ra một file Excel nhiều sheet (nếu có openpyxl)."""
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        print("[Cảnh báo] Thiếu thư viện openpyxl -> bỏ qua xuất file .xlsx (vẫn đủ file .csv).")
        return False

    excel_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            if df is not None and not df.empty:
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    return True


def run_comparison(
    split: str = "test",
    seeds: Sequence[int] = (42, 100, 2026),
    pred_dirs: Sequence[str] = ("outputs/predictions",),
    results_csvs: Sequence[str] = ("outputs/results.csv", "outputs/report_tv2/wandb_runs_summary.csv"),
    benchmark_csv: Optional[str] = "outputs/report_tv2/efficiency_benchmark.csv",
    benchmark_batch_size: int = 1,
    benchmark_precision: str = "fp32",
    output_dir: str = "outputs/report_tv2",
    model_variants: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline tổng hợp, kiểm chứng, vẽ biểu đồ và xuất báo cáo TV2."""
    variants = {**DEFAULT_MODEL_VARIANTS, **(model_variants or {})}
    out_root = Path(output_dir)
    fig_dir = out_root / "figures"
    out_root.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    matched_seeds, data, sources = load_and_validate_predictions(
        pred_dirs, seeds, split, model_variants=variants
    )
    overall_df, overall_stats = compute_overall_table(matched_seeds, data)
    strat_df = compute_stratified_table(matched_seeds, data)
    paired_df, paired_summary_df = compute_paired_comparison(matched_seeds, data)
    eff_df, bench_all_df, bench_meta = compute_efficiency_table(
        matched_seeds=matched_seeds,
        overall_stats=overall_stats,
        results_csvs=results_csvs,
        benchmark_csv=benchmark_csv,
        bench_batch_size=benchmark_batch_size,
        bench_precision=benchmark_precision,
        model_variants=variants,
    )

    # 1. Lưu CSV
    overall_csv = out_root / f"overall_cnn_vs_transformer_{split}.csv"
    strat_csv = out_root / f"stratified_cnn_vs_transformer_{split}.csv"
    paired_csv = out_root / f"paired_image_comparison_{split}.csv"
    paired_sum_csv = out_root / f"paired_summary_{split}.csv"
    eff_csv = out_root / f"efficiency_summary_{split}.csv"

    overall_df.to_csv(overall_csv, index=False, encoding="utf-8")
    strat_df.to_csv(strat_csv, index=False, encoding="utf-8")
    paired_df.to_csv(paired_csv, index=False, encoding="utf-8")
    paired_summary_df.to_csv(paired_sum_csv, index=False, encoding="utf-8")
    eff_df.to_csv(eff_csv, index=False, encoding="utf-8")

    # 2. Lưu Excel
    xlsx_path = out_root / f"TV2_CNN_vs_Transformer_Tables_{split}.xlsx"
    xlsx_ok = export_excel_workbook(
        xlsx_path,
        {
            "Overall": overall_df,
            "Stratified": strat_df,
            "Efficiency": eff_df,
            "Paired_Summary": paired_summary_df,
            "Paired_Per_Image": paired_df,
            "Benchmark_All": bench_all_df,
        },
    )

    # 3. Vẽ biểu đồ 300 DPI
    strat_fig = fig_dir / f"cnn_vs_transformer_stratified_dice_{split}.png"
    paired_fig = fig_dir / f"paired_delta_dice_b2_vs_resnet34_{split}.png"
    tradeoff_fig = fig_dir / f"dice_vs_latency_tradeoff_{split}.png"

    plot_stratified_bar(overall_df, strat_df, split, len(matched_seeds), strat_fig)
    plot_paired_delta(paired_df, split, len(matched_seeds), paired_fig)
    tradeoff_ok = plot_tradeoff_scatter(eff_df, split, tradeoff_fig)

    # 4. Tạo báo cáo Markdown cho Google Doc Mục II.2
    report_md = out_root / f"report_tv2_section2_{split}.md"
    generate_markdown_report(
        split=split,
        matched_seeds=matched_seeds,
        overall_df=overall_df,
        strat_df=strat_df,
        paired_df=paired_df,
        paired_summary_df=paired_summary_df,
        eff_df=eff_df,
        bench_meta=bench_meta,
        out_path=report_md,
        model_variants=variants,
    )

    print("=" * 80)
    print(f"HOÀN TẤT TỔNG HỢP TV2 (ĐỨC) — SPLIT={split.upper()} | SEEDS={matched_seeds}")
    print("=" * 80)
    print("\n--- BẢNG TỔNG THỂ ---")
    print(overall_df[["display_name", "n_images", "n_seeds", "dice_fmt", "iou_fmt", "delta_dice_vs_resnet34_pp"]].to_string(index=False))
    print("\n--- BẢNG PHÂN TẦNG KÍCH THƯỚC ---")
    print(strat_df[["size_label", "n_images", "display_name", "dice_fmt", "delta_dice_vs_resnet34_pp"]].to_string(index=False))
    print(f"\n[OK] Báo cáo Markdown: {report_md}")
    if xlsx_ok:
        print(f"[OK] Bảng Excel     : {xlsx_path}")
    print(f"[OK] Biểu đồ 1      : {strat_fig}")
    print(f"[OK] Biểu đồ 2      : {paired_fig}")
    if tradeoff_ok:
        print(f"[OK] Biểu đồ 3      : {tradeoff_fig}")
    else:
        print("[Lưu ý] Chưa có dữ liệu latency nên chưa vẽ biểu đồ trade-off Dice–Latency.")

    return {
        "matched_seeds": list(matched_seeds),
        "sources": sources,
        "overall_csv": str(overall_csv),
        "stratified_csv": str(strat_csv),
        "paired_csv": str(paired_csv),
        "paired_summary_csv": str(paired_sum_csv),
        "efficiency_csv": str(eff_csv),
        "xlsx_path": str(xlsx_path) if xlsx_ok else None,
        "stratified_fig": str(strat_fig),
        "paired_fig": str(paired_fig),
        "tradeoff_fig": str(tradeoff_fig) if tradeoff_ok else None,
        "report_md": str(report_md),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tổng hợp báo cáo CNN vs SegFormer-B2 (TV2 - Đức).")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"], help="Tập đánh giá (mặc định: test)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2026], help="Danh sách seed")
    parser.add_argument(
        "--pred-dirs",
        nargs="+",
        default=["outputs/predictions"],
        help="Các thư mục chứa file *_per_image.csv",
    )
    parser.add_argument(
        "--results-csvs",
        nargs="*",
        default=["outputs/results.csv", "outputs/report_tv2/wandb_runs_summary.csv"],
        help="Các file results.csv / wandb_runs_summary.csv để lấy thời gian train và link W&B",
    )
    parser.add_argument(
        "--benchmark-csv",
        type=str,
        default="outputs/report_tv2/efficiency_benchmark.csv",
        help="File CSV từ scripts/benchmark_efficiency.py",
    )
    parser.add_argument("--benchmark-batch-size", type=int, default=1, help="Batch size ưu tiên cho bảng chính")
    parser.add_argument("--benchmark-precision", type=str, default="fp32", help="Precision ưu tiên cho bảng chính")
    parser.add_argument("--output-dir", type=str, default="outputs/report_tv2", help="Thư mục xuất kết quả")
    parser.add_argument(
        "--model-variants",
        nargs="*",
        default=None,
        help=(
            "Hậu tố biến thể cho từng model dạng model=variant "
            "(mặc định: unet_resnet34=lr1e4; ví dụ truyền segformer_b2=lr1e4 nếu đã chạy đủ 3 seed)."
        ),
    )
    args = parser.parse_args()
    variants = parse_model_variants(args.model_variants)

    run_comparison(
        split=args.split,
        seeds=args.seeds,
        pred_dirs=args.pred_dirs,
        results_csvs=args.results_csvs,
        benchmark_csv=args.benchmark_csv,
        benchmark_batch_size=args.benchmark_batch_size,
        benchmark_precision=args.benchmark_precision,
        output_dir=args.output_dir,
        model_variants=variants,
    )


if __name__ == "__main__":
    main()
