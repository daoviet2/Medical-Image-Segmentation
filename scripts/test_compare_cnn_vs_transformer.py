import csv
import math
import os
import sys
from pathlib import Path
import pandas as pd
import pytest
#unit test, không import torch/transformers

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.compare_cnn_vs_transformer import DEFAULT_MODEL_VARIANTS, canonical_run_name, run_comparison


def _mean_std(vals):
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(v)


def _create_synthetic_dataset(root: Path, model_variants=None, include_clinical: bool = False):
    """Tạo bộ dữ liệu giả lập 100 ảnh (20 small, 53 medium, 27 large) × 3 seeds × 3 models."""
    variants = {**DEFAULT_MODEL_VARIANTS, **(model_variants or {})}
    pred_dir = root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    categories = (["small"] * 20) + (["medium"] * 53) + (["large"] * 27)
    seeds = [42, 100, 2026]

    seed_offsets = {42: -0.01, 100: 0.00, 2026: 0.02}
    base_dice = {
        "unet_scratch": {"small": 0.72, "medium": 0.86, "large": 0.75},
        "unet_resnet34": {"small": 0.84, "medium": 0.90, "large": 0.85},
        "segformer_b2": {"small": 0.89, "medium": 0.92, "large": 0.90},
    }

    expected_seed_overall = {m: [] for m in base_dice}
    expected_seed_cat = {m: {c: [] for c in ("small", "medium", "large")} for m in base_dice}

    fieldnames = ["run_name", "id", "dice", "iou", "size_category", "polyp_ratio", "num_polyps"]
    if include_clinical:
        fieldnames.extend(["precision", "recall", "hd95", "boundary_f1"])

    for model, cat_map in base_dice.items():
        for seed in seeds:
            run_name = canonical_run_name(model, seed, variants)
            csv_path = pred_dir / f"{run_name}_test_per_image.csv"
            dices_all = []
            dices_by_cat = {"small": [], "medium": [], "large": []}

            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for idx, cat in enumerate(categories):
                    img_id = f"img_{idx:03d}"
                    if model == "segformer_b2" and idx == 72:
                        dice = 0.8500
                    else:
                        dice = round(cat_map[cat] + seed_offsets[seed] + (idx % 3) * 0.002, 4)
                    iou = round(dice * 0.9, 4)
                    dices_all.append(dice)
                    dices_by_cat[cat].append(dice)
                    row_out = {
                        "run_name": run_name,
                        "id": img_id,
                        "dice": dice,
                        "iou": iou,
                        "size_category": cat,
                        "polyp_ratio": 0.03 if cat == "small" else (0.12 if cat == "medium" else 0.30),
                        "num_polyps": 1,
                    }
                    if include_clinical:
                        row_out.update({
                            "precision": round(min(1.0, dice + 0.02), 4),
                            "recall": round(max(0.0, dice - 0.01), 4),
                            "hd95": "" if (model == "unet_scratch" and idx == 0) else round(12.0 - dice * 6.0, 4),
                            "boundary_f1": round(max(0.0, dice - 0.03), 4),
                        })
                    writer.writerow(row_out)

            expected_seed_overall[model].append(sum(dices_all) / len(dices_all))
            for cat in ("small", "medium", "large"):
                expected_seed_cat[model][cat].append(sum(dices_by_cat[cat]) / len(dices_by_cat[cat]))

    results_csv = root / "results.csv"
    with results_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "run_name", "model", "encoder_pretrained", "loss", "seed", "image_size",
            "use_augmentation", "split", "epochs_run", "best_epoch", "dice_mean", "dice_std",
            "iou_mean", "iou_std", "n_params", "train_time_min", "infer_ms_per_img", "wandb_url",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model, t_base in [("unet_scratch", 22.0), ("unet_resnet34", 5.8), ("segformer_b2", 8.5)]:
            for seed in seeds:
                rn = canonical_run_name(model, seed, variants)
                writer.writerow(
                    {
                        "run_name": rn,
                        "model": model,
                        "encoder_pretrained": model != "unet_scratch",
                        "loss": "bce_dice",
                        "seed": seed,
                        "image_size": 256,
                        "use_augmentation": True,
                        "split": "val",
                        "epochs_run": 40,
                        "best_epoch": 30,
                        "dice_mean": 0.85,
                        "dice_std": 0.10,
                        "iou_mean": 0.78,
                        "iou_std": 0.12,
                        "n_params": 27347777 if model == "segformer_b2" else 24436369,
                        "train_time_min": t_base,
                        "infer_ms_per_img": 7.0,
                        "wandb_url": f"https://wandb.ai/daoviet-uet/kvasir-seg-polyp/runs/{rn}",
                    }
                )

    # Tạo benchmark CSV giả lập
    bench_csv = root / "efficiency_benchmark.csv"
    with bench_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model", "display_name", "architecture", "batch_size", "precision", "image_size",
                "n_params", "params_m", "latency_ms", "latency_std_ms", "fps", "peak_mem_mb",
                "gpu_name", "warmup_runs", "test_runs",
            ],
        )
        writer.writeheader()
        for model, params, lat in [
            ("unet_scratch", 31037633, 27.5),
            ("unet_resnet34", 24436369, 7.0),
            ("segformer_b2", 27347777, 13.8),
        ]:
            writer.writerow(
                {
                    "model": model,
                    "display_name": model,
                    "architecture": "Test",
                    "batch_size": 1,
                    "precision": "fp32",
                    "image_size": 256,
                    "n_params": params,
                    "params_m": round(params / 1e6, 2),
                    "latency_ms": lat,
                    "latency_std_ms": 0.4,
                    "fps": round(1000.0 / lat, 1),
                    "peak_mem_mb": 450.0,
                    "gpu_name": "Tesla T4",
                    "warmup_runs": 10,
                    "test_runs": 50,
                }
            )

    return pred_dir, results_csv, bench_csv, expected_seed_overall, expected_seed_cat


def test_compare_metrics_and_outputs(tmp_path: Path):
    pred_dir, results_csv, bench_csv, exp_overall, exp_cat = _create_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "report_tv2"

    artifacts = run_comparison(
        split="test",
        seeds=[42, 100, 2026],
        pred_dirs=[str(pred_dir)],
        results_csvs=[str(results_csv)],
        benchmark_csv=str(bench_csv),
        output_dir=str(out_dir),
    )

    # 1. Kiểm chứng mean ± std qua seed ở Overall
    overall_df = pd.read_csv(artifacts["overall_csv"])
    for _, row in overall_df.iterrows():
        m, s = _mean_std(exp_overall[row["model"]])
        assert row["dice_mean"] == pytest.approx(round(m, 4), abs=1e-4)
        assert row["dice_std"] == pytest.approx(round(s, 4), abs=1e-4)
        assert row["n_images"] == 100
        assert row["n_seeds"] == 3

    # 2. Kiểm chứng mean ± std qua seed ở từng nhóm kích thước
    strat_df = pd.read_csv(artifacts["stratified_csv"])
    for _, row in strat_df.iterrows():
        m, s = _mean_std(exp_cat[row["model"]][row["size_category"]])
        assert row["dice_mean"] == pytest.approx(round(m, 4), abs=1e-4)
        assert row["dice_std"] == pytest.approx(round(s, 4), abs=1e-4)

    paired_sum_df = pd.read_csv(artifacts["paired_summary_csv"])
    row_b2_res = paired_sum_df[
        (paired_sum_df["comparison"] == "SegFormer-B2 vs U-Net ResNet34")
        & (paired_sum_df["size_category"] == "all")
    ].iloc[0]
    assert int(row_b2_res["wins"]) == 99
    assert int(row_b2_res["losses"]) == 1
    assert int(row_b2_res["ties"]) == 0

    for key in (
        "overall_csv",
        "stratified_csv",
        "paired_csv",
        "paired_summary_csv",
        "efficiency_csv",
        "xlsx_path",
        "stratified_fig",
        "paired_fig",
        "tradeoff_fig",
        "report_md",
    ):
        p = Path(artifacts[key])
        assert p.is_file(), f"Thiếu file {key}: {p}"
        assert p.stat().st_size > 0, f"File rỗng {key}: {p}"

    md_text = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    assert "SegFormer-B2" in md_text
    assert "segformer_b0" not in md_text.lower()
    assert "Slide 8–10" in md_text
    assert "(Slide 8)" in md_text
    assert "(Slide 9)" in md_text
    assert "(Slide 10)" in md_text
    assert "`1e-4` AdamW cho ResNet34" in md_text
    assert "Slide 7–9" not in md_text
    assert "3e-4" not in md_text


def test_id_and_category_mismatch_raises(tmp_path: Path):
    pred_dir, results_csv, bench_csv, _, _ = _create_synthetic_dataset(tmp_path)
    bad_file = pred_dir / "segformer_b2_bce_dice_s42_256_test_per_image.csv"
    df = pd.read_csv(bad_file)
    df.loc[0, "size_category"] = "large"  # sai size_category so với ảnh gốc (small)
    df.to_csv(bad_file, index=False)

    with pytest.raises(ValueError, match="size_category"):
        run_comparison(
            split="test",
            seeds=[42, 100, 2026],
            pred_dirs=[str(pred_dir)],
            results_csvs=[str(results_csv)],
            benchmark_csv=str(bench_csv),
            output_dir=str(tmp_path / "out_bad_cat"),
        )

    df.loc[0, "size_category"] = "small"
    df.loc[0, "id"] = "img_wrong_id"
    df.to_csv(bad_file, index=False)

    with pytest.raises(ValueError, match="ID ảnh không khớp"):
        run_comparison(
            split="test",
            seeds=[42, 100, 2026],
            pred_dirs=[str(pred_dir)],
            results_csvs=[str(results_csv)],
            benchmark_csv=str(bench_csv),
            output_dir=str(tmp_path / "out_bad_id"),
        )


def test_segformer_lr1e4_variant_and_missing_variant_hint(tmp_path: Path):
    variants = {"unet_scratch": "", "unet_resnet34": "lr1e4", "segformer_b2": "lr1e4"}
    dir_ok = tmp_path / "ok_lr1e4"
    pred_dir, results_csv, bench_csv, _, _ = _create_synthetic_dataset(dir_ok, model_variants=variants)

    artifacts = run_comparison(
        split="test",
        seeds=[42, 100, 2026],
        pred_dirs=[str(pred_dir)],
        results_csvs=[str(results_csv)],
        benchmark_csv=str(bench_csv),
        output_dir=str(dir_ok / "report_tv2"),
        model_variants=variants,
    )
    md_text = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    assert "`lr = 1e-4`" in md_text
    assert "`1e-4` AdamW cho SegFormer-B2" in md_text

    dir_untuned = tmp_path / "untuned_resnet"
    pred_u, res_u, bench_u, _, _ = _create_synthetic_dataset(
        dir_untuned, model_variants={"unet_scratch": "", "unet_resnet34": "", "segformer_b2": ""}
    )
    with pytest.raises(FileNotFoundError, match="lr1e4"):
        run_comparison(
            split="test",
            seeds=[42, 100, 2026],
            pred_dirs=[str(pred_u)],
            results_csvs=[str(res_u)],
            benchmark_csv=str(bench_u),
            output_dir=str(dir_untuned / "report_tv2"),
        )


def test_clinical_metrics_and_wilcoxon(tmp_path: Path):
    pred_dir, results_csv, bench_csv, _, _ = _create_synthetic_dataset(tmp_path, include_clinical=True)
    out_dir = tmp_path / "report_tv2_clin"

    artifacts = run_comparison(
        split="test",
        seeds=[42, 100, 2026],
        pred_dirs=[str(pred_dir)],
        results_csvs=[str(results_csv)],
        benchmark_csv=str(bench_csv),
        output_dir=str(out_dir),
    )
    assert Path(artifacts["clinical_summary_csv"]).is_file()
    assert Path(artifacts["clinical_wilcoxon_csv"]).is_file()
    assert Path(artifacts["dice_vs_hd95_fig"]).is_file()
    assert Path(artifacts["precision_recall_fig"]).is_file()

    clin_df = pd.read_csv(artifacts["clinical_summary_csv"])
    scr_small = clin_df[(clin_df["model"] == "unet_scratch") & (clin_df["size_category"] == "small")].iloc[0]
    assert int(scr_small["n_empty_pred_total"]) == 3

    wil_df = pd.read_csv(artifacts["clinical_wilcoxon_csv"])
    assert set(["dice", "precision", "recall", "boundary_f1", "hd95"]).issubset(set(wil_df["metric"]))
    md_text = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    assert "Đánh giá lâm sàng" in md_text
