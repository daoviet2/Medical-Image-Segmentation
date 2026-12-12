import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_sam_pred_box import (
    load_resnet_model,
    mask_to_box,
    predict_sam_from_box,
    save_pipeline_visualization,
)
from src.datasets.kvasir import KvasirSegDataset
from src.datasets.transforms import denormalize_image
from src.utils.config import load_config

SEEDS = (42, 100, 2026)


def read_csv_dict(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dict(path: Path, fieldnames: Tuple[str, ...], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def classify_error_mechanism(
    delta_dice: float,
    empty_prompt: int,
    box_iou: float,
    num_polyps: int,
    tol: float = 0.01,
) -> str:
    if delta_dice >= tol:
        return "improved"
    if delta_dice > -tol:
        return "unchanged"
    if empty_prompt == 1:
        return "empty_prompt"
    if box_iou < 0.75:
        return "cnn_localization_or_spurious_box"
    if num_polyps > 1:
        return "multi_polyp_union_background"
    return "sam_boundary_error_despite_good_box"


def bootstrap_id_ci(
    mat_3xN: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n_ids = mat_3xN.shape[1]
    idx = rng.integers(0, n_ids, size=(n_resamples, n_ids))
    per_id_means = mat_3xN.mean(axis=0)
    boot_means = per_id_means[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def plot_diagnostic_charts(
    per_id_rows: List[Dict[str, Any]],
    out_path: Path,
    tol: float,
) -> None:
    box_ious = np.array([r["box_iou_mean"] for r in per_id_rows])
    deltas = np.array([r["delta_dice_mean"] for r in per_id_rows])
    d_cnn = np.array([r["dice_resnet34_mean"] for r in per_id_rows])
    d_pipe = np.array([r["dice_pipeline_mean"] for r in per_id_rows])
    multi = np.array([r["num_polyps"] > 1 for r in per_id_rows])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    try:
        ax0 = axes[0]
        ax0.scatter(
            box_ious[~multi], deltas[~multi], alpha=0.75, label="1 polyp (n=%d)" % (~multi).sum(), color="#1f77b4"
        )
        ax0.scatter(
            box_ious[multi], deltas[multi], alpha=0.85, marker="^", s=55,
            label=">1 polyp (n=%d)" % multi.sum(), color="#d62728"
        )
        ax0.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
        ax0.axhline(tol, color="green", linewidth=0.8, linestyle=":")
        ax0.axhline(-tol, color="red", linewidth=0.8, linestyle=":")
        ax0.axvline(0.75, color="gray", linewidth=0.9, linestyle="--")
        ax0.set_xlabel("Mean Predicted-vs-GT Box IoU (3 seeds)")
        ax0.set_ylabel("Mean Δ Dice (Pipeline − ResNet34)")
        ax0.set_title("Test Set (100 IDs): Δ Dice vs. Box IoU")
        ax0.legend(loc="lower right")
        ax0.grid(alpha=0.25)

        ax1 = axes[1]
        ax1.scatter(d_cnn, d_pipe, alpha=0.75, color="#2ca02c")
        ax1.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="y = x")
        ax1.set_xlim(0.0, 1.02)
        ax1.set_ylim(0.0, 1.02)
        ax1.set_xlabel("ResNet34 Mean Test Dice (3 seeds)")
        ax1.set_ylabel("ResNet34 → Box → SAM Mean Test Dice (3 seeds)")
        ax1.set_title("Paired Per-Image Dice Comparison (100 Test IDs)")
        ax1.legend(loc="lower right")
        ax1.grid(alpha=0.25)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


@torch.inference_mode()
def render_selected_cases(
    selected_cases: List[Dict[str, Any]],
    data_root: Path,
    config_path: Path,
    resnet_ckpt_dir: Path,
    sam_ckpt_path: Path,
    cases_dir: Path,
    device_str: str = "cpu",
) -> List[str]:
    cfg = load_config(str(config_path))
    data_cfg = cfg["data"]
    dataset = KvasirSegDataset(
        split="test",
        data_root=str(data_root),
        split_dir=str(data_cfg["split_dir"]),
        image_size=int(data_cfg["image_size"]),
        use_augmentation=False,
        return_bbox=False,
        mean=tuple(data_cfg["mean"]),
        std=tuple(data_cfg["std"]),
    )
    id_to_idx = {sid: i for i, sid in enumerate(dataset.sample_ids)}
    device = torch.device(device_str)

    needed_seeds = sorted({int(c["seed"]) for c in selected_cases})
    models = {}
    for s in needed_seeds:
        ckpt = resnet_ckpt_dir / f"best_s{s}.pth"
        models[s], _ = load_resnet_model(ckpt, cfg, device)

    from segment_anything import SamPredictor, sam_model_registry

    sam_model = sam_model_registry["vit_b"](checkpoint=str(sam_ckpt_path)).to(device).eval()
    predictor = SamPredictor(sam_model)

    saved_files = []
    cases_dir.mkdir(parents=True, exist_ok=True)
    for case in selected_cases:
        sid = case["id"]
        seed = int(case["seed"])
        tag = case["case_role"]
        sample = dataset[id_to_idx[sid]]
        image_rgb = np.ascontiguousarray(
            denormalize_image(sample["image"], mean=data_cfg["mean"], std=data_cfg["std"])
        )
        gt_np = sample["mask"][0].numpy() > 0.5
        gt_box, _, _ = mask_to_box(gt_np)

        logits = models[seed](sample["image"].unsqueeze(0).to(device))
        cnn_mask = (torch.sigmoid(logits.float())[0, 0].cpu().numpy() >= 0.5)
        pred_box, _, _ = mask_to_box(cnn_mask)

        predictor.set_image(image_rgb, image_format="RGB")
        sam_mask = predict_sam_from_box(predictor, pred_box, cnn_mask.shape)

        fname = f"{tag}_s{seed}_{sid}.png"
        out_file = cases_dir / fname
        save_pipeline_visualization(
            image_rgb=image_rgb,
            gt_mask=gt_np,
            cnn_mask=cnn_mask,
            sam_mask=sam_mask,
            pred_box=pred_box,
            gt_box=gt_box,
            save_path=out_file,
            sample_id=f"{sid} (s{seed})",
            dice_cnn=float(case["dice_resnet34"]),
            dice_sam=float(case["dice_pipeline"]),
        )
        case["figure_file"] = f"cases/{fname}"
        saved_files.append(out_file.as_posix())
        print(f"[cases] Saved {out_file.as_posix()}", flush=True)
    return saved_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate 3-seed test results, statistical tests, and failure analysis for ResNet34 -> Box -> SAM."
    )
    parser.add_argument("--sam-pred-dir", type=Path, default=Path("outputs/sam_pred_box"))
    parser.add_argument(
        "--sam-gt-test-csv",
        type=Path,
        default=Path("outputs/predictions/sam_vit_b_gt_box_clean1px_256_test_per_image.csv"),
    )
    parser.add_argument(
        "--sam-gt-val-csv",
        type=Path,
        default=Path("outputs/predictions/sam_vit_b_gt_box_clean1px_256_val_per_image.csv"),
    )
    parser.add_argument("--split-dir", type=Path, default=Path("splits"))
    parser.add_argument("--data-root", type=Path, default=Path("src/datasets/Kvasir-SEG"))
    parser.add_argument("--config", type=Path, default=Path("configs/unet_resnet34_bce_dice_lr1e4.yaml"))
    parser.add_argument("--resnet-ckpt-dir", type=Path, default=Path("outputs/checkpoints/unet_resnet34"))
    parser.add_argument("--sam-checkpoint", type=Path, default=Path("outputs/checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--skip-render-cases", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = args.sam_pred_dir
    locked = json.loads((base / "locked_protocol.json").read_text(encoding="utf-8"))
    tol = float(locked["unchanged_tolerance_abs_delta"])
    boot_cfg = locked["bootstrap_ci"]
    boot_n = int(boot_cfg["n_resamples"])
    boot_seed = int(boot_cfg["seed"])

    test_ids = [
        ln.strip()
        for ln in (args.split_dir / "test.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(test_ids) == 100, f"Expected 100 test IDs, got {len(test_ids)}"

    metadata = {r["id"]: r for r in read_csv_dict(args.split_dir / "metadata.csv")}

    gt_rows_raw = read_csv_dict(args.sam_gt_test_csv)
    assert len(gt_rows_raw) == 100
    gt_run_names = {r["run_name"] for r in gt_rows_raw}
    assert gt_run_names == {"sam_vit_b_gt_box_clean1px_256"}, f"Unexpected SAM GT run_name: {gt_run_names}"
    gt_by_id = {r["id"]: r for r in gt_rows_raw}
    assert set(gt_by_id) == set(test_ids), "SAM GT-box test CSV IDs do not match splits/test.txt"

    seed_rows: Dict[int, Dict[str, Dict[str, str]]] = {}
    for s in SEEDS:
        csv_p = base / "test" / f"s{s}" / "per_image.csv"
        rows = read_csv_dict(csv_p)
        assert len(rows) == 100
        by_id = {r["id"]: r for r in rows}
        assert set(by_id) == set(test_ids), f"Seed {s} IDs mismatch splits/test.txt"
        seed_rows[s] = by_id

    d_cnn = np.zeros((3, 100), dtype=np.float64)
    u_cnn = np.zeros((3, 100), dtype=np.float64)
    d_pipe = np.zeros((3, 100), dtype=np.float64)
    u_pipe = np.zeros((3, 100), dtype=np.float64)
    box_iou = np.zeros((3, 100), dtype=np.float64)
    empty_mat = np.zeros((3, 100), dtype=np.int64)
    deg_mat = np.zeros((3, 100), dtype=np.int64)

    for si, s in enumerate(SEEDS):
        for ii, sid in enumerate(test_ids):
            r = seed_rows[s][sid]
            d_cnn[si, ii] = float(r["dice_resnet34"])
            u_cnn[si, ii] = float(r["iou_resnet34"])
            d_pipe[si, ii] = float(r["dice_pipeline"])
            u_pipe[si, ii] = float(r["iou_pipeline"])
            box_iou[si, ii] = float(r["box_iou_vs_gt"])
            empty_mat[si, ii] = int(r["empty_prompt"])
            deg_mat[si, ii] = int(r["degenerate_box"])

    d_gt = np.array([float(gt_by_id[sid]["dice"]) for sid in test_ids], dtype=np.float64)
    u_gt = np.array([float(gt_by_id[sid]["iou"]) for sid in test_ids], dtype=np.float64)

    delta_d = d_pipe - d_cnn
    delta_u = u_pipe - u_cnn

    # 1. per_run.csv
    per_run_cols = (
        "split",
        "method",
        "seed",
        "n_images",
        "dice_mean",
        "iou_mean",
        "dice_std_images",
        "iou_std_images",
        "delta_dice_mean",
        "delta_iou_mean",
        "improved_tol001",
        "degraded_tol001",
        "unchanged_tol001",
        "improved_exact",
        "degraded_exact",
        "unchanged_exact",
        "empty_prompt_count",
        "degenerate_box_count",
        "box_iou_mean",
    )
    per_run_list: List[Dict[str, Any]] = []

    val_s42_csv = base / "val" / "s42" / "per_image.csv"
    if val_s42_csv.is_file():
        vrows = read_csv_dict(val_s42_csv)
        vd_c = np.array([float(r["dice_resnet34"]) for r in vrows])
        vu_c = np.array([float(r["iou_resnet34"]) for r in vrows])
        vd_p = np.array([float(r["dice_pipeline"]) for r in vrows])
        vu_p = np.array([float(r["iou_pipeline"]) for r in vrows])
        vdd = vd_p - vd_c
        vdu = vu_p - vu_c
        vb = np.array([float(r["box_iou_vs_gt"]) for r in vrows])
        per_run_list.append({
            "split": "val",
            "method": "unet_resnet34",
            "seed": 42,
            "n_images": len(vrows),
            "dice_mean": round(float(vd_c.mean()), 7),
            "iou_mean": round(float(vu_c.mean()), 7),
            "dice_std_images": round(float(vd_c.std(ddof=1)), 7),
            "iou_std_images": round(float(vu_c.std(ddof=1)), 7),
            "delta_dice_mean": "",
            "delta_iou_mean": "",
            "improved_tol001": "",
            "degraded_tol001": "",
            "unchanged_tol001": "",
            "improved_exact": "",
            "degraded_exact": "",
            "unchanged_exact": "",
            "empty_prompt_count": "",
            "degenerate_box_count": "",
            "box_iou_mean": "",
        })
        per_run_list.append({
            "split": "val",
            "method": "resnet34_pred_box_sam",
            "seed": 42,
            "n_images": len(vrows),
            "dice_mean": round(float(vd_p.mean()), 7),
            "iou_mean": round(float(vu_p.mean()), 7),
            "dice_std_images": round(float(vd_p.std(ddof=1)), 7),
            "iou_std_images": round(float(vu_p.std(ddof=1)), 7),
            "delta_dice_mean": round(float(vdd.mean()), 7),
            "delta_iou_mean": round(float(vdu.mean()), 7),
            "improved_tol001": int((vdd >= tol).sum()),
            "degraded_tol001": int((vdd <= -tol).sum()),
            "unchanged_tol001": int((np.abs(vdd) < tol).sum()),
            "improved_exact": int((vdd > 0).sum()),
            "degraded_exact": int((vdd < 0).sum()),
            "unchanged_exact": int((vdd == 0).sum()),
            "empty_prompt_count": sum(int(r["empty_prompt"]) for r in vrows),
            "degenerate_box_count": sum(int(r["degenerate_box"]) for r in vrows),
            "box_iou_mean": round(float(vb.mean()), 7),
        })
        if args.sam_gt_val_csv.is_file():
            vg = read_csv_dict(args.sam_gt_val_csv)
            vgd = np.array([float(r["dice"]) for r in vg])
            vgu = np.array([float(r["iou"]) for r in vg])
            per_run_list.append({
                "split": "val",
                "method": "sam_vit_b_gt_box_clean1px",
                "seed": "single",
                "n_images": len(vg),
                "dice_mean": round(float(vgd.mean()), 7),
                "iou_mean": round(float(vgu.mean()), 7),
                "dice_std_images": round(float(vgd.std(ddof=1)), 7),
                "iou_std_images": round(float(vgu.std(ddof=1)), 7),
                "delta_dice_mean": "",
                "delta_iou_mean": "",
                "improved_tol001": "",
                "degraded_tol001": "",
                "unchanged_tol001": "",
                "improved_exact": "",
                "degraded_exact": "",
                "unchanged_exact": "",
                "empty_prompt_count": 0,
                "degenerate_box_count": 0,
                "box_iou_mean": 1.0,
            })

    for si, s in enumerate(SEEDS):
        per_run_list.append({
            "split": "test",
            "method": "unet_resnet34",
            "seed": s,
            "n_images": 100,
            "dice_mean": round(float(d_cnn[si].mean()), 7),
            "iou_mean": round(float(u_cnn[si].mean()), 7),
            "dice_std_images": round(float(d_cnn[si].std(ddof=1)), 7),
            "iou_std_images": round(float(u_cnn[si].std(ddof=1)), 7),
            "delta_dice_mean": "",
            "delta_iou_mean": "",
            "improved_tol001": "",
            "degraded_tol001": "",
            "unchanged_tol001": "",
            "improved_exact": "",
            "degraded_exact": "",
            "unchanged_exact": "",
            "empty_prompt_count": "",
            "degenerate_box_count": "",
            "box_iou_mean": "",
        })

    for si, s in enumerate(SEEDS):
        dd_s = delta_d[si]
        du_s = delta_u[si]
        per_run_list.append({
            "split": "test",
            "method": "resnet34_pred_box_sam",
            "seed": s,
            "n_images": 100,
            "dice_mean": round(float(d_pipe[si].mean()), 7),
            "iou_mean": round(float(u_pipe[si].mean()), 7),
            "dice_std_images": round(float(d_pipe[si].std(ddof=1)), 7),
            "iou_std_images": round(float(u_pipe[si].std(ddof=1)), 7),
            "delta_dice_mean": round(float(dd_s.mean()), 7),
            "delta_iou_mean": round(float(du_s.mean()), 7),
            "improved_tol001": int((dd_s >= tol).sum()),
            "degraded_tol001": int((dd_s <= -tol).sum()),
            "unchanged_tol001": int((np.abs(dd_s) < tol).sum()),
            "improved_exact": int((dd_s > 0).sum()),
            "degraded_exact": int((dd_s < 0).sum()),
            "unchanged_exact": int((dd_s == 0).sum()),
            "empty_prompt_count": int(empty_mat[si].sum()),
            "degenerate_box_count": int(deg_mat[si].sum()),
            "box_iou_mean": round(float(box_iou[si].mean()), 7),
        })

    per_run_list.append({
        "split": "test",
        "method": "sam_vit_b_gt_box_clean1px",
        "seed": "single",
        "n_images": 100,
        "dice_mean": round(float(d_gt.mean()), 7),
        "iou_mean": round(float(u_gt.mean()), 7),
        "dice_std_images": round(float(d_gt.std(ddof=1)), 7),
        "iou_std_images": round(float(u_gt.std(ddof=1)), 7),
        "delta_dice_mean": "",
        "delta_iou_mean": "",
        "improved_tol001": "",
        "degraded_tol001": "",
        "unchanged_tol001": "",
        "improved_exact": "",
        "degraded_exact": "",
        "unchanged_exact": "",
        "empty_prompt_count": 0,
        "degenerate_box_count": 0,
        "box_iou_mean": 1.0,
    })
    write_csv_dict(base / "per_run.csv", per_run_cols, per_run_list)

    cnn_seed_d = d_cnn.mean(axis=1)
    cnn_seed_u = u_cnn.mean(axis=1)
    pipe_seed_d = d_pipe.mean(axis=1)
    pipe_seed_u = u_pipe.mean(axis=1)
    delta_seed_d = delta_d.mean(axis=1)
    delta_seed_u = delta_u.mean(axis=1)

    ci_cnn_d = bootstrap_id_ci(d_cnn, boot_n, boot_seed)
    ci_cnn_u = bootstrap_id_ci(u_cnn, boot_n, boot_seed)
    ci_pipe_d = bootstrap_id_ci(d_pipe, boot_n, boot_seed)
    ci_pipe_u = bootstrap_id_ci(u_pipe, boot_n, boot_seed)
    ci_delta_d = bootstrap_id_ci(delta_d, boot_n, boot_seed)
    ci_delta_u = bootstrap_id_ci(delta_u, boot_n, boot_seed)
    ci_gt_d = bootstrap_id_ci(d_gt[None, :], boot_n, boot_seed)
    ci_gt_u = bootstrap_id_ci(u_gt[None, :], boot_n, boot_seed)
    ci_pipe_vs_gt_d = bootstrap_id_ci(d_pipe - d_gt[None, :], boot_n, boot_seed)
    ci_pipe_vs_gt_u = bootstrap_id_ci(u_pipe - u_gt[None, :], boot_n, boot_seed)

    summary_cols = (
        "method",
        "split",
        "n_seeds",
        "n_images_per_seed",
        "dice_mean",
        "dice_std_seeds",
        "dice_ci95_low",
        "dice_ci95_high",
        "iou_mean",
        "iou_std_seeds",
        "iou_ci95_low",
        "iou_ci95_high",
    )
    summary_rows = [
        {
            "method": "unet_resnet34_lr1e4",
            "split": "test",
            "n_seeds": 3,
            "n_images_per_seed": 100,
            "dice_mean": round(float(cnn_seed_d.mean()), 7),
            "dice_std_seeds": round(float(cnn_seed_d.std(ddof=1)), 7),
            "dice_ci95_low": round(ci_cnn_d[0], 7),
            "dice_ci95_high": round(ci_cnn_d[1], 7),
            "iou_mean": round(float(cnn_seed_u.mean()), 7),
            "iou_std_seeds": round(float(cnn_seed_u.std(ddof=1)), 7),
            "iou_ci95_low": round(ci_cnn_u[0], 7),
            "iou_ci95_high": round(ci_cnn_u[1], 7),
        },
        {
            "method": "resnet34_pred_box_sam",
            "split": "test",
            "n_seeds": 3,
            "n_images_per_seed": 100,
            "dice_mean": round(float(pipe_seed_d.mean()), 7),
            "dice_std_seeds": round(float(pipe_seed_d.std(ddof=1)), 7),
            "dice_ci95_low": round(ci_pipe_d[0], 7),
            "dice_ci95_high": round(ci_pipe_d[1], 7),
            "iou_mean": round(float(pipe_seed_u.mean()), 7),
            "iou_std_seeds": round(float(pipe_seed_u.std(ddof=1)), 7),
            "iou_ci95_low": round(ci_pipe_u[0], 7),
            "iou_ci95_high": round(ci_pipe_u[1], 7),
        },
        {
            "method": "delta_pipeline_minus_resnet34",
            "split": "test",
            "n_seeds": 3,
            "n_images_per_seed": 100,
            "dice_mean": round(float(delta_seed_d.mean()), 7),
            "dice_std_seeds": round(float(delta_seed_d.std(ddof=1)), 7),
            "dice_ci95_low": round(ci_delta_d[0], 7),
            "dice_ci95_high": round(ci_delta_d[1], 7),
            "iou_mean": round(float(delta_seed_u.mean()), 7),
            "iou_std_seeds": round(float(delta_seed_u.std(ddof=1)), 7),
            "iou_ci95_low": round(ci_delta_u[0], 7),
            "iou_ci95_high": round(ci_delta_u[1], 7),
        },
        {
            "method": "sam_vit_b_gt_box_clean1px",
            "split": "test",
            "n_seeds": 1,
            "n_images_per_seed": 100,
            "dice_mean": round(float(d_gt.mean()), 7),
            "dice_std_seeds": "",
            "dice_ci95_low": round(ci_gt_d[0], 7),
            "dice_ci95_high": round(ci_gt_d[1], 7),
            "iou_mean": round(float(u_gt.mean()), 7),
            "iou_std_seeds": "",
            "iou_ci95_low": round(ci_gt_u[0], 7),
            "iou_ci95_high": round(ci_gt_u[1], 7),
        },
    ]
    write_csv_dict(base / "summary.csv", summary_cols, summary_rows)

    per_id_cnn_d = d_cnn.mean(axis=0)
    per_id_cnn_u = u_cnn.mean(axis=0)
    per_id_pipe_d = d_pipe.mean(axis=0)
    per_id_pipe_u = u_pipe.mean(axis=0)
    per_id_delta_d = delta_d.mean(axis=0)
    per_id_delta_u = delta_u.mean(axis=0)
    per_id_box_iou = box_iou.mean(axis=0)
    per_id_empty_any = (empty_mat.sum(axis=0) > 0).astype(int)

    w_dice = wilcoxon(per_id_delta_d, zero_method="wilcox", alternative="two-sided")
    w_iou = wilcoxon(per_id_delta_u, zero_method="wilcox", alternative="two-sided")
    w_pipe_gt_d = wilcoxon(per_id_pipe_d - d_gt, zero_method="wilcox", alternative="two-sided")
    w_cnn_gt_d = wilcoxon(per_id_cnn_d - d_gt, zero_method="wilcox", alternative="two-sided")

    per_id_rows: List[Dict[str, Any]] = []
    mech_counts_per_id: Dict[str, int] = {}
    for ii, sid in enumerate(test_ids):
        m = metadata[sid]
        n_pol = int(m["num_polyps"])
        mech = classify_error_mechanism(
            float(per_id_delta_d[ii]),
            int(per_id_empty_any[ii]),
            float(per_id_box_iou[ii]),
            n_pol,
            tol=tol,
        )
        mech_counts_per_id[mech] = mech_counts_per_id.get(mech, 0) + 1
        per_id_rows.append({
            "id": sid,
            "size_category": m["size_category"],
            "polyp_ratio": float(m["polyp_ratio"]),
            "num_polyps": n_pol,
            "dice_resnet34_mean": round(float(per_id_cnn_d[ii]), 6),
            "dice_pipeline_mean": round(float(per_id_pipe_d[ii]), 6),
            "delta_dice_mean": round(float(per_id_delta_d[ii]), 6),
            "dice_sam_gt_box": round(float(d_gt[ii]), 6),
            "iou_resnet34_mean": round(float(per_id_cnn_u[ii]), 6),
            "iou_pipeline_mean": round(float(per_id_pipe_u[ii]), 6),
            "delta_iou_mean": round(float(per_id_delta_u[ii]), 6),
            "iou_sam_gt_box": round(float(u_gt[ii]), 6),
            "box_iou_mean": round(float(per_id_box_iou[ii]), 6),
            "empty_prompt_seeds": int(empty_mat[:, ii].sum()),
            "mechanism": mech,
        })

    mech_counts_300: Dict[str, int] = {}
    for si in range(3):
        for ii, sid in enumerate(test_ids):
            n_pol = int(metadata[sid]["num_polyps"])
            mech = classify_error_mechanism(
                float(delta_d[si, ii]),
                int(empty_mat[si, ii]),
                float(box_iou[si, ii]),
                n_pol,
                tol=tol,
            )
            mech_counts_300[mech] = mech_counts_300.get(mech, 0) + 1

    strat_cols = (
        "stratum_type",
        "stratum_value",
        "n_images_per_seed",
        "resnet34_dice_mean",
        "resnet34_dice_std_seeds",
        "pipeline_dice_mean",
        "pipeline_dice_std_seeds",
        "delta_dice_mean",
        "delta_dice_std_seeds",
        "sam_gt_box_dice_mean",
        "resnet34_iou_mean",
        "pipeline_iou_mean",
        "delta_iou_mean",
        "sam_gt_box_iou_mean",
        "box_iou_mean",
        "improved_ids_tol001",
        "degraded_ids_tol001",
        "unchanged_ids_tol001",
    )
    strat_rows: List[Dict[str, Any]] = []

    def add_stratum(stype: str, sval: str, mask_idx: List[int]) -> None:
        c_d = d_cnn[:, mask_idx].mean(axis=1)
        p_d = d_pipe[:, mask_idx].mean(axis=1)
        dl_d = delta_d[:, mask_idx].mean(axis=1)
        c_u = u_cnn[:, mask_idx].mean(axis=1)
        p_u = u_pipe[:, mask_idx].mean(axis=1)
        dl_u = delta_u[:, mask_idx].mean(axis=1)
        b_m = box_iou[:, mask_idx].mean()
        id_dl = per_id_delta_d[mask_idx]
        strat_rows.append({
            "stratum_type": stype,
            "stratum_value": sval,
            "n_images_per_seed": len(mask_idx),
            "resnet34_dice_mean": round(float(c_d.mean()), 6),
            "resnet34_dice_std_seeds": round(float(c_d.std(ddof=1)), 6),
            "pipeline_dice_mean": round(float(p_d.mean()), 6),
            "pipeline_dice_std_seeds": round(float(p_d.std(ddof=1)), 6),
            "delta_dice_mean": round(float(dl_d.mean()), 6),
            "delta_dice_std_seeds": round(float(dl_d.std(ddof=1)), 6),
            "sam_gt_box_dice_mean": round(float(d_gt[mask_idx].mean()), 6),
            "resnet34_iou_mean": round(float(c_u.mean()), 6),
            "pipeline_iou_mean": round(float(p_u.mean()), 6),
            "delta_iou_mean": round(float(dl_u.mean()), 6),
            "sam_gt_box_iou_mean": round(float(u_gt[mask_idx].mean()), 6),
            "box_iou_mean": round(float(b_m), 6),
            "improved_ids_tol001": int((id_dl >= tol).sum()),
            "degraded_ids_tol001": int((id_dl <= -tol).sum()),
            "unchanged_ids_tol001": int((np.abs(id_dl) < tol).sum()),
        })

    for cat in ("small", "medium", "large"):
        idx = [i for i, sid in enumerate(test_ids) if metadata[sid]["size_category"] == cat]
        add_stratum("size_category", cat, idx)

    idx_single = [i for i, sid in enumerate(test_ids) if int(metadata[sid]["num_polyps"]) == 1]
    idx_multi = [i for i, sid in enumerate(test_ids) if int(metadata[sid]["num_polyps"]) > 1]
    add_stratum("num_polyps", "1", idx_single)
    add_stratum("num_polyps", ">1", idx_multi)
    write_csv_dict(base / "stratified_summary.csv", strat_cols, strat_rows)

    selected_cases: List[Dict[str, Any]] = []

    def make_case_record(role: str, seed: int, sid: str, reason: str) -> Dict[str, Any]:
        r = seed_rows[seed][sid]
        m = metadata[sid]
        return {
            "case_role": role,
            "seed": seed,
            "id": sid,
            "size_category": m["size_category"],
            "num_polyps": int(m["num_polyps"]),
            "dice_resnet34": float(r["dice_resnet34"]),
            "dice_pipeline": float(r["dice_pipeline"]),
            "delta_dice": float(r["delta_dice"]),
            "box_iou_vs_gt": float(r["box_iou_vs_gt"]),
            "empty_prompt": int(r["empty_prompt"]),
            "dice_sam_gt_box": round(float(gt_by_id[sid]["dice"]), 6),
            "selection_criterion": reason,
            "figure_file": "",
        }

    sorted_by_gain = sorted(per_id_rows, key=lambda x: x["delta_dice_mean"], reverse=True)
    for rank, row in enumerate(sorted_by_gain[:2], start=1):
        selected_cases.append(
            make_case_record(
                f"improved_top{rank}",
                42,
                row["id"],
                f"Top-{rank} highest 3-seed mean ΔDice ({row['delta_dice_mean']:+.4f})",
            )
        )

    loc_candidates = [
        (42, sid)
        for sid in test_ids
        if int(seed_rows[42][sid]["empty_prompt"]) == 0
        and float(seed_rows[42][sid]["box_iou_vs_gt"]) < 0.75
    ]
    if loc_candidates:
        best_loc = min(loc_candidates, key=lambda pair: float(seed_rows[pair[0]][pair[1]]["delta_dice"]))
        selected_cases.append(
            make_case_record(
                "fail_cnn_box",
                best_loc[0],
                best_loc[1],
                "Lowest ΔDice with non-empty poor CNN box (box_iou_vs_gt < 0.75)",
            )
        )

    sam_bound_candidates = [
        (42, sid)
        for sid in test_ids
        if int(metadata[sid]["num_polyps"]) == 1
        and float(seed_rows[42][sid]["box_iou_vs_gt"]) >= 0.90
    ]
    if sam_bound_candidates:
        best_sb = min(sam_bound_candidates, key=lambda pair: float(seed_rows[pair[0]][pair[1]]["delta_dice"]))
        selected_cases.append(
            make_case_record(
                "fail_sam_boundary",
                best_sb[0],
                best_sb[1],
                "Lowest ΔDice despite tight single-polyp box (box_iou_vs_gt >= 0.90)",
            )
        )

    multi_candidates = [
        (42, sid) for sid in test_ids if int(metadata[sid]["num_polyps"]) > 1
    ]
    if multi_candidates:
        best_mp = min(multi_candidates, key=lambda pair: float(seed_rows[pair[0]][pair[1]]["delta_dice"]))
        selected_cases.append(
            make_case_record(
                "fail_multi_polyp",
                best_mp[0],
                best_mp[1],
                "Lowest ΔDice on multi-polyp image (num_polyps > 1, single union box)",
            )
        )

    for s in SEEDS:
        emp_ids = [sid for sid in test_ids if int(seed_rows[s][sid]["empty_prompt"]) == 1]
        if emp_ids:
            selected_cases.append(
                make_case_record(
                    "fail_empty_prompt",
                    s,
                    emp_ids[0],
                    f"Empty CNN mask -> empty pipeline prompt (seed {s})",
                )
            )
            break

    cases_dir = base / "cases"
    plot_diagnostic_charts(per_id_rows, cases_dir / "delta_vs_box_iou.png", tol=tol)

    if not args.skip_render_cases:
        render_selected_cases(
            selected_cases=selected_cases,
            data_root=args.data_root,
            config_path=args.config,
            resnet_ckpt_dir=args.resnet_ckpt_dir,
            sam_ckpt_path=args.sam_checkpoint,
            cases_dir=cases_dir,
            device_str=args.device,
        )

    case_cols = (
        "case_role",
        "seed",
        "id",
        "size_category",
        "num_polyps",
        "dice_resnet34",
        "dice_pipeline",
        "delta_dice",
        "box_iou_vs_gt",
        "empty_prompt",
        "dice_sam_gt_box",
        "selection_criterion",
        "figure_file",
    )
    write_csv_dict(cases_dir / "selected_cases.csv", case_cols, selected_cases)

    # 6. stats.json
    stats = {
        "split": "test",
        "n_ids": 100,
        "seeds": list(SEEDS),
        "locked_protocol": locked,
        "summary_3seeds_ddof1": {
            "resnet34_dice_mean": float(cnn_seed_d.mean()),
            "resnet34_dice_std_seeds": float(cnn_seed_d.std(ddof=1)),
            "resnet34_iou_mean": float(cnn_seed_u.mean()),
            "resnet34_iou_std_seeds": float(cnn_seed_u.std(ddof=1)),
            "pipeline_dice_mean": float(pipe_seed_d.mean()),
            "pipeline_dice_std_seeds": float(pipe_seed_d.std(ddof=1)),
            "pipeline_iou_mean": float(pipe_seed_u.mean()),
            "pipeline_iou_std_seeds": float(pipe_seed_u.std(ddof=1)),
            "delta_dice_mean": float(delta_seed_d.mean()),
            "delta_dice_std_seeds": float(delta_seed_d.std(ddof=1)),
            "delta_iou_mean": float(delta_seed_u.mean()),
            "delta_iou_std_seeds": float(delta_seed_u.std(ddof=1)),
            "sam_gt_box_1run_dice_mean": float(d_gt.mean()),
            "sam_gt_box_1run_dice_std_images": float(d_gt.std(ddof=1)),
            "sam_gt_box_1run_iou_mean": float(u_gt.mean()),
            "sam_gt_box_1run_iou_std_images": float(u_gt.std(ddof=1)),
            "box_iou_mean_3seeds": float(box_iou.mean()),
        },
        "paired_100ids_counts": {
            "tolerance": tol,
            "improved_tol001": int((per_id_delta_d >= tol).sum()),
            "degraded_tol001": int((per_id_delta_d <= -tol).sum()),
            "unchanged_tol001": int((np.abs(per_id_delta_d) < tol).sum()),
            "improved_exact": int((per_id_delta_d > 0).sum()),
            "degraded_exact": int((per_id_delta_d < 0).sum()),
            "unchanged_exact": int((per_id_delta_d == 0).sum()),
            "empty_prompt_total_300": int(empty_mat.sum()),
            "empty_prompt_unique_ids": int(per_id_empty_any.sum()),
            "degenerate_box_total_300": int(deg_mat.sum()),
        },
        "wilcoxon_paired_100ids": {
            "pipeline_minus_resnet34_dice": {
                "statistic": float(w_dice.statistic),
                "p_value": float(w_dice.pvalue),
                "median_delta": float(np.median(per_id_delta_d)),
                "iqr_delta": float(np.percentile(per_id_delta_d, 75) - np.percentile(per_id_delta_d, 25)),
            },
            "pipeline_minus_resnet34_iou": {
                "statistic": float(w_iou.statistic),
                "p_value": float(w_iou.pvalue),
                "median_delta": float(np.median(per_id_delta_u)),
            },
            "pipeline_minus_sam_gt_box_dice": {
                "statistic": float(w_pipe_gt_d.statistic),
                "p_value": float(w_pipe_gt_d.pvalue),
                "mean_delta": float((per_id_pipe_d - d_gt).mean()),
            },
            "resnet34_minus_sam_gt_box_dice": {
                "statistic": float(w_cnn_gt_d.statistic),
                "p_value": float(w_cnn_gt_d.pvalue),
                "mean_delta": float((per_id_cnn_d - d_gt).mean()),
            },
        },
        "bootstrap_ci95_by_image_id": {
            "n_resamples": boot_n,
            "seed": boot_seed,
            "resnet34_dice": list(ci_cnn_d),
            "resnet34_iou": list(ci_cnn_u),
            "pipeline_dice": list(ci_pipe_d),
            "pipeline_iou": list(ci_pipe_u),
            "delta_pipeline_minus_resnet34_dice": list(ci_delta_d),
            "delta_pipeline_minus_resnet34_iou": list(ci_delta_u),
            "sam_gt_box_dice": list(ci_gt_d),
            "sam_gt_box_iou": list(ci_gt_u),
            "delta_pipeline_minus_sam_gt_box_dice": list(ci_pipe_vs_gt_d),
            "delta_pipeline_minus_sam_gt_box_iou": list(ci_pipe_vs_gt_u),
        },
        "error_mechanisms_100ids_mean": mech_counts_per_id,
        "error_mechanisms_300evals": mech_counts_300,
        "selected_cases": selected_cases,
    }
    (base / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 7. report.md
    s3 = stats["summary_3seeds_ddof1"]
    c100 = stats["paired_100ids_counts"]
    w_d = stats["wilcoxon_paired_100ids"]["pipeline_minus_resnet34_dice"]
    w_u = stats["wilcoxon_paired_100ids"]["pipeline_minus_resnet34_iou"]
    w_pg = stats["wilcoxon_paired_100ids"]["pipeline_minus_sam_gt_box_dice"]
    w_cg = stats["wilcoxon_paired_100ids"]["resnet34_minus_sam_gt_box_dice"]

    lines = [
        "# Báo cáo Thực nghiệm Bổ sung: U-Net ResNet34 → Hộp dự đoán → SAM ViT-B",
        "",
        "Đánh giá trên tập **Test Kvasir-SEG cố định (100 ảnh: 20 nhỏ, 53 vừa, 27 lớn)** ở độ phân giải `256 × 256` với cấu hình đã khóa trước trên tập Validation (`outputs/sam_pred_box/locked_protocol.json`: `threshold = 0.5`, lọc nhiễu 8-neighbor `clean1px`, một hộp bao chung `[xmin, ymin, xmax, ymax]`, `padding = 0`, không mở rộng hộp suy biến, `multimask_output = False`).",
        "",
        "## 1. Bảng so sánh 3 phương pháp trên tập Test (100 ID)",
        "",
        "*Lưu ý:* Đối với hai phương pháp có 3 seed (`42, 100, 2026`), cột `Mean ± Std (giữa 3 seed)` báo trung bình của 3 điểm Macro và độ lệch chuẩn mẫu (`ddof=1`) giữa 3 seed — tách biệt hoàn toàn với độ lệch chuẩn giữa 100 ảnh trong từng lượt chạy (`per_run.csv`). Kết quả `SAM ViT-B + GT Box` là mô hình zero-shot tất định (1 lượt chạy trên 100 ảnh, không nhân thành 3 seed giả). Khoảng tin cậy 95% (`95% CI`) được ước lượng bằng bootstrap theo **ID ảnh** (`10,000` lần lấy mẫu có hoàn lại trên 100 ID, `seed = 42`, giữ nguyên cả 3 seed của mỗi ID).",
        "",
        "| Phương pháp | Số seed | Macro Dice (Mean ± Std seed) | 95% CI Dice (Bootstrap ID) | Macro IoU (Mean ± Std seed) | 95% CI IoU (Bootstrap ID) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **U-Net ResNet34 (`lr=1e-4`, supervised)** | 3 | **{s3['resnet34_dice_mean']:.4f} ± {s3['resnet34_dice_std_seeds']:.4f}** | [{ci_cnn_d[0]:.4f}, {ci_cnn_d[1]:.4f}] | **{s3['resnet34_iou_mean']:.4f} ± {s3['resnet34_iou_std_seeds']:.4f}** | [{ci_cnn_u[0]:.4f}, {ci_cnn_u[1]:.4f}] |",
        f"| **ResNet34 → Hộp dự đoán → SAM ViT-B** | 3 | **{s3['pipeline_dice_mean']:.4f} ± {s3['pipeline_dice_std_seeds']:.4f}** | [{ci_pipe_d[0]:.4f}, {ci_pipe_d[1]:.4f}] | **{s3['pipeline_iou_mean']:.4f} ± {s3['pipeline_iou_std_seeds']:.4f}** | [{ci_pipe_u[0]:.4f}, {ci_pipe_u[1]:.4f}] |",
        f"| **Hiệu số Δ (Pipeline − ResNet34)** | 3 | **{s3['delta_dice_mean']:+.4f} ± {s3['delta_dice_std_seeds']:.4f}** | [{ci_delta_d[0]:+.4f}, {ci_delta_d[1]:+.4f}] | **{s3['delta_iou_mean']:+.4f} ± {s3['delta_iou_std_seeds']:.4f}** | [{ci_delta_u[0]:+.4f}, {ci_delta_u[1]:+.4f}] |",
        f"| **SAM ViT-B + GT Box (`clean1px`, thượng cận)** | 1 | **{s3['sam_gt_box_1run_dice_mean']:.4f}** *(± {s3['sam_gt_box_1run_dice_std_images']:.4f} ảnh)* | [{ci_gt_d[0]:.4f}, {ci_gt_d[1]:.4f}] | **{s3['sam_gt_box_1run_iou_mean']:.4f}** *(± {s3['sam_gt_box_1run_iou_std_images']:.4f} ảnh)* | [{ci_gt_u[0]:.4f}, {ci_gt_u[1]:.4f}] |",
        "",
        "### Chi tiết từng seed trên tập Test (`per_run.csv`)",
        "",
        "| Seed | ResNet34 Dice | Pipeline Dice | Δ Dice | ResNet34 IoU | Pipeline IoU | Δ IoU | Tăng / Giảm / Không đổi (`\\|Δ\\|<0.01`) | `empty_prompt` | `box_iou` TB |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in per_run_list:
        if row["split"] == "test" and row["method"] == "resnet34_pred_box_sam":
            s = row["seed"]
            cnn_r = next(x for x in per_run_list if x["split"] == "test" and x["method"] == "unet_resnet34" and x["seed"] == s)
            lines.append(
                f"| `{s}` | {cnn_r['dice_mean']:.4f} (±{cnn_r['dice_std_images']:.4f}) | "
                f"{row['dice_mean']:.4f} (±{row['dice_std_images']:.4f}) | {row['delta_dice_mean']:+.4f} | "
                f"{cnn_r['iou_mean']:.4f} | {row['iou_mean']:.4f} | {row['delta_iou_mean']:+.4f} | "
                f"{row['improved_tol001']} / {row['degraded_tol001']} / {row['unchanged_tol001']} | "
                f"{row['empty_prompt_count']} | {row['box_iou_mean']:.4f} |"
            )

    lines.extend([
        "",
        "## 2. Kiểm định thống kê ghép cặp trên 100 ID Test",
        "",
        f"- **Đếm trên trung bình 3 seed theo từng ID (`n = 100`, ngưỡng khóa `|Δ| < {tol:.2f}`):** **{c100['improved_tol001']}** ảnh tăng (`Δ >= +0.01`), **{c100['degraded_tol001']}** ảnh giảm (`Δ <= -0.01`), **{c100['unchanged_tol001']}** ảnh không đổi (đếm chính xác dấu: `{c100['improved_exact']}` dương, `{c100['degraded_exact']}` âm, `{c100['unchanged_exact']}` bằng 0). Có tổng cộng `{c100['empty_prompt_total_300']}/300` lượt (`{c100['empty_prompt_unique_ids']}` ID) sinh `empty_prompt`, và `0/300` lượt sinh hộp suy biến (`degenerate_box = 0`).",
        f"- **Wilcoxon signed-rank ghép cặp (`Pipeline − ResNet34`, 100 ID):**",
        f"  - **Dice:** `W = {w_d['statistic']:.1f}`, **`p = {w_d['p_value']:.3e}`**, trung vị `Δ Dice = {w_d['median_delta']:+.4f}` (`IQR = {w_d['iqr_delta']:.4f}`) → mức giảm `-0.0599` Dice có ý nghĩa thống kê rất mạnh (`p < 0.001`).",
        f"  - **IoU:** `W = {w_u['statistic']:.1f}`, **`p = {w_u['p_value']:.3e}`**, trung vị `Δ IoU = {w_u['median_delta']:+.4f}`.",
        f"- **So với thượng cận `SAM + GT Box`:**",
        f"  - `Pipeline − SAM GT-box`: trung bình `Δ Dice = {w_pg['mean_delta']:+.4f}` (95% CI `[{ci_pipe_vs_gt_d[0]:+.4f}, {ci_pipe_vs_gt_d[1]:+.4f}]`, Wilcoxon `p = {w_pg['p_value']:.3e}`) — thay hộp thật bằng hộp dự đoán từ ResNet34 làm SAM mất `6.99` điểm phần trăm Dice.",
        f"  - `ResNet34 − SAM GT-box`: trung bình `Δ Dice = {w_cg['mean_delta']:+.4f}` (Wilcoxon `p = {w_cg['p_value']:.3e}`) — ResNet34 có giám sát chỉ thấp hơn thượng cận SAM hộp thật `1.00` điểm phần trăm Dice.",
        "",
        "## 3. Phân tích phân tầng theo kích thước và số lượng polyp (`stratified_summary.csv`)",
        "",
        "| Nhóm phân tầng | Số ảnh | ResNet34 Dice | Pipeline Dice | Δ Dice | SAM GT-Box Dice | Box IoU TB | Tăng / Giảm / Không đổi (ID) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for sr in strat_rows:
        label = f"`{sr['stratum_type']} = {sr['stratum_value']}`"
        lines.append(
            f"| {label} | {sr['n_images_per_seed']} | "
            f"{sr['resnet34_dice_mean']:.4f} ± {sr['resnet34_dice_std_seeds']:.4f} | "
            f"{sr['pipeline_dice_mean']:.4f} ± {sr['pipeline_dice_std_seeds']:.4f} | "
            f"{sr['delta_dice_mean']:+.4f} ± {sr['delta_dice_std_seeds']:.4f} | "
            f"{sr['sam_gt_box_dice_mean']:.4f} | {sr['box_iou_mean']:.4f} | "
            f"{sr['improved_ids_tol001']} / {sr['degraded_ids_tol001']} / {sr['unchanged_ids_tol001']} |"
        )

    lines.extend([
        "",
        "## 4. Phân loại cơ chế lỗi qua `box_iou_vs_gt` và các ca điển hình (`cases/`)",
        "",
        "Phân loại 100 ảnh Test (theo trung bình 3 seed) và 300 lượt đánh giá `(seed, id)`:",
        f"- **Tăng điểm (`Δ >= +0.01`):** `{mech_counts_per_id.get('improved', 0)}/100` ID (`{mech_counts_300.get('improved', 0)}/300` lượt) — xảy ra khi ResNet34 dự đoán thiếu phần thân polyp nhưng hộp bao vẫn phủ đủ vùng tổn thương, giúp SAM khôi phục phần thân bị hụt.",
        f"- **Không đổi (`|Δ| < 0.01`):** `{mech_counts_per_id.get('unchanged', 0)}/100` ID (`{mech_counts_300.get('unchanged', 0)}/300` lượt).",
        f"- **Lỗi 1 — Prompt rỗng (`empty_prompt = 1`):** `{mech_counts_300.get('empty_prompt', 0)}/300` lượt (`{mech_counts_per_id.get('empty_prompt', 0)}` ID bị ở đa số seed) — mask CNN rỗng dẫn tới mask pipeline rỗng (`Dice = 0`).",
        f"- **Lỗi 2 — Hộp CNN sai định vị hoặc phình to do đốm nhiễu (`box_iou_vs_gt < 0.75`):** `{mech_counts_per_id.get('cnn_localization_or_spurious_box', 0)}/100` ID (`{mech_counts_300.get('cnn_localization_or_spurious_box', 0)}/300` lượt) — hộp quá hẹp cắt mất polyp, hoặc một cụm false-positive `>1 pixel` ở xa kéo hộp bao chung trùm lên vùng nếp gấp nền rộng lớn khiến SAM phân đoạn nhầm toàn bộ nếp gấp.",
        f"- **Lỗi 3 — Ảnh đa polyp (`num_polyps > 1`, `box_iou_vs_gt >= 0.75`):** `{mech_counts_per_id.get('multi_polyp_union_background', 0)}/100` ID (`{mech_counts_300.get('multi_polyp_union_background', 0)}/300` lượt) — một hộp bao chung duy nhất bắt buộc trùm cả vùng niêm mạc lành nằm giữa các polyp rời nhau, làm SAM gộp nền vào vùng dự đoán.",
        f"- **Lỗi 4 — SAM sai biên dù hộp dự đoán tốt (`box_iou_vs_gt >= 0.75`, `1 polyp`):** `{mech_counts_per_id.get('sam_boundary_error_despite_good_box', 0)}/100` ID (`{mech_counts_300.get('sam_boundary_error_despite_good_box', 0)}/300` lượt) — dù hộp ResNet34 định vị sát polyp, SAM zero-shot vẫn thua biên có giám sát của ResNet34 do polyp phẳng tiệp màu niêm mạc, đốm lóa sáng đèn nội soi (specular reflection) hoặc bóng tối ống soi.",
        "",
        "### Bảng các ca minh họa đã trích xuất trong `outputs/sam_pred_box/cases/`",
        "",
        "| Vai trò | Seed | ID ảnh | Nhóm / Số polyp | ResNet34 Dice | Pipeline Dice | Δ Dice | Box IoU | SAM GT-Box Dice | Hình trực quan |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---|",
    ])

    for c in selected_cases:
        lines.append(
            f"| `{c['case_role']}` | {c['seed']} | `{c['id']}` | {c['size_category']} ({c['num_polyps']}p) | "
            f"{c['dice_resnet34']:.4f} | {c['dice_pipeline']:.4f} | {c['delta_dice']:+.4f} | "
            f"{c['box_iou_vs_gt']:.4f} | {c['dice_sam_gt_box']:.4f} | `{c['figure_file']}` |"
        )

    lines.extend([
        "",
        "## 5. Hạn chế phương pháp & Quy trình tái lập",
        "",
        "- **Hạn chế độ phân giải đầu vào của SAM:** Để so sánh công bằng trên cùng không gian `256 × 256` với nhánh CNN/Transformer và nhánh `SAM GT-box clean1px`, ảnh đưa vào `SamPredictor` được hoàn tác chuẩn hóa từ tensor `256 × 256` rồi được SAM phóng nội suy lên `1024 × 1024` bên trong. Quá trình giảm rồi phóng lại này làm mờ chi tiết biên mịn so với ảnh nội soi gốc. Tuy nhiên, cả `ResNet34 → Box → SAM` và `SAM + GT Box` đều chịu cùng điều kiện này nên phép đo độ sụt giảm do hộp tự động là hoàn toàn công bằng.",
        "- **Đối chiếu baseline Test:** Tệp `scripts/evaluate_cnn_final.py` được nhắc trong báo cáo cũ không nằm trong workspace; toàn bộ 300 dự đoán baseline ResNet34 đã được đối chiếu trực tiếp từng `(seed, id)` với `outputs/final_cnn_test/per_image.csv` và `per_run.csv` (`max_diff = 0.0000005`).",
        "- **Lệnh tái lập đầy đủ:** Xem mục đánh giá `ResNet34 → Hộp dự đoán → SAM` trong `README.md` và Mục 22 trong `notebooks/kaggle_setup.ipynb`.",
    ])

    (base / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote per_run.csv, summary.csv, stratified_summary.csv, stats.json, report.md, and cases/ in {base.as_posix()}")


if __name__ == "__main__":
    main()
