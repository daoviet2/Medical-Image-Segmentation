import argparse
import csv
import json
import math
import os
import sys
import tempfile
import time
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
from scipy.stats import wilcoxon
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.kvasir import KvasirSegDataset
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.metrics import clinical_metrics_per_sample, dice_iou_per_sample

TTA_TRANSFORMS: Dict[str, List[Tuple[int, bool]]] = {
    "none": [(0, False)],
    "hflip": [(0, False), (0, True)],
    "4way": [(0, False), (0, True), (2, True), (2, False)],
    "d4": [(k, f) for k in range(4) for f in (False, True)],
}

PER_IMAGE_COLS = [
    "run_name",
    "id",
    "dice",
    "iou",
    "size_category",
    "polyp_ratio",
    "num_polyps",
    "precision",
    "recall",
    "hd95",
    "boundary_f1",
]


def _parse_seeds(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _mean_sample_std(vals: Sequence[float]) -> Tuple[float, float]:
    clean = [float(v) for v in vals if not math.isnan(float(v))]
    if not clean:
        return float("nan"), float("nan")
    m = sum(clean) / len(clean)
    if len(clean) == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in clean) / (len(clean) - 1)
    return m, math.sqrt(var)


def _bootstrap_ci(diffs: np.ndarray, n_resamples: int = 5000, seed: int = 42) -> Tuple[float, float]:
    if diffs.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    means = diffs[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _resolve_checkpoint(
    ckpt_dir: Path,
    model_name: str,
    seed: int,
    image_size: int,
    variant: str,
) -> Path:
    suffix = f"_{variant.strip().lstrip('_')}" if variant.strip() else ""
    run_name = f"{model_name}_bce_dice_s{seed}_{image_size}{suffix}"
    path = ckpt_dir / run_name / "best.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {path}")
    return path


def _load_model_from_ckpt(ckpt_path: Path, fallback_model_name: str, device: torch.device) -> torch.nn.Module:
    cp = load_checkpoint(str(ckpt_path), device=device)
    cfg = cp.get("config")
    if not cfg:
        cfg = load_config("configs/base.yaml")
        cfg["model"]["name"] = fallback_model_name
        cfg["model"]["encoder_pretrained"] = False
    else:
        cfg = dict(cfg)
        cfg["model"] = dict(cfg.get("model", {}))
        cfg["model"]["encoder_pretrained"] = False
    model = build_model(cfg).to(device)
    load_checkpoint(str(ckpt_path), model=model, device=device)
    model.eval()
    return model


def _apply_tta_forward(x: torch.Tensor, k_rot: int, hflip: bool) -> torch.Tensor:
    out = torch.rot90(x, k=k_rot, dims=(-2, -1)) if k_rot != 0 else x
    if hflip:
        out = torch.flip(out, dims=(-1,))
    return out


def _apply_tta_inverse(p: torch.Tensor, k_rot: int, hflip: bool) -> torch.Tensor:
    out = torch.flip(p, dims=(-1,)) if hflip else p
    if k_rot != 0:
        out = torch.rot90(out, k=-k_rot, dims=(-2, -1))
    return out


@torch.inference_mode()
def infer_probability_cache(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta_mode: str,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    ops = TTA_TRANSFORMS[tta_mode]
    probs_no_tta: List[torch.Tensor] = []
    probs_tta: List[torch.Tensor] = []
    t_no_tta = 0.0
    t_tta = 0.0
    n_samples = 0

    for batch in loader:
        images = batch["image"].to(device)
        n_samples += images.size(0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p0 = torch.sigmoid(model(images).float())
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_no_tta += time.perf_counter() - t0
        probs_no_tta.append(p0.squeeze(1).cpu())

        if tta_mode == "none":
            probs_tta.append(p0.squeeze(1).cpu())
            t_tta += time.perf_counter() - t0
            continue

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        acc = torch.zeros_like(p0)
        for k_rot, hflip in ops:
            x_aug = _apply_tta_forward(images, k_rot, hflip)
            p_aug = torch.sigmoid(model(x_aug).float())
            acc += _apply_tta_inverse(p_aug, k_rot, hflip)
        acc /= float(len(ops))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_tta += time.perf_counter() - t1
        probs_tta.append(acc.squeeze(1).cpu())

    ms_no_tta = (t_no_tta * 1000.0) / max(1, n_samples)
    ms_tta = (t_tta * 1000.0) / max(1, n_samples)
    return torch.cat(probs_no_tta, dim=0), torch.cat(probs_tta, dim=0), ms_no_tta, ms_tta


def _load_split_gt(
    split: str,
    data_root: str,
    split_dir: str,
    image_size: int,
    batch_size: int,
) -> Tuple[DataLoader, torch.Tensor, List[str], List[Dict[str, Any]]]:
    dataset = KvasirSegDataset(
        split=split,
        data_root=data_root,
        split_dir=split_dir,
        image_size=image_size,
        use_augmentation=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, drop_last=False)

    meta_lookup: Dict[str, Dict[str, str]] = {}
    meta_path = Path(split_dir) / "metadata.csv"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8-sig", newline="") as f:
            meta_lookup = {r["id"]: r for r in csv.DictReader(f)}

    gt_masks: List[torch.Tensor] = []
    ids: List[str] = []
    metas: List[Dict[str, Any]] = []
    for batch in loader:
        gt_masks.append(batch["mask"].squeeze(1).cpu())
        for sid in batch["id"]:
            ids.append(sid)
            m = meta_lookup.get(sid, {})
            metas.append({
                "size_category": m.get("size_category", "unknown"),
                "polyp_ratio": float(m.get("polyp_ratio") or 0.0),
                "num_polyps": int(float(m.get("num_polyps") or 1)),
            })

    return loader, torch.cat(gt_masks, dim=0), ids, metas


def _eval_probs_fast(probs: torch.Tensor, gt_masks: torch.Tensor, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    logits = torch.logit(probs.clamp(1e-6, 1.0 - 1e-6))
    dices, ious = dice_iou_per_sample(logits, gt_masks, threshold=threshold)
    return dices.numpy(), ious.numpy()


def _eval_probs_full(
    probs: torch.Tensor,
    gt_masks: torch.Tensor,
    threshold: float,
    boundary_tol: int,
) -> List[Dict[str, float]]:
    logits = torch.logit(probs.clamp(1e-6, 1.0 - 1e-6))
    dices, ious = dice_iou_per_sample(logits, gt_masks, threshold=threshold)
    clins = clinical_metrics_per_sample(logits, gt_masks, threshold=threshold, boundary_tol=boundary_tol)
    out: List[Dict[str, float]] = []
    for d, u, c in zip(dices.tolist(), ious.tolist(), clins):
        out.append({"dice": d, "iou": u, **c})
    return out


def _segformer_display_name(model_name: str) -> str:
    low = model_name.strip().lower()
    if "hr_edge" in low:
        return "SegFormer-B2-HR-Edge"
    if "b2" in low:
        return "SegFormer-B2"
    return model_name


def tune_on_validation(
    val_cache: Dict[int, Dict[str, Any]],
    gt_val: torch.Tensor,
    out_dir: Path,
    segformer_label: str = "SegFormer-B2",
) -> Dict[str, Any]:
    weights = [round(0.1 * i, 1) for i in range(11)]
    taus = [round(0.35 + 0.05 * i, 2) for i in range(7)]

    grid_rows: List[Dict[str, Any]] = []
    best_no_tta = {"mean_dice": -1.0, "weight": 0.5, "threshold": 0.5}
    best_tta = {"mean_dice": -1.0, "weight": 0.5, "threshold": 0.5}

    for mode_key, res_k, seg_k in (
        ("no_tta", "res_no_tta", "seg_no_tta"),
        ("tta", "res_tta", "seg_tta"),
    ):
        for w in weights:
            for tau in taus:
                seed_dices = []
                seed_ious = []
                for seed, entry in val_cache.items():
                    p_ens = w * entry[seg_k] + (1.0 - w) * entry[res_k]
                    d_arr, i_arr = _eval_probs_fast(p_ens, gt_val, threshold=tau)
                    seed_dices.append(float(d_arr.mean()))
                    seed_ious.append(float(i_arr.mean()))
                dm, ds = _mean_sample_std(seed_dices)
                im, ist = _mean_sample_std(seed_ious)
                grid_rows.append({
                    "mode": mode_key,
                    "weight_segformer": w,
                    "threshold": tau,
                    "val_dice_mean": round(dm, 5),
                    "val_dice_std": round(ds, 5),
                    "val_iou_mean": round(im, 5),
                    "val_iou_std": round(ist, 5),
                })
                target = best_no_tta if mode_key == "no_tta" else best_tta
                if dm > target["mean_dice"]:
                    target.update({"mean_dice": round(dm, 5), "weight": w, "threshold": tau})

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(out_dir / "ensemble_val_grid.csv", index=False, encoding="utf-8")

    best_payload = {"no_tta": best_no_tta, "tta": best_tta}
    (out_dir / "ensemble_best_params.json").write_text(
        json.dumps(best_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for mode_key, label, color, best_info in (
        ("no_tta", "Ensemble (No TTA)", "#2563EB", best_no_tta),
        ("tta", "Ensemble (+ TTA)", "#EA580C", best_tta),
    ):
        sub = grid_df[(grid_df["mode"] == mode_key) & (grid_df["threshold"] == best_info["threshold"])]
        ax.plot(
            sub["weight_segformer"],
            sub["val_dice_mean"],
            "o-",
            color=color,
            linewidth=2.0,
            label=f"{label} (τ*={best_info['threshold']}, w*={best_info['weight']})",
        )
    ax.set_xlabel(f"Trọng số {segformer_label} (w)  [0 = chỉ ResNet34, 1 = chỉ {segformer_label}]", fontsize=10, fontweight="bold")
    ax.set_ylabel(f"Validation Macro Dice (mean {len(val_cache)} seeds)", fontsize=10, fontweight="bold")
    ax.set_title(f"Quét trọng số hợp nhất CNN + {segformer_label} trên Validation", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_ensemble_weight_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return best_payload


def evaluate_test_strategies(
    test_cache: Dict[int, Dict[str, Any]],
    gt_test: torch.Tensor,
    ids: List[str],
    metas: List[Dict[str, Any]],
    best_params: Dict[str, Any],
    boundary_tol: int,
    out_dir: Path,
    segformer_label: str = "SegFormer-B2",
) -> None:
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    w_no = float(best_params["no_tta"]["weight"])
    t_no = float(best_params["no_tta"]["threshold"])
    w_tta = float(best_params["tta"]["weight"])
    t_tta = float(best_params["tta"]["threshold"])

    seeds = sorted(test_cache.keys())
    strategies = [
        ("resnet34_single", "U-Net ResNet34 (Single)", 0.0, 0.5, False),
        ("segformer_single", f"{segformer_label} (Single)", 1.0, 0.5, False),
        ("resnet34_tta", "U-Net ResNet34 (+ TTA)", 0.0, 0.5, True),
        ("segformer_tta", f"{segformer_label} (+ TTA)", 1.0, 0.5, True),
        ("ensemble_default_0.5", "Ensemble (w=0.5, τ=0.5)", 0.5, 0.5, False),
        ("ensemble_tuned", f"Ensemble Tuned (w={w_no}, τ={t_no})", w_no, t_no, False),
        ("ensemble_tuned_tta", f"Ensemble Tuned + TTA (w={w_tta}, τ={t_tta})", w_tta, t_tta, True),
    ]

    summary_rows: List[Dict[str, Any]] = []
    per_seed_records: Dict[str, Dict[int, List[Dict[str, float]]]] = {s[0]: {} for s in strategies}

    for key, label, w, tau, use_tta in strategies:
        res_k = "res_tta" if use_tta else "res_no_tta"
        seg_k = "seg_tta" if use_tta else "seg_no_tta"
        seed_metrics: Dict[str, List[float]] = {m: [] for m in ("dice", "iou", "precision", "recall", "boundary_f1", "hd95")}
        n_empty_total = 0
        latencies = []

        for seed in seeds:
            entry = test_cache[seed]
            probs = w * entry[seg_k] + (1.0 - w) * entry[res_k]
            if w == 0.0:
                lat = entry["res_tta_ms"] if use_tta else entry["res_ms"]
            elif w == 1.0:
                lat = entry["seg_tta_ms"] if use_tta else entry["seg_ms"]
            else:
                lat = (entry["res_tta_ms"] + entry["seg_tta_ms"]) if use_tta else (entry["res_ms"] + entry["seg_ms"])
            latencies.append(lat)

            recs = _eval_probs_full(probs, gt_test, threshold=tau, boundary_tol=boundary_tol)
            per_seed_records[key][seed] = recs

            csv_rows = []
            for sid, meta, r in zip(ids, metas, recs):
                csv_rows.append({
                    "run_name": f"{key}_s{seed}",
                    "id": sid,
                    "dice": round(r["dice"], 4),
                    "iou": round(r["iou"], 4),
                    "size_category": meta["size_category"],
                    "polyp_ratio": round(meta["polyp_ratio"], 6),
                    "num_polyps": meta["num_polyps"],
                    "precision": round(r["precision"], 4),
                    "recall": round(r["recall"], 4),
                    "hd95": "" if math.isnan(r["hd95"]) else round(r["hd95"], 4),
                    "boundary_f1": round(r["boundary_f1"], 4),
                })

            with (pred_dir / f"{key}_s{seed}_test_per_image.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=PER_IMAGE_COLS)
                writer.writeheader()
                writer.writerows(csv_rows)

            for m in ("dice", "iou", "precision", "recall", "boundary_f1"):
                seed_metrics[m].append(float(np.mean([r[m] for r in recs])))
            hd_v = [r["hd95"] for r in recs if not math.isnan(r["hd95"])]
            n_empty_total += sum(1 for r in recs if math.isnan(r["hd95"]))
            if hd_v:
                seed_metrics["hd95"].append(float(np.mean(hd_v)))

        row_sum: Dict[str, Any] = {
            "strategy": key,
            "display_name": label,
            "n_seeds": len(seeds),
            "latency_ms_per_img": round(float(np.mean(latencies)), 2),
            "n_empty_pred_total": n_empty_total,
        }
        for m in ("dice", "iou", "precision", "recall", "boundary_f1", "hd95"):
            mean_v, std_v = _mean_sample_std(seed_metrics[m])
            digits = 2 if m == "hd95" else 4
            row_sum[f"{m}_mean"] = round(mean_v, digits) if not math.isnan(mean_v) else float("nan")
            row_sum[f"{m}_std"] = round(std_v, digits) if not math.isnan(std_v) else float("nan")
            row_sum[f"{m}_fmt"] = f"{mean_v:.{digits}f} ± {std_v:.{digits}f}" if not math.isnan(mean_v) else "NaN"
        summary_rows.append(row_sum)

    oracle_metrics: Dict[str, List[float]] = {m: [] for m in ("dice", "iou", "precision", "recall", "boundary_f1", "hd95")}
    oracle_empty = 0
    for seed in seeds:
        r_res = per_seed_records["resnet34_single"][seed]
        r_seg = per_seed_records["segformer_single"][seed]
        chosen = [a if a["dice"] >= b["dice"] else b for a, b in zip(r_res, r_seg)]
        for m in ("dice", "iou", "precision", "recall", "boundary_f1"):
            oracle_metrics[m].append(float(np.mean([r[m] for r in chosen])))
        hd_v = [r["hd95"] for r in chosen if not math.isnan(r["hd95"])]
        oracle_empty += sum(1 for r in chosen if math.isnan(r["hd95"]))
        if hd_v:
            oracle_metrics["hd95"].append(float(np.mean(hd_v)))

    oracle_row: Dict[str, Any] = {
        "strategy": "oracle_single",
        "display_name": "Oracle Upper Bound (max per-image CNN/ViT)",
        "n_seeds": len(seeds),
        "latency_ms_per_img": float("nan"),
        "n_empty_pred_total": oracle_empty,
    }
    for m in ("dice", "iou", "precision", "recall", "boundary_f1", "hd95"):
        mean_v, std_v = _mean_sample_std(oracle_metrics[m])
        digits = 2 if m == "hd95" else 4
        oracle_row[f"{m}_mean"] = round(mean_v, digits) if not math.isnan(mean_v) else float("nan")
        oracle_row[f"{m}_std"] = round(std_v, digits) if not math.isnan(std_v) else float("nan")
        oracle_row[f"{m}_fmt"] = f"{mean_v:.{digits}f} ± {std_v:.{digits}f}" if not math.isnan(mean_v) else "NaN"
    summary_rows.append(oracle_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "ensemble_tta_summary.csv", index=False, encoding="utf-8")

    single_cands = [r for r in summary_rows if r["strategy"] in ("resnet34_single", "segformer_single")]
    best_single = max(single_cands, key=lambda r: float(r["dice_mean"]))["strategy"]

    wil_rows: List[Dict[str, Any]] = []
    for metric in ("dice", "iou", "precision", "recall", "boundary_f1", "hd95"):
        a_imgs = []
        b_imgs = []
        for idx in range(len(ids)):
            a_vals = [per_seed_records["ensemble_tuned_tta"][s][idx][metric] for s in seeds]
            b_vals = [per_seed_records[best_single][s][idx][metric] for s in seeds]
            a_fin = [v for v in a_vals if not math.isnan(v)]
            b_fin = [v for v in b_vals if not math.isnan(v)]
            if a_fin and b_fin:
                a_imgs.append(float(np.mean(a_fin)))
                b_imgs.append(float(np.mean(b_fin)))
        a_arr = np.array(a_imgs, dtype=float)
        b_arr = np.array(b_imgs, dtype=float)
        diffs = a_arr - b_arr
        ci_lo, ci_hi = _bootstrap_ci(diffs)
        if diffs.size >= 2 and np.any(np.abs(diffs) > 1e-12):
            try:
                stat, pval = wilcoxon(a_arr, b_arr)
                stat_f, pval_f = float(stat), float(pval)
            except ValueError:
                stat_f, pval_f = float("nan"), 1.0
        else:
            stat_f, pval_f = 0.0, 1.0
        wil_rows.append({
            "comparison": f"ensemble_tuned_tta vs {best_single}",
            "metric": metric,
            "n_images": int(diffs.size),
            "mean_diff": round(float(np.mean(diffs)), 4) if diffs.size else float("nan"),
            "ci95_low": round(ci_lo, 4) if not math.isnan(ci_lo) else float("nan"),
            "ci95_high": round(ci_hi, 4) if not math.isnan(ci_hi) else float("nan"),
            "wilcoxon_stat": round(stat_f, 2) if not math.isnan(stat_f) else float("nan"),
            "p_value": round(pval_f, 6),
            "significant_0_05": bool(pval_f < 0.05),
        })

    wil_df = pd.DataFrame(wil_rows)
    wil_df.to_csv(out_dir / "ensemble_tta_wilcoxon.csv", index=False, encoding="utf-8")

    print("\n=== TỔNG HỢP ENSEMBLE + TTA TRÊN TEST ===")
    print(summary_df[["display_name", "dice_fmt", "iou_fmt", "boundary_f1_fmt", "hd95_fmt", "latency_ms_per_img"]].to_string(index=False))
    print("\n=== KIỂM ĐỊNH WILCOXON & BOOTSTRAP 95% CI ===")
    print(wil_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Danh gia Ensemble (ResNet34 + SegFormer-B2) + TTA khong can train lai.")
    parser.add_argument("--seeds", type=str, default="42,100,2026")
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--resnet-variant", type=str, default="lr1e4")
    parser.add_argument("--segformer-model", type=str, default="segformer_b2")
    parser.add_argument("--segformer-variant", type=str, default="")
    parser.add_argument("--data-root", type=str, default="./Kvasir-SEG")
    parser.add_argument("--split-dir", type=str, default="./splits")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tta-mode", type=str, default="4way", choices=["none", "hflip", "4way", "d4"])
    parser.add_argument("--boundary-tol", type=int, default=2)
    parser.add_argument("--tune-on-val", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", type=str, default="outputs/report_tv2/ensemble_tta")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if not args.tune_on_val and not args.eval_test:
        args.tune_on_val = True

    seeds = _parse_seeds(args.seeds)
    ckpt_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seg_label = _segformer_display_name(args.segformer_model)
    best_params = {
        "no_tta": {"weight": args.weight, "threshold": args.threshold},
        "tta": {"weight": args.weight, "threshold": args.threshold},
    }

    if args.tune_on_val:
        val_loader, gt_val, _, _ = _load_split_gt("val", args.data_root, args.split_dir, args.image_size, args.batch_size)
        val_cache: Dict[int, Dict[str, Any]] = {}
        for seed in seeds:
            res_ckpt = _resolve_checkpoint(ckpt_dir, "unet_resnet34", seed, args.image_size, args.resnet_variant)
            seg_ckpt = _resolve_checkpoint(ckpt_dir, args.segformer_model, seed, args.image_size, args.segformer_variant)
            m_res = _load_model_from_ckpt(res_ckpt, "unet_resnet34", device)
            r0, r1, _, _ = infer_probability_cache(m_res, val_loader, device, args.tta_mode)
            del m_res
            m_seg = _load_model_from_ckpt(seg_ckpt, args.segformer_model, device)
            s0, s1, _, _ = infer_probability_cache(m_seg, val_loader, device, args.tta_mode)
            del m_seg
            if device.type == "cuda":
                torch.cuda.empty_cache()
            val_cache[seed] = {"res_no_tta": r0, "res_tta": r1, "seg_no_tta": s0, "seg_tta": s1}
        best_params = tune_on_validation(val_cache, gt_val, out_dir, segformer_label=seg_label)
        print(f"[VAL TUNING] Best params: {best_params}")

    if args.eval_test:
        params_file = out_dir / "ensemble_best_params.json"
        if not args.tune_on_val and params_file.is_file():
            best_params = json.loads(params_file.read_text(encoding="utf-8"))

        test_loader, gt_test, test_ids, test_metas = _load_split_gt(
            "test", args.data_root, args.split_dir, args.image_size, args.batch_size
        )
        test_cache: Dict[int, Dict[str, Any]] = {}
        for seed in seeds:
            res_ckpt = _resolve_checkpoint(ckpt_dir, "unet_resnet34", seed, args.image_size, args.resnet_variant)
            seg_ckpt = _resolve_checkpoint(ckpt_dir, args.segformer_model, seed, args.image_size, args.segformer_variant)
            m_res = _load_model_from_ckpt(res_ckpt, "unet_resnet34", device)
            r0, r1, r_ms, r_tta_ms = infer_probability_cache(m_res, test_loader, device, args.tta_mode)
            del m_res
            m_seg = _load_model_from_ckpt(seg_ckpt, args.segformer_model, device)
            s0, s1, s_ms, s_tta_ms = infer_probability_cache(m_seg, test_loader, device, args.tta_mode)
            del m_seg
            if device.type == "cuda":
                torch.cuda.empty_cache()
            test_cache[seed] = {
                "res_no_tta": r0,
                "res_tta": r1,
                "seg_no_tta": s0,
                "seg_tta": s1,
                "res_ms": r_ms,
                "res_tta_ms": r_tta_ms,
                "seg_ms": s_ms,
                "seg_tta_ms": s_tta_ms,
            }
        evaluate_test_strategies(
            test_cache=test_cache,
            gt_test=gt_test,
            ids=test_ids,
            metas=test_metas,
            best_params=best_params,
            boundary_tol=args.boundary_tol,
            out_dir=out_dir,
            segformer_label=seg_label,
        )


if __name__ == "__main__":
    main()
