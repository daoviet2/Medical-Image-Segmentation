import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.kvasir import KvasirSegDataset
from src.datasets.transforms import denormalize_image
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.metrics import MetricTracker, dice_iou_per_sample
from src.utils.vis import create_overlay, draw_bounding_box

CSV_COLUMNS = (
    "seed",
    "id",
    "dice_resnet34",
    "iou_resnet34",
    "dice_pipeline",
    "iou_pipeline",
    "delta_dice",
    "delta_iou",
    "empty_prompt",
    "degenerate_box",
    "box_xmin",
    "box_ymin",
    "box_xmax",
    "box_ymax",
    "box_iou_vs_gt",
    "size_category",
    "polyp_ratio",
    "num_polyps",
)

ORACLE_CSV_COLUMNS = (
    "id",
    "dice_sam_gt_box",
    "iou_sam_gt_box",
    "gt_box_xmin",
    "gt_box_ymin",
    "gt_box_xmax",
    "gt_box_ymax",
    "size_category",
    "polyp_ratio",
    "num_polyps",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_data_root(data_root: Path) -> Dict[str, Any]:
    images_dir = data_root / "images"
    masks_dir = data_root / "masks"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError(
            f"data_root '{data_root}' must contain 'images/' and 'masks/' subdirectories."
        )

    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    mask_files = sorted(
        p for p in masks_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if len(image_files) < 1000 or len(mask_files) < 1000:
        raise ValueError(
            f"Expected >= 1000 images and masks in '{data_root}', "
            f"got {len(image_files)} images and {len(mask_files)} masks."
        )

    img_md5s = {md5_file(p) for p in image_files}
    msk_md5s = {md5_file(p) for p in mask_files}
    if len(img_md5s) < 1000 or len(msk_md5s) < 1000:
        raise ValueError(
            f"Rejected dummy or duplicated dataset at '{data_root}': "
            f"unique image MD5s={len(img_md5s)}, unique mask MD5s={len(msk_md5s)} (expected >= 1000)."
        )

    first_img = cv2.imread(str(image_files[0]), cv2.IMREAD_UNCHANGED)
    if first_img is None:
        raise ValueError(f"Unable to read sample image '{image_files[0]}'.")
    if first_img.shape[:2] == (64, 64):
        raise ValueError(
            f"Rejected dummy 64x64 dataset at '{data_root}' (sample '{image_files[0].name}')."
        )

    img_manifest = hashlib.sha256(
        "\n".join(f"{p.name}:{sha256_file(p)}" for p in image_files).encode("utf-8")
    ).hexdigest()
    msk_manifest = hashlib.sha256(
        "\n".join(f"{p.name}:{sha256_file(p)}" for p in mask_files).encode("utf-8")
    ).hexdigest()

    return {
        "data_root": data_root.as_posix(),
        "image_count": len(image_files),
        "mask_count": len(mask_files),
        "unique_image_md5": len(img_md5s),
        "unique_mask_md5": len(msk_md5s),
        "images_manifest_sha256": img_manifest,
        "masks_manifest_sha256": msk_manifest,
    }


def mask_to_box(mask: np.ndarray) -> Tuple[Optional[np.ndarray], bool, bool]:
    mask_2d = np.asarray(mask)
    if mask_2d.ndim == 3 and mask_2d.shape[0] == 1:
        mask_2d = mask_2d[0]
    if mask_2d.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask_2d.shape}")

    mask_bin = (mask_2d > 0).astype(np.uint8)
    if not mask_bin.any():
        return None, True, False

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bin, connectivity=8
    )
    component_ids = np.arange(1, num_labels)
    valid_ids = component_ids[stats[1:, cv2.CC_STAT_AREA] > 1]
    if len(valid_ids) == 0:
        valid_ids = component_ids

    ys, xs = np.where(np.isin(labels, valid_ids))
    xmin, ymin, xmax, ymax = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    box = np.array([xmin, ymin, xmax, ymax], dtype=np.float32)
    degenerate_box = bool(xmin == xmax or ymin == ymax)
    return box, False, degenerate_box


def compute_box_iou(
    box_a: Optional[np.ndarray],
    box_b: Optional[np.ndarray],
) -> float:
    if box_a is None and box_b is None:
        return 1.0
    if box_a is None or box_b is None:
        return 0.0

    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1 + 1.0)
    ih = max(0.0, iy2 - iy1 + 1.0)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1 + 1.0) * max(0.0, ay2 - ay1 + 1.0)
    area_b = max(0.0, bx2 - bx1 + 1.0) * max(0.0, by2 - by1 + 1.0)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def predict_sam_from_box(
    predictor: Any,
    box: Optional[np.ndarray],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    if box is None:
        return np.zeros(image_shape, dtype=bool)
    masks, _, _ = predictor.predict(box=box, multimask_output=False)
    return np.asarray(masks[0], dtype=bool)


def sam_mask_to_logits(sam_mask: np.ndarray) -> torch.Tensor:
    mask_t = torch.from_numpy(np.asarray(sam_mask, dtype=np.float32))[None, None]
    return mask_t * 2.0 - 1.0


def run_gt_oracle_for_image(
    predictor: Any,
    gt_mask_2d: np.ndarray,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    gt_box, _, _ = mask_to_box(gt_mask_2d)
    sam_mask = predict_sam_from_box(predictor, gt_box, gt_mask_2d.shape)
    return gt_box, sam_mask


def load_resnet_model(
    ckpt_path: Path,
    ref_cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ResNet34 checkpoint not found: '{ckpt_path}'")

    cp = load_checkpoint(str(ckpt_path), device="cpu")
    ckpt_cfg = cp.get("config", {})
    if not ckpt_cfg:
        raise ValueError(f"Checkpoint '{ckpt_path}' is missing 'config' metadata.")

    ref_model_name = ref_cfg["model"]["name"]
    ckpt_model_name = ckpt_cfg.get("model", {}).get("name")
    if ckpt_model_name != ref_model_name:
        raise ValueError(
            f"Model mismatch in '{ckpt_path}': expected '{ref_model_name}', got '{ckpt_model_name}'"
        )

    ref_img_size = int(ref_cfg["data"]["image_size"])
    ckpt_img_size = int(ckpt_cfg.get("data", {}).get("image_size", ref_img_size))
    if ckpt_img_size != ref_img_size:
        raise ValueError(
            f"Image size mismatch in '{ckpt_path}': expected {ref_img_size}, got {ckpt_img_size}"
        )

    model_cfg = dict(ckpt_cfg.get("model", {}))
    model_cfg["encoder_weights"] = None
    model_cfg["encoder_pretrained"] = False

    model = build_model({"model": model_cfg})
    load_checkpoint(str(ckpt_path), model=model, device=device)
    model = model.to(device).eval()

    meta = {
        "path": ckpt_path.as_posix(),
        "sha256": sha256_file(ckpt_path),
        "seed": int(ckpt_cfg["seed"]),
        "epoch": int(cp.get("epoch", -1)),
        "best_epoch": int(cp.get("best_epoch", -1)),
        "best_metric": float(cp.get("best_metric", 0.0)),
        "lr": float(ckpt_cfg.get("train", {}).get("lr", 0.0)),
        "loss": str(ckpt_cfg.get("train", {}).get("loss", "")),
        "recorded_data_root": ckpt_cfg.get("data", {}).get("data_root"),
    }
    return model, meta


def _draw_box_with_degenerate(
    image: np.ndarray,
    box: Optional[np.ndarray],
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> np.ndarray:
    if box is None:
        return image.copy()
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    if x2 > x1 and y2 > y1:
        return draw_bounding_box(image, box, color=color, thickness=thickness)
    img = image.copy()
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img


def save_pipeline_visualization(
    image_rgb: np.ndarray,
    gt_mask: np.ndarray,
    cnn_mask: np.ndarray,
    sam_mask: np.ndarray,
    pred_box: Optional[np.ndarray],
    gt_box: Optional[np.ndarray],
    save_path: Path,
    sample_id: str,
    dice_cnn: float,
    dice_sam: float,
) -> Path:
    img_boxes = _draw_box_with_degenerate(image_rgb, gt_box, color=(255, 60, 60), thickness=2)
    img_boxes = _draw_box_with_degenerate(img_boxes, pred_box, color=(255, 220, 0), thickness=2)

    overlay = create_overlay(image_rgb, sam_mask, color=(0, 230, 80), alpha=0.40, draw_border=False)
    gt_contours, _ = cv2.findContours(
        (gt_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cnn_contours, _ = cv2.findContours(
        (cnn_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, gt_contours, -1, (255, 50, 50), 1)
    cv2.drawContours(overlay, cnn_contours, -1, (60, 140, 255), 1)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    try:
        axes[0].imshow(img_boxes)
        axes[0].set_title(f"{sample_id}\nBoxes (Y=Pred, R=GT)")
        axes[1].imshow(gt_mask > 0, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Ground Truth")
        axes[2].imshow(cnn_mask > 0, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title(f"ResNet34\nDice={dice_cnn:.4f}")
        axes[3].imshow(sam_mask > 0, cmap="gray", vmin=0, vmax=1)
        axes[3].set_title(f"SAM Pred-Box\nDice={dice_sam:.4f}")
        axes[4].imshow(overlay)
        axes[4].set_title("Overlay\n(G=SAM, R=GT, B=CNN)")
        for ax in axes:
            ax.axis("off")

        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return save_path


def get_package_versions() -> Dict[str, Optional[str]]:
    pkgs = (
        "torch",
        "torchvision",
        "segmentation-models-pytorch",
        "segment-anything",
        "opencv-python",
        "albumentations",
        "numpy",
        "pandas",
        "scipy",
        "PyYAML",
    )
    out = {}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def get_git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, cwd=str(ROOT)
        ).strip()
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ResNet34 -> predicted box -> SAM ViT-B pipeline."
    )
    parser.add_argument(
        "--resnet-checkpoints",
        nargs="+",
        required=True,
        type=Path,
        help="One or more ResNet34 checkpoints (e.g. best_s42.pth best_s100.pth best_s2026.pth).",
    )
    parser.add_argument(
        "--sam-checkpoint",
        required=True,
        type=Path,
        help="Path to SAM ViT-B checkpoint (sam_vit_b_01ec64.pth).",
    )
    parser.add_argument(
        "--config",
        default="configs/unet_resnet34_bce_dice_lr1e4.yaml",
        help="Reference YAML config path.",
    )
    parser.add_argument(
        "--data-root",
        default="./src/datasets/Kvasir-SEG",
        type=Path,
        help="Real Kvasir-SEG data root (must have >= 1000 unique MD5 images/masks).",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Evaluation split.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device.",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("outputs/sam_pred_box"),
        type=Path,
        help="Base output directory.",
    )
    parser.add_argument(
        "--save-vis",
        type=int,
        default=10,
        help="Number of sample visualizations to save per seed.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional sample limit (for smoke testing only).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="CNN sigmoid threshold.",
    )
    parser.add_argument(
        "--with-gt-oracle",
        action="store_true",
        help="Also run SAM GT-box oracle on the same image embeddings and save sam_gt_box_per_image.csv.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=("disabled", "offline", "online"),
        default="disabled",
        help="Weights & Biases logging mode (default: disabled).",
    )
    return parser.parse_args()


@torch.inference_mode()
def evaluate_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    if not args.sam_checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: '{args.sam_checkpoint}'")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")
    if args.save_vis < 0:
        raise ValueError("--save-vis must be nonnegative.")

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    image_size = int(data_cfg["image_size"])
    mean = tuple(data_cfg["mean"])
    std = tuple(data_cfg["std"])
    split_dir = Path(data_cfg["split_dir"])

    data_validation = validate_data_root(args.data_root)

    # Load metadata (post-inference analysis only)
    metadata: Dict[str, Dict[str, str]] = {}
    meta_path = split_dir / "metadata.csv"
    if meta_path.is_file():
        with meta_path.open(encoding="utf-8-sig", newline="") as f:
            metadata = {row["id"]: row for row in csv.DictReader(f)}

    split_file = split_dir / f"{args.split}.txt"
    split_sha256 = sha256_file(split_file)

    dataset = KvasirSegDataset(
        split=args.split,
        data_root=str(args.data_root),
        split_dir=str(split_dir),
        image_size=image_size,
        use_augmentation=False,
        return_bbox=False,
        mean=mean,
        std=std,
    )

    device = torch.device(args.device)

    # Load all ResNet34 checkpoints
    models_by_seed: Dict[int, Dict[str, Any]] = {}
    for ckpt_path in args.resnet_checkpoints:
        model, meta = load_resnet_model(ckpt_path, cfg, device)
        seed = meta["seed"]
        if seed in models_by_seed:
            raise ValueError(f"Duplicate seed {seed} in --resnet-checkpoints.")
        models_by_seed[seed] = {
            "model": model,
            "meta": meta,
            "rows": [],
            "cnn_tracker": MetricTracker(),
            "pipe_tracker": MetricTracker(),
        }

    # Load SAM ViT-B
    from segment_anything import SamPredictor, sam_model_registry

    sam_model = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint))
    sam_model = sam_model.to(device).eval()
    predictor = SamPredictor(sam_model)
    sam_sha256 = sha256_file(args.sam_checkpoint)

    oracle_rows: List[Dict[str, Any]] = []
    oracle_tracker = MetricTracker()

    t0 = time.time()
    n_samples = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    for idx, sample in enumerate(islice((dataset[i] for i in range(len(dataset))), args.limit)):
        sample_id = sample["id"]
        image_tensor = sample["image"].unsqueeze(0).to(device)
        gt_tensor = sample["mask"].unsqueeze(0).to(device)
        gt_np = sample["mask"][0].numpy() > 0.5

        image_rgb = np.ascontiguousarray(
            denormalize_image(sample["image"], mean=mean, std=std)
        )
        # Set SAM image embedding ONCE per image
        predictor.set_image(image_rgb, image_format="RGB")

        # GT box for post-inference box_iou_vs_gt / visualization only
        gt_box_post, _, _ = mask_to_box(gt_np)
        meta_row = metadata.get(sample_id, {})

        for seed, bundle in models_by_seed.items():
            logits = bundle["model"](image_tensor)
            dice_cnn, iou_cnn = dice_iou_per_sample(
                logits, gt_tensor, threshold=args.threshold
            )
            cnn_mask = (torch.sigmoid(logits.float())[0, 0].cpu().numpy() >= args.threshold)

            pred_box, empty_prompt, degenerate_box = mask_to_box(cnn_mask)
            sam_mask = predict_sam_from_box(predictor, pred_box, cnn_mask.shape)
            sam_logits = sam_mask_to_logits(sam_mask).to(device)
            dice_pipe, iou_pipe = dice_iou_per_sample(
                sam_logits, gt_tensor, threshold=0.5
            )

            d_cnn = float(dice_cnn.item())
            u_cnn = float(iou_cnn.item())
            d_pipe = float(dice_pipe.item())
            u_pipe = float(iou_pipe.item())

            bundle["cnn_tracker"].update(dice_cnn, iou_cnn, [sample_id])
            bundle["pipe_tracker"].update(dice_pipe, iou_pipe, [sample_id])

            box_iou = compute_box_iou(pred_box, gt_box_post)
            bx1, by1, bx2, by2 = (
                [int(v) for v in pred_box[:4]] if pred_box is not None else ["", "", "", ""]
            )

            bundle["rows"].append(
                {
                    "seed": seed,
                    "id": sample_id,
                    "dice_resnet34": round(d_cnn, 6),
                    "iou_resnet34": round(u_cnn, 6),
                    "dice_pipeline": round(d_pipe, 6),
                    "iou_pipeline": round(u_pipe, 6),
                    "delta_dice": round(d_pipe - d_cnn, 6),
                    "delta_iou": round(u_pipe - u_cnn, 6),
                    "empty_prompt": int(empty_prompt),
                    "degenerate_box": int(degenerate_box),
                    "box_xmin": bx1,
                    "box_ymin": by1,
                    "box_xmax": bx2,
                    "box_ymax": by2,
                    "box_iou_vs_gt": round(box_iou, 6),
                    "size_category": meta_row.get("size_category", ""),
                    "polyp_ratio": meta_row.get("polyp_ratio", ""),
                    "num_polyps": meta_row.get("num_polyps", ""),
                }
            )

            if idx < args.save_vis:
                vis_path = args.output_dir / args.split / f"s{seed}" / "vis" / f"{sample_id}.png"
                save_pipeline_visualization(
                    image_rgb=image_rgb,
                    gt_mask=gt_np,
                    cnn_mask=cnn_mask,
                    sam_mask=sam_mask,
                    pred_box=pred_box,
                    gt_box=gt_box_post,
                    save_path=vis_path,
                    sample_id=sample_id,
                    dice_cnn=d_cnn,
                    dice_sam=d_pipe,
                )

        if args.with_gt_oracle:
            gt_box_o, sam_gt_mask = run_gt_oracle_for_image(predictor, gt_np)
            oracle_logits = sam_mask_to_logits(sam_gt_mask).to(device)
            dice_o, iou_o = dice_iou_per_sample(oracle_logits, gt_tensor, threshold=0.5)
            oracle_tracker.update(dice_o, iou_o, [sample_id])
            ox1, oy1, ox2, oy2 = (
                [int(v) for v in gt_box_o[:4]] if gt_box_o is not None else ["", "", "", ""]
            )
            oracle_rows.append(
                {
                    "id": sample_id,
                    "dice_sam_gt_box": round(float(dice_o.item()), 6),
                    "iou_sam_gt_box": round(float(iou_o.item()), 6),
                    "gt_box_xmin": ox1,
                    "gt_box_ymin": oy1,
                    "gt_box_xmax": ox2,
                    "gt_box_ymax": oy2,
                    "size_category": meta_row.get("size_category", ""),
                    "polyp_ratio": meta_row.get("polyp_ratio", ""),
                    "num_polyps": meta_row.get("num_polyps", ""),
                }
            )

        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == n_samples:
            elapsed = time.time() - t0
            print(f"[{args.split}] Processed {idx + 1}/{n_samples} images ({elapsed:.1f}s)", flush=True)

    runtime_overrides = {
        "config": str(args.config),
        "data_root": str(args.data_root),
        "split": args.split,
        "device": str(device),
        "threshold": args.threshold,
        "limit": args.limit,
        "save_vis": args.save_vis,
        "with_gt_oracle": bool(args.with_gt_oracle),
        "wandb_mode": getattr(args, "wandb_mode", "disabled"),
    }

    pkg_versions = get_package_versions()
    git_commit = get_git_commit()
    summaries: Dict[int, Dict[str, Any]] = {}

    for seed, bundle in sorted(models_by_seed.items()):
        seed_dir = args.output_dir / args.split / f"s{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        csv_path = seed_dir / "per_image.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(bundle["rows"])

        cnn_scores = bundle["cnn_tracker"].compute()
        pipe_scores = bundle["pipe_tracker"].compute()

        manifest = {
            "seed": seed,
            "split": args.split,
            "n_images": len(bundle["rows"]),
            "split_file": split_file.as_posix(),
            "split_sha256": split_sha256,
            "data_validation": data_validation,
            "reference_config_path": str(args.config),
            "reference_config_sha256": sha256_file(Path(args.config)),
            "runtime_overrides": runtime_overrides,
            "resnet_checkpoint": bundle["meta"],
            "sam_checkpoint": {
                "path": args.sam_checkpoint.as_posix(),
                "sha256": sam_sha256,
                "model_type": "vit_b",
                "multimask_output": False,
            },
            "protocol": {
                "image_size": image_size,
                "cnn_threshold": args.threshold,
                "clean1px": True,
                "padding": 0,
                "expand_degenerate_box": False,
            },
            "metrics_summary": {
                "resnet34": cnn_scores,
                "pipeline": pipe_scores,
                "empty_prompt_count": sum(r["empty_prompt"] for r in bundle["rows"]),
                "degenerate_box_count": sum(r["degenerate_box"] for r in bundle["rows"]),
            },
            "git_commit": git_commit,
            "python_executable": Path(sys.executable).as_posix(),
            "packages": pkg_versions,
        }
        manifest_path = seed_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summaries[seed] = {
            "csv_path": csv_path.as_posix(),
            "manifest_path": manifest_path.as_posix(),
            "resnet34": cnn_scores,
            "pipeline": pipe_scores,
        }
        print(
            f"[s{seed}] ResNet34 Dice={cnn_scores['dice_mean']:.4f}, IoU={cnn_scores['iou_mean']:.4f} | "
            f"Pipeline Dice={pipe_scores['dice_mean']:.4f}, IoU={pipe_scores['iou_mean']:.4f}"
        )

        wandb_mode = getattr(args, "wandb_mode", "disabled")
        if wandb_mode != "disabled":
            try:
                import wandb

                log_cfg = cfg.get("logging", {})
                run_name = f"sam_vit_b_pred_box_s{seed}_{image_size}_{args.split}"
                wb_run = wandb.init(
                    project=log_cfg.get("wandb_project", "kvasir-seg-polyp"),
                    entity=log_cfg.get("wandb_entity", "daoviet-uet"),
                    name=run_name,
                    mode=wandb_mode,
                    config=manifest,
                    tags=["sam", "pred_box", args.split, f"s{seed}"],
                    reinit=True,
                )
                delta_d = pipe_scores["dice_mean"] - cnn_scores["dice_mean"]
                delta_u = pipe_scores["iou_mean"] - cnn_scores["iou_mean"]
                wb_run.log({
                    f"{args.split}/resnet34_dice_mean": cnn_scores["dice_mean"],
                    f"{args.split}/resnet34_iou_mean": cnn_scores["iou_mean"],
                    f"{args.split}/pipeline_dice_mean": pipe_scores["dice_mean"],
                    f"{args.split}/pipeline_iou_mean": pipe_scores["iou_mean"],
                    f"{args.split}/delta_dice_mean": delta_d,
                    f"{args.split}/delta_iou_mean": delta_u,
                    f"{args.split}/empty_prompt_count": manifest["metrics_summary"]["empty_prompt_count"],
                    f"{args.split}/degenerate_box_count": manifest["metrics_summary"]["degenerate_box_count"],
                })
                vis_files = sorted((seed_dir / "vis").glob("*.png"))[:5]
                if vis_files:
                    wb_run.log({
                        f"{args.split}/samples": [
                            wandb.Image(str(vp), caption=vp.stem) for vp in vis_files
                        ]
                    })
                wb_run.save(str(csv_path), base_path=str(seed_dir))
                wb_run.save(str(manifest_path), base_path=str(seed_dir))
                wb_run.finish()
            except Exception as wb_err:
                print(f"[Cảnh báo WandB s{seed}] Không thể đồng bộ WandB: {wb_err}")

    if args.with_gt_oracle:
        oracle_path = args.output_dir / args.split / "sam_gt_box_per_image.csv"
        oracle_path.parent.mkdir(parents=True, exist_ok=True)
        with oracle_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ORACLE_CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(oracle_rows)
        o_scores = oracle_tracker.compute()
        print(
            f"[oracle] SAM GT-box Dice={o_scores['dice_mean']:.4f}, IoU={o_scores['iou_mean']:.4f} -> {oracle_path}"
        )

    return summaries


def main() -> None:
    args = parse_args()
    evaluate_pipeline(args)


if __name__ == "__main__":
    main()
