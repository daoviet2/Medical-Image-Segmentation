"""Create representative successful and failed SAM predictions for one split.

For each polyp-size category, the script selects the highest- and lowest-Dice
samples from a completed SAM per-image CSV, reruns SAM with the established
GT-box prompt, and saves image/GT/prediction/overlay panels.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from src.datasets.kvasir import build_dataloader
from src.datasets.transforms import denormalize_image
from src.utils.config import load_config
from src.utils.vis import save_prediction_visualization


SIZE_CATEGORIES = ("small", "medium", "large")


def make_gt_box(mask: torch.Tensor) -> np.ndarray:
    """Build the established SAM prompt box while ignoring isolated one-pixel noise."""
    mask_array = mask.squeeze(0).numpy().astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_array, connectivity=8
    )
    component_ids = np.arange(1, num_labels)
    valid_ids = component_ids[stats[1:, cv2.CC_STAT_AREA] > 1]
    if len(valid_ids) == 0:
        valid_ids = component_ids

    ys, xs = np.where(np.isin(labels, valid_ids))
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def save_contact_sheet(records: list[dict], output_path: Path) -> None:
    """Combine saved panels into one labeled figure for the report or slides."""
    images = [Image.open(record["path"]).convert("RGB") for record in records]
    cell_width = max(image.width for image in images)
    cell_height = max(image.height for image in images)
    caption_height = 46
    canvas = Image.new(
        "RGB", (cell_width, len(images) * (cell_height + caption_height)), "white"
    )
    draw = ImageDraw.Draw(canvas)

    for index, (image, record) in enumerate(zip(images, records)):
        y = index * (cell_height + caption_height)
        canvas.paste(image, (0, y + caption_height))
        caption = (
            f"{record['kind'].title()} | {record['size_category']} | "
            f"{record['id']} | Dice={record['dice']:.4f}, IoU={record['iou']:.4f}"
        )
        draw.text((8, y + 14), caption, fill="black", font=ImageFont.load_default())

    canvas.save(output_path)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize best and worst SAM cases for each polyp-size category."
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--category",
        choices=SIZE_CATEGORIES,
        help="Render only one size category. Useful for slower CPU inference.",
    )
    args = parser.parse_args()

    cfg = load_config("configs/base.yaml")
    image_size = cfg["data"]["image_size"]
    run_name = f"sam_vit_b_gt_box_clean1px_{image_size}"
    result_dir = Path(cfg["eval"]["pred_dir"]) / f"{run_name}_{args.split}"
    csv_path = result_dir / f"{run_name}_{args.split}_per_image.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing SAM evaluation CSV: {csv_path}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Missing SAM checkpoint: {args.checkpoint}")

    scores = pd.read_csv(csv_path)
    selected = []
    categories = (args.category,) if args.category else SIZE_CATEGORIES
    for category in categories:
        rows = scores[scores["size_category"] == category]
        if rows.empty:
            continue
        selected.extend(
            [
                {**rows.loc[rows["dice"].idxmax()].to_dict(), "kind": "success"},
                {**rows.loc[rows["dice"].idxmin()].to_dict(), "kind": "failure"},
            ]
        )

    from segment_anything import SamPredictor, sam_model_registry

    dataset = build_dataloader(args.split, cfg).dataset
    sample_indices = {sample_id: index for index, sample_id in enumerate(dataset.sample_ids)}
    model = sam_model_registry["vit_b"](checkpoint=str(args.checkpoint))
    predictor = SamPredictor(model.to(args.device).eval())

    output_dir = result_dir / "analysis_cases"
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row in selected:
        sample = dataset[sample_indices[row["id"]]]
        image = np.ascontiguousarray(
            denormalize_image(sample["image"], cfg["data"]["mean"], cfg["data"]["std"])
        )
        box = make_gt_box(sample["mask"])
        predictor.set_image(image, image_format="RGB")
        masks, _, _ = predictor.predict(box=box, multimask_output=False)

        path = output_dir / f"{row['kind']}_{row['size_category']}_{row['id']}.png"
        save_prediction_visualization(image, sample["mask"], masks[0], path, box=box)
        row["path"] = path
        records.append(row)
        print(f"Saved {path}", flush=True)

    suffix = args.category if args.category else "all_sizes"
    contact_sheet = output_dir / f"sam_{args.split}_{suffix}_success_failure_cases.png"
    save_contact_sheet(records, contact_sheet)
    print(f"Saved {contact_sheet}")


if __name__ == "__main__":
    main()
