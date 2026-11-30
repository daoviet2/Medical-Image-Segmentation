"""Rank small validation polyps by mean Dice for each baseline U-Net."""

import argparse
import csv
import math
from pathlib import Path


def read_by_id(path, split=None):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if split is not None and row["split"] != split:
                continue
            image_id = row["id"]
            if not image_id or image_id in records:
                raise ValueError(f"Missing or duplicate ID in {path}: {image_id!r}")
            records[image_id] = row
    return records


def small_polyp_errors(paired_path, split_dir):
    paired = read_by_id(paired_path)
    metadata = read_by_id(split_dir / "metadata.csv", split="val")
    val_ids = (split_dir / "val.txt").read_text(encoding="utf-8-sig").splitlines()
    ids = set(val_ids)
    if len(val_ids) != len(ids) or ids != paired.keys() or ids != metadata.keys():
        raise ValueError("Validation IDs differ across val.txt, paired scores and metadata.")

    rows = []
    for image_id in val_ids:
        scores = paired[image_id]
        meta = metadata[image_id]
        ratio = float(meta["polyp_ratio"])
        if not 0 <= ratio <= 1 or int(scores["n_seeds"]) != 3:
            raise ValueError(f"Invalid polyp ratio or seed count for {image_id}")
        small = ratio < 0.05
        if meta["size_category"] != scores["size_category"] or small != (meta["size_category"] == "small"):
            raise ValueError(f"Inconsistent size category for {image_id}")
        if not small:
            continue
        row = {"id": image_id, "polyp_ratio": meta["polyp_ratio"], "n_seeds": 3}
        for metric in ("dice", "iou"):
            scratch = float(scores[f"scratch_{metric}"])
            resnet = float(scores[f"resnet_{metric}"])
            delta = resnet - scratch
            if not (0 <= scratch <= 1 and 0 <= resnet <= 1):
                raise ValueError(f"Invalid {metric} score for {image_id}")
            if not math.isclose(delta, float(scores[f"delta_{metric}"]), abs_tol=1e-12):
                raise ValueError(f"Inconsistent {metric} difference for {image_id}")
            row.update({f"scratch_{metric}": scratch, f"resnet_{metric}": resnet, f"delta_{metric}": delta})
        rows.append(row)

    if not rows:
        raise ValueError("No validation images have polyp_ratio < 0.05.")
    for model in ("scratch", "resnet"):
        ordered = sorted(rows, key=lambda row: (row[f"{model}_dice"], row["id"]))
        for rank, row in enumerate(ordered, start=1):
            row[f"{model}_dice_rank"] = rank
    for row in rows:
        row["review_for"] = ",".join(
            model for model in ("scratch", "resnet") if row[f"{model}_dice_rank"] <= 3
        )
    return sorted(rows, key=lambda row: row["scratch_dice_rank"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-csv", type=Path, default=Path("outputs/predictions/scratch_vs_resnet34_paired.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("splits"))
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions/cnn_small_polyp_errors.csv"))
    args = parser.parse_args()
    rows = small_polyp_errors(args.paired_csv, args.split_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{args.output}: {len(rows)} small validation images, {sum(bool(row['review_for']) for row in rows)} selected.")


if __name__ == "__main__":
    main()
