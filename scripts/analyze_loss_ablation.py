"""Create quantitative loss-ablation tables and charts from per-image CSV ZIPs.

The input archives contain per-image validation metrics for U-Net ResNet34 and
SegFormer-B2. No checkpoint or predicted mask is needed for this analysis.
"""

import argparse
import re
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd


MODELS = ("unet_resnet34", "segformer_b2")
LOSSES = ("bce_dice", "dice", "focal", "tversky")
LOSS_LABELS = {
    "bce_dice": "BCE+Dice",
    "dice": "Soft Dice",
    "focal": "Focal",
    "tversky": "Tversky",
}
MODEL_LABELS = {"unet_resnet34": "U-Net ResNet34", "segformer_b2": "SegFormer-B2"}
SOURCE_PATTERNS = (
    "unet_resnet34_*.zip",
    "predictions-*.zip",
)


def parse_name(path: str) -> tuple[str, str, int] | None:
    """Return model, loss and seed for standard 256px runs only."""
    stem = Path(path).stem.removesuffix("_val_per_image")
    match = re.fullmatch(r"(.+)_s(\d+)_256", stem)
    if not match:
        return None  # excludes altered settings, e.g. an lr1e4 run
    model_loss, seed_text = match.groups()
    for model in MODELS:
        prefix = f"{model}_"
        if model_loss.startswith(prefix):
            loss = model_loss.removeprefix(prefix)
            if loss in LOSSES:
                return model, loss, int(seed_text)
    return None


def load_archives(input_dir: Path) -> pd.DataFrame:
    rows = []
    archives = []
    for pattern in SOURCE_PATTERNS:
        archives.extend(input_dir.glob(pattern))

    for archive in sorted(set(archives)):
        with ZipFile(archive) as zip_file:
            for filename in zip_file.namelist():
                if not filename.endswith("_val_per_image.csv"):
                    continue
                parsed = parse_name(filename)
                if parsed is None:
                    continue
                model, loss, seed = parsed
                with zip_file.open(filename) as handle:
                    frame = pd.read_csv(handle)
                required = {"id", "dice", "iou"}
                if not required.issubset(frame.columns):
                    raise ValueError(f"{filename} is missing {required - set(frame.columns)}")
                frame = frame.copy()
                frame["model"] = model
                frame["loss"] = loss
                frame["seed"] = seed
                rows.append(frame)

    if not rows:
        raise FileNotFoundError(f"No expected per-image CSV files found in {input_dir}")
    result = pd.concat(rows, ignore_index=True)
    expected = {(model, loss) for model in MODELS for loss in LOSSES}
    found = set(result[["model", "loss"]].itertuples(index=False, name=None))
    missing = expected - found
    if missing:
        raise ValueError(f"Missing loss/model combinations: {sorted(missing)}")
    return result


def make_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Average each run over images, then report mean/std across seeds."""
    per_seed = (
        frame.groupby(["model", "loss", "seed"], as_index=False)[["dice", "iou"]]
        .mean()
        .rename(columns={"dice": "seed_dice", "iou": "seed_iou"})
    )
    summary = (
        per_seed.groupby(["model", "loss"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            dice_mean=("seed_dice", "mean"),
            dice_std=("seed_dice", "std"),
            iou_mean=("seed_iou", "mean"),
            iou_std=("seed_iou", "std"),
        )
    )
    return summary


def plot_metric_bars(summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    colors = {"bce_dice": "#4472C4", "dice": "#70AD47", "focal": "#ED7D31", "tversky": "#A64D79"}
    width = 0.18
    positions = range(len(MODELS))
    for axis, metric, std_metric, title in zip(
        axes,
        ("dice_mean", "iou_mean"),
        ("dice_std", "iou_std"),
        ("Validation Dice", "Validation IoU"),
    ):
        for index, loss in enumerate(LOSSES):
            rows = summary[summary["loss"] == loss].set_index("model").reindex(MODELS)
            x = [value + (index - 1.5) * width for value in positions]
            axis.bar(
                x,
                rows[metric],
                width,
                yerr=rows[std_metric],
                capsize=3,
                color=colors[loss],
                label=LOSS_LABELS[loss],
            )
        axis.set_xticks(list(positions), [MODEL_LABELS[model] for model in MODELS])
        axis.set_ylim(0.75, 0.94)
        axis.set_title(title)
        axis.set_ylabel("score (mean ± std across 3 seeds)")
        axis.grid(axis="y", alpha=0.25)
    axes[1].legend(title="Loss", loc="lower right")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_disagreement(per_image: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Show images where losses have the widest Dice range after seed averaging."""
    mean_per_loss = (
        per_image.groupby(["model", "loss", "id"], as_index=False)["dice"].mean()
    )
    pivot = mean_per_loss.pivot(index=["model", "id"], columns="loss", values="dice")
    pivot["dice_range_across_losses"] = pivot[list(LOSSES)].max(axis=1) - pivot[list(LOSSES)].min(axis=1)
    cases = pivot.reset_index().sort_values(["model", "dice_range_across_losses"], ascending=[True, False])
    top_cases = cases.groupby("model", group_keys=False).head(5).copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for axis, model in zip(axes, MODELS):
        subset = top_cases[top_cases["model"] == model].sort_values("dice_range_across_losses")
        labels = [item[-9:] for item in subset["id"]]
        axis.barh(labels, subset["dice_range_across_losses"], color="#C55A11")
        axis.set_title(f"{MODEL_LABELS[model]}: 5 ảnh loss khác nhau nhất")
        axis.set_xlabel("max Dice − min Dice (trung bình 3 seeds)")
        axis.grid(axis="x", alpha=0.25)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return top_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(r"C:\Users\admin\Downloads"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/week5_loss_ablation"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_archives(args.input_dir)
    summary = make_summary(frame)
    summary.to_csv(args.output_dir / "loss_ablation_summary_from_per_image.csv", index=False)
    plot_metric_bars(summary, args.output_dir / "loss_ablation_metrics.png")
    top_cases = plot_disagreement(frame, args.output_dir / "loss_ablation_top_disagreement.png")
    top_cases.to_csv(args.output_dir / "loss_ablation_top_disagreement_cases.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
