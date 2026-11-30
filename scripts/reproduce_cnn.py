"""Reproduce the CNN validation tables and figures from saved runs."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .result_csv import read_rows, validation_runs
else:
    from result_csv import read_rows, validation_runs


ROOT = Path(__file__).resolve().parents[1]


def run_script(name, *arguments):
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, arguments)],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("outputs"),
                        help="Directory containing results.csv and predictions/*_val_per_image.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reproduced_cnn"))
    parser.add_argument("--dataset-zip", type=Path)
    parser.add_argument("--scratch", type=Path, help="Scratch baseline checkpoint for seed 42")
    parser.add_argument("--resnet", type=Path, help="ResNet34 baseline checkpoint for seed 42")
    args = parser.parse_args()
    assets = (args.dataset_zip, args.scratch, args.resnet)
    if any(assets) and not all(assets):
        parser.error("The boundary review needs --dataset-zip, --scratch and --resnet together.")
    source = args.source_dir.resolve()
    output = args.output_dir.resolve()
    if output in (source, source / "predictions"):
        parser.error("Choose a separate --output-dir for the reproduction.")
    results = source / "results.csv"
    predictions = source / "predictions"
    runs = validation_runs(read_rows(results))
    if not runs:
        parser.error(f"No validation runs in {results}")
    # Week-four baseline, loss and no-augmentation runs have per-image measurements.
    required = [predictions / f"{name}_val_per_image.csv" for name in runs
                if name.endswith(("_256", "_256_noaug"))]
    for path in [*required, *(p for p in assets if p is not None)]:
        if not path.is_file():
            parser.error(f"Missing input: {path}")

    output.mkdir(parents=True, exist_ok=True)
    # Build from raw CSVs in an empty directory, including when repeating a run.
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        cases = stage / "predictions"
        run_script("aggregate_results.py", "--results-csv", results, "--pred-dir", predictions,
                   "--output-dir", stage)
        run_script("sensitivity.py", "--results-csv", results, "--output-md", stage / "sensitivity.md")
        run_script("analyze_small_polyps.py", "--paired-csv", cases / "scratch_vs_resnet34_paired.csv",
                   "--output", cases / "cnn_small_polyp_errors.csv")
        if all(assets):
            run_script("review_cnn_boundaries.py", "--results-csv", results, "--pred-dir", predictions,
                       "--case-dir", cases, "--output-dir", cases, "--dataset-zip", args.dataset_zip.resolve(),
                       "--scratch", args.scratch.resolve(), "--resnet", args.resnet.resolve())
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                destination = output / path.relative_to(stage)
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.replace(destination)
    print(f"Reproduced CNN validation outputs in {output}")


if __name__ == "__main__":
    main()
