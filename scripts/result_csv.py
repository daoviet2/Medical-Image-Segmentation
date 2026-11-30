"""CSV readers shared by the CNN validation analysis scripts."""

import csv
from pathlib import Path


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_by_id(path, split=None):
    records = {}
    for row in read_rows(path):
        if split is not None and row["split"] != split:
            continue
        image_id = row["id"]
        if not image_id:
            raise ValueError(f"Missing image ID in {path}")
        if image_id in records:
            raise ValueError(f"Duplicate image ID {image_id} in {path}")
        records[image_id] = row
    return records


def validation_runs(rows):
    runs = {}
    for row in rows:
        if row.get("split") != "val":
            continue
        name = row["run_name"]
        if name in runs:
            raise ValueError(f"Duplicate validation result: {name}")
        runs[name] = row
    return runs
