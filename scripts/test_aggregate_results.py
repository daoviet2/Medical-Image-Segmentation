"""Regression checks for keeping baseline, tuned runs and test splits separate."""

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import aggregate_results as aggregate
import advanced_analysis


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for seed, dice, iou in ((42, 0.8621, 0.7995), (100, 0.8823, 0.8194), (2026, 0.8889, 0.8325)):
            self.rows.append({
                "run_name": f"unet_resnet34_bce_dice_s{seed}_256",
                "model": "unet_resnet34", "loss": "bce_dice", "seed": str(seed),
                "encoder_pretrained": "True", "use_augmentation": "True",
                "image_size": "256", "split": "val", "dice_mean": str(dice),
                "iou_mean": str(iou),
            })
        for row, dice in zip(self.rows.copy(), (0.8962, 0.8895, 0.8744)):
            self.rows.append(dict(row, run_name=row["run_name"] + "_lr1e4", dice_mean=str(dice)))

    def test_variant_groups_keep_baseline_and_seed_counts(self):
        self.rows.append(dict(self.rows[0], run_name=self.rows[0]["run_name"] + "_bs4"))
        self.rows.append(dict(self.rows[0], split="test", dice_mean="0.1"))
        groups = aggregate.group_results_by_model(self.rows)
        self.assertEqual(len(groups), 3)
        baseline, tuned, batch = groups.values()
        self.assertEqual(len(baseline["seeds"]), 3)
        self.assertAlmostEqual(aggregate.calculate_mean_std(baseline["dice_scores"])[0], 0.8777666667)
        self.assertAlmostEqual(aggregate.calculate_mean_std(tuned["dice_scores"])[0], 0.8867)
        self.assertEqual(batch["variant"], "bs4")
        with self.assertRaisesRegex(ValueError, "Repeated validation"):
            aggregate.group_results_by_model(self.rows + [self.rows[0]])

    def test_loss_and_augmentation_use_baseline_hyperparameters(self):
        self.rows.append(dict(self.rows[0], run_name=self.rows[0]["run_name"] + "_noaug",
                              use_augmentation="False", dice_mean="0.85"))
        self.rows.append(dict(self.rows[0], run_name="unet_resnet34_dice_s42_256",
                              loss="dice", dice_mean="0.8759"))
        groups = aggregate.group_results_by_model(self.rows)
        loss = aggregate.format_table_loss_comparison(groups, {})
        self.assertIn("0.8778", loss)
        self.assertNotIn("0.8867", loss)
        self.assertLess(loss.index("`bce_dice`"), loss.index("`dice`"))
        augmentation = aggregate.format_table_ablation_aug(groups)
        self.assertIn("+0.0278", augmentation)
        self.assertNotIn("0.8867", augmentation)

    def test_per_image_variant_is_separate_and_empty_category_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix, score in (("", 0.8), ("_lr1e4", 0.9)):
                path = Path(directory) / f"unet_resnet34_bce_dice_s42_256{suffix}_val_per_image.csv"
                path.write_text(f"size_category,dice,iou\nsmall,{score},0.7\n", encoding="utf-8")
            other_size = Path(directory) / "unet_resnet34_bce_dice_s42_352_val_per_image.csv"
            other_size.write_text("size_category,dice,iou\nsmall,0.6,0.5\n", encoding="utf-8")
            stratified = aggregate.load_stratified_per_image(directory)
            self.assertEqual(stratified["unet_resnet34"]["small"]["dice"], [0.8])
            self.assertEqual(stratified["unet_resnet34_lr1e4"]["small"]["dice"], [0.9])
            self.assertEqual(stratified["unet_resnet34_352"]["small"]["dice"], [0.6])
            self.assertIn("N/A", aggregate.format_table_2(stratified))

    def test_csv_retains_variant_and_marks_single_seed_std_missing(self):
        self.rows.append(dict(self.rows[0], run_name=self.rows[0]["run_name"] + "_bs4"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                aggregate.export_aggregate_csv(aggregate.group_results_by_model(self.rows), str(path))
            with path.open(encoding="utf-8", newline="") as handle:
                rows = {row["variant"]: row for row in csv.DictReader(handle)}
            self.assertEqual(rows["baseline"]["n_seeds"], "3")
            self.assertEqual(rows["lr1e4"]["dice_mean"], "0.8867")
            self.assertEqual(rows["bs4"]["dice_std"], "")
            self.assertEqual(rows["bs4"]["iou_std"], "")

    def test_pairing_matches_ids_and_averages_seeds_before_counting_images(self):
        metadata = []
        with tempfile.TemporaryDirectory() as directory:
            for seed in (42, 100):
                for model in ("unet_scratch", "unet_resnet34"):
                    name = f"{model}_bce_dice_s{seed}_256"
                    metadata.append({"run_name": name, "seed": str(seed), "split": "val"})
                    first = 0.2 if seed == 42 else 0.4
                    second = 0.9 if seed == 42 else 0.7
                    if model == "unet_resnet34":
                        first += 0.3
                        second = 0.8
                    records = [{"id": "a", "dice": first, "iou": first, "size_category": "small"},
                               {"id": "b", "dice": second, "iou": second, "size_category": "large"}]
                    if model == "unet_resnet34":
                        records.reverse()
                    path = Path(directory) / f"{name}_val_per_image.csv"
                    with path.open("w", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                        writer.writeheader()
                        writer.writerows(records)
            seeds, paired = advanced_analysis.paired_validation_images(metadata, directory)
            self.assertEqual(seeds, [42, 100])
            self.assertEqual(len(paired), 2)
            self.assertEqual(paired[0]["n_seeds"], 2)
            self.assertAlmostEqual(paired[0]["delta_dice"], 0.3)
            self.assertAlmostEqual(paired[1]["delta_dice"], 0.0)
            table = advanced_analysis.format_paired_image_analysis(seeds, paired)
            self.assertIn("1 / 0 / 1", table)

    def test_pairing_rejects_mismatched_or_duplicate_image_ids(self):
        metadata = [{"run_name": f"{model}_bce_dice_s42_256", "seed": "42", "split": "val"}
                    for model in ("unet_scratch", "unet_resnet34")]
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{row['run_name']}_val_per_image.csv" for row in metadata]
            paths[0].write_text("id,dice,iou,size_category\na,0.7,0.6,small\n", encoding="utf-8")
            paths[1].write_text("id,dice,iou,size_category\nb,0.8,0.7,small\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Paired image IDs differ"):
                advanced_analysis.paired_validation_images(metadata, directory)
            paths[1].write_text("id,dice,iou,size_category\na,0.8,0.7,small\na,0.9,0.8,small\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate image ID"):
                advanced_analysis.paired_validation_images(metadata, directory)

    def test_stratification_reads_excel_utf8_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unet_scratch_bce_dice_s42_256_val_per_image.csv"
            path.write_text("size_category,dice,iou\nsmall,0.75,0.6\n", encoding="utf-8-sig")
            values = aggregate.load_stratified_per_image(directory)
            self.assertEqual(values["unet_scratch"]["small"], {"dice": [0.75], "iou": [0.6]})


if __name__ == "__main__":
    unittest.main()
