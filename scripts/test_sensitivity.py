"""Regression checks for confirmation run isolation and across-seed reporting."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sensitivity as study


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.rows = {}
        for item in (study.BASE, *study.EXPERIMENTS):
            name = item[2]
            self.rows[name] = {
                "run_name": name, "split": "val", "dice_mean": "0.86",
                "iou_mean": "0.80", "train_time_min": "5.0",
            }
        self.rows[study.BASE_NAME + "_lr1e4"]["dice_mean"] = "0.90"

    def test_confirmation_uses_distinct_names_and_selected_config(self):
        _, jobs = study.confirmation_jobs(self.rows)
        self.assertEqual([job[2] for job in jobs], [100, 2026])
        for config, name, seed in jobs:
            self.assertEqual(config, "unet_resnet34_bce_dice_lr1e4.yaml")
            self.assertEqual(name, f"unet_resnet34_bce_dice_s{seed}_256_lr1e4")
            self.assertNotIn(name, self.rows)
            command = study.training_command(config, name, seed)
            self.assertEqual(command[command.index("--seed") + 1], str(seed))

    def test_report_waits_for_both_confirmation_seeds(self):
        _, jobs = study.confirmation_jobs(self.rows)
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "sensitivity.md"
            with patch.object(study, "REPORT", report), patch.object(study, "ROOT", Path(directory)):
                with contextlib.redirect_stdout(io.StringIO()):
                    study.render_report(self.rows)
                self.assertIn("chờ kết quả", report.read_text(encoding="utf-8"))
                for _, name, seed in jobs:
                    base = f"unet_resnet34_bce_dice_s{seed}_256"
                    self.rows[base] = dict(self.rows[study.BASE_NAME], run_name=base)
                    self.rows[name] = dict(self.rows[study.BASE_NAME], run_name=name, dice_mean="0.90")
                with contextlib.redirect_stdout(io.StringIO()):
                    study.render_report(self.rows)
                text = report.read_text(encoding="utf-8")
                self.assertIn("0.9000 ± 0.0000", text)
                self.assertIn("Δ = +0.0400", text)
                self.assertNotIn("chờ kết quả", text)
                # Already completed runs must not launch training again.
                with patch.object(study.subprocess, "run") as train, contextlib.redirect_stdout(io.StringIO()):
                    study.run_jobs(self.rows, jobs)
                train.assert_not_called()

    def test_duplicate_validation_runs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.rows[study.BASE_NAME]))
                writer.writeheader()
                writer.writerows([self.rows[study.BASE_NAME]] * 2)
            with patch.object(study, "RESULTS", path), self.assertRaises(ValueError):
                study.load_rows()

    def test_custom_results_path_is_shared_with_training_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "saved results.csv"
            path.write_text("run_name,split,dice_mean\nsample,test,0.1\nsample,val,0.9\n",
                            encoding="utf-8-sig")
            self.assertEqual(study.load_rows(path)["sample"]["dice_mean"], "0.9")
            command = study.training_command("config.yaml", "sample", 42, results_path=path)
            key, value = command[command.index("--override") + 1].split("=", 1)
            self.assertEqual(key, "eval.results_csv")
            self.assertEqual(Path(json.loads(value)), path.resolve())


if __name__ == "__main__":
    unittest.main()
