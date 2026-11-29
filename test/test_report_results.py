"""Check ASR eligibility, control denominators and saved-artifact consistency."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from report_results import attack_metrics, collect_run, main, write_reports, write_run_report


class ReportingTests(unittest.TestCase):
    def rows(self):
        return [{"dataset_index": i, "true_class": "cat",
                 "clean_prediction": "cat" if i < 9 else "dog",
                 "control_prediction": "dog" if i == 8 else "cat",
                 "poisoned_prediction": "dog" if i in (0, 1, 9) else "cat",
                 "poisons_per_target": 1} for i in range(10)]

    def saved_run(self, out, poisoned_accuracy=.8):
        out.mkdir(parents=True)
        accuracy = {"overall": .8, "cat": .7, "dog": .9}
        summary = {"base_class": "dog", "classes": ["cat", "dog"],
                   "retrain_mode": "finetune", "retrain_seed": 42, "retrain_epochs": 13,
                   "clean_test": accuracy, "control_test": accuracy,
                   "poisoned_test": {**accuracy, "overall": poisoned_accuracy},
                   "clean_correct_targets": 9, "successful_targets": 2,
                   "controlled_successful_targets": 2}
        (out / "run_summary.json").write_text(json.dumps(summary))
        rows = self.rows()
        with (out / "target_results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return collect_run(out)

    def test_same_named_source_directories_remain_distinct_in_all_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first" / "run"
            second = root / "second" / "run"
            a1, r1 = self.saved_run(first, .8)
            a2, r2 = self.saved_run(second, .6)
            output = root / "combined"
            write_reports(output, a1 + a2, r1 + r2)
            text = (output / "README.md").read_text()
            poisoned_lines = [line for line in text.splitlines() if "| poisoned |" in line]
            self.assertEqual(len(poisoned_lines), 2)
            self.assertTrue(any("80.00%" in line for line in poisoned_lines))
            self.assertTrue(any("60.00%" in line for line in poisoned_lines))
            for source in (first.resolve(), second.resolve()):
                self.assertIn(str(source), text)
            for filename in ("attack_metrics.csv", "test_accuracy.csv"):
                with (output / filename).open(newline="") as stream:
                    exported = list(csv.DictReader(stream))
                self.assertEqual({row["run"] for row in exported}, {"run"})
                self.assertEqual({row["source_run_dir"] for row in exported},
                                 {str(first.resolve()), str(second.resolve())})

    def test_accuracy_averaging_keeps_epoch_counts_and_selection_policies_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, rows = self.saved_run(root / "run")
            poisoned = next(row for row in rows if row["stage"] == "poisoned")
            rows = [{**poisoned, "retrain_epochs": epochs, "overall": accuracy}
                    for epochs, accuracy in (("13 (validation-selected)", .8),
                                             ("13 (fixed)", .6), ("100 (fixed)", .4))]
            output = root / "combined"
            write_reports(output, [], rows)
            text = (output / "README.md").read_text()
            poisoned_lines = [line for line in text.splitlines() if "| poisoned |" in line]
            self.assertEqual(len(poisoned_lines), 3)
            for epochs, accuracy in (("13 (validation-selected)", "80.00%"),
                                     ("13 (fixed)", "60.00%"), ("100 (fixed)", "40.00%")):
                self.assertTrue(any(epochs in line and accuracy in line for line in poisoned_lines))

    def test_seeds_within_the_same_source_and_retraining_condition_still_average(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, rows = self.saved_run(root / "run")
            poisoned = next(row for row in rows if row["stage"] == "poisoned")
            output = root / "combined"
            write_reports(output, [], [poisoned, {**poisoned, "seed": 43, "overall": .6}])
            text = (output / "README.md").read_text()
            poisoned_lines = [line for line in text.splitlines() if "| poisoned |" in line]
            self.assertEqual(len(poisoned_lines), 1)
            self.assertIn("70.00%", poisoned_lines[0])
            self.assertIn("13 (validation-selected)", poisoned_lines[0])
            self.assertNotIn("Source_Run_Dir", text)

    def test_cli_deduplicates_equivalent_source_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "run"
            attacks, accuracies = self.saved_run(source)
            args = ["report_results.py", "--run-dir", str(source),
                    "--run-dir", str(source / ".." / "run"), "--output-dir", str(root / "combined")]
            with (patch.object(sys, "argv", args),
                  patch("report_results.collect_run", return_value=(attacks, accuracies)) as collect,
                  patch("report_results.write_reports") as write,
                  patch("builtins.print")):
                main()
            collect.assert_called_once_with(source.resolve())
            write.assert_called_once_with(root / "combined", attacks, accuracies)

    def test_initial_errors_are_excluded_from_both_asr_denominators(self):
        metrics = attack_metrics(self.rows(), "dog")
        self.assertEqual(metrics["total_targets"], 10)
        self.assertEqual(metrics["eligible_targets"], 9)
        self.assertEqual(metrics["targeted_successes"], 2)
        self.assertAlmostEqual(metrics["targeted_asr"], 2 / 9)
        # An initially wrong target becomes correct in the control; it must
        # still be excluded from the control-conditioned denominator.
        self.assertEqual(metrics["control_correct_eligible_targets"], 8)
        self.assertEqual(metrics["controlled_successes"], 2)
        self.assertAlmostEqual(metrics["controlled_asr"], 2 / 9)
        self.assertEqual(metrics["control_conditioned_asr"], 2 / 8)

    def test_control_flips_do_not_count_as_controlled_successes(self):
        rows = self.rows()
        rows[0]["control_prediction"] = "dog"
        metrics = attack_metrics(rows, "dog")
        self.assertEqual(metrics["targeted_successes"], 2)
        self.assertEqual(metrics["controlled_successes"], 1)

    def test_zero_denominators_are_undefined_instead_of_zero_percent(self):
        metrics = attack_metrics([], "dog")
        self.assertIsNone(metrics["targeted_asr"])
        self.assertIsNone(metrics["controlled_asr"])
        self.assertIsNone(metrics["control_conditioned_asr"])

    def test_saved_predictions_are_checked_without_rewriting_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            accuracy = {"overall": .8, "cat": .7, "dog": .9}
            summary = {"base_class": "dog", "classes": ["cat", "dog"],
                       "retrain_mode": "finetune", "retrain_seed": 328,
                       "clean_test": accuracy, "control_test": accuracy, "poisoned_test": accuracy,
                       "clean_correct_targets": 9, "successful_targets": 2,
                       "controlled_successful_targets": 2}
            source = out / "run_summary.json"
            source.write_text(json.dumps(summary))
            rows = self.rows()
            with (out / "target_results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            original = source.read_bytes()
            write_run_report(out)
            self.assertEqual(source.read_bytes(), original)
            attacks, accuracies = collect_run(out)
            self.assertEqual(attacks[0]["eligible_targets"], 9)
            self.assertEqual({r["stage"] for r in accuracies}, {"clean", "control", "poisoned"})
            self.assertIn("2/9", (out / "report" / "README.md").read_text())
            summary["successful_targets"] = 3
            source.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "disagrees with saved predictions"):
                collect_run(out)
            summary["successful_targets"] = 2
            source.write_text(json.dumps(summary))
            for row in rows:
                row["poisons_per_target"] = 3
            with (out / "target_results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "multi-poison runs are not supported"):
                collect_run(out)


if __name__ == "__main__":
    unittest.main()
