"""Check ASR eligibility, control denominators and saved-artifact consistency."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from report_results import attack_metrics, collect_run, write_run_report


class ReportingTests(unittest.TestCase):
    def rows(self):
        return [{"dataset_index": i, "true_class": "cat",
                 "clean_prediction": "cat" if i < 9 else "dog",
                 "control_prediction": "dog" if i == 8 else "cat",
                 "poisoned_prediction": "dog" if i in (0, 1, 9) else "cat",
                 "poisons_per_target": 1} for i in range(10)]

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
