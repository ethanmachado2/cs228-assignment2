"""Results tables keep model stages, conditions and eligibility separate."""
import copy
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from experiment_report_table import result_tables, write_experiment_tables


class ResultsTableTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"target": i + 1, "dataset_index": 100 + i, "true_class": "cat",
                      "clean_prediction": "cat", "control_prediction": "cat",
                      "poisoned_prediction": "dog" if i == 0 else "cat"} for i in range(10)]
        self.report = {"overall": .75, "airplane": .9, "automobile": .8, "cat": .6, "dog": .7}
        self.counts = {"clean_correct_targets": 10, "successful_targets": 1,
                       "controlled_successful_targets": 1}
        self.summary = {**self.counts, "classes": ["airplane", "automobile", "cat", "dog"],
                        "base_class": "dog", "retrain_seed": 42, "retrain_epochs": 13,
                        "clean_test": self.report, "control_test": self.report,
                        "poisoned_test": {**self.report, "overall": .74}}

    def test_main_run_writes_report_png_with_actual_accuracy_and_counts(self):
        result = result_tables(self.summary, self.rows)[0]
        self.assertEqual(result["reports"]["poisoned"]["overall"], .74)
        self.assertEqual(result["metrics"]["targeted_asr"], .1)
        self.assertIn("13 validation-selected epochs", result["subtitle"])
        with tempfile.TemporaryDirectory() as directory:
            paths = write_experiment_tables(Path(directory), self.summary, self.rows)
            with Image.open(paths[0]) as png:
                self.assertEqual(png.size, (2700, 2100))

    def test_comparison_keeps_feature_modes_and_seeds_separate(self):
        conditions, rows = [], []
        for mode in ("trainable", "frozen"):
            for seed in (42, 43):
                counts = self.counts if seed == 42 else {**self.counts, "successful_targets": 0,
                                                        "controlled_successful_targets": 0}
                conditions.append({**counts, "feature_mode": mode, "seed": seed, "poisons_per_target": 1,
                                   "control": {"test": self.report}, "poisoned": {"test": self.report}})
                rows.extend({**row, "feature_mode": mode, "seed": str(seed), "poisons_per_target": "1",
                             "poisoned_prediction": row["poisoned_prediction"] if seed == 42 else "cat"}
                            for row in self.rows)
        summary = {**self.summary, "conditions": conditions, "clean": {"test": self.report},
                   "settings": {"retrain_epochs": 100}}
        results = result_tables(summary, rows)
        self.assertEqual(len({result["filename"] for result in results}), 4)
        self.assertEqual([result["metrics"]["targeted_successes"] for result in results], [1, 0, 1, 0])
        self.assertEqual([len(result["rows"]) for result in results], [10] * 4)

    def test_lbfgs_uses_refit_baseline_and_excludes_initial_errors(self):
        rows = copy.deepcopy(self.rows)
        rows[1].update(clean_prediction="dog", poisoned_prediction="dog")
        refit = {**self.report, "overall": .77}
        summary = {**self.summary, "optimizer": "L-BFGS", "clean_correct_targets": 9,
                   "settings": {"max_iter": 500},
                   "test": {"clean": refit, "control": self.report, "poisoned": self.report}}
        result = result_tables(summary, rows)[0]
        self.assertEqual(result["reports"]["clean"]["overall"], .77)
        self.assertEqual(result["metrics"]["eligible_targets"], 9)
        self.assertEqual(result["metrics"]["targeted_successes"], 1)
        self.assertAlmostEqual(result["metrics"]["targeted_asr"], 1 / 9)
        self.assertIn("refit", result["clean_note"])

    def test_zero_eligibility_renders_without_dividing_by_zero(self):
        rows = [{**row, "clean_prediction": "dog"} for row in self.rows]
        summary = {**self.summary, "clean_correct_targets": 0, "successful_targets": 0,
                   "controlled_successful_targets": 0}
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(write_experiment_tables(Path(directory), summary, rows)[0].exists())

    def test_rejects_stale_counts_and_missing_targets(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            result_tables({**self.summary, "successful_targets": 9}, self.rows)
        with self.assertRaisesRegex(ValueError, "ten distinct"):
            result_tables(self.summary, self.rows[:-1])


if __name__ == "__main__":
    unittest.main()
