"""Accuracy artifacts must distinguish feature modes and average seeds only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.axes

from frozen_feature_experiment import write_accuracy_outputs


class ComparisonAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.classes = ["airplane", "automobile", "cat", "dog"]

        def report(value):
            return dict.fromkeys(["overall", *self.classes], value)

        self.summary = {"classes": self.classes, "clean": {"test": report(.75)}, "conditions": [
            {"feature_mode": mode, "seed": seed, "poisons_per_target": 1,
             "control": {"test": report(control)}, "poisoned": {"test": report(poisoned)}}
            for mode, seed, control, poisoned in [
                ("trainable", 42, .7, .8), ("frozen", 42, .5, .2),
                ("trainable", 43, .9, 1.), ("frozen", 43, .7, .6)]
        ]}

    def test_json_keeps_modes_separate_and_averages_only_their_seeds(self):
        rows = [{"feature_mode": "trainable", "seed": 42, "dataset_index": 100}]
        with tempfile.TemporaryDirectory() as directory, patch(
                "frozen_feature_experiment.write_comparison_accuracy_figure") as plot:
            out = Path(directory)
            write_accuracy_outputs(out, self.summary, rows)
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertNotIn("control_test", metrics)
            self.assertNotIn("poisoned_test", metrics)
            self.assertEqual(metrics["target_results"], rows)
            modes = metrics["feature_modes"]
            for key in ["overall", *self.classes]:
                self.assertAlmostEqual(modes["trainable"]["poisoned_test"][key], .9)
                self.assertAlmostEqual(modes["frozen"]["poisoned_test"][key], .4)
                self.assertAlmostEqual(modes["trainable"]["control_test"][key], .8)
                self.assertAlmostEqual(modes["frozen"]["control_test"][key], .6)
            self.assertEqual(modes["trainable"]["seeds"], [42, 43])
            plot.assert_called_once_with(out, metrics["clean_test"], modes, self.classes)

    def test_chart_has_a_panel_and_correct_bar_values_for_each_mode(self):
        original_bar = matplotlib.axes.Axes.bar
        with tempfile.TemporaryDirectory() as directory, patch.object(
                matplotlib.axes.Axes, "bar", autospec=True, side_effect=original_bar) as bars:
            out = Path(directory)
            write_accuracy_outputs(out, self.summary, [])
            self.assertTrue((out / "accuracy_before_after.png").is_file())
        calls = bars.call_args_list
        self.assertEqual(len({id(call.args[0]) for call in calls}), 2)
        self.assertEqual(len(calls), 6)
        for call, expected in zip(calls, [.75, .8, .9, .75, .6, .4]):
            for height in call.args[2]:
                self.assertAlmostEqual(height, expected)

    def test_missing_modes_and_duplicate_seeds_are_rejected(self):
        for conditions in (self.summary["conditions"][:1],
                           self.summary["conditions"] + [self.summary["conditions"][0]]):
            with self.subTest(conditions=conditions), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    write_accuracy_outputs(Path(directory), {**self.summary, "conditions": conditions}, [])


if __name__ == "__main__":
    unittest.main()
