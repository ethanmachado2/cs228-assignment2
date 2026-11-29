"""Check that baseline output generation includes a data-driven report table."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import matplotlib.figure

import cifar10_feature_collision as experiment
from baseline_report_table import write_baseline_table


class BaselineTableTests(unittest.TestCase):
    def setUp(self):
        classes = ["airplane", "automobile", "cat", "dog"]
        self.summary = {
            "classes": classes,
            "clean_training": {"selected_epoch": 2, "epochs_trained": 3},
            "clean_validation": dict.fromkeys(["overall", *classes], .625),
            "clean_test": dict.fromkeys(["overall", *classes], .735),
            "split_indices": {"targets": list(range(100, 110)),
                              "target_candidates": list(range(100, 130)),
                              "validation": list(range(40))},
            "target_results": [{"dataset_index": i, "true_class": "cat",
                                "clean_prediction": "cat"} for i in range(100, 110)],
            "clean_correct_targets": 10, "correct_target_candidates": 22,
        }

    def test_baseline_outputs_generate_table_using_current_run(self):
        model = experiment.SmallCIFARNet(4)
        model.training_summary = self.summary["clean_training"]
        model.training_history = []
        original_text = matplotlib.figure.Figure.text
        with tempfile.TemporaryDirectory() as directory, patch.object(
                matplotlib.figure.Figure, "text", autospec=True,
                side_effect=original_text) as text:
            experiment.write_baseline_outputs(Path(directory), model, self.summary)
            with Image.open(Path(directory) / "baseline_accuracy_targets.png") as png:
                self.assertEqual(png.size, (2400, 1800))
                self.assertAlmostEqual(png.info["dpi"][0], 300, places=1)
        captions = [call.args[3] for call in text.call_args_list]
        self.assertTrue(any("Selected epoch 2 of 3" in caption for caption in captions))
        self.assertTrue(any("22/30" in caption for caption in captions))
        self.assertTrue(any("Validation: 40 images" in caption for caption in captions))

    def test_rejects_incorrect_or_mismatched_targets_before_writing(self):
        for incorrect_prediction in (True, False):
            summary = copy.deepcopy(self.summary)
            if incorrect_prediction:
                summary["target_results"][0]["clean_prediction"] = "dog"
            else:
                summary["split_indices"]["targets"][0] = 999
            with self.subTest(incorrect_prediction=incorrect_prediction), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    write_baseline_table(Path(directory), summary)
                self.assertFalse((Path(directory) / "baseline_accuracy_targets.png").exists())


if __name__ == "__main__":
    unittest.main()
