"""Verify console metrics, confidence labels, pixel units and log routing."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import torch

import console_summary as console
from experiment_cli import LOGGER, configure_logging
from experiment_protocol import build_target_results


class ConsoleSummaryTests(unittest.TestCase):
    def tearDown(self):
        for handler in LOGGER.handlers[:]:
            LOGGER.removeHandler(handler)
            handler.close()

    def test_clean_summary_uses_predicted_class_confidence_and_exact_counts(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            console.clean_summary(
                training_count=12, test_predictions=[0, 1, 1], test_labels=[0, 0, 1],
                target_indices=[123], target_labels=[0], target_predictions=[1],
                target_probabilities=[[.1, .9]], class_names=["cat", "dog"])
        text = stream.getvalue()
        self.assertIn("=== Clean classifier ===", text)
        self.assertIn("Training images: 12.", text)
        self.assertIn("2 of 3 (66.67%)", text)
        self.assertIn("cat 50.00%; dog 100.00%", text)
        self.assertIn("Target 1 (cat, training index 123) is classified as dog (p = 0.90)", text)

    def test_poison_changes_convert_float_pixels_to_255_levels(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            console.poison_summary(
                bases=torch.zeros(1, 1, 1, 2), poisons=torch.tensor([[[[0., 1.]]]]),
                distances=[[2.44], [.005]], base_indices=[22], target_indices=[11],
                base_class="dog", poison_predictions=[0], class_names=["cat", "dog"])
        text = stream.getvalue()
        self.assertIn("base: dog, training index 22; target training index 11", text)
        self.assertIn("2.44 -> 0.005", text)
        self.assertIn("largest pixel change 255.00 levels, mean 127.50", text)
        self.assertIn("all training labels remain dog", text)
        self.assertIn("classifies the poisons as: cat", text)

    def test_retraining_counts_test_changes_and_separates_controlled_successes(self):
        stream = io.StringIO()
        rows = build_target_results([1, 2], [0, 0], [0, 0], [0, 1], [1, 1], 1, ["cat", "dog"])
        with contextlib.redirect_stdout(stream):
            console.section("Retraining")
            console.model_summary(
                label="Poisoned frozen-feature Adam", training_count=14,
                test_predictions=[0, 1], test_labels=[0, 0], clean_test_predictions=[1, 1],
                control_test_predictions=[0, 0], target_indices=[1, 2], target_labels=[0, 0],
                target_predictions=[1, 1], target_probabilities=[[.1, .9], [.2, .8]],
                class_names=["cat", "dog"])
            console.attack_summary(rows)
        text = stream.getvalue()
        # Training target IDs do not exclude images from the separate test set.
        self.assertIn("Test predictions changed from clean: 1 of 2.", text)
        self.assertIn("Test predictions changed from matched control: 1 of 2.", text)
        self.assertIn("Targeted ASR: 2/2 (100.0%)", text)
        self.assertIn("true class): 1/2 (50.0%); among control-correct targets: 1/1 (100.0%)", text)

    def test_summary_prints_once_and_is_preserved_without_timestamp_in_log(self):
        with tempfile.TemporaryDirectory() as directory:
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                configure_logging(Path(directory))
                console.section("Clean classifier")
                LOGGER.info("Training progress")
                console.output_location(directory)
            self.assertEqual(stdout.getvalue().count("=== Clean classifier ==="), 1)
            self.assertNotIn("Clean classifier", stderr.getvalue())
            self.assertIn("Training progress", stderr.getvalue())
            log = (Path(directory) / "run.log").read_text()
            self.assertEqual(log.count("=== Clean classifier ==="), 1)
            self.assertIn("\n=== Clean classifier ===\n", log)
            self.assertIn(f"Figures, poison images and metrics are in {Path(directory).resolve()}", log)


if __name__ == "__main__":
    unittest.main()
