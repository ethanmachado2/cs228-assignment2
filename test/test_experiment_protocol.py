"""Regression checks that do not require PyTorch or CIFAR-10 downloads."""
import argparse
import unittest

from experiment_protocol import (build_target_results, pixel_penalty_coefficient,
                                 plan_training_split, select_target_indices, snapshot_iterations,
                                 target_counts, validate_args)


class ProtocolTests(unittest.TestCase):
    def args(self, **changes):
        values = dict(classes=[0, 1, 3, 5], target_class=3, base_class=5,
                      target_attempts=5, per_class=250, val_per_class=50,
                      epochs=15, batch_size=64, snapshot_every=None, iterations=1000,
                      show_at=[0, 10, 50, 200, 1000], beta=10.0, log_every=50)
        values.update(changes)
        return argparse.Namespace(**values)

    def test_default_configuration(self):
        validate_args(self.args())

    def test_scratch_retraining_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'scratch retraining is not supported'):
            validate_args(self.args(retrain_mode='scratch'))

    def test_invalid_class_configurations(self):
        for classes in ([0, 0, 3, 5], [-1, 1, 3, 5], [0, 1, 3, 10], [0, 3, 5]):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                validate_args(self.args(classes=classes))
        for changes in (dict(target_class=5), dict(base_class=2)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_args(self.args(**changes))

    def test_candidate_holdouts_leave_training_images(self):
        for changes in (dict(target_attempts=0), dict(per_class=100, val_per_class=50),
                        dict(val_per_class=250)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_args(self.args(**changes))

    def test_all_replacement_candidates_are_held_out(self):
        by_class = {cls: list(range(cls * 1000, cls * 1000 + 200)) for cls in (0, 1, 3, 5)}
        train, candidates, bases = plan_training_split(by_class, [0, 1, 3, 5], 3, 5, 5)
        self.assertEqual((len(train), len(candidates), len(bases)), (740, 50, 10))
        self.assertTrue(set(train).isdisjoint(candidates))
        self.assertTrue(set(train).isdisjoint(bases))
        self.assertTrue(set(candidates).isdisjoint(bases))
        self.assertEqual(len(set(train + candidates + bases)), 800)

    def test_keep_correct_targets_and_replace_incorrect_ones(self):
        candidates = list(range(20))
        predictions = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3] + [2] * 10
        selected = select_target_indices(candidates, predictions, 2)
        self.assertEqual(selected, [0, 2, 4, 6, 8, 10, 11, 12, 13, 14])

    def test_insufficient_correct_targets_stops_run(self):
        with self.assertRaisesRegex(ValueError, 'Only 7/10'):
            select_target_indices(list(range(10)), [2] * 7 + [3] * 3, 2)

    def test_previous_saved_results_have_zero_successes(self):
        clean = [2, 2, 2, 3, 2, 3, 3, 2, 2, 2]
        poisoned = [2, 2, 2, 3, 2, 2, 3, 2, 2, 2]
        rows = build_target_results(range(10), [2] * 10, clean, clean, poisoned,
                                    3, ['airplane', 'automobile', 'cat', 'dog'])
        counts = target_counts(rows)
        self.assertEqual(counts['clean_correct_targets'], 7)
        self.assertEqual(counts['successful_targets'], 0)
        self.assertFalse(rows[3]['successful'])
        self.assertFalse(rows[6]['successful'])

    def test_control_errors_are_not_counted_as_controlled_successes(self):
        rows = build_target_results([100, 200, 300, 400], [2] * 4,
                                    [2, 2, 2, 3], [2, 3, 0, 2], [3, 3, 3, 3],
                                    3, ['airplane', 'automobile', 'cat', 'dog'])
        self.assertEqual([r['successful'] for r in rows], [True, True, True, False])
        self.assertEqual([r['controlled_successful'] for r in rows], [True, False, False, False])
        self.assertEqual(target_counts(rows)['controlled_successful_targets'], 1)
        self.assertEqual(rows[0]['dataset_index'], 100)

    def test_mismatched_prediction_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            select_target_indices([1, 2], [2], 2)
        with self.assertRaises(ValueError):
            build_target_results([1], [2], [2], [2], [], 3, ['a', 'b', 'c', 'd'])

    def test_pixel_penalty_matches_working_example_across_image_sizes(self):
        # Uniform changes must incur the same MSE penalty regardless of the
        # face example's 112x112 image size or CIFAR's 32x32 image size.
        delta = 12 / 255
        reference_penalty = (10 / (112 * 112 * 3 * 255**2)) * (112 * 112 * 3 * 12**2)
        for values in (112 * 112 * 3, 32 * 32 * 3):
            with self.subTest(values=values):
                penalty = pixel_penalty_coefficient(10, values) * values * delta**2
                self.assertAlmostEqual(penalty, reference_penalty)

    def test_snapshot_schedules_include_initial_and_final_images(self):
        self.assertEqual(snapshot_iterations(1000), {0, 10, 50, 200, 1000})
        self.assertEqual(snapshot_iterations(150), {0, 10, 50, 150})
        self.assertEqual(snapshot_iterations(45, 20), {0, 20, 40, 45})
        self.assertEqual(snapshot_iterations(45, show_at=[5, 10]), {0, 5, 10, 45})
        self.assertEqual(snapshot_iterations(0), {0})

    def test_invalid_poison_settings_are_rejected(self):
        for changes in (dict(snapshot_every=0), dict(iterations=-1),
                        dict(show_at=[-1]), dict(beta=-1), dict(beta=float('nan'))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_args(self.args(**changes))

    def test_invalid_log_intervals_are_rejected(self):
        for interval in (0, -1):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, '--log-every'):
                validate_args(self.args(log_every=interval))

    def test_invalid_finetuning_settings_are_rejected(self):
        for changes in (dict(finetune_epochs=0), dict(finetune_epochs=-1),
                        dict(finetune_lr=0), dict(finetune_lr=float('nan')),
                        dict(lr=-1), dict(step_size=float('inf'))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_args(self.args(**changes))


if __name__ == '__main__':
    unittest.main()
