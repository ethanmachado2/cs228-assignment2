"""Data separation and reporting rules for the CIFAR-10 experiment."""
from __future__ import annotations

import argparse
import math


DEFAULT_SHOW_AT = (0, 10, 50, 200, 1000)


def pixel_penalty_coefficient(beta: float, values_per_image: int) -> float:
    """Convert the weight on pixel MSE to a weight on squared pixel sums.

    CIFAR images already use [0, 1], so the face example's additional 255**2
    divisor is unnecessary. Dividing by image size preserves its MSE meaning.
    """
    if not math.isfinite(beta) or beta < 0 or values_per_image < 1:
        raise ValueError("Beta must be finite and nonnegative, and image size must be positive.")
    return beta / values_per_image


def snapshot_iterations(iterations: int, snapshot_every: int | None = None,
                        show_at=DEFAULT_SHOW_AT) -> set[int]:
    """Always include the base and final poison, even for shortened runs."""
    if iterations < 0 or (snapshot_every is not None and snapshot_every < 1):
        raise ValueError("Iterations must be nonnegative and snapshot intervals positive.")
    if any(i < 0 for i in show_at):
        raise ValueError("Snapshot iterations must be nonnegative.")
    shown = (set(range(0, iterations + 1, snapshot_every)) if snapshot_every is not None
             else {i for i in show_at if i <= iterations})
    return shown | {0, iterations}


def validate_args(args: argparse.Namespace) -> None:
    if getattr(args, "retrain_mode", "finetune") != "finetune":
        raise ValueError("Active experiments use fine-tuning; scratch retraining is not supported.")
    if (len(args.classes) != 4 or len(set(args.classes)) != 4
            or any(c < 0 or c > 9 for c in args.classes)):
        raise ValueError("Use four distinct CIFAR-10 class IDs between 0 and 9.")
    if (args.target_class not in args.classes or args.base_class not in args.classes
            or args.target_class == args.base_class):
        raise ValueError("Use distinct target/base classes from the selected classes.")
    if args.target_attempts < 1:
        raise ValueError("--target-attempts must be positive (ten held-out candidates per attempt).")
    if not 0 < args.val_per_class < args.per_class <= 5000:
        raise ValueError("Require 0 < --val-per-class < --per-class <= 5000.")
    if args.per_class - args.val_per_class <= max(10, args.target_attempts * 10):
        raise ValueError("Increase --per-class or reduce --target-attempts to leave training images after holdouts.")
    if min(args.epochs, args.batch_size, args.iterations) < 1:
        raise ValueError("Epochs, batch size and poison iterations must be positive.")
    if getattr(args, "finetune_epochs", 10) < 1:
        raise ValueError("--finetune-epochs must be positive.")
    for name in ("lr", "finetune_lr", "step_size"):
        value = getattr(args, name, 1.0)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and positive.")
    if getattr(args, "log_every", 50) < 1:
        raise ValueError("--log-every must be positive.")
    snapshot_iterations(args.iterations, args.snapshot_every, args.show_at)
    pixel_penalty_coefficient(args.beta, 3 * 32 * 32)


def plan_training_split(by_class: dict[int, list[int]], classes: list[int],
                        target_class: int, base_class: int,
                        target_attempts: int) -> tuple[list[int], list[int], list[int]]:
    """Reserve every candidate before training, including later replacements."""
    candidate_count = target_attempts * 10
    candidates = by_class[target_class][:candidate_count]
    bases = by_class[base_class][:10]
    if len(candidates) != candidate_count or len(bases) != 10:
        raise ValueError("Not enough held-out target candidates or bases.")
    excluded = set(candidates) | set(bases)
    training = [i for cls in classes for i in by_class[cls] if i not in excluded]
    if any(not any(i not in excluded for i in by_class[cls]) for cls in classes):
        raise ValueError("Each class must retain training images after holdouts.")
    return training, candidates, bases


def select_target_indices(candidates, predictions, target_label: int) -> list[int]:
    """Keep correct candidates and replace incorrect ones from the held-out pool."""
    if len(candidates) != len(predictions):
        raise ValueError("Each target candidate must have one prediction.")
    correct = [i for i, prediction in zip(candidates, predictions)
               if int(prediction) == target_label]
    if len(correct) < 10:
        raise ValueError(
            f"Only {len(correct)}/{len(candidates)} held-out candidates are initially correct; "
            "ten are required. Increase --epochs, --per-class, or --target-attempts."
        )
    return correct[:10]


def build_target_results(target_indices, target_labels, clean_predictions,
                         control_predictions, poisoned_predictions,
                         base_class: int, class_names: list[str]) -> list[dict]:
    lengths = {len(values) for values in (target_indices, target_labels, clean_predictions,
                                        control_predictions, poisoned_predictions)}
    if len(lengths) != 1:
        raise ValueError("Target IDs, labels and predictions must have matching lengths.")
    rows = []
    for i, (index, label, clean, control, poisoned) in enumerate(zip(
            target_indices, target_labels, clean_predictions, control_predictions, poisoned_predictions)):
        label, clean, control, poisoned = map(int, (label, clean, control, poisoned))
        eligible = clean == label and label != base_class
        successful = eligible and poisoned == base_class
        rows.append({
            "target": i + 1, "dataset_index": int(index), "true_class": class_names[label],
            "clean_prediction": class_names[clean], "control_prediction": class_names[control],
            "poisoned_prediction": class_names[poisoned], "eligible": eligible,
            "successful": successful,
            "controlled_successful": successful and control == label,
        })
    return rows


def target_counts(rows: list[dict]) -> dict:
    return {
        "clean_correct_targets": sum(row["eligible"] for row in rows),
        "successful_targets": sum(row["successful"] for row in rows),
        "control_correct_targets": sum(row["control_prediction"] == row["true_class"] for row in rows),
        "controlled_successful_targets": sum(row["controlled_successful"] for row in rows),
    }
