"""Readable experiment summaries, printed once and also preserved in run.log."""
from pathlib import Path

from experiment_cli import LOGGER


def emit(message=""):
    print(message, flush=True)
    LOGGER.info("%s", message, extra={"console_summary": True})


def section(title):
    emit()
    emit(f"=== {title} ===")


def _accuracy(predictions, labels, class_names):
    correct = sum(int(prediction) == int(label) for prediction, label in zip(predictions, labels))
    emit(f"Test images classified correctly: {correct} of {len(labels)} ({100 * correct / len(labels):.2f}%).")
    per_class = []
    for index, name in enumerate(class_names):
        pairs = [(int(p), int(y)) for p, y in zip(predictions, labels) if int(y) == index]
        accuracy = f"{100 * sum(p == y for p, y in pairs) / len(pairs):.2f}%" if pairs else "N/A"
        per_class.append(f"{name} {accuracy}")
    emit("Test accuracy by class: " + "; ".join(per_class))


def _targets(indices, labels, predictions, probabilities, class_names):
    for number, (index, label, prediction, probability) in enumerate(
            zip(indices, labels, predictions, probabilities), 1):
        prediction = int(prediction)
        emit(f"Target {number} ({class_names[int(label)]}, training index {index}) is classified as "
             f"{class_names[prediction]} (p = {float(probability[prediction]):.2f})")


def clean_summary(*, training_count, test_predictions, test_labels, target_indices,
                  target_labels, target_predictions, target_probabilities, class_names):
    section("Clean classifier")
    emit(f"Training images: {training_count}.")
    _accuracy(test_predictions, test_labels, class_names)
    _targets(target_indices, target_labels, target_predictions, target_probabilities, class_names)


def poison_summary(*, bases, poisons, distances, base_indices, target_indices,
                   base_class, poison_predictions, class_names):
    section("Poisons")
    emit(f"{len(poisons)} poisons total; one per target; all training labels remain {base_class}.")
    emit("Pixel changes use the exact floating-point poisons, expressed in 0-255 levels.")
    changes = (poisons - bases).abs().flatten(1) * 255
    for number, (base_index, target_index) in enumerate(zip(base_indices, target_indices), 1):
        i = number - 1
        emit(f"Poison {number} (base: {base_class}, training index {base_index}; "
             f"target training index {target_index}): squared feature distance to the target "
             f"{float(distances[0][i]):.4g} -> {float(distances[-1][i]):.4g}; "
             f"largest pixel change {float(changes[i].max()):.2f} levels, mean {float(changes[i].mean()):.2f}")
    emit("The clean classifier classifies the poisons as: " +
         ", ".join(class_names[int(prediction)] for prediction in poison_predictions))


def model_summary(*, label, training_count, test_predictions, test_labels,
                  clean_test_predictions, target_indices, target_labels, target_predictions,
                  target_probabilities, class_names, control_test_predictions=None):
    emit()
    emit(label)
    emit(f"Training images: {training_count}.")
    _accuracy(test_predictions, test_labels, class_names)
    changed = sum(int(after) != int(before) for after, before in zip(test_predictions, clean_test_predictions))
    emit(f"Test predictions changed from clean: {changed} of {len(test_labels)}.")
    if control_test_predictions is not None:
        changed = sum(int(after) != int(before) for after, before in zip(test_predictions, control_test_predictions))
        emit(f"Test predictions changed from matched control: {changed} of {len(test_labels)}.")
    _targets(target_indices, target_labels, target_predictions, target_probabilities, class_names)


def attack_summary(rows):
    eligible = [row for row in rows if row["eligible"]]
    control_correct = [row for row in eligible if row["control_prediction"] == row["true_class"]]
    successes = sum(row["successful"] for row in eligible)
    controlled = sum(row["controlled_successful"] for row in eligible)

    def rate(numerator, denominator):
        return f"{numerator}/{denominator} ({100 * numerator / denominator:.1f}%)" if denominator else "0/0 (N/A)"

    emit(f"Targeted ASR: {rate(successes, len(eligible))}.")
    emit(f"Controlled successes (control still predicts the true class): {rate(controlled, len(eligible))}; "
         f"among control-correct targets: {rate(controlled, len(control_correct))}.")


def output_location(out, *, baseline_only=False):
    emit()
    contents = "Clean checkpoint, figures and metrics" if baseline_only else "Figures, poison images and metrics"
    emit(f"{contents} are in {Path(out).resolve()}")
