"""Create the requirement 3 report table from a saved clean-baseline summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def write_baseline_table(out: Path, summary: dict) -> None:
    """Write the clean CNN table as a normal experiment artifact."""
    _render_table(summary, out / "baseline_accuracy_targets.png")


def write_table(summary_path: Path, output_path: Path) -> None:
    """Regenerate the same artifact from a previously saved summary."""
    _render_table(json.loads(summary_path.read_text()), output_path)


def _render_table(summary: dict, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = summary["target_results"]
    indices = [row["dataset_index"] for row in targets]
    if indices != summary["split_indices"]["targets"] or len(set(indices)) != 10:
        raise ValueError("The summary must identify ten distinct selected targets in order.")
    correct = sum(row["clean_prediction"] == row["true_class"] for row in targets)
    if correct != 10 or correct != summary["clean_correct_targets"]:
        raise ValueError("Replace incorrectly classified targets before generating this table.")

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    # Match the default Matplotlib typography used by the other figures.
    fig.text(.5, .95, "Baseline Accuracy and Target Verification",
             ha="center", fontsize=12, fontweight="bold")
    selected = summary["clean_training"]["selected_epoch"]
    trained = summary["clean_training"]["epochs_trained"]
    fig.text(.5, .907, f"Clean CNN before poisoning | Selected epoch {selected} of {trained}",
             ha="center", fontsize=9)

    def table(headers, rows, bbox, widths=None):
        artist = ax.table(cellText=rows, colLabels=headers, cellLoc="center",
                          bbox=bbox, colWidths=widths)
        artist.auto_set_font_size(False)
        artist.set_fontsize(10)
        for cell in artist.get_celld().values():
            cell.set_linewidth(.5)
            cell.set_edgecolor("black")
            cell.set_facecolor("white")
            cell.PAD = .04
        return artist

    fig.text(.055, .852, "Baseline accuracy", fontsize=10)
    classes = summary["classes"]
    table(["Split", "Overall"] + [name.title() for name in classes],
          [[label] + [f"{100 * summary[key][name]:.2f}%" for name in ["overall", *classes]]
           for label, key in [("Validation", "clean_validation"), ("Test", "clean_test")]],
          [.055, .71, .89, .12])

    fig.text(.055, .672, "Initial classification of selected targets", fontsize=10)
    target_table = table(
        ["Target", "CIFAR-10\ntraining index", "True class", "Clean\nprediction", "Initially\ncorrect?"],
        [[str(i), str(row["dataset_index"]), row["true_class"].title(),
          row["clean_prediction"].title(), "Yes"] for i, row in enumerate(targets, 1)],
        [.055, .183, .89, .462], [.12, .25, .20, .22, .21])
    for column in range(5):
        cell = target_table[0, column]
        cell.set_height(cell.get_height() * 1.7)
    candidates = len(summary["split_indices"]["target_candidates"])
    fig.text(.055, .132, f"Verification: {correct}/10 selected targets initially correct (100%); all retained.",
             fontsize=9)
    fig.text(.055, .094,
             f"Selection: only correct predictions retained from {summary['correct_target_candidates']}/{candidates} correct held-out candidates.",
             fontsize=9)
    validation_count = len(summary["split_indices"]["validation"])
    fig.text(.055, .055,
             f"Validation: {validation_count:,} images. Targets: held-out CIFAR-10 training images.",
             fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name("baseline_accuracy_targets.png")
    write_table(args.summary, output)
    print(output.resolve())


if __name__ == "__main__":
    main()
