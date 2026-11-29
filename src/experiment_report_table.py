"""Plain requirements 5/6 results tables for each experiment condition and seed."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from report_results import attack_metrics


def result_tables(summary: dict, target_rows: list[dict]) -> list[dict]:
    """Normalize saved results without averaging predictions across runs."""
    if summary.get("optimizer") == "L-BFGS":
        conditions = [("experiment_results.png", "Frozen-Feature L-BFGS",
                       f"Linear head fit from zero | Optimizer iteration budget: {summary['settings']['max_iter']}",
                       summary["test"], summary, target_rows)]
        clean_note = "Clean predictions and accuracy use the refit clean L-BFGS head."
    elif "conditions" in summary:
        conditions = []
        for condition in summary["conditions"]:
            mode, seed = condition["feature_mode"], condition["seed"]
            if mode not in ("trainable", "frozen"):
                raise ValueError(f"Unsupported feature mode: {mode}")
            if condition["poisons_per_target"] != 1:
                raise ValueError("Results tables require one poison per target.")
            rows = [row for row in target_rows if row["feature_mode"] == mode
                    and int(row["seed"]) == seed and int(row["poisons_per_target"]) == 1]
            title = "Full-CNN Adam" if mode == "trainable" else "Frozen-Feature Adam"
            conditions.append((f"experiment_results_{mode}_seed{seed}.png", title,
                               f"Seed {seed} | Retraining: {summary['settings']['retrain_epochs']} fixed epochs",
                               {"clean": summary["clean"]["test"],
                                "control": condition["control"]["test"],
                                "poisoned": condition["poisoned"]["test"]}, condition, rows))
        clean_note = "Clean predictions and accuracy use the initial clean CNN."
    else:
        conditions = [("experiment_results.png", "Full-CNN Adam Fine-Tuning",
                       f"Seed {summary['retrain_seed']} | Retraining: {summary['retrain_epochs']} validation-selected epochs",
                       {stage: summary[f"{stage}_test"] for stage in ("clean", "control", "poisoned")},
                       summary, target_rows)]
        clean_note = "Clean predictions and accuracy use the initial clean CNN."

    tables = []
    for filename, title, subtitle, reports, condition, rows in conditions:
        if len(rows) != 10 or len({int(row["dataset_index"]) for row in rows}) != 10:
            raise ValueError("Each results table requires ten distinct targets.")
        metrics = attack_metrics(rows, summary["base_class"])
        for reported, computed in (("clean_correct_targets", "eligible_targets"),
                                   ("successful_targets", "targeted_successes"),
                                   ("controlled_successful_targets", "controlled_successes")):
            if condition[reported] != metrics[computed]:
                raise ValueError(f"{reported} disagrees with target predictions.")
        tables.append(dict(filename=filename, title=title, subtitle=subtitle,
                           reports=reports, rows=rows, metrics=metrics,
                           classes=summary["classes"], base_class=summary["base_class"],
                           clean_note=clean_note))
    return tables


def _render_table(out: Path, result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    fig.text(.5, .96, result["title"], ha="center", fontsize=12, fontweight="bold")
    fig.text(.5, .924, result["subtitle"], ha="center", fontsize=9)

    def table(headers, rows, bbox, widths):
        artist = ax.table(cellText=rows, colLabels=headers, cellLoc="center",
                          bbox=bbox, colWidths=widths)
        artist.auto_set_font_size(False)
        artist.set_fontsize(9)
        for cell in artist.get_celld().values():
            cell.set_linewidth(.5)
            cell.set_edgecolor("black")
            cell.set_facecolor("white")
            cell.PAD = .03
        return artist

    keys = ["overall", *result["classes"]]
    reports = result["reports"]
    accuracy_rows = [[stage.title()] + [f"{100 * reports[stage][key]:.2f}%" for key in keys]
                     for stage in ("clean", "control", "poisoned")]
    for reference in ("clean", "control"):
        accuracy_rows.append([f"Poisoned - {reference}"] +
                             [f"{100 * (reports['poisoned'][key] - reports[reference][key]):+.2f}"
                              for key in keys])
    fig.text(.04, .875, "Test accuracy (changes in percentage points)", fontsize=10)
    table(["Model / change", "Overall", *[name.title() for name in result["classes"]]],
          accuracy_rows, [.04, .652, .92, .20], [.25] + [.75 / len(keys)] * len(keys))

    fig.text(.04, .608, f"Target predictions (attack destination: {result['base_class']})", fontsize=10)
    rows = []
    for row in result["rows"]:
        eligible = row["clean_prediction"] == row["true_class"] and row["true_class"] != result["base_class"]
        success = eligible and row["poisoned_prediction"] == result["base_class"]
        controlled = success and row["control_prediction"] == row["true_class"]
        rows.append([str(row["target"]), str(row["dataset_index"]), row["true_class"],
                     row["clean_prediction"], row["control_prediction"], row["poisoned_prediction"],
                     ("Yes" if success else "No") if eligible else "N/A",
                     ("Yes" if controlled else "No") if eligible else "N/A"])
    targets = table(["Target", "CIFAR-10\ntrain index", "True\nclass", "Clean", "Control", "Poisoned",
                     "Targeted\nsuccess", "Controlled\nsuccess"],
                    rows, [.04, .246, .92, .34], [.07, .15, .11, .13, .13, .13, .14, .14])
    for column in range(8):
        cell = targets[0, column]
        cell.set_height(cell.get_height() * 1.6)

    metrics = result["metrics"]
    denominator = metrics["eligible_targets"]

    def rate(count):
        return f"{count}/{denominator} ({100 * count / denominator:.2f}%)" if denominator else "0/0 (N/A)"

    fig.text(.04, .205,
             f"Targeted ASR: {rate(metrics['targeted_successes'])}    Controlled ASR: {rate(metrics['controlled_successes'])}",
             fontsize=9)
    fig.text(.04, .169, "ASR denominator: initially clean-correct targets. N/A: target initially incorrect.", fontsize=9)
    fig.text(.04, .133, "Targeted success: eligible target predicted as the base class after poisoning.", fontsize=9)
    fig.text(.04, .097, "Controlled success: targeted success with a control prediction equal to the true class.", fontsize=9)
    fig.text(.04, .061, result["clean_note"], fontsize=9)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / result["filename"], dpi=300, facecolor="white")
    plt.close(fig)


def write_experiment_tables(out: Path, summary: dict, target_rows: list[dict]) -> list[Path]:
    """Write a plain PNG per condition/seed, using that condition's own clean model."""
    tables = result_tables(summary, target_rows)
    for result in tables:
        _render_table(out, result)
    return [out / result["filename"] for result in tables]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    args = parser.parse_args()
    for out in args.run_dir:
        summary = json.loads((out / "run_summary.json").read_text())
        with (out / "target_results.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for path in write_experiment_tables(out, summary, rows):
            print(path.resolve())


if __name__ == "__main__":
    main()
