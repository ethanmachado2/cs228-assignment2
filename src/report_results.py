"""Report the supported experiments from saved predictions; no training required."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent


def attack_metrics(rows, base_class):
    """Use the clean-correct set for ASR and its control-correct subset separately."""
    eligible = [r for r in rows if r["clean_prediction"] == r["true_class"]
                and r["true_class"] != base_class]
    control_correct = [r for r in eligible if r["control_prediction"] == r["true_class"]]
    successes = sum(r["poisoned_prediction"] == base_class for r in eligible)
    controlled = sum(r["poisoned_prediction"] == base_class for r in control_correct)
    return {
        "total_targets": len(rows), "eligible_targets": len(eligible),
        "targeted_successes": successes,
        "targeted_asr": successes / len(eligible) if eligible else None,
        "control_correct_eligible_targets": len(control_correct),
        "controlled_successes": controlled,
        "controlled_asr": controlled / len(eligible) if eligible else None,
        "control_conditioned_asr": controlled / len(control_correct) if control_correct else None,
    }


def collect_run(run_dir):
    """Read original summaries/CSVs without changing checkpoint provenance."""
    run_dir = Path(run_dir).resolve()
    source = run_dir / "run_summary.json"
    summary = json.loads(source.read_text())
    with (run_dir / "target_results.csv").open(newline="") as stream:
        target_rows = list(csv.DictReader(stream))
    if "clean_lbfgs" in summary or summary.get("optimizer") == "L-BFGS":
        raise ValueError("L-BFGS runs write their own attack_metrics.csv and test_accuracy.csv; "
                         "pass only Adam experiment directories here.")
    if any(int(r.get("poisons_per_target", 1)) != 1 for r in target_rows):
        raise ValueError("Active reports require exactly one poison per target; multi-poison runs are not supported.")
    if "aggregated" in summary:
        if any(c["poisons_per_target"] != 1 for c in summary["conditions"]):
            raise ValueError("Active reports require exactly one poison per target.")
        clean = summary["clean"]["test"]
        conditions = [("Adam frozen features" if c["feature_mode"] == "frozen" else "Adam full CNN",
                       c["poisons_per_target"], c["seed"],
                       f"{summary['settings']['retrain_epochs']} (fixed)", c,
                       [r for r in target_rows if r["feature_mode"] == c["feature_mode"]
                        and int(r["poisons_per_target"]) == c["poisons_per_target"]
                        and int(r["seed"]) == c["seed"]]) for c in summary["conditions"]]
    else:
        if summary.get("retrain_mode") != "finetune":
            raise ValueError("Only full-CNN fine-tuning and frozen-feature Adam are active.")
        clean = summary["clean_test"]
        conditions = [("Adam full CNN", 1, summary["retrain_seed"],
                       f"{summary.get('retrain_epochs', 'N/A')} (validation-selected)",
                       {**summary, "control": {"test": summary["control_test"]},
                        "poisoned": {"test": summary["poisoned_test"]}}, target_rows)]
    attacks, accuracies = [], []
    for method, count, seed, epochs, condition, rows in conditions:
        if len(rows) != 10 or len({r["dataset_index"] for r in rows}) != 10:
            raise ValueError(f"{run_dir.name}: each condition must contain ten distinct targets.")
        identity = {"run": run_dir.name, "source_run_dir": str(run_dir), "method": method,
                    "poisons_per_target": count, "seed": seed, "retrain_epochs": epochs}
        metrics = attack_metrics(rows, summary["base_class"])
        # Catch stale/mispaired CSVs instead of producing plausible but false reports.
        for reported, computed in (("clean_correct_targets", "eligible_targets"),
                                   ("successful_targets", "targeted_successes"),
                                   ("controlled_successful_targets", "controlled_successes")):
            if condition[reported] != metrics[computed]:
                raise ValueError(f"{run_dir.name}: {reported} disagrees with saved predictions.")
        attacks.append({**identity, **metrics,
                        "source_summary_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        for stage, report in (("clean", clean), ("control", condition["control"]["test"]),
                              ("poisoned", condition["poisoned"]["test"])):
            accuracies.append({**identity, "stage": stage, "overall": report["overall"],
                               **{name: report[name] for name in summary["classes"]}})
    return attacks, accuracies


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percent(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


def write_reports(output_dir, attacks, accuracies):
    """Write explicit rates plus overall/per-class test accuracies in [0, 1]."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "attack_metrics.csv", attacks)
    write_csv(output_dir / "test_accuracy.csv", accuracies)
    sources_by_name = {}
    for row in [*attacks, *accuracies]:
        sources_by_name.setdefault(row["run"], set()).add(row["source_run_dir"])

    def run_label(row):
        # Keep normal reports concise; disambiguate colliding folder names in both tables.
        return row["source_run_dir"] if len(sources_by_name[row["run"]]) > 1 else row["run"]

    lines = ["# Assignment experiment results", "",
             "Generated from saved predictions and summaries; no models were retrained.", "",
             "All experiments use one poison per target: ten bases and ten poisons for ten targets.", "",
             "Targeted ASR = targeted successes / initially clean-correct targets. Controlled successes also require "
             "the matched unmodified-base control to predict the true class. Controlled ASR uses the same "
             "clean-correct denominator; control-conditioned ASR uses only clean-correct targets that stay "
             "correct in the control. A zero denominator is N/A. CSV rates are fractions in [0, 1].", "",
             "## Target outcomes", "",
             "| Run | Method | Retrain epochs | Poisons/target | Seed | Targeted ASR | Controlled successes / eligible | Control-conditioned ASR |",
             "| --- | --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for row in attacks:
        lines.append(f"| {run_label(row)} | {row['method']} | {row['retrain_epochs']} | {row['poisons_per_target']} | {row['seed']} | "
                     f"{row['targeted_successes']}/{row['eligible_targets']} ({percent(row['targeted_asr'])}) | "
                     f"{row['controlled_successes']}/{row['eligible_targets']} | "
                     f"{row['controlled_successes']}/{row['control_correct_eligible_targets']} "
                     f"({percent(row['control_conditioned_asr'])}) |")
    groups = {}
    for row in accuracies:
        key = (row["source_run_dir"], row["method"], row["retrain_epochs"],
               row["poisons_per_target"], row["stage"])
        groups.setdefault(key, []).append(row)
    classes = list(dict.fromkeys(k for r in accuracies for k in r if k not in
                                ("run", "source_run_dir", "method", "poisons_per_target", "seed", "retrain_epochs",
                                 "stage", "overall")))
    lines.extend(["", "## Overall and per-class test accuracy", "",
                  "Rows average retraining seeds only within the same source directory, method, retraining duration "
                  "and selection policy. CSVs identify each source by its resolved source_run_dir; runs with the "
                  "same folder name display their full paths in these tables. The clean baseline is shared "
                  "within the Adam comparison. Repeated seeds vary retraining order, not the clean checkpoint or targets.", "",
                  "| Run | Method | Retrain epochs | Poisons/target | Stage | " + " | ".join(["Overall", *classes]) + " |",
                  "| --- | --- | --- | ---: | --- | " + " | ".join(["---:"] * (len(classes) + 1)) + " |"])
    for (_source, method, epochs, count, stage), group in groups.items():
        values = [percent(mean(r[name] for r in group if name in r))
                  if any(name in r for r in group) else "N/A" for name in ["overall", *classes]]
        lines.append(f"| {run_label(group[0])} | {method} | {epochs} | {count} | {stage} | " + " | ".join(values) + " |")
    lines.append("")
    (output_dir / "README.md").write_text("\n".join(lines))


def write_run_report(run_dir):
    attacks, accuracies = collect_run(run_dir)
    write_reports(Path(run_dir) / "report", attacks, accuracies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True,
                        help="Read a completed experiment directory; repeat to combine runs.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()
    runs = [path.resolve() for path in args.run_dir]
    attacks, accuracies = [], []
    for run_dir in dict.fromkeys(runs):
        run_attacks, run_accuracies = collect_run(run_dir)
        attacks.extend(run_attacks)
        accuracies.extend(run_accuracies)
    write_reports(args.output_dir, attacks, accuracies)
    print(f"Wrote reports to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
