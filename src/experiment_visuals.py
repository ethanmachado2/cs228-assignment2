"""Shared visual outputs for the assignment's poison experiments."""
from __future__ import annotations

from pathlib import Path


def _save_image(axis, image, title):
    axis.imshow(image.permute(1, 2, 0).clamp(0, 1).numpy())
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def _save(fig, path, dpi, title=None, subtitle=None):
    """Lay out, add an optional figure title/subtitle above the axes, save and close."""
    import matplotlib.pyplot as plt
    if title is None:
        fig.tight_layout()
    else:
        height = fig.get_figheight()  # Reserve a fixed number of inches so tall figures get no gap.
        fig.tight_layout(rect=(0, 0, 1, 1 - (0.65 if subtitle else 0.4) / height))
        fig.text(0.5, 1 - 0.08 / height, title, ha="center", va="top", fontsize=12, fontweight="bold")
        if subtitle:
            fig.text(0.5, 1 - 0.36 / height, subtitle, ha="center", va="top", fontsize=9)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def write_poison_figures(out: Path, poisons, bases, targets, snapshots, distances,
                         title: str | None = None) -> None:
    """Write poison visuals; distance history always uses the clean baseline title.

    The experiment title applies to the image grid and evolution figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for index, axis in enumerate(axes.ravel()):
        _save_image(axis, poisons[index], f"poison {index + 1}")
        plt.imsave(out / f"poison_{index + 1}.png",
                   poisons[index].permute(1, 2, 0).clamp(0, 1).numpy())
    _save(fig, out / "final_poisons.png", 160, title)

    shown = sorted(snapshots)
    fig, axes = plt.subplots(10, len(shown) + 1,
                             figsize=(2 * (len(shown) + 1), 18), squeeze=False)
    for index in range(10):
        _save_image(axes[index, 0], targets[index], "target")
        for column, iteration in enumerate(shown, 1):
            _save_image(axes[index, column], snapshots[iteration][index],
                        f"p{index + 1}, iter {iteration}")
    _save(fig, out / "poison_evolution.png", 150, title)

    distances = distances.detach().cpu().numpy() if hasattr(distances, "detach") else np.asarray(distances)
    fig, ax = plt.subplots(figsize=(7, 4))
    for index in range(distances.shape[1]):
        ax.plot(distances[:, index], label=f"poison {index + 1}")
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("squared feature distance")
    ax.legend(ncol=2, fontsize=7)
    _save(fig, out / "feature_distance.png", 160,
          "Poison Generation: Clean Baseline Feature Distances")


def write_target_comparison_figure(out: Path, targets, bases, poisons,
                                   title: str | None = None) -> None:
    """Write the ten target/base/poison comparison figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(10, 3, figsize=(6, 17))
    for index in range(10):
        for axis, image, label in zip(
                axes[index], (targets[index], bases[index], poisons[index]),
                (f"Target {index + 1}", "Base", "Poison")):
            _save_image(axis, image, label)
    _save(fig, out / "targets_bases_poisons.png", 130, title)


def _plot_accuracy(ax, clean_report, control_report, poisoned_report, class_names,
                   clean_label="initial clean"):
    import numpy as np

    x = np.arange(len(class_names) + 1)
    for offset, report, label in ((-.25, clean_report, clean_label),
                                  (0, control_report, "matched control"),
                                  (.25, poisoned_report, "poisoned")):
        values = [report["overall"]] + [report[name] for name in class_names]
        ax.bar(x + offset, values, .25, label=label)
    ax.set_xticks(x, ["overall"] + class_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("test accuracy")


def write_accuracy_figure(out: Path, clean_report: dict, control_report: dict,
                          poisoned_report: dict, class_names: list[str],
                          clean_label: str = "initial clean", title: str | None = None) -> None:
    """Write the clean/control/poisoned accuracy comparison figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    _plot_accuracy(ax, clean_report, control_report, poisoned_report, class_names, clean_label)
    # Above the axes so the legend never hides bars.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)
    _save(fig, out / "accuracy_before_after.png", 160, title)


def write_comparison_accuracy_figure(out: Path, clean_report: dict, feature_modes: dict,
                                     class_names: list[str]) -> None:
    """Keep feature modes in separate panels; each treatment averages seeds only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (mode, label) in zip(axes, (("trainable", "Full-CNN Adam"),
                                       ("frozen", "Frozen-Feature Adam"))):
        report = feature_modes[mode]
        _plot_accuracy(ax, clean_report, report["control_test"], report["poisoned_test"], class_names)
        count = len(report["seeds"])
        ax.set_title(f"{label}\nMean across {count} retraining seed{'s' if count != 1 else ''}", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Full-CNN vs. Frozen-Feature Adam Comparison", fontsize=12, fontweight="bold", y=.98)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .93),
               ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .86))
    fig.savefig(out / "accuracy_before_after.png", dpi=160)
    plt.close(fig)


def write_learning_curves(out: Path, history: list[dict] | None,
                          selected_epoch: int | None = None) -> None:
    """Write source-checkpoint training curves with the clean baseline title."""
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ("loss", "accuracy")):
        # History rows use train_* and validation_* keys (see train_model).
        for split, label in (("train", "training"), ("validation", "validation")):
            key = f"{split}_{metric}"
            if key in history[0]:
                axis.plot(epochs, [row[key] for row in history], label=label)
        if selected_epoch is not None:
            axis.axvline(selected_epoch, color="gray", linestyle="--", label="selected epoch")
        axis.set_xlabel("epoch")
        axis.set_ylabel(metric)
        axis.legend()
    axes[0].set_title("Clean training loss")
    axes[1].set_title("Clean training accuracy")
    axes[1].set_ylim(0, 1.05)
    subtitle = None
    if "validation_accuracy" in history[0]:
        # Same rule as clean checkpoint selection: best validation accuracy, then lowest loss.
        best = max(history, key=lambda row: (row["validation_accuracy"], -row["validation_loss"]))
        subtitle = (f"Best epoch {best['epoch']}: val acc {100 * best['validation_accuracy']:.1f}%, "
                    f"val loss {best['validation_loss']:.3f}")
    _save(fig, out / "clean_learning_curves.png", 160,
          "Clean Baseline CNN (4-class CIFAR-10)", subtitle)
