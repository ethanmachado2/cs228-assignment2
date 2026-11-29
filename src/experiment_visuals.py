"""Shared visual outputs for the assignment's poison experiments."""
from __future__ import annotations

from pathlib import Path


def _save_image(axis, image, title):
    axis.imshow(image.permute(1, 2, 0).clamp(0, 1).numpy())
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def write_poison_figures(out: Path, poisons, bases, targets, snapshots, distances) -> None:
    """Write the poison image, evolution, and feature-distance figures."""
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
    fig.tight_layout()
    fig.savefig(out / "final_poisons.png", dpi=160)
    plt.close(fig)

    shown = sorted(snapshots)
    fig, axes = plt.subplots(10, len(shown) + 1,
                             figsize=(2 * (len(shown) + 1), 18), squeeze=False)
    for index in range(10):
        _save_image(axes[index, 0], targets[index], "target")
        for column, iteration in enumerate(shown, 1):
            _save_image(axes[index, column], snapshots[iteration][index],
                        f"p{index + 1}, iter {iteration}")
    fig.tight_layout()
    fig.savefig(out / "poison_evolution.png", dpi=150)
    plt.close(fig)

    distances = distances.detach().cpu().numpy() if hasattr(distances, "detach") else np.asarray(distances)
    fig, ax = plt.subplots(figsize=(7, 4))
    for index in range(distances.shape[1]):
        ax.plot(distances[:, index], label=f"poison {index + 1}")
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("squared feature distance")
    ax.legend(ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "feature_distance.png", dpi=160)
    plt.close(fig)


def write_target_comparison_figure(out: Path, targets, bases, poisons) -> None:
    """Write the ten target/base/poison comparison figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(10, 3, figsize=(6, 17))
    for index in range(10):
        for axis, image, title in zip(
                axes[index], (targets[index], bases[index], poisons[index]),
                (f"Target {index + 1}", "Base", "Poison")):
            _save_image(axis, image, title)
    fig.tight_layout()
    fig.savefig(out / "targets_bases_poisons.png", dpi=130)
    plt.close(fig)


def write_accuracy_figure(out: Path, clean_report: dict, control_report: dict,
                          poisoned_report: dict, class_names: list[str],
                          clean_label: str = "initial clean") -> None:
    """Write the clean/control/poisoned accuracy comparison figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(class_names) + 1)
    for offset, report, label in ((-.25, clean_report, clean_label),
                                  (0, control_report, "matched control"),
                                  (.25, poisoned_report, "poisoned")):
        values = [report["overall"]] + [report[name] for name in class_names]
        ax.bar(x + offset, values, .25, label=label)
    ax.set_xticks(x, ["overall"] + class_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("test accuracy")
    # Above the axes so the legend never hides bars.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "accuracy_before_after.png", dpi=160)
    plt.close(fig)


def write_learning_curves(out: Path, history: list[dict] | None,
                          selected_epoch: int | None = None) -> None:
    """Write clean-training curves when the source checkpoint contains history."""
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
    fig.tight_layout()
    fig.savefig(out / "clean_learning_curves.png", dpi=160)
    plt.close(fig)
