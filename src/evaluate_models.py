"""
STEP 10 - Evaluation and comparison

Two jobs:
  1. save_results(): write the comparison table, classification reports,
     confusion-matrix pictures and comparison chart into results/
     (called automatically by train_all_models.py).
  2. When run directly, it LOADS the saved models from models/ (no retraining),
     rebuilds the same test set and re-evaluates them. This proves that the
     saved .pkl files work and give the same results.

    python src/evaluate_models.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix

from data_utils import RESULTS_DIR, prepare_dataset, split_data
from model_utils import (
    MODEL_COLORS,
    load_models,
    load_vectorizer,
    models_are_saved,
    plot_confusion_matrix,
    train_and_evaluate,
)

METRICS = ["Accuracy", "Precision", "Recall", "F1 Score"]


def comparison_table(all_results):
    columns = ["Algorithm"] + METRICS + ["Training Time (s)", "Prediction Time (s)"]
    return pd.DataFrame([{c: r[c] for c in columns} for r in all_results])


def plot_comparison(table, file_path):
    """Left: the four metrics per model (dot plot). Right: training time per model."""
    fig, (ax_metrics, ax_time) = plt.subplots(
        1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 2]}
    )

    # Dot plot: all scores are close to 1, so dots on a zoomed axis show the
    # small differences honestly (bars on a cut axis would exaggerate them).
    offsets = {name: (i - 1) * 0.18 for i, name in enumerate(table["Algorithm"])}
    for _, row in table.iterrows():
        name = row["Algorithm"]
        y_positions = [m + offsets[name] for m in range(len(METRICS))]
        ax_metrics.scatter(
            [row[m] * 100 for m in METRICS], y_positions,
            s=70, color=MODEL_COLORS[name], label=name, zorder=3,
            edgecolors="white", linewidths=1.5,
        )
    ax_metrics.set_yticks(range(len(METRICS)))
    ax_metrics.set_yticklabels(METRICS)
    ax_metrics.invert_yaxis()
    ax_metrics.set_xlabel("Score on the test set (%)")
    ax_metrics.set_title("Classification metrics")
    ax_metrics.grid(axis="x", color="#e6e5e0")
    ax_metrics.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)

    names = list(table["Algorithm"])
    times = list(table["Training Time (s)"])
    bars = ax_time.barh(names, times, color=[MODEL_COLORS[n] for n in names], height=0.5)
    ax_time.bar_label(bars, labels=[f"{t:.2f} s" for t in times], padding=4)
    ax_time.invert_yaxis()
    ax_time.set_xlabel("Training time (seconds)")
    ax_time.set_title("Training time")
    ax_time.set_xlim(0, max(times) * 1.3)
    ax_time.grid(axis="x", color="#e6e5e0")

    for ax in (ax_metrics, ax_time):
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


def save_confusion_matrices(matrices):
    """Save confusion-matrix counts as a table (used by the web app's charts).

    matrices: {model name: 2x2 array}, rows = actual Fake/Real, columns = predicted Fake/Real
    """
    labels = ["Fake", "Real"]
    rows = [
        {"Algorithm": name, "Actual": labels[i], "Predicted": labels[j], "Count": int(cm[i][j])}
        for name, cm in matrices.items()
        for i in range(2)
        for j in range(2)
    ]
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "confusion_matrices.csv", index=False)


def save_results(all_results):
    """Write every result file into the results/ folder."""
    RESULTS_DIR.mkdir(exist_ok=True)

    table = comparison_table(all_results)
    table.round(4).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    with open(RESULTS_DIR / "classification_reports.txt", "w") as report_file:
        for r in all_results:
            report_file.write(f"{r['Algorithm']}\n{'=' * len(r['Algorithm'])}\n")
            report_file.write("Confusion matrix (rows = actual Fake/Real, "
                              "columns = predicted Fake/Real):\n")
            report_file.write(f"{r['confusion_matrix']}\n\n{r['report']}\n\n")

    for r in all_results:
        file_name = "confusion_matrix_" + r["Algorithm"].lower().replace(" ", "_") + ".png"
        plot_confusion_matrix(
            r["confusion_matrix"], f"Confusion Matrix - {r['Algorithm']}", RESULTS_DIR / file_name
        )

    plot_comparison(table, RESULTS_DIR / "model_comparison.png")
    save_confusion_matrices({r["Algorithm"]: r["confusion_matrix"] for r in all_results})
    return table


def print_table(table):
    shown = table.copy()
    for m in METRICS:
        shown[m] = (shown[m] * 100).round(2)
    shown["Training Time (s)"] = shown["Training Time (s)"].round(3)
    shown["Prediction Time (s)"] = shown["Prediction Time (s)"].round(3)
    print(shown.to_string(index=False))


if __name__ == "__main__":
    if not models_are_saved():
        raise SystemExit("No saved models found. Run:  python src/train_all_models.py")

    data = prepare_dataset()
    _, text_test, _, y_test = split_data(data)

    vectorizer = load_vectorizer()
    X_test = vectorizer.transform(text_test)

    print("\nRe-evaluating the SAVED models on the test set:")
    matrices = {}
    for name, model in load_models().items():
        predictions = model.predict(X_test)
        accuracy = (predictions == y_test.to_numpy()).mean()
        matrices[name] = confusion_matrix(y_test, predictions)
        print(f"  {name:<20} accuracy = {accuracy * 100:.2f} %")
    save_confusion_matrices(matrices)
    print("Confusion matrices saved to results/confusion_matrices.csv")

    saved = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    print("\nResults saved during training (results/model_comparison.csv):")
    print_table(saved)
