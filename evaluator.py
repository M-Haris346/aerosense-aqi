"""
evaluator.py
============
Shared evaluation helpers: classification reports and confusion-matrix
heatmaps. Confusion-matrix functions RETURN figures (for Streamlit) and can
optionally save them. Text results are appended to outputs/results.txt.

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import theme
from preprocessor import LABEL_TO_CATEGORY

PLOTS_DIR = os.path.join("outputs", "plots")
RESULTS_FILE = os.path.join("outputs", "results.txt")
theme.apply_plot_theme()


def reset_results_file():
    """Start a fresh outputs/results.txt at the beginning of a run."""
    os.makedirs("outputs", exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as handle:
        handle.write("AeroSense AI - Evaluation Results\n")
        handle.write("=" * 50 + "\n\n")


def _append_results(text):
    """Append text to outputs/results.txt (creating it if needed)."""
    os.makedirs("outputs", exist_ok=True)
    with open(RESULTS_FILE, "a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def _labels_and_names(y_true, y_pred):
    """Return the sorted numeric labels present and their text names."""
    present = sorted(set(list(y_true) + list(y_pred)))
    names = [LABEL_TO_CATEGORY[label] for label in present]
    return present, names


def classification_report_full(y_true, y_pred, model_name, save=True):
    """Build a precision/recall/F1 report; print and optionally save it.

    Args:
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
        model_name (str): Name shown in the header.
        save (bool): Whether to append to results.txt.

    Returns:
        str: The classification report text.
    """
    present, names = _labels_and_names(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=present,
                                   target_names=names, zero_division=0)
    header = f"\n----- {model_name}: Classification Report -----"
    print(header)
    print(report)
    if save:
        _append_results(header)
        _append_results(report)
    return report


def plot_confusion_matrix(y_true, y_pred, model_name, save=False):
    """Build a confusion-matrix heatmap figure (Lab 9 style).

    Args:
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
        model_name (str): Title and file-name stem.
        save (bool): Whether to save the PNG.

    Returns:
        matplotlib.figure.Figure: The confusion-matrix figure.
    """
    present, names = _labels_and_names(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=present)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    # A cyan sequential map keeps the matrix on-brand.
    sns.heatmap(matrix, annot=True, fmt="d", cmap="GnBu",
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        stem = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
        fig.savefig(os.path.join(PLOTS_DIR, f"confusion_matrix_{stem}.png"),
                    dpi=110, bbox_inches="tight")
        print(f"[evaluator] Saved confusion_matrix_{stem}.png")
    return fig


def save_regression_results(mse, mae, persistence_mae=None):
    """Append the next-day PM2.5 regression metrics to results.txt.

    Args:
        mse (float): Test mean squared error.
        mae (float): Test mean absolute error.
        persistence_mae (float | None): MAE of "tomorrow = today", the
            baseline the network has to beat.
    """
    block = ("\n----- Neural Network: tomorrow's PM2.5 (chronological split) -----\n"
             f"Test MSE : {mse:.3f}\n"
             f"Test MAE : {mae:.3f} ug/m3\n")
    if persistence_mae is not None:
        block += f"Persistence baseline MAE : {persistence_mae:.3f} ug/m3\n"
    print(block)
    _append_results(block)


def save_leakage_audit(rows):
    """Append the leakage audit table (see forecasting.leakage_audit)."""
    lines = ["\n----- Leakage audit (Decision Tree unless named) -----",
             f"{'Setup':<88} {'Acc':>6} {'BalAcc':>7}"]
    for description, accuracy, balanced in rows:
        lines.append(f"{description:<88} {accuracy:6.3f} {balanced:7.3f}")
    block = "\n".join(lines) + "\n"
    print(block)
    _append_results(block)


def save_forecast_scores(scores):
    """Append tomorrow's-category scores for models and baselines."""
    lines = ["\n----- Tomorrow's AQI category (chronological split) -----",
             f"{'Model':<32} {'Acc':>6} {'BalAcc':>7} {'MacroF1':>8}"]
    for s in scores:
        lines.append(f"{s.name:<32} {s.accuracy:6.3f} {s.balanced_accuracy:7.3f} {s.macro_f1:8.3f}")
    block = "\n".join(lines) + "\n"
    print(block)
    _append_results(block)


# Quick self-test.
if __name__ == "__main__":
    reset_results_file()
    y_t = [0, 1, 2, 1, 0, 3]
    y_p = [0, 1, 2, 2, 0, 3]
    classification_report_full(y_t, y_p, "Demo")
    plot_confusion_matrix(y_t, y_p, "Demo", save=True)
