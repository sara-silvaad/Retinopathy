"""
Evaluation utilities: inference, confusion matrix, threshold tuning.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from tensorflow import keras


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def compute_confusion_matrix(
    model: keras.Model,
    dataset: tf.data.Dataset,
    true_labels: np.ndarray,
) -> np.ndarray:
    """Predict on *dataset* and return a confusion matrix."""
    predictions = model.predict(dataset)
    predicted_labels = np.argmax(predictions, axis=1)
    return confusion_matrix(true_labels, predicted_labels)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] | None = None,
    title: str = "Normalized Confusion Matrix",
    save_path: str | None = None,
) -> None:
    """Plot a normalized confusion matrix."""
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticks(ticks)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j, i, f"{cm_norm[i, j]:.2f}",
                ha="center", va="center", color="white",
            )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Confusion matrix saved to {save_path}")
    plt.show()


def evaluate_sparse_model(
    model: keras.Model,
    dataset: tf.data.Dataset,
    class_names: List[str] | None = None,
    save_path: str | None = None,
) -> dict:
    """
    Full evaluation for a softmax model with integer labels.

    Returns a dict with ``"kappa"``, ``"accuracy"``, ``"confusion_matrix"``.
    """
    true_labels = np.concatenate([y.numpy() for _, y in dataset], axis=0)
    predictions = model.predict(dataset)
    predicted_labels = np.argmax(predictions, axis=1)

    kappa = cohen_kappa_score(true_labels, predicted_labels, weights="quadratic")
    accuracy = np.mean(true_labels == predicted_labels)

    cm = confusion_matrix(true_labels, predicted_labels)
    plot_confusion_matrix(cm, class_names=class_names, save_path=save_path)

    print(f"Quadratic Weighted Kappa: {kappa:.4f}")
    print(f"Accuracy:                 {accuracy:.4f}")

    return {"kappa": kappa, "accuracy": accuracy, "confusion_matrix": cm}


# ---------------------------------------------------------------------------
# MSE threshold tuning
# ---------------------------------------------------------------------------

def threshold_round(y: np.ndarray, thresholds: List[float]) -> np.ndarray:
    """
    Map continuous predictions to ordinal classes using custom thresholds.

    Parameters
    ----------
    y : array of float
    thresholds : list of 4 floats
        Boundaries between classes 0/1, 1/2, 2/3, 3/4.
    """
    conditions = [
        y < thresholds[0],
        (y >= thresholds[0]) & (y < thresholds[1]),
        (y >= thresholds[1]) & (y < thresholds[2]),
        (y >= thresholds[2]) & (y < thresholds[3]),
        y >= thresholds[3],
    ]
    choices = [0, 1, 2, 3, 4]
    return np.select(conditions, choices, default=0)


def evaluate_mse_model(
    model: keras.Model,
    dataset: tf.data.Dataset,
    thresholds_list: List[List[float]] | None = None,
    class_names: List[str] | None = None,
) -> dict:
    """
    Evaluate an MSE regression model, trying multiple threshold sets.

    Returns a dict mapping ``str(thresholds)`` → ``kappa_score``.
    """
    if thresholds_list is None:
        thresholds_list = [
            [0.5, 1.5, 2.5, 3.5],
            [0.4, 1.3, 2.3, 3.6],
        ]

    true_labels = np.concatenate([y.numpy() for _, y in dataset], axis=0)
    raw_output = model.predict(dataset)

    results = {}
    for thresholds in thresholds_list:
        predicted = threshold_round(raw_output, thresholds)
        y_pred = np.concatenate(predicted) if predicted.ndim > 1 else predicted.ravel()

        kappa = cohen_kappa_score(true_labels, y_pred, weights="quadratic")
        results[str(thresholds)] = kappa
        print(f"Thresholds {thresholds}  →  kappa = {kappa:.4f}")

        cm = confusion_matrix(true_labels, y_pred)
        plot_confusion_matrix(cm, class_names=class_names, title=f"Thresholds {thresholds}")

    return results


# ---------------------------------------------------------------------------
# Standalone inference
# ---------------------------------------------------------------------------

def load_and_evaluate(
    checkpoint_path: str,
    dataset: tf.data.Dataset,
    class_names: List[str] | None = None,
) -> dict:
    """Load a saved model and run evaluation."""
    model = keras.models.load_model(checkpoint_path)
    return evaluate_sparse_model(model, dataset, class_names=class_names)
