"""Metrics for the classifier (spec section 8).

Headline metric = macro-F1: every player counts equally, so a model cannot
score well by always guessing the player with the most games. Accuracy is
reported too, next to a majority-class baseline to show what "free" accuracy is.
"""

import matplotlib

matplotlib.use("Agg")  # write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def metrics(y_true, proba):
    """Summary metrics from true labels (ints) and class probabilities (n x k)."""
    y_true = np.asarray(y_true)
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    correct = pred == y_true
    labels = list(range(proba.shape[1]))
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_precision": precision_score(y_true, pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, pred, labels=labels, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, pred, labels=labels, average="macro", zero_division=0),
        "top3_accuracy": float((np.argsort(-proba, axis=1)[:, :3] == y_true[:, None]).any(axis=1).mean()),
        "mean_conf_correct": float(conf[correct].mean()) if correct.any() else float("nan"),
        "mean_conf_wrong": float(conf[~correct].mean()) if (~correct).any() else float("nan"),
    }


def majority_baseline(y_train, y_test, n_classes):
    """Metrics of always predicting the most common TRAIN player."""
    top = np.bincount(np.asarray(y_train), minlength=n_classes).argmax()
    proba = np.zeros((len(y_test), n_classes))
    proba[:, top] = 1.0
    return metrics(y_test, proba)


def per_player(y_true, proba, classes):
    """Precision / recall / F1 / support for every player."""
    pred = proba.argmax(axis=1)
    p, r, f, s = precision_recall_fscore_support(
        y_true, pred, labels=list(range(len(classes))), zero_division=0
    )
    return pd.DataFrame({"player": classes, "precision": p, "recall": r, "f1": f, "test_games": s})


def plot_confusion(y_true, proba, classes, path, title):
    """Row-normalised confusion matrix: row = true player, cell = share predicted as column."""
    cm = confusion_matrix(y_true, proba.argmax(axis=1), labels=list(range(len(classes))), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j,
                i,
                f"{cm[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > 0.5 else "black",
                fontsize=8,
            )
    ax.set_xlabel("predicted player")
    ax.set_ylabel("true player")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return cm
