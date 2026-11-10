"""Fixed-label metrics. UAR is macro recall; WA is ordinary accuracy."""
from __future__ import annotations

import numpy as np


def classification_metrics(labels, predictions, num_classes: int) -> dict:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(predictions, dtype=np.int64)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Nonempty equal-length 1-D labels/predictions required")
    if np.any(y < 0) or np.any(y >= num_classes) or np.any(p < 0) or np.any(p >= num_classes):
        raise ValueError("Label outside fixed class vocabulary")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    support = cm.sum(1)
    if np.any(support == 0):
        raise ValueError("Missing class in evaluation cohort; cannot compare full-class UAR")
    tp = cm.diagonal().astype(float)
    recall = tp / support
    precision = np.divide(tp, cm.sum(0), out=np.zeros(num_classes), where=cm.sum(0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(num_classes), where=(precision + recall) > 0)
    return {
        "n": int(len(y)), "wa": float(tp.sum() / len(y)), "uar": float(recall.mean()),
        "macro_f1": float(f1.mean()), "precision": precision.tolist(),
        "recall": recall.tolist(), "f1": f1.tolist(), "support": support.tolist(),
        "confusion_matrix": cm.tolist(),
    }
