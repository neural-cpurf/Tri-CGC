"""Evaluation metrics shared by training, threshold search, and AD analysis."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def sigmoid_probs(logits) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))


def softmax_probs(logits) -> np.ndarray:
    """Row-wise softmax over a [N, C] logits array."""
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def find_optimal_threshold(labels, probs) -> float:
    """F1-optimal threshold from the Precision-Recall curve."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(labels, probs)
    numerator = 2 * precision * recall
    denominator = precision + recall
    f1_scores = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )

    best_idx = int(np.argmax(f1_scores))
    if best_idx < len(thresholds):
        return float(thresholds[best_idx])
    return 0.5


def calculate_metrics_dict(
    logits_list,
    labels_list,
    task_idx: int,
    prefix: str = "val",
    threshold: float = 0.5,
    task_name: str = "Task",
) -> dict:
    """Compute the standard binary classification metric set for one task."""
    if len(logits_list) == 0:
        return {
            f"{prefix}_{task_name}_{k}": 0.0
            for k in ["loss", "acc", "prec", "rec", "spec", "mcc", "f1", "auc"]
        }

    logits = np.asarray(logits_list)
    labels = np.asarray(labels_list)
    probs = sigmoid_probs(logits)
    preds = (probs >= threshold).astype(int)

    metrics = {
        f"{prefix}_{task_name}_acc": accuracy_score(labels, preds),
        f"{prefix}_{task_name}_prec": precision_score(labels, preds, zero_division=0),
        f"{prefix}_{task_name}_rec": recall_score(labels, preds, zero_division=0),
        f"{prefix}_{task_name}_f1": f1_score(labels, preds, zero_division=0),
        f"{prefix}_{task_name}_mcc": matthews_corrcoef(labels, preds),
    }

    try:
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    except Exception:
        specificity = 0.0
    metrics[f"{prefix}_{task_name}_spec"] = specificity

    try:
        metrics[f"{prefix}_{task_name}_auc"] = roc_auc_score(labels, probs)
    except Exception:
        metrics[f"{prefix}_{task_name}_auc"] = 0.5
    return metrics


def compute_metrics_summary(logits_list, labels_list) -> dict:
    """Compact metrics used by AD subset evaluation (AUC/MCC/F1/Sens/ACC)."""
    if len(logits_list) == 0:
        return {"Count": 0, "AUC": 0.0, "MCC": 0.0, "F1": 0.0, "Sens": 0.0, "ACC": 0.0}

    logits = np.asarray(logits_list)
    labels = np.asarray(labels_list)
    probs = sigmoid_probs(logits)
    preds = (probs > 0.5).astype(int)

    metrics = {
        "Count": len(labels),
        "MCC": matthews_corrcoef(labels, preds),
        "F1": f1_score(labels, preds, zero_division=0),
        "Sens": recall_score(labels, preds, zero_division=0),
        "ACC": accuracy_score(labels, preds),
    }
    try:
        metrics["AUC"] = roc_auc_score(labels, probs)
    except Exception:
        metrics["AUC"] = 0.5
    return metrics


def calculate_multiclass_metrics_dict(
    logits_list,
    labels_list,
    task_idx: int,
    prefix: str,
    task_name: str = "Task",
    num_classes: int = 5,
    class_names=None,
    thresholds=None,
) -> dict:
    """Per-task metrics for a multiclass endpoint."""
    metric_names = [
        "acc",
        "macro_f1",
        "weighted_f1",
        "kappa",
        "mcc",
        "auc_ovr_macro",
        "n_valid",
    ]
    if len(logits_list) == 0:
        return {f"{prefix}_{task_name}_{k}": 0.0 for k in metric_names}

    logits = np.asarray(logits_list)
    labels = np.asarray(labels_list).astype(int)
    probs = softmax_probs(logits)
    if thresholds is not None:
        t = np.asarray(thresholds, dtype=np.float64)
        preds = np.argmax(probs / (t + 1e-8), axis=1)
    else:
        preds = np.argmax(probs, axis=1)

    metrics = {
        f"{prefix}_{task_name}_acc": accuracy_score(labels, preds),
        f"{prefix}_{task_name}_macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        f"{prefix}_{task_name}_weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
        f"{prefix}_{task_name}_kappa": cohen_kappa_score(labels, preds),
        f"{prefix}_{task_name}_n_valid": len(labels),
    }
    try:
        metrics[f"{prefix}_{task_name}_mcc"] = matthews_corrcoef(labels, preds)
    except Exception:
        metrics[f"{prefix}_{task_name}_mcc"] = 0.0

    try:
        metrics[f"{prefix}_{task_name}_auc_ovr_macro"] = roc_auc_score(
            labels, probs, multi_class="ovr", average="macro"
        )
    except Exception:
        metrics[f"{prefix}_{task_name}_auc_ovr_macro"] = float("nan")

    p, r, f, sup = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), zero_division=0
    )
    if class_names is None:
        class_names = [f"Class{c + 1}" for c in range(num_classes)]
    for c in range(num_classes):
        metrics[f"{prefix}_{task_name}_prec_{class_names[c]}"] = p[c]
        metrics[f"{prefix}_{task_name}_rec_{class_names[c]}"] = r[c]
        metrics[f"{prefix}_{task_name}_f1_{class_names[c]}"] = f[c]
        metrics[f"{prefix}_{task_name}_support_{class_names[c]}"] = int(sup[c])
    return metrics
