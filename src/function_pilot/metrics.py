"""Threshold-free and val-tuned multi-label scores. Test never chooses the threshold."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    if y_true.max() == 0:
        return 0.0
    return float(average_precision_score(y_true, y_score, average="micro"))


def _safe_ap_macro(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or y_true.shape[1] == 0:
        return 0.0
    values = []
    for col in range(y_true.shape[1]):
        if y_true[:, col].max() == 0:
            continue
        values.append(average_precision_score(y_true[:, col], y_score[:, col]))
    return float(np.mean(values)) if values else 0.0


def classification_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (y_score >= threshold).astype(np.int8)
    if y_true.size == 0:
        return {
            "threshold": threshold,
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "coverage": 0.0,
        }
    return {
        "threshold": float(threshold),
        "micro_f1": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, pred, average="micro", zero_division=0)),
        "recall": float(recall_score(y_true, pred, average="micro", zero_division=0)),
        "coverage": float((pred.sum(axis=1) > 0).mean()) if pred.shape[0] else 0.0,
    }


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Max micro-F1 on validation. Not for use on the test set."""
    best_t = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 19):
        f1 = classification_at_threshold(y_true, y_score, float(threshold))["micro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(threshold)
    return best_t


def fmax(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Protein-centric Fmax (CAFA-style). Diagnostic; do not pick t on test."""
    if y_true.size == 0:
        return {"fmax": 0.0, "threshold": 0.5}
    best = {"fmax": 0.0, "threshold": 0.5}
    n = y_true.shape[0]
    for threshold in np.linspace(0.01, 1.0, 100):
        pred = y_score >= threshold
        f1s = []
        for i in range(n):
            tp = np.logical_and(y_true[i], pred[i]).sum()
            fp = np.logical_and(1 - y_true[i], pred[i]).sum()
            fn = np.logical_and(y_true[i], 1 - pred[i]).sum()
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
        mean_f1 = float(np.mean(f1s))
        if mean_f1 > best["fmax"]:
            best = {"fmax": mean_f1, "threshold": float(threshold)}
    return best


def coverage_at_precision(
    y_true: np.ndarray,
    y_score: np.ndarray,
    precision_target: float,
) -> dict[str, float]:
    """Highest annotation coverage among thresholds with micro-precision ≥ target."""
    best_cov = 0.0
    best_t = 1.0
    achieved = False
    for threshold in np.linspace(0.01, 1.0, 100):
        packed = classification_at_threshold(y_true, y_score, float(threshold))
        if packed["precision"] < precision_target:
            continue
        achieved = True
        if packed["coverage"] > best_cov:
            best_cov = packed["coverage"]
            best_t = float(threshold)
    return {
        "coverage": best_cov if achieved else 0.0,
        "threshold": best_t,
        "precision_target": float(precision_target),
        "achieved": achieved,
    }


def score_pack(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    packed = classification_at_threshold(y_true, y_score, threshold)
    packed["micro_auprc"] = _safe_ap(y_true, y_score)
    packed["macro_auprc"] = _safe_ap_macro(y_true, y_score)
    packed["fmax_diagnostic"] = fmax(y_true, y_score)["fmax"]
    packed["n"] = int(y_true.shape[0])
    packed["n_terms"] = int(y_true.shape[1]) if y_true.ndim == 2 else 0
    packed["n_positives"] = int(y_true.sum())
    return packed
