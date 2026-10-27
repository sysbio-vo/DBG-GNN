"""Multiclass scores for one gene, one function label."""
from __future__ import annotations

from gene_function.data import N_CLASSES, Example


def classification_scores(y_true: list[int], y_pred: list[int], n_classes: int = N_CLASSES) -> dict:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("predictions must align with labels")
    per_class = []
    present = []
    for cls in range(n_classes):
        tp = sum(true == cls and pred == cls for true, pred in zip(y_true, y_pred))
        fp = sum(true != cls and pred == cls for true, pred in zip(y_true, y_pred))
        fn = sum(true == cls and pred != cls for true, pred in zip(y_true, y_pred))
        support = sum(true == cls for true in y_true)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class.append({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })
        if support:
            present.append(f1)
    correct = sum(true == pred for true, pred in zip(y_true, y_pred))
    return {
        "accuracy": correct / len(y_true),
        "macro_f1": (sum(present) / len(present)) if present else 0.0,
        "per_class": per_class,
        "n": len(y_true),
    }


def slice_scores(examples: list[Example], preds: list[int]) -> dict[str, dict]:
    buckets: dict[str, dict[str, list[int]]] = {}

    def add(name: str, example: Example, pred: int) -> None:
        bucket = buckets.setdefault(name, {"y": [], "p": []})
        bucket["y"].append(example.label)
        bucket["p"].append(pred)

    for example, pred in zip(examples, preds):
        add(f"similarity:{example.similarity}", example, pred)
        add("family_supported" if example.family_supported else "family_unsupported", example, pred)
        add("held_out_family" if example.held_out_family else "family_seen_in_train", example, pred)
        low_context = example.n_context <= 1 or example.missing_coverage
        add("context:low" if low_context else "context:high", example, pred)
    return {
        name: classification_scores(bucket["y"], bucket["p"])
        for name, bucket in buckets.items()
        if bucket["y"]
    }
