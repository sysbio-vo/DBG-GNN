"""Ranking metrics for one predicted family per gene."""

from __future__ import annotations


def classification_scores(y_true: list[str | None], y_pred: list[str | None]) -> dict:
    """Accuracy and macro-F1.

    Macro-F1 is the unweighted mean of per-family F1 over families that occur
    in ``y_true``. An abstention (None) is an error. Accuracy would otherwise
    reward a model that always predicts the largest family; macro-F1 does not.
    """
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("predictions must align with labels")
    labels = sorted({label for label in y_true if label is not None})
    per_class = []
    f1s = []
    for label in labels:
        tp = sum(true == label and pred == label for true, pred in zip(y_true, y_pred))
        fp = sum(true != label and pred == label for true, pred in zip(y_true, y_pred))
        fn = sum(true == label and pred != label for true, pred in zip(y_true, y_pred))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class.append({
            "label": label,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        })
        f1s.append(f1)
    correct = sum(true == pred and true is not None for true, pred in zip(y_true, y_pred))
    predicted = sum(pred is not None for pred in y_pred)
    return {
        "accuracy": correct / len(y_true),
        "macro_f1": (sum(f1s) / len(f1s)) if f1s else 0.0,
        "n": len(y_true),
        "n_families": len(labels),
        "prediction_rate": predicted / len(y_true),
        "per_class": per_class,
    }


def clan_accuracy(
    y_true: list[str | None],
    y_pred: list[str | None],
    clans: dict[str, str | None],
) -> float:
    """Fraction of genes whose prediction shares the gold clan, or the gold family if it has no clan."""
    if not y_true:
        return 0.0
    ok = 0
    for true, pred in zip(y_true, y_pred):
        if true is None or pred is None:
            continue
        if true == pred:
            ok += 1
            continue
        true_clan = clans.get(true)
        pred_clan = clans.get(pred)
        if true_clan and true_clan == pred_clan:
            ok += 1
    return ok / len(y_true)


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, var ** 0.5
