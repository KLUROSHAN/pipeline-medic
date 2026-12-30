"""Measures for the Expected Results slide: accuracy, precision, recall, F1, calibration."""
from __future__ import annotations


def classification_report(actual: list[str], predicted: list[str]) -> dict:
    """Accuracy plus precision, recall and F1 for every label, and the macro average."""
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Need two lists of the same length, with at least one item.")
    labels = sorted(set(actual) | set(predicted))
    per_label = {}
    for label in labels:
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "count": tp + fn}
    correct = sum(a == p for a, p in zip(actual, predicted))
    return {
        "accuracy": correct / len(actual),
        "macro_f1": sum(v["f1"] for v in per_label.values()) / len(per_label),
        "labels": per_label,
    }


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = 5) -> float:
    """ECE: if the agent says 80%, it should be right about 80% of the time.

    confidences are between 0 and 1. The result is 0 for perfect calibration.
    """
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("Need two lists of the same length, with at least one item.")
    total, error = len(confidences), 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            i for i, c in enumerate(confidences)
            if (low < c <= high) or (index == 0 and c == 0)
        ]
        if not members:
            continue
        average_confidence = sum(confidences[i] for i in members) / len(members)
        accuracy = sum(bool(correct[i]) for i in members) / len(members)
        error += len(members) / total * abs(average_confidence - accuracy)
    return error
