"""Measure the agent on labelled failures.

    python tools/evaluate.py                       uses evaluation/labelled_failures.jsonl
    python tools/evaluate.py my_failures.jsonl

Each line of the file is one failure:
    {"log": "...error lines...", "failed_steps": ["Test"], "category": "dependency"}

This measures the failure-type classifier (accuracy, precision, recall, F1) with the
rules only, so it runs in seconds and needs no LLM. Root-cause accuracy and the
calibration error need a person to mark each diagnosis right or wrong; record those
marks in a "correct" field together with "confidence" and they are reported too.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medic.classifier import FailureClassifier  # noqa: E402
from medic.log_processor import LogProcessor  # noqa: E402
from medic.metrics import classification_report, expected_calibration_error  # noqa: E402
from medic.models import PipelineRun  # noqa: E402


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "evaluation" / "labelled_failures.jsonl"
    if not path.exists():
        print(f"{path} does not exist.")
        return 1
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    processor, classifier = LogProcessor(), FailureClassifier()

    actual, predicted = [], []
    for case in cases:
        run = PipelineRun(run_id=0, repo="", logs=case["log"], failed_steps=case.get("failed_steps", []))
        category, _ = classifier.classify(processor.extract_evidence(run))
        actual.append(case["category"])
        predicted.append(category.value)

    report = classification_report(actual, predicted)
    print(f"Failures: {len(cases)}")
    print(f"Accuracy: {report['accuracy']:.1%}   Macro F1: {report['macro_f1']:.2f}\n")
    print(f"{'type':<16}{'precision':>10}{'recall':>8}{'f1':>6}{'count':>7}")
    for label, row in report["labels"].items():
        print(f"{label:<16}{row['precision']:>10.2f}{row['recall']:>8.2f}{row['f1']:>6.2f}{row['count']:>7}")

    marked = [c for c in cases if "correct" in c and "confidence" in c]
    if marked:
        ece = expected_calibration_error(
            [c["confidence"] / 100 for c in marked], [bool(c["correct"]) for c in marked]
        )
        right = sum(bool(c["correct"]) for c in marked) / len(marked)
        print(f"\nRoot-cause accuracy: {right:.1%} on {len(marked)} marked diagnoses")
        print(f"Calibration error (ECE): {ece:.3f}  (0 is perfect)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
