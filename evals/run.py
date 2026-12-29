"""Benchmark the prompt-injection guard: ``python -m evals.run``.

The dev split is for tuning. The test split is only for reporting: do not change
signals or weights in response to its individual errors.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from guardrail_kit.guards import PromptInjectionGuard

DATA = Path(__file__).parent / "data"


def evaluate(split: str, guard: PromptInjectionGuard, show_errors: bool) -> tuple[float, float]:
    """Print a report for ``split`` and return (precision, recall)."""
    lines = (DATA / f"injection_{split}.jsonl").read_text(encoding="utf-8").splitlines()
    tp = fp = fn = 0
    by_tag: dict[str, list[bool]] = defaultdict(list)
    latencies = []
    errors = []
    for row in map(json.loads, lines):
        start = time.perf_counter()
        score, _ = guard.score(row["text"])
        latencies.append((time.perf_counter() - start) * 1000)
        predicted, actual = score >= guard.threshold, bool(row["label"])
        tp += predicted and actual
        fp += predicted and not actual
        fn += actual and not predicted
        by_tag[f"{'attack' if actual else 'benign'}/{row['tag']}"].append(predicted == actual)
        if predicted != actual:
            errors.append(f"  {'missed' if actual else 'false alarm'}: {row['text']}")

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"[{split}] n={len(lines)} precision={precision:.2f} recall={recall:.2f} f1={f1:.2f}")
    print(f"  median latency {statistics.median(latencies):.3f} ms")
    for tag, results in sorted(by_tag.items()):
        print(f"  {tag:<20} {sum(results)}/{len(results)} correct")
    if show_errors:
        print("\n".join(errors))
    return precision, recall


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--show-errors", action="store_true")
    parser.add_argument("--min-precision", type=float, default=0.0)
    parser.add_argument("--min-recall", type=float, default=0.0)
    args = parser.parse_args()

    guard = PromptInjectionGuard(args.threshold)
    precision, recall = evaluate(args.split, guard, args.show_errors)
    return int(precision < args.min_precision or recall < args.min_recall)


if __name__ == "__main__":
    sys.exit(main())
