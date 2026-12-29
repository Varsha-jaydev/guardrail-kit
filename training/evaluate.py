"""Compare rules, model and both on held-out public data: ``python -m training.evaluate``."""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Callable
from pathlib import Path

from guardrail_kit.guards import InjectionModelGuard, PromptInjectionGuard

from .data import Example, load_notinject, load_split

HANDWRITTEN = Path(__file__).parents[1] / "evals" / "data" / "injection_test.jsonl"


def interval(hits: int, total: int) -> str:
    """Format a rate with its 95% Wilson confidence interval."""
    z, p = 1.96, hits / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    return f"{p:.0%} ({center - margin:.0%}-{center + margin:.0%})"


def main() -> None:
    rules, model = PromptInjectionGuard(), InjectionModelGuard()

    def by_rules(text: str) -> bool:
        return rules.score(text)[0] >= rules.threshold

    def by_model(text: str) -> bool:
        return model.score(text) >= model.threshold

    detectors: dict[str, Callable[[str], bool]] = {
        "rules": by_rules,
        "model": by_model,
        "both": lambda text: by_rules(text) or by_model(text),
    }
    rows = map(json.loads, HANDWRITTEN.read_text(encoding="utf-8").splitlines())
    examples = [
        *load_split("test"),
        *load_notinject(),
        *(Example(r["text"], r["label"], "handwritten") for r in rows),
    ]
    groups: dict[tuple[str, int], list[str]] = {}
    for example in examples:
        groups.setdefault((example.source, example.label), []).append(example.text)

    print("| Data | Measure | n | " + " | ".join(detectors) + " |")
    print("|---|---|---|" + "---|" * len(detectors))
    for (source, label), texts in sorted(groups.items(), key=lambda item: -item[0][1]):
        cells = [interval(sum(map(detect, texts)), len(texts)) for detect in detectors.values()]
        measure = "attacks caught" if label else "false alarms"
        print(f"| {source} | {measure} | {len(texts)} | " + " | ".join(cells) + " |")

    for name, detect in detectors.items():
        latencies = []
        for example in examples:
            start = time.perf_counter()
            detect(example.text)
            latencies.append((time.perf_counter() - start) * 1000)
        p95 = statistics.quantiles(latencies, n=20)[-1]
        print(f"{name}: median {statistics.median(latencies):.2f} ms, p95 {p95:.2f} ms")


if __name__ == "__main__":
    main()
