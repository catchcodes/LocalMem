"""
recalc_f1.py
Re-compute F1 scores from an existing locomo10_test_results.json
using the v2 metric logic (PorterStemmer + locomo_tokenize,
Cat1 multi-answer, Cat3 semicolon-split, Cat5 skipped).

Usage:
    python recalc_f1.py [--input PATH] [--output PATH]
"""

import argparse
import json
import string
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    import regex
except ImportError:
    import re as regex

try:
    from nltk.stem import PorterStemmer

    _stemmer = PorterStemmer()
except ImportError:
    _stemmer = None

# ---------------------------------------------------------------------------
# Metric helpers (identical to test_locomo10_v2.py)
# ---------------------------------------------------------------------------


def locomo_tokenize(s: str) -> List[str]:
    s = str(s).replace(",", "")
    s = regex.sub(r"\b(a|an|the|and)\b", " ", s.lower())
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split()).split()


def _f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = locomo_tokenize(prediction)
    gt_tokens = locomo_tokenize(ground_truth)
    if _stemmer:
        pred_tokens = [_stemmer.stem(w) for w in pred_tokens]
        gt_tokens = [_stemmer.stem(w) for w in gt_tokens]
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def _f1_multi(prediction: str, ground_truth: str) -> float:
    """Category 1 (multi-hop): split by comma, take max F1 per GT, then mean."""
    predictions = [p.strip() for p in prediction.split(",")]
    ground_truths = [g.strip() for g in ground_truth.split(",")]
    return float(np.mean([max(_f1_score(p, gt) for p in predictions) for gt in ground_truths]))


def calculate_metrics(prediction: str, reference: str, category: int = 0) -> Dict[str, float]:
    """
    V2 F1 only (category-aware):
      Cat1: multi-answer comma-split F1 mean
      Cat3: reference takes first segment before semicolon
      Other: standard token-level F1
    """
    if not prediction or not reference:
        return {"f1": 0.0}
    prediction = str(prediction).strip()
    reference = str(reference).strip()

    if category == 1:
        f1 = _f1_multi(prediction, reference)
    elif category == 3:
        f1 = _f1_score(prediction, reference.split(";")[0].strip())
    else:
        f1 = _f1_score(prediction, reference)
    return {"f1": f1}


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------


def _stats(values: List[float]) -> dict:
    if not values:
        return {"mean": 0.0, "std": 0.0, "count": 0}
    arr = np.array(values)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "count": len(values),
    }


def aggregate(results: List[dict]) -> dict:
    overall: List[float] = []
    by_cat: Dict[int, List[float]] = defaultdict(list)
    for r in results:
        f1 = r["metrics"]["f1"]
        overall.append(f1)
        by_cat[r["category"]].append(f1)
    out = {"overall": _stats(overall)}
    for cat in sorted(by_cat):
        out[f"category_{cat}"] = _stats(by_cat[cat])
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DEFAULT_INPUT = "outputs/retrieval/locomo10_test_results.json"
DEFAULT_OUTPUT = "outputs/retrieval/locomo10_test_results_v2.json"


def main():
    parser = argparse.ArgumentParser(description="Recompute F1 with v2 metric logic.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to existing results JSON")
    # parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Path to save updated results JSON")
    args = parser.parse_args()

    input_path = Path(args.input)
    output = args.input.replace(".json", "_v2.json")
    output_path = Path(output)

    print(f"Loading: {input_path}")
    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    old_aggregated = data.get("aggregated_metrics", {})
    detailed = data.get("detailed_results", [])
    print(f"Total entries: {len(detailed)}")

    skipped = 0
    kept: List[dict] = []

    for entry in detailed:
        # Empty entries ({}) are Cat5 placeholders — skip them
        if not entry or "category" not in entry:
            skipped += 1
            continue

        cat = entry.get("category", 0)
        answer = entry.get("answer", "")
        reference = entry.get("reference", "")
        new_metrics = calculate_metrics(answer, reference, cat)
        entry = dict(entry)  # shallow copy to avoid mutating original
        entry["metrics"] = new_metrics
        kept.append(entry)

    new_aggregated = aggregate(kept)

    # Build comparison table
    _CAT_LABELS = {
        "overall": "Overall",
        "category_1": "Category 1",
        "category_2": "Category 2",
        "category_3": "Category 3",
        "category_4": "Category 4",
        "category_5": "Category 5",
    }
    print()
    print(f"{'Category':<14} {'Count':>6}  {'Old F1':>8}  {'New F1':>8}  {'Delta':>8}")
    print("-" * 52)
    for key, label in _CAT_LABELS.items():
        new_s = new_aggregated.get(key, {})
        old_s = old_aggregated.get(key, {}).get("f1", {})
        old_f1 = old_s.get("mean", float("nan")) if isinstance(old_s, dict) else float("nan")
        new_f1 = new_s.get("mean", float("nan"))
        count = new_s.get("count", 0)
        delta = new_f1 - old_f1
        print(f"{label:<14} {count:>6}  {old_f1:>8.4f}  {new_f1:>8.4f}  {delta:>+8.4f}")
    print()

    # Save output
    output_data = {
        "summary": data.get("summary", {}),
        "aggregated_metrics": new_aggregated,
        "detailed_results": kept,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
