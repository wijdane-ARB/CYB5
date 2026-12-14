"""Private in-memory observations to JSON aggregates, without row identifiers."""
from collections import Counter
import math
from statistics import mean, median, quantiles, stdev

FORMAT = "cyb5_english_aggregate_v1"
TRIALS = {key: ("42", "123", "2026") for key in (
    "distil_original_fixed", "distil_original_calibrated",
    "distil_adapted_fixed", "distil_adapted_calibrated", "url_rf")}
TRIALS.update({key: ("fixed",) for key in ("tfidf_lr", "url_lr", "qwen")})
METRICS = ("f1", "precision", "recall", "fpr")

def ratio(a, b):
    return a / b if b else None

def aggregate(labels, rows):
    """rows[key] = (prediction or None, status, ms, prompt tokens, output tokens)."""
    conf = Counter()
    status = Counter()
    latency = []
    pt = gt = 0
    for key, col in labels.items():
        value, mark, ms, prompt, generated = rows[key]
        status[mark] += 1
        if ms is not None and math.isfinite(ms) and ms >= 0:
            latency.append(ms)
        pt += prompt
        gt += generated
        if value is not None:
            conf[col, value] += 1
    tn, fp, fn, tp = (conf[pair] for pair in ((0, 0), (0, 1), (1, 0), (1, 1)))
    count = tn + fp + fn + tp
    complete = count == len(labels)
    comparable = complete and len(set(labels.values())) == 2
    return {
        "eligible": len(labels), "evaluated": count, "failed": len(labels) - count,
        "label_support": {"legitimate": sum(y == 0 for y in labels.values()),
                          "phishing": sum(y == 1 for y in labels.values())},
        "status": "complete" if comparable else ("single_class" if complete else "incomplete"),
        "output_status_counts": dict(sorted(status.items())),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "matrix_coverage": "entire_condition" if complete else "scored_subset_only",
        "metrics": dict(precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                        f1=ratio(2 * tp, 2 * tp + fp + fn), fpr=ratio(fp, fp + tn))
                   if comparable else dict.fromkeys(METRICS),
        "latency_ms": dict(n=len(latency), mean=mean(latency) if latency else None,
                           p50=median(latency) if latency else None,
                           p95=quantiles(latency, n=100, method="inclusive")[94] if len(latency) > 1
                           else (latency[0] if latency else None)),
        "qwen_tokens": dict(prompt=pt, generated=gt),
    }

def summarize(trials):
    output = []
    for model, seeds in TRIALS.items():
        for cond in ("clean", "format"):
            rows = [r for r in trials if r["system"] == model and r["condition"] == cond]
            if not rows:
                continue
            stats = {}
            for name in (*METRICS, "f1_degradation", "mean_ms", "p50_ms", "p95_ms"):
                vals = []
                for row in rows:
                    val = (row["result"]["latency_ms"][name.removesuffix("_ms")]
                           if name.endswith("_ms") else
                           row.get(name) if name == "f1_degradation" else row["result"]["metrics"][name])
                    if val is not None and row["result"]["status"] == "complete":
                        vals.append(val)
                stats[name] = {"defined_trials": len(vals),
                               "mean": mean(vals) if len(vals) == len(seeds) else None,
                               "sample_sd": stdev(vals) if len(vals) == len(seeds) and len(vals) > 1 else None}
            output.append({"system": model, "condition": cond, "expected_trials": len(seeds), "statistics": stats})
    return output
