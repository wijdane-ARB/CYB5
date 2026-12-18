"""Compare saved models on ONE labelled file with: metrics, Wilson CI (recall/FPR), bootstrap CI (F1),
exact McNemar test vs a baseline, and results split by has_url / no_url. Prints aggregates only."""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import joblib, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from url_features import (LABEL_CANDIDATES, TEXT_CANDIDATES, binary_metrics, extract_urls,
                          featurize, guess_column, normalize_labels, read_table, wilson)


def load_scorer(path):
    b = joblib.load(path)
    obj = b["pipeline"] if isinstance(b, dict) and "pipeline" in b else b
    pos = list(obj.classes_).index(1)
    thr = float(b.get("threshold", 0.5)) if isinstance(b, dict) else 0.5
    if isinstance(b, dict) and "feature_names" in b:      # v1 URL bundle: takes feature vectors
        return (lambda texts: obj.predict_proba(featurize(texts))[:, pos]), thr
    return (lambda texts: obj.predict_proba(texts)[:, pos]), thr    # v2 / TF-IDF: raw text


def boot_f1(y, pred, n=1000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); v = []
    for _ in range(n):
        s = rng.choice(idx, len(idx)); v.append(binary_metrics(y[s], pred[s])["f1"])
    return np.percentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True); ap.add_argument("--text-col"); ap.add_argument("--label-col")
    ap.add_argument("--model", action="append", required=True, help="NAME=path.joblib[:threshold]")
    ap.add_argument("--baseline", required=True, help="NAME of the reference model")
    ap.add_argument("--only-with-url", action="store_true", help="keep only emails that contain at least one URL")
    a = ap.parse_args()
    df = read_table(Path(a.data))
    t = guess_column(df, a.text_col, TEXT_CANDIDATES, "text"); l = guess_column(df, a.label_col, LABEL_CANDIDATES, "label")
    texts, y = df[t].astype(str).tolist(), normalize_labels(df[l])
    has = np.array([len(extract_urls(x)) > 0 for x in texts])
    if a.only_with_url:
        keep = np.flatnonzero(has)
        texts, y, has = [texts[i] for i in keep], y[keep], has[keep]
        if len(y) == 0:
            sys.exit("No email with a URL in this file.")
    preds, scores, rows = {}, {}, []
    for spec in a.model:
        name, rest = spec.split("=", 1); path, _, thr = rest.partition(":")
        fn, thr0 = load_scorer(path); thr = float(thr) if thr else thr0
        scores[name] = fn(texts); preds[name] = (scores[name] >= thr).astype(int)
    base = preds[a.baseline]
    for name, p in preds.items():
        m = binary_metrics(y, p); lo, hi = boot_f1(y, p)
        rl, rh = wilson(m["tp"], m["tp"] + m["fn"]); fl, fh = wilson(m["fp"], m["fp"] + m["tn"])
        b = int(((base != y) & (p == y)).sum()); c = int(((base == y) & (p != y)).sum())
        pv = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        mu = binary_metrics(y[has], p[has]); mn = binary_metrics(y[~has], p[~has]) if (~has).any() else {"recall": float("nan")}
        rows.append({"model": name, "F1": m["f1"], "F1_CI95": f"[{lo:.2f},{hi:.2f}]", "precision": m["precision"],
                     "AUC": float(roc_auc_score(y, scores[name])) if len(set(y)) == 2 else float("nan"),
                     "recall": m["recall"], "recall_CI": f"[{rl:.2f},{rh:.2f}]", "FPR": m["fpr"],
                     "FPR_CI": f"[{fl:.2f},{fh:.2f}]", "acc": m["accuracy"],
                     "recall_withURL": mu["recall"], "recall_noURL": mn["recall"],
                     "McNemar_p_vs_base": pv, "fixed/broken_vs_base": f"{b}/{c}"})
    print(f"n={len(y)}  positives={int(y.sum())}  with_url={int(has.sum())}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
