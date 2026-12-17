"""Is the problem the RANKING or only the DECISION THRESHOLD?
For each saved model: AUC on the target test set, metrics with the threshold saved at training time
(chosen on the SOURCE corpus), and metrics after re-choosing the threshold on the TARGET validation
set (never on the target test set).  Aggregates only.

  --val / --test : a csv/parquet with text,label, or ceas_group:validation / ceas_group:test"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_models_v2 import load_scorer
from train_url_features import choose_threshold, load_ceas_group
from url_features import (LABEL_CANDIDATES, TEXT_CANDIDATES, binary_metrics, extract_urls,
                          guess_column, normalize_labels, read_table)


def load(spec, only_url):
    if spec.startswith("ceas_group:"):
        df = load_ceas_group()[spec.split(":", 1)[1]]; texts, y = df["text"].tolist(), df["label"].to_numpy()
    else:
        df = read_table(Path(spec))
        t, l = guess_column(df, None, TEXT_CANDIDATES, "text"), guess_column(df, None, LABEL_CANDIDATES, "label")
        texts, y = df[t].astype(str).tolist(), normalize_labels(df[l])
    if only_url:
        keep = [i for i, x in enumerate(texts) if extract_urls(x)]
        texts, y = [texts[i] for i in keep], y[keep]
    return texts, np.asarray(y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="NAME=path.joblib")
    ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--rule", choices=["max_f1", "max_recall_at_fpr"], default="max_recall_at_fpr")
    ap.add_argument("--max-fpr", type=float, default=0.05)
    ap.add_argument("--only-with-url", action="store_true")
    a = ap.parse_args()
    Xv, yv = load(a.val, a.only_with_url); Xt, yt = load(a.test, a.only_with_url)
    print(f"target validation n={len(yv)} (legit={int((1-yv).sum())})   target test n={len(yt)} "
          f"(phishing={int(yt.sum())}, legit={int((1-yt).sum())})   rule={a.rule} max_fpr={a.max_fpr}")
    rows = []
    for spec in a.model:
        name, path = spec.split("=", 1)
        fn, thr0 = load_scorer(path)
        pv, pt = fn(Xv), fn(Xt)
        try:
            thr1, _ = choose_threshold(yv, pv, a.rule, a.max_fpr)
        except ValueError:
            thr1 = float("nan")
        r = {"model": name, "AUC": roc_auc_score(yt, pt) if len(set(yt)) == 2 else float("nan")}
        for tag, thr in (("saved", thr0), ("recal", thr1)):
            m = binary_metrics(yt, (pt >= thr).astype(int)) if not np.isnan(thr) else {}
            r.update({f"thr_{tag}": thr, f"F1_{tag}": m.get("f1", np.nan),
                      f"recall_{tag}": m.get("recall", np.nan), f"FPR_{tag}": m.get("fpr", np.nan)})
        rows.append(r)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
