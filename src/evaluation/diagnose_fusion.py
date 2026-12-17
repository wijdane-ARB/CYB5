"""Diagnose a saved fusion model: which part carries the score, and is there a train/test gap?
Prints aggregates only. Use --show-terms K to also print the K most influential words of the text
model (single words/bigrams, useful to spot dataset artifacts)."""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import joblib, numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from train_url_features import load_ceas_group, load_synthetic
from url_features import (LABEL_CANDIDATES, TEXT_CANDIDATES, binary_metrics, extract_urls,
                          guess_column, normalize_labels, read_table)


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def report(tag, f, texts, y, thr):
    p_text = f.text_.predict_proba(texts)[:, 1]
    p_url = f.url_.predict_proba(texts)[:, 1]
    p_fus = f.predict_proba(texts)[:, 1]
    has = np.array([len(extract_urls(t)) > 0 for t in texts])
    m = binary_metrics(y, (p_fus >= thr).astype(int))
    print(f"[{tag}] n={len(y)}  with_URL={has.mean():.0%}")
    print(f"   AUC  text-only(URLs masked)={auc(y, p_text):.4f}   url-only={auc(y, p_url):.4f}   fusion={auc(y, p_fus):.4f}")
    if (~has).any():
        print(f"   AUC on mails WITHOUT any URL: text-only={auc(y[~has], p_text[~has]):.4f}")
    print(f"   fusion @thr={thr:.2f}: F1={m['f1']:.4f} recall={m['recall']:.4f} FPR={m['fpr']:.4f} acc={m['accuracy']:.4f}")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="models/url_v2/url2_fusion_seed42.joblib")
    ap.add_argument("--test", required=True, help="CSV/parquet with text,label (e.g. data/processed/ceas_group_test.csv)")
    ap.add_argument("--train-source", choices=["ceas_group", "synthetic"])
    ap.add_argument("--synthetic-dir", type=Path)
    ap.add_argument("--train-sample", type=int, default=3000)
    ap.add_argument("--show-terms", type=int, default=0)
    a = ap.parse_args()

    b = joblib.load(a.model); f, thr = b["pipeline"], float(b["threshold"])
    df = read_table(Path(a.test))
    t = guess_column(df, None, TEXT_CANDIDATES, "text"); l = guess_column(df, None, LABEL_CANDIDATES, "label")
    mt = report("TEST", f, df[t].astype(str).tolist(), normalize_labels(df[l]), thr)

    if a.train_source:
        sp = load_ceas_group() if a.train_source == "ceas_group" else load_synthetic(a.synthetic_dir, None, None)
        tr = sp["train"].sample(min(a.train_sample, len(sp["train"])), random_state=0)
        mr = report("TRAIN sample", f, tr["text"].tolist(), tr["label"].to_numpy(), thr)
        print(f"   train-test gap in F1 = {mr['f1'] - mt['f1']:+.4f}   (a large positive gap = overfitting)")

    print("\nMeta-model weights on [logit(p_text), has_url*logit(p_url), has_url]:",
          np.round(f.meta_.coef_[0], 2), "intercept", np.round(f.meta_.intercept_, 2))
    if a.show_terms:
        tf, clf = f.text_.named_steps["tfidf"], f.text_.named_steps["clf"]
        terms, w = tf.get_feature_names_out(), clf.coef_[0]
        o = np.argsort(w)
        print(f"\nTop {a.show_terms} text features -> LEGIT:   ", ", ".join(terms[o[:a.show_terms]]))
        print(f"Top {a.show_terms} text features -> PHISHING: ", ", ".join(terms[o[::-1][:a.show_terms]]))


if __name__ == "__main__":
    main()
