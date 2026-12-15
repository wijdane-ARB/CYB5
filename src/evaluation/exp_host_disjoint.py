"""Is the CEAS result (F1 ~0.99 with URL features only) real signal or host fingerprinting?
Same RandomForest as the v1 baseline, emails WITH a URL, all CEAS splits pooled, 5 folds, threshold fixed at 0.5
(nothing tuned):
  random CV      : emails are split at random  -> the same website can be in train and in test
  host-disjoint  : emails pointing to the same registered domain stay in the same fold
If the score collapses when sites are disjoint, the model memorised sites (a shortcut of the corpus,
i.e. a leakage the group-by-text-hash split does not catch).  Also prints, per class, the share of test emails
whose domain was already seen in training under random CV.
Saves a metrics CSV and a figure (results/).  No model is saved: this experiment is a cross-validation.
Aggregates only."""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_outputs import fig_host, save_csv
from recalibrate_eval import load
from train_url_features import make_model
from url_features import binary_metrics, extract_urls, featurize

SECOND = {"co", "com", "org", "net", "gov", "edu", "ac"}


def reg_domain(url: str) -> str:
    cand = "http://" + url if url.lower().startswith("www.") else url
    try:
        host = (urlsplit(cand).hostname or "").lower()
    except ValueError:
        host = ""
    if not host or re.fullmatch(r"[\d.]+", host) or ":" in host:
        return host or url
    p = [x for x in host.split(".") if x]
    return ".".join(p[-3:]) if len(p) >= 3 and len(p[-1]) == 2 and p[-2] in SECOND else ".".join(p[-2:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specs", nargs="+", default=["ceas_group:train", "ceas_group:validation", "ceas_group:test"])
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    texts, y = [], []
    for s in a.specs:
        t, l = load(s, True); texts += t; y += list(l)
    y = np.asarray(y); X = featurize(texts)
    dom = np.array([reg_domain(extract_urls(t)[0]) for t in texts])
    print(f"{len(y)} emails with URL ({int(y.sum())} phishing / {int((1 - y).sum())} legit), "
          f"{len(set(dom))} distinct registered domains (first URL)")

    def run(name, splits):
        p = np.zeros(len(y)); seen = np.zeros(len(y), bool)
        for tr, te in splits:
            m = make_model("rf", a.seed).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
            seen[te] = np.isin(dom[te], np.unique(dom[tr]))
        mt = binary_metrics(y, (p >= 0.5).astype(int))
        return {"protocol": name, "AUC": roc_auc_score(y, p), "F1": mt["f1"], "recall": mt["recall"], "FPR": mt["fpr"],
                "domain_seen_phish": seen[y == 1].mean(), "domain_seen_legit": seen[y == 0].mean()}
    rows = [run("random CV", StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(X, y)),
            run("host-disjoint CV", GroupKFold(a.folds).split(X, y, dom))]
    print("\n(domain_seen_* = share of test emails whose domain was already in the training folds)\n")
    df = pd.DataFrame(rows); print(df.round(3).to_string(index=False))
    csv = save_csv(df, "exp_host_disjoint.csv"); fig = fig_host(df, "host_disjoint_comparison.png")
    print(f"\nSaved metrics: {csv}\nSaved figure : {fig}\n(no model saved: this experiment is a cross-validation)")


if __name__ == "__main__":
    main()
