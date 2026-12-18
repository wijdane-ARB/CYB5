"""AUC / balanced accuracy des modèles URL-only sur CEAS-80. Agrégats uniquement."""
from __future__ import annotations
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.url_features import (  # noqa: E402
    FEATURE_NAMES, LABEL_CANDIDATES, TEXT_CANDIDATES,
    featurize, guess_column, normalize_labels, read_table,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MANIFEST = "data/audit/cyb5_experiment38_pilot/pilot_manifest_ceas_only.csv"
MODELS = [
    "models/url/url_lr_seed42.joblib",
    "models/url/url_rf_seed42.joblib",
    "models/url/url_rf_seed123.joblib",
    "models/url/url_rf_seed2026.joblib",
]


def bal_acc(y, p):
    return ((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean()) / 2


def boot(y, s, p, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n, a, b = len(y), [], []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        a.append(roc_auc_score(y[i], s[i]))
        b.append(bal_acc(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5]), np.percentile(b, [2.5, 97.5])


def report(name, y, s, p):
    auc = roc_auc_score(y, s)
    (a0, a1), (b0, b1) = boot(y, s, p)
    print(f"  {name:<22} n={len(y):<3} AUC={auc:.3f} [{a0:.2f}-{a1:.2f}] "
          f"balAcc={bal_acc(y, p):.3f} [{b0:.2f}-{b1:.2f}]")


df = read_table(Path(MANIFEST))
texts = df[guess_column(df, None, TEXT_CANDIDATES, "text")].astype(str).tolist()
y = normalize_labels(df[guess_column(df, None, LABEL_CANDIDATES, "label")])
X = featurize(texts)
has = X[:, FEATURE_NAMES.index("has_url")] == 1
prev = y.mean()
print(f"n={len(y)} prévalence={prev:.2f} avec URL={has.sum()} | "
      f"F1 de 'tout phishing' = {2 * prev / (1 + prev):.3f}")

for sub, m in (("tous", np.ones(len(y), bool)), ("avec URL", has)):
    print(f"\n### sous-ensemble : {sub}")
    print(" bases triviales :")
    report("has_url", y[m], has[m].astype(float), has[m].astype(int))
    ph = X[:, FEATURE_NAMES.index("any_plain_http")]
    report("any_plain_http", y[m], ph[m], ph[m].astype(int))
    print(" modèles :")
    for path in MODELS:
        d = joblib.load(path)
        s = d["pipeline"].predict_proba(X)[:, 1]
        report(Path(path).stem, y[m], s[m], (s[m] >= float(d["threshold"])).astype(int))