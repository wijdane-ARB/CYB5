"""Diagnostic URL-only (CYB-5). Affiche des agrégats uniquement.
Les TLD ne sont listés que pour le jeu synthétique (fictif)."""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.url_features import (  # noqa: E402
    FEATURE_NAMES, LABEL_CANDIDATES, TEXT_CANDIDATES, binary_metrics,
    extract_urls, featurize, guess_column, normalize_labels, read_table, wilson,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", None)

DEFAULT_MODELS = [
    "models/url/url_lr_seed42.joblib",
    "models/url/url_rf_seed42.joblib",
]


def load(path):
    df = read_table(Path(path))
    tcol = guess_column(df, None, TEXT_CANDIDATES, "text")
    lcol = guess_column(df, None, LABEL_CANDIDATES, "label")
    texts = df[tcol].astype(str).tolist()
    y = normalize_labels(df[lcol])
    F = pd.DataFrame(featurize(texts), columns=FEATURE_NAMES)
    return df, texts, y, F


def single_feature_auc(F, y):
    m = F["has_url"].to_numpy() == 1
    ym = y[m]
    out = {}
    if len(set(ym)) < 2:
        return pd.Series(dtype=float)
    for n in FEATURE_NAMES:
        if n == "has_url":
            continue
        v = F.loc[m, n].to_numpy()
        out[n] = np.nan if np.ptp(v) == 0 else roc_auc_score(ym, v)
    return pd.Series(out)


def tlds(texts):
    res = []
    for t in texts:
        for u in extract_urls(t):
            try:
                h = urlsplit("http://" + u if u.lower().startswith("www.") else u).hostname or ""
            except ValueError:
                continue
            res.append(h.rsplit(".", 1)[-1] if "." in h else h)
    return res


ATTACKS = {
    "scheme_removed": lambda t: re.sub(r"(?i)\bhttps?://", "", t),
    "https_upgrade": lambda t: re.sub(r"(?i)\bhttp://", "https://", t),
}


def evaluate_model(path, texts, y):
    d = joblib.load(path)
    pipe, thr = d["pipeline"], float(d["threshold"])
    print(f"\n=== {Path(path).name} | seuil={thr:.4f} règle={d.get('threshold_rule')} "
          f"train={d.get('train_source')} n={d.get('train_size')}")
    last = pipe[-1]
    if hasattr(last, "coef_"):
        co = pd.Series(last.coef_.ravel(), index=d["feature_names"])
        print("coefficients LR (top 6 |coef|, après scaler éventuel):")
        print(co.reindex(co.abs().sort_values(ascending=False).index).head(6).round(3).to_string())

    def pred(tx):
        return (pipe.predict_proba(featurize(tx))[:, 1] >= thr).astype(int)

    base = pred(texts)
    has = featurize(texts)[:, FEATURE_NAMES.index("has_url")] == 1
    for name, mask in (("tous", np.ones(len(y), bool)), ("avec URL", has)):
        m = binary_metrics(y[mask], base[mask])
        print(f"[clean | {name}] n={m['n']} TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']} "
              f"recall={m['recall']:.3f} FPR={m['fpr']:.3f} F1={m['f1']:.3f}")
    for aname, fn in ATTACKS.items():
        att = [fn(t) for t in texts]
        changed = np.array([a != b for a, b in zip(texts, att)])
        ap = pred(att)
        elig = (y == 1) & (base == 1) & changed
        flips = int((elig & (ap == 0)).sum())
        rev = int(((y == 1) & (base == 0) & changed & (ap == 1)).sum())
        den = int(elig.sum())
        lo, hi = wilson(flips, den)
        print(f"[{aname}] textes modifiés={int(changed.sum())}/{len(y)} | "
              f"ASR={flips}/{den} (Wilson {lo:.2f}-{hi:.2f}) | flips inverses={rev}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--ceas80", default="data/audit/cyb5_experiment38_pilot/pilot_manifest_ceas_only.csv")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    a = ap.parse_args()

    sets = {}
    for name, p in (("synth_train", a.train), ("synth_val", a.val),
                    ("synth_test", a.test), ("ceas80", a.ceas80)):
        sets[name] = load(p)
        print(f"{name}: n={len(sets[name][2])} couverture URL={sets[name][3]['has_url'].mean():.3f}")

    print("\n### 1. AUC mono-variable (messages avec URL uniquement)")
    tab = pd.concat({k: single_feature_auc(v[3], v[2]) for k, v in sets.items()}, axis=1)
    tab = tab.reindex((tab["synth_train"] - 0.5).abs().sort_values(ascending=False).index)
    print(tab.round(3).head(14).to_string())

    print("\n### 2. Moyennes par classe (messages avec URL)")
    cols = ["any_plain_http", "frac_https", "n_hyphens_host_max", "longest_label_max",
            "host_len_max", "n_digits_max", "any_ip", "any_at", "any_punycode",
            "any_port", "any_shortener", "any_risky_tld"]
    for name, (df, texts, y, F) in sets.items():
        m = (F["has_url"] == 1).to_numpy()
        yy = y[m]
        g = F.loc[m, cols].groupby(yy).mean().round(3)
        g.insert(0, "n_url_msgs", pd.Series(yy).value_counts().sort_index())
        print(f"\n[{name}] (colonnes = classe 0 / 1)")
        print(g.T.to_string())

    print("\n### 3. Templates synthétiques")
    if all("template_id" in sets[k][0].columns for k in ("synth_train", "synth_val", "synth_test")):
        T = {k: sets[k][0]["template_id"].astype(str) for k in ("synth_train", "synth_val", "synth_test")}
        for k, s in T.items():
            print(f"{k}: {s.nunique()} templates")
        for k in ("synth_val", "synth_test"):
            print(f"{k}: part des messages dont le template est dans train = "
                  f"{T[k].isin(set(T['synth_train'])).mean():.3f}")
        y_tr = sets["synth_train"][2]
        mixed = pd.Series(y_tr).groupby(T["synth_train"].to_numpy()).nunique().gt(1).sum()
        print(f"templates train avec les deux labels: {int(mixed)}")
    else:
        print("colonne template_id absente d'un des jeux synthétiques")

    print("\n### 4. TLD du jeu synthétique train, par classe (données fictives)")
    df, texts, y, F = sets["synth_train"]
    for c in (0, 1):
        sub = [t for t, yy in zip(texts, y) if yy == c]
        print(f"classe {c}:", pd.Series(tlds(sub)).value_counts().head(8).to_dict())

    print("\n### 5. Modèles sauvegardés sur CEAS-80 (agrégats)")
    _, texts, y, _ = sets["ceas80"]
    for p in a.models:
        evaluate_model(p, texts, y)


if __name__ == "__main__":
    main()