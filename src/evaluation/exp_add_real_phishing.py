"""Experiment: does adding REAL phishing links (Nazario) to the training set fix the transfer problem?

Why: CEAS "phishing" = commercial spam, so a model trained on CEAS catches few real phishing links.
Nazario contains only phishing, so it can only ADD positives; the negatives stay CEAS legit.
Protocol (v1 features + the same RandomForest as the v1 baseline, emails WITH a URL only):
  * baseline            : RF trained on CEAS train only
  * +Nazario (weight w) : RF trained on CEAS train + Nazario URL emails (each weighted w)
  * Nazario is evaluated OUT-OF-FOLD: GroupKFold, emails pointing to the same host stay in the same fold,
    so a held-out phishing link is never seen (nor its host) during training.
  * threshold chosen on CEAS validation (max_recall_at_fpr); FPR is checked on TWO legit corpora
    (CEAS test and --other-test), never on Nazario (it has no legit emails).
Saves: final models trained on ALL Nazario URL emails (models/url_v1_nazario), a metrics CSV and a figure.
Aggregates only; no text printed."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_outputs import fig_nazario, save_bundle, save_csv
from recalibrate_eval import load
from train_url_features import choose_threshold, make_model
from url_features import binary_metrics, extract_urls, featurize


def _host(u):
    cand = "http://" + u if u.lower().startswith("www.") else u
    try:
        return (urlsplit(cand).hostname or "").lower()
    except ValueError:
        return ""


def host_of(text, i):
    u = extract_urls(text)
    return (_host(u[0]) or u[0]) if u else f"nohost{i}"


def summarize(y, p, thr):
    m = binary_metrics(y, (p >= thr).astype(int))
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")
    return m["f1"], m["recall"], m["fpr"], auc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ceas-train", default="ceas_group:train"); ap.add_argument("--ceas-val", default="ceas_group:validation")
    ap.add_argument("--ceas-test", default="ceas_group:test"); ap.add_argument("--nazario", required=True)
    ap.add_argument("--other-test", required=True, help="second corpus with both classes and URLs")
    ap.add_argument("--weights", nargs="+", type=float, default=[1, 10, 30])
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rule", default="max_recall_at_fpr"); ap.add_argument("--max-fpr", type=float, default=0.05)
    ap.add_argument("--save-dir", default=str(ROOT / "models" / "url_v1_nazario"))
    a = ap.parse_args()

    def feats(spec, url_only):
        t, y = load(spec, False); X = featurize(t)
        k = X[:, 0] > 0 if url_only else np.ones(len(y), bool)
        return X[k], y[k], [t[i] for i in np.flatnonzero(k)]
    Xtr, ytr, _ = feats(a.ceas_train, False)           # same as v1: train keeps every email
    Xva, yva, _ = feats(a.ceas_val, True)
    Xte, yte, _ = feats(a.ceas_test, True)
    Xot, yot, _ = feats(a.other_test, True)
    Xn, yn, tn = feats(a.nazario, True)
    groups = np.array([host_of(t, i) for i, t in enumerate(tn)])
    print(f"train CEAS n={len(ytr)} | CEAS val(URL) n={len(yva)} | CEAS test(URL) n={len(yte)} | "
          f"{Path(a.other_test).name}(URL) n={len(yot)} | Nazario(URL) n={len(yn)} in {len(set(groups))} host groups")

    rows = []
    # ---- baseline
    m = make_model("rf", a.seed).fit(Xtr, ytr)
    thr, _ = choose_threshold(yva, m.predict_proba(Xva)[:, 1], a.rule, a.max_fpr)
    pn = m.predict_proba(Xn)[:, 1]
    r = {"config": "CEAS only (baseline)", "thr": thr, "Naz_recall": float((pn >= thr).mean())}
    for tag, X, y in (("CEAS", Xte, yte), ("other", Xot, yot)):
        f1, rec, fpr, auc = summarize(y, m.predict_proba(X)[:, 1], thr)
        r.update({f"{tag}_F1": f1, f"{tag}_recall": rec, f"{tag}_FPR": fpr, f"{tag}_AUC": auc})
    rows.append(r)
    # ---- + Nazario, out-of-fold
    k = min(a.folds, len(set(groups)))
    for w in a.weights:
        oof = np.zeros(len(yn)); per = {"thr": [], "CEAS": [], "other": []}
        for tr_i, te_i in GroupKFold(n_splits=k).split(Xn, yn, groups):
            X = np.vstack([Xtr, Xn[tr_i]]); y = np.concatenate([ytr, yn[tr_i]])
            sw = np.concatenate([np.ones(len(ytr)), np.full(len(tr_i), w)])
            m = make_model("rf", a.seed).fit(X, y, clf__sample_weight=sw)
            thr, _ = choose_threshold(yva, m.predict_proba(Xva)[:, 1], a.rule, a.max_fpr)
            oof[te_i] = m.predict_proba(Xn[te_i])[:, 1] >= thr
            per["thr"].append(thr)
            for tag, Xe, ye in (("CEAS", Xte, yte), ("other", Xot, yot)):
                per[tag].append(summarize(ye, m.predict_proba(Xe)[:, 1], thr))
        r = {"config": f"+ Nazario, weight {w:g}", "thr": float(np.mean(per["thr"])), "Naz_recall": float(oof.mean())}
        for tag in ("CEAS", "other"):
            f1, rec, fpr, auc = np.nanmean(np.array(per[tag]), axis=0)
            r.update({f"{tag}_F1": f1, f"{tag}_recall": rec, f"{tag}_FPR": fpr, f"{tag}_AUC": auc})
        rows.append(r)
    print(f"\n(Naz_recall = recall on held-out real phishing links; CEAS_/other_ = emails with URL; "
          f"threshold chosen on CEAS validation, rule={a.rule}, max_fpr={a.max_fpr})\n")
    df = pd.DataFrame(rows); print(df.round(3).to_string(index=False))
    # final deployable models: CEAS train + ALL Nazario URL emails, threshold on CEAS validation
    for w in a.weights:
        X = np.vstack([Xtr, Xn]); y = np.concatenate([ytr, yn]); sw = np.concatenate([np.ones(len(ytr)), np.full(len(yn), w)])
        m = make_model("rf", a.seed).fit(X, y, clf__sample_weight=sw)
        thr, _ = choose_threshold(yva, m.predict_proba(Xva)[:, 1], a.rule, a.max_fpr)
        save_bundle(a.save_dir, f"URL_RF_NAZARIO_W{w:g}", "rf", m, thr, a.seed, suffix=f"_naz_w{w:g}",
                    threshold_rule=a.rule, max_fpr=a.max_fpr, train_source="ceas_group+nazario_all_url_emails",
                    nazario_weight=float(w), train_size=int(len(y)),
                    note="trained on ALL Nazario URL emails: do not evaluate recall on Nazario with this model")
    csv = save_csv(df, "exp_add_real_phishing.csv"); fig = fig_nazario(df, "nazario_enrichment.png")
    print(f"\nSaved models : {a.save_dir}  (url_rf_naz_w*_seed{a.seed}.joblib)\nSaved metrics: {csv}\nSaved figure : {fig}")


if __name__ == "__main__":
    main()
