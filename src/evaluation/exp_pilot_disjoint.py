"""Fix for the transfer errors on the single-source pilot (80 emails): train the URL-only RF on CEAS,
but REMOVE from train and validation (a) the pilot emails themselves and (b) every email whose TF-IDF
cosine similarity to a pilot email is >= --tau (near-duplicates).  This is the roadmap's option (ii):
a documented disjoint evaluation set.  Threshold chosen on the cleaned CEAS validation (max_recall_at_fpr).
Reports the confusion matrix and splits every error into what a URL-only model can and cannot fix:
  FN without any link  -> impossible for a URL-only model (no signal)
  FN with a link       -> fixable (model / data)
  FP with a link       -> fixable
  FP without a link    -> prior of the all-zero vector
Saves: the 3 models (models/url_v1_pilot_disjoint), a metrics CSV and a figure (results/).
Aggregates only; 3 seeds (RF is stochastic)."""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_outputs import fig_confusion, save_bundle, save_csv
from recalibrate_eval import load
from train_url_features import choose_threshold, make_model
from url_features import binary_metrics, featurize, norm_hash


def near_dup_mask(train_texts, pilot_texts, tau):
    vec = TfidfVectorizer(min_df=2, max_features=200_000, sublinear_tf=True).fit(train_texts)
    S = (vec.transform(train_texts) @ vec.transform(pilot_texts).T).toarray()
    exact = np.isin([norm_hash(t) for t in train_texts], [norm_hash(t) for t in pilot_texts])
    return exact | (S.max(axis=1) >= tau), int(exact.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", default=str(ROOT / "data/audit/cyb5_experiment38_pilot/pilot_manifest_ceas_only.csv"))
    ap.add_argument("--ceas-train", default="ceas_group:train"); ap.add_argument("--ceas-val", default="ceas_group:validation")
    ap.add_argument("--tau", type=float, default=0.9); ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    ap.add_argument("--rule", default="max_recall_at_fpr"); ap.add_argument("--max-fpr", type=float, default=0.05)
    ap.add_argument("--save-dir", default=str(ROOT / "models" / "url_v1_pilot_disjoint"))
    a = ap.parse_args()

    tp_, yp = load(a.pilot, False); ttr, ytr = load(a.ceas_train, False); tva, yva = load(a.ceas_val, False)
    rm_tr, ex_tr = near_dup_mask(ttr, tp_, a.tau); rm_va, ex_va = near_dup_mask(tva, tp_, a.tau)
    print(f"pilot n={len(yp)} ({int(yp.sum())} phishing / {int((1-yp).sum())} legit)")
    print(f"removed from CEAS train: {int(rm_tr.sum())} (exact {ex_tr}) of {len(ytr)} | from validation: {int(rm_va.sum())} (exact {ex_va}) of {len(yva)}  [tau={a.tau}]")
    Xtr, ytr = featurize(np.array(ttr, dtype=object)[~rm_tr]), ytr[~rm_tr]
    Xva, yva = featurize(np.array(tva, dtype=object)[~rm_va]), yva[~rm_va]
    Xp = featurize(tp_); has = Xp[:, 0] > 0
    print(f"pilot emails with a link: {int(has.sum())}/{len(yp)} ({has.mean():.0%}); positives with a link: "
          f"{int(has[yp == 1].sum())}/{int(yp.sum())}  -> recall ceiling of any URL-only model = {has[yp == 1].mean():.2f}\n")
    rows = []
    for s in a.seeds:
        m = make_model("rf", s).fit(Xtr, ytr)
        thr, _ = choose_threshold(yva, m.predict_proba(Xva)[:, 1], a.rule, a.max_fpr)
        pred = (m.predict_proba(Xp)[:, 1] >= thr).astype(int)
        f = binary_metrics(yp, pred); e = binary_metrics(yp[has], pred[has])
        save_bundle(a.save_dir, "URL_RF_PILOT_DISJOINT", "rf", m, thr, s, threshold_rule=a.rule, max_fpr=a.max_fpr,
                    train_source="ceas_group_minus_pilot_and_near_duplicates", tau=a.tau, train_size=int(len(ytr)))
        rows.append({"seed": s, "thr": thr, "TN": f["tn"], "FP": f["fp"], "FN": f["fn"], "TP": f["tp"],
                     "F1": f["f1"], "recall": f["recall"], "FPR": f["fpr"], "acc": f["accuracy"],
                     "F1_withURL": e["f1"], "recall_withURL": e["recall"], "FPR_withURL": e["fpr"],
                     "FN_noURL": int(((yp == 1) & (pred == 0) & ~has).sum()), "FN_withURL": int(((yp == 1) & (pred == 0) & has).sum()),
                     "FP_withURL": int(((yp == 0) & (pred == 1) & has).sum()), "FP_noURL": int(((yp == 0) & (pred == 1) & ~has).sum())})
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    print("\nmean +/- sd over seeds:")
    for c in ["F1", "recall", "FPR", "acc", "F1_withURL", "recall_withURL", "FPR_withURL", "FN_noURL", "FN_withURL", "FP_withURL"]:
        print(f"  {c:15s} {df[c].mean():.3f} +/- {df[c].std(ddof=0):.3f}")
    csv = save_csv(df, "exp_pilot_disjoint.csv")
    fig = fig_confusion(df.iloc[0], f"URL RF entraîné sur CEAS sans le pilote (graine {int(df.iloc[0]['seed'])}, n={len(yp)})",
                        "pilot_disjoint_confusion.png")
    print(f"\nSaved models : {a.save_dir}  (url_rf_seed*.joblib)\nSaved metrics: {csv}\nSaved figure : {fig}")


if __name__ == "__main__":
    main()
