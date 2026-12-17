"""Train URL-only v2 models and/or the URL+text fusion with the SAME protocol as Exp42:
threshold chosen on VALIDATION only; --eval-test evaluates once, last. Saves joblib bundles."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_url_features import METRICS, ROOT, choose_threshold, load_ceas_group, load_synthetic
from url_features import binary_metrics
from url_models_v2 import make_model_v2
from fusion_v2 import FusionModel


def build(kind, seed, splits=5):
    return FusionModel("ens", seed, splits) if kind == "fusion" else make_model_v2(kind, seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-source", choices=["synthetic", "ceas_group"], required=True)
    ap.add_argument("--synthetic-dir", type=Path)
    ap.add_argument("--text-col"); ap.add_argument("--label-col")
    ap.add_argument("--models", nargs="+", choices=["lr_ngram", "hgb", "ens", "fusion"], default=["ens", "fusion"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    ap.add_argument("--threshold-rule", choices=["max_f1", "max_recall_at_fpr"], default="max_recall_at_fpr")
    ap.add_argument("--max-fpr", type=float, default=0.05)
    ap.add_argument("--fusion-splits", type=int, default=5, help="CV folds of the fusion (3 = faster)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "url_v2")
    ap.add_argument("--eval-test", action="store_true")
    a = ap.parse_args()

    splits = (load_synthetic(a.synthetic_dir, a.text_col, a.label_col) if a.train_source == "synthetic"
              else load_ceas_group())
    tr, va = splits["train"], splits["validation"]
    Xtr, ytr, Xva, yva = tr["text"].tolist(), tr["label"].to_numpy(), va["text"].tolist(), va["label"].to_numpy()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report = {"experiment": "CYB-5 URL v2", "train_source": a.train_source,
              "threshold_rule": a.threshold_rule, "max_fpr": a.max_fpr, "models": []}
    for kind in a.models:
        for seed in ([42] if kind == "lr_ngram" else a.seeds):
            t0 = time.time()
            m = build(kind, seed, a.fusion_splits).fit(Xtr, ytr)
            pva = m.predict_proba(Xva)[:, 1]
            thr, _ = choose_threshold(yva, pva, a.threshold_rule, a.max_fpr)
            val = binary_metrics(yva, (pva >= thr).astype(int))
            val.update(auc=float(roc_auc_score(yva, pva)), auc_pr=float(average_precision_score(yva, pva)))
            entry = {"name": f"URL2_{kind}", "seed": seed, "threshold": thr, "validation": val}
            if a.eval_test and "test" in splits:
                te = splits["test"]; pte = m.predict_proba(te["text"].tolist())[:, 1]
                entry["test"] = binary_metrics(te["label"].to_numpy(), (pte >= thr).astype(int))
            joblib.dump({"name": f"URL2_{kind}", "pipeline": m, "threshold": thr, "seed": seed,
                         "train_source": a.train_source}, a.out_dir / f"url2_{kind}_seed{seed}.joblib")
            report["models"].append(entry)
            print(f"{kind:8s} seed={seed} thr={thr:.2f} VAL F1={val['f1']:.3f} recall={val['recall']:.3f} "
                  f"FPR={val['fpr']:.3f} AUC={val['auc']:.3f} AUC-PR={val['auc_pr']:.3f}  [{time.time()-t0:.0f}s]", flush=True)
    (METRICS / "url_v2_training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
