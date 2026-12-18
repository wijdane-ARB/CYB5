"""Quel .joblib correspond à TFIDF_HISTORIQUE ? Agrégats + coefficients de tokens listés."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.url_features import extract_urls  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MANIFEST = "data/audit/cyb5_experiment38_pilot/pilot_manifest_ceas_only.csv"
TOKENS = ["http", "https", "hxxp", "hxxps", "www", "com", "net", "org",
          "support", "site", "info", "online", "link", "example"]

pred = pd.read_csv(sys.argv[1])
ref = pred[pred["model"].astype(str).str.startswith("TFIDF") & (pred["condition"] == "clean")]
ref_auc = roc_auc_score(ref["label"].astype(int), ref["score"].astype(float))
print(f"AUC de référence (TFIDF_HISTORIQUE, clean) = {ref_auc:.4f}")

m = pd.read_csv(MANIFEST)
texts = m["text"].astype(str).tolist()
y = m["label"].astype(int).to_numpy()
has = np.array([len(extract_urls(t)) > 0 for t in texts])


def find(o, attr):
    if hasattr(o, attr):
        return o
    if isinstance(o, dict):
        for v in o.values():
            if hasattr(v, attr):
                return v
    return None


for p in sorted(Path("models").glob("*.joblib")):
    print(f"\n=== {p.name}")
    try:
        o = joblib.load(p)
        if isinstance(o, dict):
            print("  clés:", {k: (v if isinstance(v, (str, int, float, bool)) else type(v).__name__)
                              for k, v in o.items()})
        pipe = find(o, "predict_proba")
        s = pipe.predict_proba(texts)[:, 1]
        a_all = roc_auc_score(y, s)
        a_url = roc_auc_score(y[has], s[has])
        flag = "  <== CORRESPOND" if abs(a_all - ref_auc) < 1e-3 else ""
        print(f"  AUC tous={a_all:.4f} | avec URL={a_url:.4f}{flag}")
        vec = clf = None
        if hasattr(pipe, "named_steps"):
            for st in pipe.named_steps.values():
                vec = st if hasattr(st, "vocabulary_") else vec
                clf = st if hasattr(st, "coef_") else clf
        if vec is not None and clf is not None:
            coef = clf.coef_.ravel()
            out = {t: round(float(coef[vec.vocabulary_[t]]), 3) for t in TOKENS if t in vec.vocabulary_}
            print("  coef (>0 = classe 1):", out)
            print("  absents du vocabulaire:", [t for t in TOKENS if t not in vec.vocabulary_])
    except Exception as e:
        print("  échec:", type(e).__name__, str(e)[:200])