"""Résumé 'clean' par run depuis un CSV au format partagé. Agrégats uniquement."""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
df = pd.read_csv(sys.argv[1])
print("colonnes:", df.columns.tolist())
print("conditions:", sorted(df["condition"].unique()))
cl = df[df["condition"] == "clean"]
rng = np.random.default_rng(0)
for key, g in cl.groupby(["model", "model_version", "seed"], dropna=False):
    y = g["label"].to_numpy().astype(int)
    p = g["pred"].to_numpy().astype(int)
    s = g["score"].to_numpy(float)
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boot.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{key} n={len(y)} TP={tp} FP={fp} TN={tn} FN={fn} "
          f"recall={tp/(tp+fn):.3f} FPR={fp/(fp+tn):.3f} "
          f"AUC={roc_auc_score(y, s):.3f} [{lo:.2f}-{hi:.2f}]")