"""Shared helpers: save v1-compatible model bundles, metric CSVs and report figures."""
from __future__ import annotations
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METRICS, FIGS = ROOT / "results" / "metrics", ROOT / "results" / "figures"
sys.path.insert(0, str(ROOT / "src" / "models"))


def save_bundle(out_dir, name, kind, model, thr, seed, suffix="", **meta):
    """Same layout as train_url_features.py bundles, so compare_models_v2 / recalibrate_eval can load it."""
    from url_features import FEATURE_NAMES
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"url_{kind}{suffix}_seed{seed}.joblib"
    joblib.dump({"name": name, "kind": kind, "seed": seed, "pipeline": model, "feature_names": FEATURE_NAMES,
                 "threshold": float(thr), **meta}, path)
    return path


def save_csv(df, filename):
    METRICS.mkdir(parents=True, exist_ok=True); p = METRICS / filename; df.to_csv(p, index=False); return p


def _save(fig, filename):
    FIGS.mkdir(parents=True, exist_ok=True); p = FIGS / filename
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); return p


def fig_confusion(row, title, filename):
    tn, fp, fn, tp = (int(row[k]) for k in ("TN", "FP", "FN", "TP"))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    M = np.array([[tn, fp], [fn, tp]]); ax[0].imshow(M, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, str(M[i, j]), ha="center", va="center", fontsize=15,
                       color="white" if M[i, j] > M.max() / 2 else "black")
    ax[0].set_xticks([0, 1], ["prédit 0", "prédit 1"]); ax[0].set_yticks([0, 1], ["vrai 0", "vrai 1"])
    ax[0].set_title("Matrice de confusion")
    labels = ["FN\nsans lien", "FN\navec lien", "FP\navec lien", "FP\nsans lien"]
    vals = [int(row["FN_noURL"]), int(row["FN_withURL"]), int(row["FP_withURL"]), int(row["FP_noURL"])]
    bars = ax[1].bar(labels, vals, color=["#c0392b", "#e67e22", "#2980b9", "#7f8c8d"])
    for b, v in zip(bars, vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom")
    ax[1].set_ylabel("nombre d'emails"); ax[1].set_title("Origine des erreurs")
    fig.suptitle(title); return _save(fig, filename)


def fig_host(df, filename):
    metrics = ["AUC", "F1", "recall", "FPR"]; x = np.arange(len(metrics)); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, (_, r) in enumerate(df.iterrows()):
        vals = [float(r[m]) for m in metrics]
        bars = ax.bar(x + (k - 0.5) * w, vals, w, label=r["protocol"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, metrics); ax.set_ylim(0, 1.12); ax.legend()
    ax.set_title("CEAS (emails avec lien) : validation aléatoire vs sites disjoints")
    return _save(fig, filename)


def fig_nazario(df, filename):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); cfg = [c.replace("+ ", "+\n") for c in df["config"]]
    b = ax[0].bar(cfg, df["Naz_recall"], color="#27ae60")
    for bb, v in zip(b, df["Naz_recall"]):
        ax[0].text(bb.get_x() + bb.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    ax[0].set_ylim(0, 1.05); ax[0].set_title("Rappel sur vrais liens de phishing\n(Nazario, hors-pli par site)")
    x = np.arange(len(df)); w = 0.38
    for k, (col, lab) in enumerate((("CEAS_FPR", "FPR CEAS test"), ("other_FPR", "FPR jeu synthétique"))):
        bars = ax[1].bar(x + (k - 0.5) * w, df[col], w, label=lab)
        for bb, v in zip(bars, df[col]):
            ax[1].text(bb.get_x() + bb.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax[1].set_xticks(x, cfg); ax[1].set_ylim(0, 1.05); ax[1].legend(); ax[1].set_title("Fausses alertes sur emails légitimes avec lien")
    return _save(fig, filename)
