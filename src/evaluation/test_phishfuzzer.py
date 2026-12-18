"""Test externe : 178 emails prives en anglais de PhishFuzzer (91 phishing, 87 legitimes).
Aucun entrainement, aucun reglage : modeles et seuils sauvegardes par exp_fusion.py.
Deux versions des memes emails ([link] retire dans les deux) :
  corps      : objet + corps
  avec_liens : objet + corps + adresses du champ URL du jeu
Les liens ne sont jamais ouverts ; aucun texte n'est affiche.
Source (CC BY-NC 4.0) : Toth, Gruschka, Bisztray, arXiv:2511.21448, github.com/DataPhish/PhishFuzzer
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_outputs import save_csv
from url_features import binary_metrics, extract_urls, wilson

SRC = ROOT / "data" / "external" / "phishfuzzer" / "PhishFuzzer_emails_original_seed_v1.json"


def norm(t):
    return " ".join(str(t).lower().split())


def build(mail, with_links):
    body = re.sub(r"(?i)\[link\]", " ", mail["Body"] or "")
    text = f"{(mail['Subject'] or '').strip()}\n{body.strip()}"
    if with_links:
        text += "".join(f"\n{u}" for u in (mail["URL"] or []) if str(u) not in body)
    return text


def main():
    data = json.loads(SRC.read_text(encoding="utf-8"))
    mails = [m for m in data if m["Source"] == "Manual" and m["Language"] == "en" and m["Type"] in ("Phishing", "Valid")]
    y = np.array([int(m["Type"] == "Phishing") for m in mails])
    print(f"n={len(y)} (phishing={int(y.sum())}, legit={int((1 - y).sum())})")

    # recouvrement avec les donnees du projet (200 premiers caracteres du corps)
    keys = [k for k in (norm(m["Body"])[:200] for m in mails) if len(k) >= 60]
    for name in ("ceas_clean.csv", "nazario_external.csv"):
        p = ROOT / "data" / "processed" / name
        if p.is_file():
            blob = "\x00".join(norm(t) for t in pd.read_csv(p)["text"].astype(str))
            print(f"recouvrement avec {name} : {sum(k in blob for k in keys)} / {len(keys)}")

    models = {n: joblib.load(ROOT / "models" / "fusion" / f"{n}_seed42.joblib") for n in ("texte", "lien", "fusion")}
    rows = []
    for version, with_links in (("corps", False), ("avec_liens", True)):
        X = [build(m, with_links) for m in mails]
        has = np.array([bool(extract_urls(x)) for x in X])
        print(f"\n[{version}] emails avec lien : phishing {int(has[y == 1].sum())}, legit {int(has[y == 0].sum())}")
        pred = {n: (b["pipeline"].predict_proba(X)[:, 1] >= b["threshold"]).astype(int) for n, b in models.items()}
        pred["fusion_ou_lien"] = pred["fusion"] | pred["lien"]
        for name, p in pred.items():
            m = binary_metrics(y, p)
            rl, rh = wilson(m["tp"], m["tp"] + m["fn"]); fl, fh = wilson(m["fp"], m["fp"] + m["tn"])
            rows.append({"version": version, "modele": name, "TP": m["tp"], "FN": m["fn"], "FP": m["fp"], "TN": m["tn"],
                         "F1": m["f1"], "rappel": m["recall"], "rappel_IC95": f"[{rl:.2f},{rh:.2f}]",
                         "FPR": m["fpr"], "FPR_IC95": f"[{max(fl, 0):.2f},{fh:.2f}]"})
    df = pd.DataFrame(rows)
    print("\n" + df.round(3).to_string(index=False))

    csv = save_csv(df, "test_phishfuzzer.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (version, part) in zip(axes, df.groupby("version", sort=False)):
        part.set_index("modele")[["rappel", "FPR"]].plot.bar(ax=ax, rot=15, width=0.8)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
        ax.set_title(version); ax.set_xlabel(""); ax.set_ylim(0, 1.12)
    out = ROOT / "results" / "figures" / "test_phishfuzzer.png"; out.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle("Test externe PhishFuzzer (178 emails)"); fig.tight_layout(); fig.savefig(out, dpi=150)
    print(f"\nMetriques : {csv}\nFigure : {out}")


if __name__ == "__main__":
    main()