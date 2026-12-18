"""Texte seul vs lien seul vs fusion texte+lien, memes donnees et meme protocole.
Entrainement : CEAS train. Seuils : CEAS validation (max_recall_at_fpr). Les tests ne servent a aucun reglage.
La fusion utilise des probabilites hors-pli groupees par domaine du premier lien.
Test de conflit (SYNTHETIQUE) : emails legitimes sans lien du test CEAS + un lien Nazario ajoute.
Les liens ne sont jamais ouverts ; aucun texte n'est affiche.

  python src/evaluation/exp_fusion.py --nazario data/processed/nazario_external.csv \
      --other-test data/phishing_validation/processed/test.parquet
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_host_disjoint import reg_domain
from exp_outputs import save_csv
from fusion_v2 import FusionModel, make_text_model
from recalibrate_eval import load
from train_url_features import choose_threshold
from url_features import binary_metrics, extract_urls
from url_models_v2 import make_model_v2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nazario", required=True); ap.add_argument("--other-test", required=True)
    ap.add_argument("--url-kind", default="ens", choices=["ens", "hgb", "lr_ngram"])
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--max-fpr", type=float, default=0.05)
    a = ap.parse_args()

    Xtr, ytr = load("ceas_group:train", False); Xva, yva = load("ceas_group:validation", False)
    tests = {"CEAS": load("ceas_group:test", False), "autre": load(a.other_test, False)}
    naz = load(a.nazario, False)[0]
    groups = np.array([reg_domain(extract_urls(t)[0]) if extract_urls(t) else f"sans_lien_{i}"
                       for i, t in enumerate(Xtr)])

    links = [u for t in naz for u in extract_urls(t)[:1]]
    clean = [t for t, y in zip(*tests["CEAS"]) if y == 0 and not extract_urls(t)]
    rng = np.random.default_rng(a.seed)
    conflict = [f"{t}\n{links[rng.integers(len(links))]}" for t in clean] if links else []

    models = {"texte": make_text_model(a.seed), "lien": make_model_v2(a.url_kind, a.seed),
              "fusion": FusionModel(a.url_kind, a.seed)}
    out_dir = ROOT / "models" / "fusion"; out_dir.mkdir(parents=True, exist_ok=True)
    thr, score = {}, {}
    for name, m in models.items():
        print(f"entrainement : {name} ...", flush=True)
        m.fit(Xtr, ytr, groups=groups) if name == "fusion" else m.fit(Xtr, ytr)
        score[name] = lambda X, m=m: m.predict_proba(X)[:, 1]
        thr[name], _ = choose_threshold(yva, score[name](Xva), "max_recall_at_fpr", a.max_fpr)
        joblib.dump({"name": name, "pipeline": m, "threshold": thr[name], "seed": a.seed,
                     "train_source": "ceas_group:train"}, out_dir / f"{name}_seed{a.seed}.joblib")

    def predict(name, X):
        if name == "fusion_ou_lien":      # regle prudente : un lien juge dangereux suffit
            return predict("fusion", X) | predict("lien", X)
        return (score[name](X) >= thr[name]).astype(int)

    rows = []
    for name in [*models, "fusion_ou_lien"]:
        r = {"modele": name}
        for tag, (X, y) in tests.items():
            m = binary_metrics(y, predict(name, X))
            r.update({f"{tag}_F1": m["f1"], f"{tag}_rappel": m["recall"], f"{tag}_FPR": m["fpr"]})
        r["Nazario_rappel"] = float(predict(name, naz).mean())
        r["conflit_signales"] = float(predict(name, conflict).mean()) if conflict else float("nan")
        rows.append(r)
    df = pd.DataFrame(rows)
    print(f"\nconflit = {len(conflict)} emails legitimes sans lien + un lien Nazario (synthetique)\n")
    print(df.round(3).to_string(index=False))

    csv = save_csv(df, "exp_fusion.csv")
    cols = ["CEAS_rappel", "CEAS_FPR", "autre_FPR", "Nazario_rappel", "conflit_signales"]
    ax = df.set_index("modele")[cols].T.plot.bar(figsize=(10, 4.8), rot=0, width=0.8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7, padding=2)
    ax.set_ylim(0, 1.12); ax.set_title("Texte seul, lien seul et fusion")
    ax.legend(title=None, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig = ROOT / "results" / "figures" / "fusion_comparaison.png"; fig.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(fig, dpi=150); plt.close()
    print(f"\nModeles : {out_dir}\nMetriques : {csv}\nFigure : {fig}")


if __name__ == "__main__":
    main()