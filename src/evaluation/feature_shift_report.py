"""Which URL features mean the OPPOSITE in two corpora?  (counts/AUCs only, no text printed)
For every feature, among emails that contain a URL, compute its univariate AUC against the label
in corpus A and in corpus B.  AUC > 0.5: the feature goes up for phishing; < 0.5: it goes up for
legit.  A feature whose AUC is on opposite sides of 0.5 in A and B is a SHORTCUT of one corpus and
makes models trained on A fail on B (this is what gives AUC < 0.5 on the synthetic test).

  python src/evaluation/feature_shift_report.py --a ceas_group --b data/phishing_validation/processed/train.parquet
A / B = the word ceas_group (train split of the CEAS group split) or a csv/parquet with text,label."""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from train_url_features import load_ceas_group
from url_features import LABEL_CANDIDATES, TEXT_CANDIDATES, guess_column, normalize_labels, read_table
from url_features_v2 import FEATURE_FAMILIES_V2, FEATURE_NAMES_V2, featurize_v2


def load(spec):
    if spec == "ceas_group":
        df = load_ceas_group()["train"]; return df["text"].tolist(), df["label"].to_numpy()
    df = read_table(Path(spec))
    t, l = guess_column(df, None, TEXT_CANDIDATES, "text"), guess_column(df, None, LABEL_CANDIDATES, "label")
    return df[t].astype(str).tolist(), normalize_labels(df[l])


def aucs(spec):
    texts, y = load(spec)
    X = featurize_v2(texts); keep = X[:, 0] > 0           # column 0 = has_url
    X, y = X[keep], y[keep]
    print(f"  {spec}: {len(y)} emails with URL ({int(y.sum())} phishing / {int((1 - y).sum())} legit)")
    out = {}
    for j, n in enumerate(FEATURE_NAMES_V2):
        out[n] = float(roc_auc_score(y, X[:, j])) if len(set(y)) == 2 and X[:, j].std() > 0 else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--top", type=int, default=30); ap.add_argument("--margin", type=float, default=0.05)
    a = ap.parse_args()
    print("Loading and featurizing (cached) ...")
    A, B = aucs(a.a), aucs(a.b)
    fam = {n: f for f, names in FEATURE_FAMILIES_V2.items() for n in names}
    rows = []
    for n in FEATURE_NAMES_V2:
        x, y = A[n], B[n]
        if np.isnan(x) or np.isnan(y): continue
        flip = (x - .5) * (y - .5) < 0 and abs(x - .5) >= a.margin and abs(y - .5) >= a.margin
        rows.append((flip, abs(x - .5), fam[n], n, x, y))
    rows.sort(key=lambda r: (not r[0], -r[1]))
    print(f"\n{'family':14s} {'feature':28s} {'AUC_A':>6s} {'AUC_B':>6s}  verdict")
    for flip, _, f, n, x, y in rows[:a.top]:
        v = "FLIPS  <- shortcut of A" if flip else ("same direction" if (x - .5) * (y - .5) > 0 else "unclear")
        print(f"{f:14s} {n:28s} {x:6.3f} {y:6.3f}  {v}")
    print("\nFlips per family:")
    for f in FEATURE_FAMILIES_V2:
        r = [x for x in rows if x[2] == f]
        print(f"  {f:14s} {sum(x[0] for x in r)} flipping / {len(r)} features")


if __name__ == "__main__":
    main()
