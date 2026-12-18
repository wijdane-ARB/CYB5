"""Templates et TLD du jeu synthétique par split. Données fictives."""
import sys
from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.url_features import extract_urls  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D = {k: pd.read_parquet(f"data/phishing_validation/processed/{n}.parquet")
     for k, n in (("train", "train"), ("val", "validation"), ("test", "test"))}


def tlds(texts):
    out = []
    for t in texts:
        for u in extract_urls(t):
            try:
                h = urlsplit("http://" + u if u.lower().startswith("www.") else u).hostname or ""
            except ValueError:
                continue
            if "." in h:
                out.append(h.rsplit(".", 1)[-1])
    return set(out)


T = {}
for k, df in D.items():
    T[k] = set(df["template_id"].astype(str))
    g = df.groupby(df["template_id"].astype(str))["label"].nunique()
    print(f"{k}: n={len(df)} templates={len(T[k])} templates avec 2 labels={int((g > 1).sum())}")
    cls = {c: tlds(df.loc[df["label"] == c, "text"]) for c in sorted(df["label"].unique())}
    for c, s in cls.items():
        print(f"   classe {c}: TLD={sorted(s)}")
    if len(cls) == 2:
        a, b = list(cls.values())
        print(f"   TLD communs aux deux classes: {sorted(a & b)}")
print("templates communs train/val:", len(T["train"] & T["val"]),
      "| train/test:", len(T["train"] & T["test"]), "| val/test:", len(T["val"] & T["test"]))