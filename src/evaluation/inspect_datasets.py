"""Which file should I use? Lists every table under data/, with rows, label balance and URL coverage
(counts only, never any text), checks whether pilot files overlap with the CEAS train/validation/test
split, and can export the held-out CEAS test split as a CSV for compare_models_v2.py.

  python src/evaluation/inspect_datasets.py
  python src/evaluation/inspect_datasets.py --export-group-test
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import pandas as pd

ROOT0 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT0 / "src" / "models"))
from url_features import (LABEL_CANDIDATES, TEXT_CANDIDATES, extract_urls, norm_hash,
                          normalize_labels, read_table)


def first(cols, cands):
    return next((c for c in cands if c in cols), None)


def describe(path: Path, root: Path):
    rel = path.relative_to(root)
    if "private" in path.parts:
        print(f"  [skipped: private folder] {rel}"); return
    try:
        df = read_table(path)
    except Exception as e:
        print(f"  [unreadable] {rel}: {e}"); return
    t, l = first(df.columns, TEXT_CANDIDATES), first(df.columns, LABEL_CANDIDATES)
    line = f"  {rel}   rows={len(df)}"
    if t and l:
        try:
            y = normalize_labels(df[l]); line += f"  phishing={int(y.sum())} legit={int((1 - y).sum())}"
        except Exception:
            line += f"  labels={df[l].value_counts().to_dict()}"
        has = df[t].astype(str).map(lambda x: len(extract_urls(x)) > 0)
        line += f"  with_URL={has.mean():.0%}  -> readable (text col '{t}', label col '{l}')"
        if "clean" in path.name.lower():
            line += "\n     !! full corpus = train+validation+test mixed: NEVER use it as the test set"
    else:
        line += f"  columns={list(df.columns)[:8]}"
    print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT0)
    ap.add_argument("--export-group-test", action="store_true")
    a = ap.parse_args(); root = a.root
    data = root / "data"
    print("=== 1. Tables found under data/ ===")
    files = sorted(p for p in data.rglob("*") if p.suffix.lower() in (".csv", ".parquet"))
    if not files:
        print("  none found - run this from the repository root, or pass --root")
    for p in files:
        describe(p, root)

    ids = {n: root / "results" / "metrics" / f"group_{n}_ids.csv" for n in ("train", "validation", "test")}
    ceas_path = root / "data" / "processed" / "ceas_clean.csv"
    print("\n=== 2. CEAS group split (what --train-source ceas_group uses) ===")
    if not (ceas_path.is_file() and all(p.is_file() for p in ids.values())):
        print("  ceas_clean.csv or group_*_ids.csv missing: cannot rebuild the split"); return
    ceas = pd.read_csv(ceas_path).dropna(subset=["text", "label", "text_hash"])
    split_of = {}
    for n, p in ids.items():
        h = pd.read_csv(p)["text_hash"]
        split_of.update({x: n for x in h})
        print(f"  {n:10s} {len(h)} ids   ({p.relative_to(root)})")
    ceas["split"] = ceas["text_hash"].map(split_of)
    sets = {n: {norm_hash(t) for t in ceas.loc[ceas.split == n, "text"]} for n in ids}

    print("\n=== 3. Do the pilot files overlap with the CEAS split? ===")
    for p in [f for f in files if "pilot" in f.name.lower() and "private" not in f.parts]:
        df = read_table(p); t = first(df.columns, TEXT_CANDIDATES)
        if not t: continue
        hs = {norm_hash(x) for x in df[t]}
        ov = {n: len(hs & s) for n, s in sets.items()}
        print(f"  {p.name}: {len(hs)} messages | in CEAS train={ov['train']} validation={ov['validation']} test={ov['test']}")
        if ov["train"] + ov["validation"]:
            print("     -> LEAKY for any model trained with --train-source ceas_group "
                  "(fine for models trained on synthetic data)")

    if a.export_group_test:
        out = root / "data" / "processed" / "ceas_group_test.csv"
        ceas.loc[ceas.split == "test", ["text", "label"]].to_csv(out, index=False)
        print(f"\nExported held-out CEAS test split -> {out.relative_to(root)}  (inside data/, git-ignored)")

    print("""
=== 4. Which --data for compare_models_v2.py ? ===
  Models trained with  --train-source ceas_group  -> the CEAS test split
        (run this script once with --export-group-test, then use data/processed/ceas_group_test.csv)
  Models trained with  --train-source synthetic   -> a pilot file, ONLY if section 3 shows no overlap with train/validation
  Use the SAME file for every model you compare.""")


if __name__ == "__main__":
    main()
