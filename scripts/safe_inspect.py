import sys, json, pandas as pd

def mask(df):
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            s = out[c].astype(str)
            if s.str.len().mean() > 60 or any(k in c.lower() for k in ("text","body","subject","url","email","message","content")):
                out[c] = "<masqué len=" + s.str.len().astype(str) + ">"
    return out

for p in sys.argv[1:]:
    print("\n" + "="*80 + "\n" + p)
    try:
        if p.endswith(".json"):
            d = json.load(open(p, encoding="utf-8"))
            print(json.dumps(d, indent=1)[:2500]); continue
        df = pd.read_parquet(p) if p.endswith((".parquet", ".gzip")) else pd.read_csv(p)
        print("shape:", df.shape)
        print("dtypes:\n", df.dtypes.to_string())
        for c in df.columns:
            if df[c].dtype == object and df[c].nunique() <= 12:
                print(f"valeurs de {c}:", df[c].value_counts(dropna=False).to_dict())
        print(mask(df).head(4).to_string())
    except Exception as e:
        print("ERREUR:", e)