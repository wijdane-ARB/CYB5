"""Paramètres des modèles URL-only (aucune donnée e-mail)."""
import sys
from pathlib import Path
import joblib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in sorted(Path("models/url").glob("*.joblib")):
    d = joblib.load(p)
    print(f"\n=== {p.name}")
    for k in ("name", "kind", "seed", "threshold", "threshold_rule", "train_source", "train_size"):
        print(f"  {k}: {d.get(k)}")
    print(f"  n_features: {len(d['feature_names'])}")
    for name, step in d["pipeline"].named_steps.items():
        print(f"  step {name}: {type(step).__name__} {step.get_params()}")