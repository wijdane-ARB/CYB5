"""Reconstruct missing private URL artifacts from pinned Exp42 train/validation only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def fit(project, output):
    if output.exists():
        raise FileExistsError("Private output must be a fresh directory")
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"src"/"models"))
    from train_url_features import make_model, choose_threshold, coverage
    from url_features import FEATURE_NAMES, featurize, read_table, normalize_labels, binary_metrics
    import joblib
    import pandas as pd
    import importlib.metadata as md
    context=json.loads((project/"reports/exp43_clean_v1_results/run_context.json").read_text(encoding="utf-8"))
    splits={}; hashes={}
    for name in ("train","validation"):
        rel=f"data/phishing_validation/processed/{name}.parquet"
        file=project/rel
        h=digest(file)
        if h!=context["input_fingerprints"][rel]:
            raise ValueError("Approved historical partition fingerprint mismatch")
        df=read_table(file)
        subset=pd.DataFrame(dict(text=df["text"].astype(str),label=normalize_labels(df["label"])))
        feats=featurize(subset["text"].tolist())
        y=subset["label"].to_numpy()
        if set(y)!={0,1}: raise ValueError("Binary classes required")
        splits[name]=(feats,y,coverage(name,subset,feats)); hashes[name]=h
    xt,yt,c=splits["train"]
    if c["coverage"]<.05 or min(c["label0_with_url"],c["label1_with_url"])<10:
        raise ValueError("Historical URL coverage gate failed")
    xv,yv,_=splits["validation"]
    output.mkdir(parents=True,exist_ok=False)
    info={"config_source":"58bee00; Exp42 documented synthetic original max_f1 policy", "inputs":hashes,
          "validation_only":True, "test_read":False,"models":{},
          "dependencies":{k:md.version(k) for k in ("scikit-learn","pandas","numpy","joblib","pyarrow")}}
    for kind,seed in (("lr",42),("rf",42),("rf",123),("rf",2026)):
        model=make_model(kind,seed).fit(xt,yt)
        p=model.predict_proba(xv)[:,1]
        cutoff,_=choose_threshold(yv,p,"max_f1",.05)
        out=output/f"url_{kind}_seed{seed}.joblib"
        joblib.dump(dict(pipeline=model,kind=kind,seed=seed,threshold=cutoff,feature_names=FEATURE_NAMES,
                         threshold_rule="max_f1",train_source="synthetic"),out)
        info["models"][f"{kind}_{seed}"]=dict(cutoff=cutoff,sha256=digest(out),validation=binary_metrics(yv,(p>=cutoff).astype(int)))
    (output/"provenance.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:float(v["cutoff"]) for k,v in info["models"].items()}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not a.out.resolve().is_relative_to((a.project/"models").resolve()):raise ValueError("Output must stay in private models directory")
    fit(a.project,a.out)
