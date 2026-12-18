"""Record trusted private artifact identities. Does not approve a benchmark or load weights."""
import argparse
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform

ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def load(p): return json.loads(p.read_text(encoding="utf-8-sig"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--out",type=Path,help="Fresh private registry path (under the project's models directory)")
    args=p.parse_args()
    project=args.project.resolve()
    tf="models/phishing_template_lr.joblib"
    lock="models/exp43_clean_v1/benchmark_identity_lock.json"
    tree="models/url_exp42_reconstructed"
    rebuilt=load(project/tree/"provenance.json")
    assert rebuilt["validation_only"] and not rebuilt["test_read"]
    urls={}
    for kind,seed in (("lr",42),("rf",42),("rf",123),("rf",2026)):
        key=f"{kind}_{seed}"; f=f"{tree}/url_{kind}_seed{seed}.joblib"
        r=rebuilt["models"][key]
        if digest(project/f)!=r["sha256"]:raise ValueError("URL checkpoint provenance mismatch")
        urls[key]=dict(path=f,cutoff=r["cutoff"],sha256=r["sha256"])
    deps=("numpy","pandas","scipy","joblib","scikit-learn","pyarrow","torch","transformers","safetensors","tokenizers")
    impl=("src/models/url_features.py","src/models/llm_detector.py","configs/llm_config_v1.json","configs/llm_prompt_v1.txt")
    out=dict(python=platform.python_version(),packages={k:md.version(k) for k in deps},
             implementation_sha256={f:digest(ROOT/f) for f in impl},
             tfidf=dict(path=tf,sha256=digest(project/tf),cutoff=.44),url=urls,
             distil_lock=dict(path=lock,sha256=digest(project/lock)),
             qwen=dict(model="qwen2.5:7b",digest="845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e",runtime="0.40.17"))
    path=(args.out or project/"models/cyb5_integration_registry.json").resolve()
    if not path.is_relative_to((project/"models").resolve()):
        raise ValueError("Registry must remain under project/models")
    with path.open("x",encoding="utf-8") as f:
        json.dump(out,f,sort_keys=True,indent=2);f.write("\n")
    print("Private integration artifacts recorded; no benchmark approval generated")
