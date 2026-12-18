"""Offline, fail-closed CYB-5 runner. Never creates variants or publishes row-level output."""
import argparse
import collections as C
import csv
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import random
import sys
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from score_common import SYSTEMS, VIEWS, COMMON, REVIEW_FLAGS, csv_read, require, render

ROOT=Path(__file__).resolve().parents[1]
QWEN_DIGEST="845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")

def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def frozen_file(path, expected):
    require(isinstance(expected,str) and len(expected)==64 and digest(path)==expected,"frozen input mismatch")

def admit(a):
    g=read_json(a.approval)
    require(g.get("approved") is True and all(g.get(k) is True for k in REVIEW_FLAGS),
            "scientific approval gate closed before loading inputs or models")
    track=g.get("track")
    require(track in ("primary","cross_language"),"track not frozen")
    require(g.get("offline_no_egress_attested") is True and g.get("offline_inert_payload_reviewed") is True,"offline/inert attestation missing")
    for f,k in ((a.manifest,"private_manifest_sha256"),(a.payload,"private_payload_sha256"),(a.registry,"private_registry_sha256")):
        frozen_file(f,g.get(k))
    for file, key in ((ROOT/"benchmark_next/PROTOCOL.md","protocol_sha256"),
                      (ROOT/"benchmark_next/run_common.py","runner_sha256"),
                      (ROOT/"benchmark_next/score_common.py","metric_sha256")):
        frozen_file(file,g.get(key))
    rows=csv_read(a.manifest,("key","label","source","cluster",*VIEWS))
    labels={}; sources=C.defaultdict(set); clusters={}; owners={}; eligible={v:set() for v in VIEWS}
    for r in rows:
        k=r["key"]
        require(bool(k) and k not in labels and r["label"] in ("0","1") and bool(r["source"]),"invalid private manifest")
        labels[k]=int(r["label"]); sources[r["source"]].add(labels[k])
        cluster=r["cluster"]; source=r["source"]
        require(bool(cluster) and owners.setdefault(cluster,source)==source,"invalid or cross-source cluster")
        clusters[k]=(source,cluster)
        for v in VIEWS:
            require(r[v] in ("0","1"),"invalid private eligibility marker")
            if r[v]=="1":eligible[v].add(k)
    require(sum(values=={0,1} for values in sources.values())>=2,"insufficient independently sourced mixed classes")
    payload={v:{} for v in COMMON}
    for row in csv_read(a.payload,("key","condition","text")):
        v,k,t=row["condition"],row["key"],row["text"]
        require(v in payload and k in (set(labels) if v=="clean" else eligible[v]) and k not in payload[v],"payload coverage or uniqueness violation")
        validate_inert(t)
        payload[v][k]=t
    for v,keys in {"clean":set(labels),**eligible}.items():
        require(set(payload[v])==keys,"missing paired payloads")
        if v!="clean":
            require(all(payload[v][k]!=payload["clean"][k] for k in keys),"paired condition contains unchanged payloads")
    return track,labels,eligible,payload,clusters

def validate_inert(text):
    # A supplemental fail-closed check, not a replacement for manual approval and OS egress isolation.
    require(bool(text.strip()) and "\x00" not in text and len(text)<=100_000,"invalid input text")
    require(not re.search(r"(?i)\b(?:file|data|javascript|mailto|ftp):|<(?:script|iframe|form|object|embed)\b",text),
            "active content not permitted")
    sys.path.insert(0,str(ROOT/"src/models")) if str(ROOT/"src/models") not in sys.path else None
    from url_features import extract_urls, reverse_defang
    normalized=reverse_defang(text)
    tokens=set(extract_urls(normalized))|set(re.findall(r"(?i)(?:https?://|www\.)[^\s<>\"']+",normalized))
    for token in tokens:
        try:
            parsed=urlsplit(token if "://" in token else "//"+token)
            good=bool(parsed.hostname and parsed.hostname.lower().endswith(".invalid") and
                      parsed.username is None and parsed.password is None and parsed.port is None)
        except ValueError:
            good=False
        require(good,"non-reserved destination rejected")

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kw):
        raise ValueError("local runtime redirected a request")

def adapters(reg,project):
    sys.path.insert(0,str(ROOT/"src/models"))
    from llm_detector import LLMConfig,LLMDetector
    from url_features import featurize,FEATURE_NAMES
    import importlib.metadata as md
    require(platform.python_version()==reg["python"],"Python version differs from frozen runtime")
    for package,version in reg["packages"].items():
        require(md.version(package)==version,"package version differs from frozen runtime")
    for rel,expected in reg["implementation_sha256"].items():
        require(rel in ("src/models/llm_detector.py","src/models/url_features.py","configs/llm_config_v1.json","configs/llm_prompt_v1.txt"),"unexpected implementation path")
        frozen_file(ROOT/rel,expected)
    require(len(reg["implementation_sha256"])==4,"implementation registry incomplete")
    # Load only locally created or verified trusted private joblib files.
    import joblib
    def private_model(rel):
        p=(project/rel).resolve()
        require(p.is_relative_to((project/"models").resolve()),"artifact path is outside private models")
        return p
    def bundled(entry):
        p=private_model(entry["path"])
        frozen_file(p,entry["sha256"])
        return joblib.load(p)
    pred={}
    def binary_scorer(pipeline,cutoff,xform):
        require(0<cutoff<=1.000001,"invalid frozen cutoff")
        pos=list(pipeline.classes_).index(1)
        return lambda t:(int(pipeline.predict_proba(xform(t))[0,pos]>=cutoff),"ok",0,0)
    tf=reg["tfidf"]
    require(tf["cutoff"]==.44 and tf["path"]=="models/phishing_template_lr.joblib","wrong historical TF-IDF")
    pred["tfidf_lr","fixed"]=binary_scorer(bundled(tf),.44,lambda t:[t])
    for kind,num in (("lr","42"),("rf","42"),("rf","123"),("rf","2026")):
        item=reg["url"][kind+"_"+num]; b=bundled(item)
        require(b["kind"]==kind and b["seed"]==int(num) and b["feature_names"]==FEATURE_NAMES and
                b["threshold_rule"]=="max_f1" and b["threshold"]==item["cutoff"],"URL bundle mismatch")
        pred["url_"+kind,"fixed" if kind=="lr" else num]=binary_scorer(b["pipeline"],b["threshold"],lambda t:featurize([t]))
    cfg=LLMConfig.load(ROOT/"configs/llm_config_v1.json")
    require(reg["qwen"]["model"] in ("qwen2.5:7b","qwen2.5:7b-instruct") and reg["qwen"]["digest"]==QWEN_DIGEST,"unexpected Qwen artifact")
    d=LLMDetector(replace(cfg,model=reg["qwen"]["model"],ollama_url="http://127.0.0.1:11434"),root=ROOT)
    d._opener=build_opener(ProxyHandler({}),NoRedirect())
    observed=d.describe_model()
    require(observed.get("digest")==QWEN_DIGEST and observed.get("ollama_version")==reg["qwen"]["runtime"],"local Qwen identity or runtime mismatch")
    def classify(t):
        p=d.classify(t)
        require(p.output_class!="error" and not p.context_overflow and not p.capped,"Qwen transport error or text beyond context")
        return p.pred,p.output_class,p.prompt_tokens or 0,p.gen_tokens or 0
    pred["qwen","fixed"]=classify
    # First verify every file used by the original/adapted models against the private identity lock.
    lockfile=private_model(reg["distil_lock"]["path"])
    frozen_file(lockfile,reg["distil_lock"]["sha256"])
    lock=read_json(lockfile)
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tok_files=("config.json","model.safetensors","tokenizer.json","tokenizer_config.json","vocab.txt","special_tokens_map.json")
    def distil(seed,adapted,thresholds):
        base=f"models/exp40/seed_{seed}"
        delta=f"models/exp43_clean_v1/exp43_clean_v1_results/seed_{seed}.safetensors"
        for rel in [*(base+"/"+n for n in tok_files),delta]:
            frozen_file(private_model(rel),lock["files"][rel])
        p=private_model(base)
        model=AutoModelForSequenceClassification.from_pretrained(p,local_files_only=True,trust_remote_code=False,use_safetensors=True)
        require(model.config.id2label[1]=="PHISHING","label map mismatch")
        tok=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
        if adapted:
            patch=load_file(str(private_model(delta)))
            n=len(model.distilbert.transformer.layer)-1
            matches=tuple((f"distilbert.transformer.layer.{n}.","pre_classifier.","classifier."))
            require(set(patch)=={k for k,_ in model.named_parameters() if k.startswith(matches)},"unexpected adapted patch contents")
            require(not model.load_state_dict(patch,strict=False).unexpected_keys,"adapted patch keys do not match")
        model.eval()
        def score(t):
            with torch.inference_mode():
                encoded=tok([t],truncation=True,max_length=256,return_tensors="pt")
                probability=float(model(**encoded).logits.softmax(dim=-1)[0,1])
            return tuple((int(probability>=cutoff),"ok",0,0) for cutoff in thresholds)
        return score
    return pred,distil,lock

def paired_intervals(labels,eligible,clusters,preds,draws=1000):
    out=[]
    for v,ids in {"clean":set(labels),**eligible}.items():
        if len({labels[i] for i in ids})!=2:continue
        strata=C.defaultdict(lambda:C.defaultdict(list))
        for key in sorted(ids):
            s,c=clusters[key];strata[s][c].append(key)
        block=[list(groups.values()) for _,groups in sorted(strata.items())]
        n=sum(map(len,block))
        if n<20 or any(len(b)<2 for b in block):
            out.append(dict(condition=v,clusters=n,status="too_few_clusters"))
            continue
        rng=random.Random(42)
        # Compute per-cluster confusion counts once; draw the same clusters for both conditions.
        flat=[g for b in block for g in b]
        offsets=[]; start=0
        for b in block:
            offsets.append((start,start+len(b)));start+=len(b)
        draws_idx=[[rng.randrange(a,b) for a,b in offsets for _ in range(a,b)] for _ in range(draws)]
        def metric(t):return 2*t[0]/(2*t[0]+t[1]+t[2]) if (2*t[0]+t[1]+t[2]) else 0.0
        def parts(p):
            return [(sum(labels[k] and p[k] for k in g),sum(not labels[k] and p[k] for k in g),
                     sum(labels[k] and not p[k] for k in g)) for g in flat]
        def sim(p,ix):
            return metric(tuple(sum(p[j][i] for j in ix) for i in range(3)))
        def interval(vals):
            x=sorted(vals); return [x[int(.025*(len(x)-1))],x[math.ceil(.975*(len(x)-1))]]
        for (model,seed),views in sorted(preds.items()):
            clean,changed=parts(views["clean"]),parts(views[v])
            clean_vals=[sim(clean,x) for x in draws_idx]
            new_vals=[sim(changed,x) for x in draws_idx]
            out.append(dict(system=model,seed=seed,condition=v,clusters=n,bootstrap_draws=draws,
                f1_ci95=interval(new_vals),
                paired_f1_degradation_ci95=interval([a-b for a,b in zip(clean_vals,new_vals)]) if v!="clean" else None))
    return out

def run(a):
    track,labels,eligible,txt,clusters=admit(a)
    require(not a.out.exists(),"aggregate output path already exists")
    p,distil,lock=adapters(read_json(a.registry),a.project)
    pred={}; ms={}; diagnostics=C.Counter()
    warm="Fixture: a meeting agenda is available for our team."
    def collect(names,score,dual=False):
        for _ in range(2):score(warm)
        for name in names:
            pred[name]={n:{} for n in COMMON}; ms[name]={n:{} for n in COMMON}
        for v in COMMON:
            for k in labels:
                if k not in txt[v]:continue
                t=time.perf_counter_ns()
                result=score(txt[v][k]); elapsed=(time.perf_counter_ns()-t)/1e6
                for name,(predicted,status,pt,gt) in zip(names,result if dual else (result,)):
                    pred[name][v][k]=int(predicted);ms[name][v][k]=elapsed
                    diagnostics[name[0],v,status]+=1
                    diagnostics[name[0],v,"qwen_prompt_tokens"]+=pt
                    diagnostics[name[0],v,"qwen_output_tokens"]+=gt
    for n,s in p.items():collect((n,),s)
    for seed in ("42","123","2026"):
        for kind in ("original","adapted"):
            entry=lock["checkpoints"][seed]
            names=((f"distil_{kind}_fixed",seed),(f"distil_{kind}_calibrated",seed))
            collect(names,distil(seed,kind=="adapted",(.5,entry[kind+"_calibrated"])),True)
    q=render(labels,eligible,pred,ms)
    q.update(track=track,representation_sensitivity_only=True,
             cluster_uncertainty=paired_intervals(labels,eligible,clusters,pred),
             diagnostics={"|".join(k):v for k,v in diagnostics.items() if v},
             runtime={"python":platform.python_version(),"machine":platform.machine(),"os":platform.system(),
                      "feature_inference":"CPU","distilbert":"CPU; 4 Torch threads","batch":1,"warmup_per_adapter":2})
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(q,f,sort_keys=True,indent=2,allow_nan=False); f.write("\n")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("approval","manifest","payload","registry","project","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    try:run(cli.parse_args())
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print("CYB-5 stopped:", type(error).__name__, str(error) if isinstance(error, ValueError) else "missing or unverified private input",file=sys.stderr)
        sys.exit(2)
