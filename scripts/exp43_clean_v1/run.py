import argparse
import collections as C
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics as stats
import time
import unicodedata

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")

def read(path):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as q
        return q.read_table(path, columns=["text"]).to_pylist()
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")

def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())

def extract(s):
    exact = hashlib.sha256(normalized(s).encode()).digest()
    body = re.sub(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,}", " linktoken ", normalized(s))
    w = re.findall(r"\w+", body)
    return exact, set(zip(w, w[1:], w[2:]))

def similarity(a,b,t):
    if a[0]==b[0]:return 2
    x,y=a[1],b[1]
    if min(len(x),len(y))<3 or min(len(x),len(y)) < t*max(len(x),len(y)):return 0
    common=len(x & y)
    return int(common >= t*(len(x)+len(y)-common))

def cross(a,b,t):
    counts=C.Counter()
    matched=set()
    for i,x in enumerate(a):
        for y in b:
            z=similarity(x,y,t)
            if z:
                counts["exact_pairs" if z==2 else "near_only_pairs"]+=1
                matched.add(i)
    return {"exact_pairs":counts["exact_pairs"],"near_only_pairs":counts["near_only_pairs"],"left_rows_matched":len(matched)},matched

def group_counts(rows):
    counts=C.defaultdict(C.Counter)
    for r in rows:counts[r["source"]][r["reviewer_label"]]+=1
    return {k:dict(v) for k,v in counts.items()}

def prepare(cfg,out):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    root=Path("data/experiments/exp43")
    dev_path=root/"development_review.csv"
    manifest_path=root/"candidate_manifest.csv"
    all_meta=read(manifest_path)
    meta={r["sample_id"]:r for r in all_meta}
    all_dev=read(dev_path)
    assert len(meta)==600 and len(all_dev)==440
    assert len({r["sample_id"] for r in all_dev})==440
    assert {r["sample_id"] for r in all_dev}=={r["sample_id"] for r in all_meta if r["role"]=="development"}
    for r in all_dev:
        m=meta[r["sample_id"]]
        assert r["text"]==m["text"] and r["reviewer_label"] in {"PHISHING","LEGITIMATE","SPAM_BULK","UNCERTAIN"}
        r["source"]=m["source"]
        r["y"]=int(r["reviewer_label"]=="PHISHING")
    prefix="AI-assisted classification, approved by project owner"
    provenance=C.Counter()
    for r in all_dev:
        if r["source"]!="Enron":continue
        if not r["evidence_note"].strip():raise ValueError("Enron evidence note missing")
        k="AI-assisted owner-approved updates" if r["evidence_note"].startswith(prefix) else ("earlier AI-assisted review" if int(r["sample_id"][-4:])>=273 else "original user label")
        provenance[k]+=1
    rows=[r for r in all_dev if r["reviewer_label"] in {"PHISHING","LEGITIMATE"} and r["text"].strip()]
    features=[extract(r["text"]) for r in rows]
    t=cfg["near_jaccard"]
    refs={"evaluation_manifest_text_only":[extract(r["text"]) for r in all_meta if r["role"]=="evaluation"]}
    for k,path in cfg["sources"].items():refs[k]=[extract(r["text"]) for r in read(path) if r.get("text")]
    report={"source_label_counts":group_counts(all_dev),"enron_provenance":dict(provenance),"eligible_before_audit":group_counts(rows),"refs":{}}
    dropped=set()
    for k,v in refs.items():
        report["refs"][k],overlap=cross(features,v,t)
        report["refs"][k]["reference_rows"]=len(v)
        dropped.update(overlap)
    eval_meta=[r for r in all_meta if r["role"]=="evaluation"]
    report["evaluation_exposure_metadata"]=dict(C.Counter(r["historical_exposure"] for r in eval_meta))
    report["evaluation_reference_overlap"]={}
    for k,v in refs.items():
        if k!="evaluation_manifest_text_only":
            report["evaluation_reference_overlap"][k]=cross(refs["evaluation_manifest_text_only"],v,t)[0]
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    pair_count=C.Counter()
    for i in range(len(rows)):
        for j in range(i):
            z=similarity(features[i],features[j],t)
            if z:
                parent[find(i)]=find(j)
                pair_count["exact_pairs" if z==2 else "near_only_pairs"]+=1
    groups=C.defaultdict(list)
    for i in range(len(rows)):groups[find(i)].append(i)
    report["within_development_overlap"]=dict(pair_count)
    non_cross={g for g,idx in groups.items() if not dropped.intersection(idx)}
    conflict={g for g in non_cross if len({rows[i]["y"] for i in groups[g]})>1}
    keep=[i for g in groups if g in non_cross-conflict for i in groups[g]]
    report["removed_development_after_group_expansion"]=len(rows)-len(keep)
    report["conflicting_groups_removed"]=len(conflict)
    # Exact match clusters must not inflate sample counts: retain first stable ID for each hash within remaining groups.
    # Near matches remain grouped, and never cross partitions.
    unique={}
    for i in sorted(keep,key=lambda j:rows[j]["sample_id"]):unique.setdefault(features[i][0],i)
    keep=sorted(unique.values(),key=lambda j:rows[j]["sample_id"])
    report["removed_exact_repeats_within_development"]=sum(len(groups[g]) for g in non_cross-conflict)-len(keep)
    report["eligible_after_audit"]=group_counts([rows[i] for i in keep])
    dump(out/"audit.json",report)
    k=cfg["folds"]
    if any(sum(rows[i]["y"]==y for i in keep)<max(25,k) for y in (0,1)):
        return None, report
    sg=StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=cfg["split_seed"])
    folds=[[keep[n] for n in v] for _,v in sg.split(np.zeros(len(keep)),[rows[i]["y"] for i in keep],[find(i) for i in keep])]
    split={"diagnostic":folds[0],"calibration":folds[1],"training":sum(folds[2:],[])}
    assert sum(map(len,split.values()))==len(set(sum(split.values(),[])))==len(keep)
    for n,p in split.items():p.sort(key=lambda j:rows[j]["sample_id"])
    report["split_labels"]={n:group_counts([rows[i] for i in idx]) for n,idx in split.items()}
    report["split_groups"]={n:len({find(i) for i in idx}) for n,idx in split.items()}
    report["new_cross_partition_overlap"]={}
    for a,b in (("training","calibration"),("training","diagnostic"),("calibration","diagnostic")):
        q,_=cross([features[i] for i in split[a]],[features[i] for i in split[b]],t)
        report["new_cross_partition_overlap"][a+"--"+b]=q
        assert q["left_rows_matched"]==0
    dump(out/"audit.json",report)
    if any(sum(rows[i]["y"]==y for i in idx)<10 for idx in split.values() for y in (0,1)):return None,report
    return {n:[rows[i] for i in idx] for n,idx in split.items()},report

def metrics(probs,y,cut):
    tp=fp=tn=fn=0
    for p,a in zip(probs,y):
        b=p>=cut
        if a and b:tp+=1
        elif a:fn+=1
        elif b:fp+=1
        else:tn+=1
    div=lambda x,y:x/y if y else 0.0
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,fpr=div(fp,fp+tn),precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn))

def select(probs,ys,cfg):
    candidates=[(t,metrics(probs,ys,t)) for t in cfg["thresholds"]]
    t,m=max(((t,x) for t,x in candidates if x["fpr"]<=cfg["fpr_cap"]),key=lambda z:(z[1]["f1"],z[1]["recall"],-z[1]["fpr"],z[0]))
    return t,m

def experiment(splits, cfg, out):
    import numpy as np
    import torch
    from safetensors.torch import save_file,load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    base=Path("models/exp40")
    private=Path("models/exp43_clean_v1")/out.name
    private.mkdir(parents=True,exist_ok=False)
    loaded_hash={seed:digest(base/f"seed_{seed}"/"model.safetensors") for seed in cfg["seeds"]}
    assert len(set(loaded_hash.values()))==len(cfg["seeds"])
    def load_model(seed):
        p=base/f"seed_{seed}"
        model=AutoModelForSequenceClassification.from_pretrained(p,local_files_only=True,trust_remote_code=False,use_safetensors=True)
        assert model.config.id2label[1]=="PHISHING"
        return model
    def get_tok(seed):
        return AutoTokenizer.from_pretrained(base/f"seed_{seed}",local_files_only=True,trust_remote_code=False)
    def enc(tok,rows):
        return tok([r["text"] for r in rows],truncation=True,padding=True,max_length=cfg["max_length"],return_tensors="pt")
    def score(model,tok,rows,timed=False):
        model.eval()
        vals=[]
        wall=0.0
        with torch.inference_mode():
            if timed: model(**enc(tok,rows[:cfg["batch"]]))
            for i in range(0,len(rows),cfg["batch"]):
                x=enc(tok,rows[i:i+cfg["batch"]])
                t=time.perf_counter()
                z=model(**x).logits
                wall+=time.perf_counter()-t
                vals.extend(torch.softmax(z,dim=-1)[:,1].tolist())
        return vals,wall*1000/len(rows)
    frozen={}
    cal=splits["calibration"]
    ys=[r["y"] for r in cal]
    for seed in cfg["seeds"]:
        print("Training seed",seed,flush=True)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        model=load_model(seed)
        tok=get_tok(seed)
        probs,_=score(model,tok,cal)
        ta,ma=select(probs,ys,cfg)
        # Encoder features are frozen except for the final Transformer block.
        nlayer=len(model.distilbert.transformer.layer)-1
        parts=(f"distilbert.transformer.layer.{nlayer}.","pre_classifier.","classifier.")
        params={}
        for name,w in model.named_parameters():
            w.requires_grad_(name.startswith(parts))
            if w.requires_grad:params[name]=w
        assert params and any(k.startswith(parts[0]) for k in params)
        model.train()
        order=list(range(len(splits["training"])))
        rng=random.Random(seed)
        opt=torch.optim.AdamW(list(params.values()),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
        for ep in range(cfg["train_epochs"]):
            rng.shuffle(order)
            for i in range(0,len(order),cfg["batch"]):
                chunk=[splits["training"][n] for n in order[i:i+cfg["batch"]]]
                batch=enc(tok,chunk);label=torch.tensor([r["y"] for r in chunk],dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                loss=model(**batch,labels=label).loss
                assert math.isfinite(float(loss.detach()))
                loss.backward(); opt.step()
        probs,_=score(model,tok,cal)
        tr,mr=select(probs,ys,cfg)
        patch=private/f"seed_{seed}.safetensors"
        save_file({k:v.detach().cpu().contiguous() for k,v in params.items()},str(patch))
        frozen[str(seed)]=dict(original_threshold=ta,adapted_threshold=tr,original_cal_metrics=ma,adapted_cal_metrics=mr,trainable_params=sum(w.numel() for w in params.values()),original_checkpoint_sha256=loaded_hash[seed],adapter_sha256=digest(patch))
        dump(out/"frozen_thresholds.json",frozen)
        del params,opt,model,tok;gc.collect()
    diag=splits["diagnostic"]
    y=[r["y"] for r in diag]
    measures=[];error_counts={}
    for seed in cfg["seeds"]:
        model=load_model(seed);tok=get_tok(seed)
        baseline,tb=score(model,tok,diag,timed=True)
        patch=load_file(str(private/f"seed_{seed}.safetensors"))
        ret=model.load_state_dict(patch,strict=False)
        assert not ret.unexpected_keys
        adapted,td=score(model,tok,diag,timed=True)
        checks=frozen[str(seed)]
        for arm,pr,th,lat in (("A_original_050",baseline,.5,tb),("B_original_calibrated",baseline,checks["original_threshold"],tb),("C_adapted_050",adapted,.5,td),("D_adapted_calibrated",adapted,checks["adapted_threshold"],td)):
            measures.append({"seed":seed,"arm":arm,"threshold":th,"inference_ms_per_message":lat,**metrics(pr,y,th)})
            er=C.Counter()
            for sample,pv,a in zip(diag,pr,y):
                b=int(pv>=th)
                if a!=b:
                    length=len(sample["text"].split())
                    bucket="short" if length<80 else "medium" if length<240 else "long"
                    er[f"{'FN' if a else 'FP'}|{sample['source']}|{bucket}"]+=1
            error_counts[f"{seed}|{arm}"]=dict(er)
        del model,tok,patch;gc.collect()
    def summarize(ls):
        return {"mean":stats.mean(ls),"sample_sd":stats.stdev(ls)}
    fields=["f1","precision","recall","fpr","tn","fp","fn","tp","inference_ms_per_message"]
    byarm={a:{k:summarize([r[k] for r in measures if r["arm"]==a]) for k in fields} for a in sorted({r["arm"] for r in measures})}
    indexed={(r["arm"][0],r["seed"]):r for r in measures}
    effects={b+"-"+a:{k:summarize([indexed[b,s][k]-indexed[a,s][k] for s in cfg["seeds"]]) for k in ("f1","precision","recall","fpr")} for a,b in (("A","B"),("A","C"),("B","D"),("C","D"))}
    dump(out/"results.json",{"scope":"development diagnostic only","arms":byarm,"paired_effects":effects,"per_seed":measures,"error_counts":error_counts})
    with (out/"per_seed.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(measures[0]));w.writeheader();w.writerows(measures)
    print(json.dumps(byarm),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--audit-only",action="store_true")
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8"))
    assert cfg["seeds"]==[42,123,2026]
    args.out.mkdir(parents=True,exist_ok=False)
    packages={k:importlib.metadata.version(k) for k in ("torch","transformers","safetensors","numpy","scikit-learn","pyarrow","tokenizers")}
    dump(args.out/"run_context.json",{"python":platform.python_version(),"platform":platform.platform(),"device":"CPU","software":packages,"config":cfg,"script_sha256":digest(__file__),"input_fingerprints":{p:digest(p) for p in [*cfg["sources"].values(),"data/experiments/exp43/development_review.csv","data/experiments/exp43/candidate_manifest.csv"]}})
    splits,report=prepare(cfg,args.out)
    print(json.dumps(report),flush=True)
    if splits is None:
        dump(args.out/"status.json",{"status":"blocked","reason":"Insufficient examples per class after leakage control."})
        raise SystemExit(2)
    if not args.audit_only:experiment(splits,cfg,args.out)
    dump(args.out/"status.json",{"status":"audit_passed" if args.audit_only else "complete","final_evaluation_scored":False})

if __name__=="__main__":
    main()
