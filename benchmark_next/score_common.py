"""Aggregate frozen offline predictions without releasing per-message information."""
import argparse
import collections as C
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as S

SYSTEMS = {k: ("42","123","2026") for k in
           ("distil_original_fixed","distil_original_calibrated",
            "distil_adapted_fixed","distil_adapted_calibrated","url_rf")}
SYSTEMS.update({k:("fixed",) for k in ("tfidf_lr","url_lr","qwen")})
VIEWS = ("paired_text","paired_markup","paired_url")
COMMON = ("clean",)+VIEWS
REVIEW_FLAGS = ("independent_labels","overlap_cleared","all_models_frozen",
                "offline_validated","source_diversity_checked","security_approval_recorded")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def csv_read(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data=csv.DictReader(f)
        require(set(data.fieldnames or ())==set(expected), "unexpected input columns")
        return list(data)

def div(a,b):
    return a/b if b else None

def score(ids,labels,preds,seconds):
    c=C.Counter((labels[i],preds[i]) for i in ids)
    tn,fp,fn,tp=[c[k] for k in ((0,0),(0,1),(1,0),(1,1))]
    times=[seconds[i] for i in ids]
    return dict(n=len(ids),tn=tn,fp=fp,fn=fn,tp=tp,precision=div(tp,tp+fp),
                recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),
                fpr=div(fp,fp+tn),mean_ms=S.mean(times),p50_ms=S.median(times),
                p95_ms=S.quantiles(times,n=100,method="inclusive")[94] if len(times)>1 else times[0])

def render(labels,eligible,pred,ms):
    out=[]
    for (system,seed),views in sorted(pred.items()):
        base=views["clean"]
        out.append(dict(system=system,seed=seed,condition="clean",measures=score(labels,labels,base,ms[system,seed]["clean"])))
        for name,ids in eligible.items():
            if len({labels[i] for i in ids})<2:
                out.append(dict(system=system,seed=seed,condition=name,eligible=len(ids),status="not_comparable_without_both_classes"))
                continue
            new=views[name]
            c=score(ids,labels,base,ms[system,seed]["clean"])
            t=score(ids,labels,new,ms[system,seed][name])
            at_risk=[i for i in ids if labels[i] and base[i]]
            out.append(dict(system=system,seed=seed,condition=name,clean_on_same_rows=c,measures=t,
                    f1_degradation=c["f1"]-t["f1"],initially_detected_positives=len(at_risk),
                    originally_detected_missed=sum(not new[i] for i in at_risk)))
    agg=[]
    for sys,seeds in SYSTEMS.items():
        for view in COMMON:
            rows=[r for r in out if r["system"]==sys and r["condition"]==view and "measures" in r]
            if not rows: continue
            vals={name:[r["measures"][name] for r in rows] for name in ("f1","precision","recall","fpr","mean_ms","p50_ms","p95_ms")}
            if view!="clean":vals["f1_degradation"]=[r["f1_degradation"] for r in rows]
            stats={}
            for name,x in vals.items():
                xx=[v for v in x if v is not None]
                stats[name]=dict(mean=S.mean(xx) if xx else None,
                                 sample_sd=S.stdev(xx) if len(xx)>1 else None,
                                 defined_runs=len(xx))
            agg.append(dict(system=sys,condition=view,trials=len(seeds),metrics=stats))
    counts={view:dict(legitimate=sum(labels[i]==0 for i in ids),phishing=sum(labels[i]==1 for i in ids)) for view,ids in {"clean":labels,**eligible}.items()}
    return dict(eligible_counts=counts,per_trial=out,aggregate=agg,
                latency_unit="wall-clock milliseconds per message; warm batch 1; complete local pipeline")

def run(a):
    gate=json.loads(a.approval.read_text(encoding="utf-8"))
    require(gate.get("approved") is True and all(gate.get(k) is True for k in REVIEW_FLAGS),
            "scientific approval gate is closed; no scoring")
    with a.manifest.open("rb") as f: fingerprint=hashlib.file_digest(f,"sha256").hexdigest()
    require(fingerprint==gate.get("private_manifest_sha256"),"approved manifest changed")
    rows=csv_read(a.manifest,("key","label","source",*VIEWS))
    labels={}; source=C.defaultdict(set); eligible={name:set() for name in VIEWS}
    for r in rows:
        key=r["key"]
        require(bool(key) and key not in labels and r["label"] in ("0","1") and bool(r["source"]),"invalid manifest row")
        labels[key]=int(r["label"])
        source[r["source"]].add(labels[key])
        for name in VIEWS:
            require(r[name] in ("0","1"),"invalid eligibility flag")
            if r[name]=="1": eligible[name].add(key)
    require(sum(s=={0,1} for s in source.values())>=2,"fewer than two mixed-class sources")
    pred={}; ms={}
    for r in csv_read(a.predictions,("key","system","trial","condition","prediction","ms")):
        sys,trial,name,key=r["system"],r["trial"],r["condition"],r["key"]
        require(sys in SYSTEMS and trial in SYSTEMS[sys] and name in COMMON,"unknown system, trial or view")
        require(key in (labels if name=="clean" else eligible[name]),"prediction outside frozen eligible cohort")
        require(r["prediction"] in ("0","1"),"invalid prediction or runtime failure")
        x=float(r["ms"])
        require(math.isfinite(x) and x>=0,"invalid latency")
        dest=pred.setdefault((sys,trial),{v:{} for v in COMMON})[name]
        require(key not in dest,"duplicate prediction")
        dest[key]=int(r["prediction"])
        ms.setdefault((sys,trial),{v:{} for v in COMMON})[name][key]=x
    for sys,trials in SYSTEMS.items():
        for trial in trials:
            require((sys,trial) in pred,"missing frozen model trial")
            for name,ids in {"clean":set(labels),**eligible}.items():
                require(set(pred[sys,trial][name])==ids,"mismatched conditions or sample coverage")
    result=render(labels,eligible,pred,ms)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("approval","manifest","predictions","out"):
        p.add_argument("--"+flag,required=True,type=Path)
    run(p.parse_args())
