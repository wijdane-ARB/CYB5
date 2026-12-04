"""Pass a frozen Spanish mixed-origin manifest to existing adapters, only after external signoff."""
import argparse
import collections as C
import math
import re
import json
from pathlib import Path
import sys
import run_common as core

HERE=Path(__file__).resolve().parent
_ORIGINAL_RENDER=core.render
_INPUTS={}

def wilson(k,n):
    if not n:return None
    z=1.95996398454; p=k/n; a=1+z*z/n
    c=(p+z*z/(2*n))/a
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/a
    return [max(0.0,c-h),min(1.0,c+h)]

def render_with_diagnostics(labels,eligible,pred,ms):
    out=_ORIGINAL_RENDER(labels,eligible,pred,ms)
    slices={"link_present":{k for k,t in _INPUTS.items() if re.search(r"https://item-[0-9]+\.invalid/path",t)},
            "short_lt_80_words":{k for k,t in _INPUTS.items() if len(t.split())<80}}
    slices["link_absent"]=set(labels)-slices["link_present"]
    slices["long_ge_80_words"]=set(labels)-slices["short_lt_80_words"]
    errors=[]
    for (system,trial),views in sorted(pred.items()):
        for cond in ("clean","paired_text"):
            p=views[cond]
            for subgroup,ix in slices.items():
                if len(ix)<10:continue
                errors.append(dict(system=system,seed=trial,condition=cond,subgroup=subgroup,n=len(ix),
                    positives=sum(labels[k] for k in ix),false_negative=sum(labels[k] and not p[k] for k in ix),
                    false_positive=sum(not labels[k] and p[k] for k in ix)))
    for r in out["per_trial"]:
        if "measures" not in r:continue
        m=r["measures"]
        r["wilson_ci95"]=dict(precision=wilson(m["tp"],m["tp"]+m["fp"]),
             recall=wilson(m["tp"],m["tp"]+m["fn"]),fpr=wilson(m["fp"],m["fp"]+m["tn"]))
    out["aggregate_error_slices"]=errors
    return out
def admit(a):
    review=core.read_json(a.documented_run_review)
    core.require(review.get("track")=="spanish_mixed_v1" and review.get("authorized") is True,
                 "No documented instructor-authorized isolated run")
    for f,k in ((a.instructor_approval_evidence,"instructor_approval_sha256"),
                (a.isolation_evidence,"isolated_runtime_evidence_sha256"),
                (a.registry,"private_registry_sha256"),(a.lock,"private_manifest_lock_sha256"),
                (HERE/"run_spanish_mixed.py","wrapper_sha256"),(HERE/"run_common.py","base_runner_sha256"),
                (HERE/"score_common.py","metric_sha256")):
        core.frozen_file(f,review.get(k))
    lock=core.read_json(a.lock)
    for f,k in ((HERE/"SPANISH_MIXED_PROTOCOL.md","protocol_sha256"),
                (HERE/"prepare_spanish_mixed.py","prep_sha256"),
                (a.manifest,"manifest_sha256"),(a.payload,"payload_sha256")):
        core.frozen_file(f,lock.get(k))
    rows=core.csv_read(a.manifest,("key","label","source","cluster",*core.VIEWS))
    labels={}; clusters={}; seen=set()
    for r in rows:
        k,y,g=r["key"],r["label"],r["cluster"]
        core.require(bool(k) and k not in labels and y in ("0","1") and bool(g) and g not in seen
                     and r["source"]=="SpearPhishMX-v2-mixed" and r["paired_text"]=="1"
                     and r["paired_markup"]==r["paired_url"]=="0","Manifest differs from approved track")
        labels[k]=int(y);seen.add(g)
        # Core resampler stratifies by the first entry. Here those are fixed
        # published-class strata, NOT representations of collection source.
        clusters[k]=(y,g)
    core.require(C.Counter(labels.values())=={0:60,1:60},"Unexpected frozen cohort composition")
    payload={v:{} for v in core.COMMON}
    for r in core.csv_read(a.payload,("key","condition","text")):
        k,v,t=r["key"],r["condition"],r["text"]
        core.require(k in labels and v in ("clean","paired_text") and k not in payload[v],"Inert-view coverage violation")
        core.validate_inert(t)
        payload[v][k]=t
    base,alt=payload["clean"],payload["paired_text"]
    core.require(set(base)==set(alt)==set(labels),"Missing or extra pair")
    core.require(all("\r" not in base[k] and alt[k]==base[k].replace("\n","\r\n")!=base[k] for k in labels),
                 "Condition is not a line-ending-only paired representation")
    _INPUTS.update(base)
    elig={"paired_text":set(labels),"paired_markup":set(),"paired_url":set()}
    return "spanish_mixed_v1",labels,elig,payload,clusters

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("documented-run-review","instructor-approval-evidence","isolation-evidence","lock",
              "manifest","payload","registry","project","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    args=cli.parse_args()
    core.render=render_with_diagnostics
    core.admit=admit
    try:core.run(args)
    except (ValueError,OSError,KeyError,RuntimeError) as error:
        print("Spanish mixed-origin evaluation stopped:",type(error).__name__,str(error) if isinstance(error,ValueError) else "required evidence or pin unavailable",file=sys.stderr)
        sys.exit(2)
