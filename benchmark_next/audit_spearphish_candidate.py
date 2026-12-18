"""Aggregate exposure/provenance audit of installed CYB5 corpora. No model inference."""
import collections as C
import csv
import importlib.util
import itertools
import json
from pathlib import Path
import sys

csv.field_size_limit(32*1024*1024)
P=Path(sys.argv[1])
def read(rel):
    with (P/rel).open(encoding="utf-8-sig",errors="strict",newline="") as f:
        return list(csv.DictReader(f))
def counts(rows,k):
    return dict(C.Counter(r[k] for r in rows))
def load_exp_functions():
    spec=importlib.util.spec_from_file_location("exp43_text_rules",P/"scripts/exp43_clean_v1/run.py")
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
exp=load_exp_functions()
def text_key(text):
    import hashlib
    return hashlib.sha256(exp.normalized(text).encode()).digest()
def label_cross(rows,field,used):
    return {"all":counts(rows,field),"known_exact_exposure":counts([r for r in rows if used(r)],field),
            "remaining_after_exact":counts([r for r in rows if not used(r)],field)}
def within_normalized(rows,field):
    groups=C.defaultdict(C.Counter)
    for r in rows:
        groups[text_key(r["text"])][r[field]]+=1
    return {"normalized_unique":len(groups),"duplicate_rows_beyond_first":len(rows)-len(groups),
            "cross_label_groups":sum(len(d)>1 for d in groups.values())}
def raw_text(r):
    return (r.get("subject") or "").strip()+" "+(r.get("body") or "").strip()
def rows_text(rel):
    if rel.endswith(("parquet","parquet.gzip")):
        import pyarrow.parquet as pq
        tbl=pq.ParquetFile(P/rel)
        return (x for batch in tbl.iter_batches(batch_size=512,columns=["text"]) for x in batch.column(0).to_pylist() if isinstance(x,str) and x.strip())
    return (r["text"] for r in read(rel) if r.get("text","").strip())

def scan(queries, refs):
    """Exact + word trigram Jaccard .80 via a lossless query-prefix candidate filter."""
    features=[exp.extract(s) for s in queries]
    words=C.Counter(w for _,terms in features for w in terms)
    idx=C.defaultdict(list); names=C.defaultdict(list)
    for i,(h,terms) in enumerate(features):
        names[h].append(i)
        upper=len(terms)-(4*len(terms)+4)//5+1
        if len(terms)>=3:
            for w in sorted(terms,key=lambda v:(words[v],v))[:upper]:
                idx[w].append(i)
    exact=set(); near=set(); n=0
    for s in refs:
        h,grams=exp.extract(s); n+=1
        ex=set(names.get(h,())); exact.update(ex)
        if len(grams)<3:
            continue
        candidates={i for w in grams if w in idx for i in idx[w]}
        for i in candidates-ex:
            if i in near or exp.similarity(features[i],(h,grams),.80)!=1:
                continue
            near.add(i)
    return dict(reference_rows=n,query_rows=len(queries),exact_query_rows=len(exact),
                near_query_rows=len(near),near_only_query_rows=len(near-exact),
                no_match_query_rows=len(queries)-len(near|exact))


import hashlib
import re
import zipfile
S=P/"data/benchmark_candidates/spearphishmx_v2"
file=S/"SpearPhishMX_dataset_publico.csv"
release="12c4f5fbd6458fe0a73f44db4abd634f04055e64e40d8d104f7cece5ce53ae32"
with file.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()==release
with file.open(encoding="utf-8-sig",newline="") as f:
    rd=csv.DictReader(f,delimiter=";")
    rows=list(rd)
    fields=rd.fieldnames
assert rows and all(r["etiqueta"] in ("0","1") and None not in r for r in rows)
expected={"etiqueta","asunto","cuerpo_sanitizado","conteo_urls","urls_desactivadas"}
assert expected<=set(fields)
sources={"source","origin","fuente","origen","colleccion","collection","mailbox","buzon","campaña","campaign"}
provenance={"real","autentico","authentic","synthetic","simulated","variant","variante","annotation","reviewer","annotator","revisor","verified","verificado"}
label={}
rx=re.compile(r"(?:h(?:tt|xx)ps?\s*:\s*//|www(?:\.|\[\.\]))",flags=re.I)
for y in ("0","1"):
    part=[r for r in rows if r["etiqueta"]==y]
    label["legitimate" if y=="0" else "spear_phishing"]={
        "total":len(part),
        "usable_subject_and_body":sum(bool(r["asunto"].strip() and r["cuerpo_sanitizado"].strip()) for r in part),
        "metadata_url_count_positive":sum(bool((r["conteo_urls"] or "").strip() and int(float(r["conteo_urls"]))>0) for r in part),
        "nonempty_defanged_url_list":sum(r["urls_desactivadas"].strip().casefold() not in ("","[]","null","none","nan") for r in part),
        "syntactic_url_marker_in_body":sum(bool(rx.search(r["cuerpo_sanitizado"])) for r in part),
        "date_present":sum(bool(r["fecha"].strip()) for r in part)}
texts=[f'{r["asunto"]} {r["cuerpo_sanitizado"]}' for r in rows]
features=[exp.extract(s) for s in texts]
groups=C.defaultdict(set); uniq=C.Counter()
for (h,_),r in zip(features,rows):
    groups[h].add(r["etiqueta"]);uniq[h]+=1
term_freq=C.Counter(g for _,gs in features for g in gs)
lookup=C.defaultdict(list); near_pairs=0; near_conflicts=0; near_rows=set()
for i,(h,terms) in enumerate(features):
    cand={j for t in terms for j in lookup.get(t,())}
    for j in cand:
        if exp.similarity(features[i],features[j],.80)==1:
            near_pairs+=1;near_rows.update((i,j));near_conflicts+=rows[i]["etiqueta"]!=rows[j]["etiqueta"]
    cap=len(terms)-(4*len(terms)+4)//5+1
    if len(terms)>=3:
        for w in sorted(terms,key=lambda z:(term_freq[z],z))[:cap]:lookup[w].append(i)
refs={
 "exp43_all_development_and_evaluation":"data/experiments/exp43/candidate_manifest.csv",
 "historical_external_v1":"data/audit/cyb5_external_pilot.csv",
 "historical_external_v2":"data/audit/cyb5_external_pilot_v2.csv",
 "historical_v5":"data/audit/cyb5_v5_phishing_manifest_seed20261128.csv",
 "historical_pilot38":"data/audit/cyb5_experiment38_pilot/pilot_manifest.csv",
 "ceas_processed_all":"data/processed/ceas_clean.csv",
 "enron_processed_all":"data/processed/enron_candidates.csv",
 "nazario_processed_all":"data/processed/nazario_external.csv",
 **{f"synthetic_{k}":f"data/phishing_validation/processed/{k}.parquet" for k in ("train","validation","test","original_exploratory")},
 **{f"meajor_{k}":f"data/phishing_benchmark/processed/meajor_{k}.parquet" for k in ("train","validation","test")},
}
# Index the candidate prefix signatures once and stream all historical corpora.
idx=C.defaultdict(list); names=C.defaultdict(list)
for i,(sig,terms) in enumerate(features):
    names[sig].append(i)
    cap=len(terms)-(4*len(terms)+4)//5+1
    if len(terms)>=3:
        for w in sorted(terms,key=lambda z:(term_freq[z],z))[:cap]:idx[w].append(i)
def compare(ref):
    exact=set(); near=set(); n=0
    for s in ref:
        h,terms=exp.extract(s); n+=1
        matches=set(names.get(h,())); exact.update(matches)
        if len(terms)>=3:
            possible={j for w in terms for j in idx.get(w,())}
            for j in possible-matches-near:
                if exp.similarity(features[j],(h,terms),.80)==1:near.add(j)
    return dict(reference_rows=n,exact_candidate_rows=len(exact),near_candidate_rows=len(near),
                near_only_candidate_rows=len(near-exact))
overlaps={}
for name,path in refs.items():
    overlaps[name]=compare(rows_text(path))
spa=read("data/external/spaphish/Spaphish dataset - DiB.csv")
overlaps["historical_spaphish"]=compare(raw_text(r) for r in spa)
overlaps["historical_spaphish_body_only"]=compare(r["body"] for r in spa if r["body"].strip())
with zipfile.ZipFile(S/"SpearPhishMX_supplementary_code.zip") as z:
    members=z.namelist()
res=dict(candidate="SpearPhishMX v2",doi="10.17632/h4bxjk84jb.2",license="CC BY 4.0",
         release_checksum_verified=True,reference_checksum=release,classes=label,schema_fields=fields,
         per_row_source_fields=sorted(set(x.casefold() for x in fields)&sources),
         per_row_provenance_fields=sorted(set(x.casefold() for x in fields)&provenance),
         distinct_opaque_ids=len({r["hash"] for r in rows}),
         normalized_unique=len(groups),normalized_conflicting_groups=sum(len(g)>1 for g in groups.values()),
         normalized_exact_pairs=sum(n*(n-1)//2 for n in uniq.values()),
         near_pairs=near_pairs,near_involved_rows=len(near_rows),near_pairs_label_conflict=near_conflicts,
         prior_exposure_checks=overlaps,public_supplement_members=members,
         independently_verified_operational_rows=None,approved=False,inference_run=False)
print(json.dumps(res,indent=2,sort_keys=True,ensure_ascii=False))
