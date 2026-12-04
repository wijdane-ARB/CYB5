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
    if rel.endswith("parquet"):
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

result={}
ceas=read("data/processed/ceas_clean.csv")
cset={r["text_hash"] for r in ceas}
splits={k:{r["text_hash"] for r in read(f"results/metrics/group_{k}_ids.csv")} for k in ("train","validation","test")}
random={r["text_hash"] for k in ("train","validation","test") for r in read(f"results/metrics/{k}_split_ids.csv")}
old=set.union(*splits.values())|random
ceas_used=[r for r in ceas if r["text_hash"] in old]
ceas_norm={text_key(r["text"]) for r in ceas_used}
raw=read("data/raw/CEAS_08.csv")
stage=(read("data/audit/ceas_stageA/blind/reviewer_1.csv"),read("data/audit/ceas_stageA/blind/reviewer_2.csv"))
a,b=[{r["review_id"]:r["judgment"].strip() for r in v} for v in stage]
stage_keys=read("data/audit/ceas_stageA/private/ceas_review_key.csv")
ceas_candidates=read("data/audit/ceas_phishing_review_candidates.csv")
result["CEAS"]={"raw_class_counts_spam_ham_not_phishing":counts(raw,"label"),
 "processed_by_label_and_exposure":label_cross(ceas,"label",lambda r:r["text_hash"] in old),
 "group_exposure_rows":{k:sum(r["text_hash"] in v for r in ceas) for k,v in splits.items()},
 "group_distinct_split_keys_overlap":sum(len(splits[a]&splits[b]) for a,b in itertools.combinations(splits,2)),
 "processed_normalized_duplicates":within_normalized(ceas,"label"),
 "raw_subject_body_exact_to_exposed_processed":label_cross(raw,"label",lambda r:text_key(raw_text(r)) in ceas_norm),
 "raw_nonmatching_subject_body_not_eligible_without_raw_lineage_or_labels":True,
 "positive_review_candidates":len(ceas_candidates),"positive_review_candidates_previously_used":sum(r["text_hash"] in old for r in ceas_candidates),
 "stage_a_judgments_present":[sum(bool(x) for x in y.values()) for y in (a,b)],
 "stage_a_both_agree_nonempty":sum(bool(v) and v==b.get(k) for k,v in a.items()),
 "stage_a_keys_exposed":sum(r["text_hash"] in old for r in stage_keys)}
del raw,ceas_norm,ceas_used
naz=read("data/processed/nazario_external.csv")
ext1=read("data/audit/cyb5_external_pilot.csv")
ext2=read("data/audit/cyb5_external_pilot_v2.csv")
exp43=read("data/experiments/exp43/candidate_manifest.csv")
pilot=read("data/audit/cyb5_experiment38_pilot/pilot_manifest.csv")
seen_text={text_key(r["text"]) for r in ext1+ext2+exp43+pilot}
nzleft=[r["text"] for r in naz if text_key(r["text"]) not in seen_text]
nzraw=read("data/raw/Nazario.csv")
nzprep={text_key(r["text"]) for r in naz}
result["Nazario"]={"raw_counts":counts(nzraw,"label"),"processed_exact":label_cross(naz,"label",lambda r:text_key(r["text"]) in seen_text),
 "processed_normalized_duplicates":within_normalized(naz,"label"),
 "raw_subject_body_exact_to_processed":label_cross(nzraw,"label",lambda r:text_key(raw_text(r)) in nzprep),
 "near_check_on_processed_remainder":scan(nzleft,(r["text"] for r in ext1+ext2+exp43+pilot)) if nzleft else "not applicable: no processed remainder"}
en=read("data/processed/enron_candidates.csv")
engold=read("data/audit/cyb5_enron_annotations_cleaned.csv")
en_ref=[r["text"] for r in ext1+ext2+exp43+pilot]
result["Enron"]={"processed_exact":label_cross(en,"label_candidate",lambda r:text_key(r["text"]) in seen_text),
 "processed_normalized_duplicates":within_normalized(en,"label_candidate"),
 "candidate_review_status":counts(en,"review_status"),"historic_label_provenance":counts(engold,"annotation_status"),
 "lexical_overlap_with_old_external_and_exp43":scan([r["text"] for r in en],iter(en_ref)),
 "raw_archive_present":(P/"data/external/enron/enron_mail_20150507.tar.gz").exists(),
 "raw_has_no_complete_independent_binary_labels":True}
spa=read("data/external/spaphish/Spaphish dataset - DiB.csv")
spa_text=[{"text":raw_text(r),"Label":r["Label"]} for r in spa]
spa_record=json.loads((P/"results/metrics/spaphish_distilbert_external.json").read_text(encoding="utf-8-sig"))
def ns(o,path=()):
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,(int,float)) and v==1395:
                yield ".".join((*path,k))
            if isinstance(v,dict):yield from ns(v,(*path,k))
result["SpaPhish"]={"all":counts(spa,"Label"),"normalized":within_normalized(spa_text,"Label"),
                    "prior_evaluation_total_markers":list(ns(spa_record)),
                    "row_level_unused_not_demonstrated":True}
import pyarrow.parquet as pq
def pqinfo(rel):
    q=pq.ParquetFile(P/rel)
    cols=[k for k in ("label","source","dataset") if k in q.schema.names]
    return {"rows":q.metadata.num_rows,**{k:dict(C.Counter(str(x) for x in q.read(columns=[k]).column(0).to_pylist())) for k in cols}}
meajor="data/phishing_benchmark/"
result["MeAJOR"]={"prior_partitions":{k:pqinfo(meajor+f"processed/meajor_{k}.parquet") for k in ("train","validation","test")},
                  "local_upstream":pqinfo(meajor+"meajor_cleaned_preprocessed.parquet.gzip"),
                  "raw_unselected_not_certified_phishing_or_unused":True}
syn="data/phishing_validation/processed/"
result["synthetic_validation"]={k:pqinfo(syn+k+".parquet") for k in ("train","validation","test","original_exploratory")}
result["approved"]=False
result["new_inference_run"]=False
print(json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False))
