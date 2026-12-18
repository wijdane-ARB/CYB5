"""Offline, preregistered manifest preparation. Does not load or call any detector."""
import collections as C
import csv
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

P,O=map(Path,sys.argv[1:3])
if O.exists() or not O.resolve().is_relative_to((P/"data").resolve()):
    raise SystemExit("Fresh private output under data required")
csv.field_size_limit(32*1024*1024)
spec=importlib.util.spec_from_file_location("exp43_text",P/"scripts/exp43_clean_v1/run.py")
exp=importlib.util.module_from_spec(spec);spec.loader.exec_module(exp)
def csv_iter(path, sep=","):
    with path.open(encoding="utf-8-sig",newline="",errors="strict") as f:
        yield from csv.DictReader(f,delimiter=sep)

def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
file=P/"data/benchmark_candidates/spearphishmx_v2/SpearPhishMX_dataset_publico.csv"
assert digest(file)=="12c4f5fbd6458fe0a73f44db4abd634f04055e64e40d8d104f7cece5ce53ae32"
rows=list(csv_iter(file,";"))
assert len(rows)==3006 and all(r["etiqueta"] in "01" and len(r["etiqueta"])==1 for r in rows)
label=[int(r["etiqueta"]) for r in rows]
link=re.compile(r"""(?i)\b(?:h(?:tt|xx)ps?\s*:\s*//|www(?:\.|\[\.\]))[^\s<>'"]+""")
addr=re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b")
active=re.compile(r"(?i)<\s*(?:script|iframe|form|object|embed)\b|\b(?:javascript|data|file|mailto|ftp)\s*:")
looks=re.compile(r"(?i)\b(?:[a-z][a-z0-9+.-]*\s*://|www(?:\.|\[\.\]))")
reserved=re.compile(r"https://item-[0-9]+\.invalid/path")
def inert(s):
    s=html.unescape(s or "")
    if active.search(s):return None
    s=unicodedata.normalize("NFC",s)
    s=re.sub(r"<\s*/?\s*[a-z][^\n<>]*>"," ",s,flags=re.I)
    s=addr.sub("[ADDRESS]",s)
    counter=iter(range(1,10001))
    s=link.sub(lambda m:f"https://item-{next(counter)}.invalid/path",s)
    s=s.replace("\r\n","\n").replace("\r","\n").strip()
    if re.search(r"https://item-[0-9]+\.invalid/path\]\S+",s):return None
    if not s or not any(ch.isalnum() for ch in s) or "\x00" in s or looks.search(reserved.sub("",s)):return None
    return s

def balanced_text(sub,body):
    if not body.strip():return None
    a,b=inert(sub),inert(body)
    if sub.strip() and (a is None):return None
    if b is None:return None
    # Number links over the whole message, preserving distinct positions/count only.
    raw=f"{sub}\n{body}"
    msg=inert(raw)
    if msg and len(msg)<=1800 and "\n" in msg:
        return msg
    return None

# Index both publisher text views and safely transformed equivalents. Hashes are never exported.
feat=[]; by_row=[]; inputs=[]
for i,r in enumerate(rows):
    s=r["asunto"];b=r["cuerpo_sanitizado"]
    msg=balanced_text(s,b)
    inputs.append(msg)
    for v in dict.fromkeys(x for x in [b,f"{s}\n{b}",inert(b),msg] if x and x.strip()):
        h,t=exp.extract(v);feat.append((h,t));by_row.append(i)

freq=C.Counter(w for _,t in feat for w in t)
prefix=C.defaultdict(list); exact=C.defaultdict(list)
for j,(h,t) in enumerate(feat):
    exact[h].append(j)
    if len(t)>=3:
        cap=len(t)-(4*len(t)+4)//5+1
        for w in sorted(t,key=lambda w:(freq[w],w))[:cap]:prefix[w].append(j)

parent=list(range(len(rows)))
def find(i):
    while i!=parent[i]:
        parent[i]=parent[parent[i]]
        i=parent[i]
    return i
def join(i,j):
    a,b=sorted((find(i),find(j)))
    parent[b]=a
for js in exact.values():
    for j in js[1:]:join(by_row[js[0]],by_row[j])
direct_conflicts=set(); direct_edges=0
for j,(h,t) in enumerate(feat):
    if len(t)<3:continue
    poss={k for w in t for k in prefix.get(w,()) if k!=j and by_row[k]!=by_row[j]}
    for k in poss:
        i,a=by_row[j],by_row[k]
        if find(i)==find(a):continue
        if exp.similarity(feat[j],feat[k],.80):
            direct_edges+=1
            if label[i]!=label[a]:direct_conflicts.update((i,a))
            join(i,a)
groups=C.defaultdict(list)
for i in range(len(rows)):groups[find(i)].append(i)
conflict={g for g,ids in groups.items() if len({label[i] for i in ids})>1}
print("Grouped candidate representations",len(groups),flush=True)

def variants_raw(r,sub,body):
    b=r.get(body,"")
    s=r.get(sub,"")
    return [b or "",f"{s or ''}\n{b or ''}"]

refs={
 "exp43_manifest":"data/experiments/exp43/candidate_manifest.csv",
 "external_v1":"data/audit/cyb5_external_pilot.csv","external_v2":"data/audit/cyb5_external_pilot_v2.csv",
 "historical_v5":"data/audit/cyb5_v5_phishing_manifest_seed20261128.csv",
 "pilot38":"data/audit/cyb5_experiment38_pilot/pilot_manifest.csv",
 "ceas_processed":"data/processed/ceas_clean.csv","enron_processed":"data/processed/enron_candidates.csv",
 "nazario_processed":"data/processed/nazario_external.csv",
 "ceas_raw_views":"data/raw/CEAS_08.csv","nazario_raw_views":"data/raw/Nazario.csv",
 "historical_spaphish_views":"data/external/spaphish/Spaphish dataset - DiB.csv",
 **{f"synthetic_{k}":f"data/phishing_validation/processed/{k}.parquet" for k in ("train","validation","test","original_exploratory")},
 **{f"meajor_{k}":f"data/phishing_benchmark/processed/meajor_{k}.parquet" for k in ("train","validation","test")}}
def get_ref(name,path):
    if path.suffix==".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
            yield from (x for x in batch.column(0).to_pylist() if isinstance(x,str) and x.strip())
    else:
        for row in csv_iter(path):
            vals=variants_raw(row,"subject","body") if name.endswith("_views") else [row["text"]]
            for val in vals:
                if val.strip():yield val
seen=set(); ref_summary={}
for name,rel in refs.items():
    tested=set();ex=set();nh=set();nr=0
    for t in get_ref(name,P/rel):
        for v in (t,inert(t)):
            if not v:continue
            h,s=exp.extract(v)
            if h in tested:continue
            tested.add(h);nr+=1
            e={by_row[j] for j in exact.get(h,())};ex.update(e)
            if len(s)>=3:
                cand={j for w in s for j in prefix.get(w,())}
                for j in cand:
                    i=by_row[j]
                    if i in e or i in nh:continue
                    x=feat[j][1]
                    if len(x)*4>len(s)*5 or len(s)*4>len(x)*5:continue
                    if exp.similarity(feat[j],(h,s),.80)==1:nh.add(i)
    seen.update(ex|nh)
    ref_summary[name]=dict(views=nr,exact_candidate_rows=len(ex),near_candidate_rows=len(nh),union_candidate_rows=len(ex|nh))
    print(name,ref_summary[name],flush=True)
exposed={find(i) for i in seen}
good={0:[],1:[]}
rng=random.Random(2026)
reason=C.Counter()
for g,ids in sorted(groups.items()):
    if g in exposed:
        reason["historical_component_rows"]+=len(ids);continue
    if g in conflict:
        reason["mixed_label_remaining_component_rows"]+=len(ids);continue
    valid=[i for i in ids if inputs[i]]
    reason["unusable_remaining_rows"]+=len(ids)-len(valid)
    if not valid:continue
    i=rng.choice(valid)
    good[label[i]].append(i)
    reason["extra_retained_component_members_not_sampled"]+=len(valid)-1
if min(map(len,good.values()))<60:
    raise SystemExit("Frozen mixed-origin sample size cannot be met")
chosen=rng.sample(good[0],60)+rng.sample(good[1],60);rng.shuffle(chosen)
assert len({find(i) for i in chosen})==120
assert not any(find(i) in exposed|conflict for i in chosen)
O.mkdir(exist_ok=False)
with (O/"manifest.csv").open("w",encoding="utf-8",newline="") as m,(O/"inert_inputs.csv").open("w",encoding="utf-8",newline="") as v:
    w=csv.writer(m);z=csv.writer(v)
    w.writerow(("key","label","source","cluster","paired_text","paired_markup","paired_url"))
    z.writerow(("key","condition","text"))
    for n,i in enumerate(chosen):
        k=f"item{n+1:03d}";t=inputs[i];p=t.replace("\n","\r\n")
        assert p.replace("\r\n","\n")==t and p!=t
        w.writerow((k,label[i],"SpearPhishMX-v2-mixed",k,1,0,0))
        z.writerow((k,"clean",t));z.writerow((k,"paired_text",p))
pub=dict(candidate_rows=len(rows),group_count=len(groups),conflicting_components=len(conflict),
         conflicting_component_members=sum(len(groups[g]) for g in conflict),
         direct_historical_union_rows=len(seen),historical_components=len(exposed),
         screening_exclusions=dict(reason),representatives_available_by_label={y:len(v) for y,v in good.items()},
         selected_by_label={y:sum(label[i]==y for i in chosen) for y in (0,1)},
         selected_url_bearing_by_label={y:sum(label[i]==y and bool(reserved.search(inputs[i])) for i in chosen) for y in (0,1)},
         selected_longest_chars=max(len(inputs[i]) for i in chosen),screened_refs=ref_summary,
         historical_authentic_only_decision="rejected unchanged",inference_run=False)
freeze=dict(protocol_sha256=digest(Path(__file__).with_name("SPANISH_MIXED_PROTOCOL.md")),
            raw_release_sha256=digest(file),manifest_sha256=digest(O/"manifest.csv"),
            payload_sha256=digest(O/"inert_inputs.csv"),prep_sha256=digest(Path(__file__)),
            evidence=pub)
(O/"private_manifest_lock.json").write_text(json.dumps(freeze,indent=2)+"\n",encoding="utf-8")
(O/"aggregates.json").write_text(json.dumps(pub,indent=2)+"\n",encoding="utf-8")
print("Frozen private inputs, with no inference.",flush=True)
