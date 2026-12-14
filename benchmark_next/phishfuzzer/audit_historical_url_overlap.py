"""Offline historical URL audit; emits aggregate evidence only."""
import re, html, ipaddress, unicodedata, csv, hashlib
from urllib.parse import urlsplit
PIN = "394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765"
BODY_URL = re.compile(r"""(?i)(?:https?://|www\.)[^\s<>"']+""")
PLACEHOLDER = re.compile(r"\[\s*link\s*\]", re.I)

def canonical(value):
    """Conservative strict fingerprint; never used as a model input or destination."""
    if not isinstance(value, str) or not value.strip():
        return None, "empty"
    value = html.unescape(value.strip())
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value) or "\\" in value:
        return None, "whitespace_control_or_backslash"
    if value.lower().startswith("www."):
        return None, "implicit_scheme"
    if not re.match(r"(?i)^https?://", value):
        return None, "non_http_or_missing_scheme"
    try:
        u = urlsplit(value)
        if u.username is not None or u.password is not None:
            return None, "userinfo"
        h = u.hostname
        port = u.port
        if not h or "%" in h:
            return None, "malformed_host_or_port"
        h = h.lower()
        if ":" in h:
            h = str(ipaddress.IPv6Address(h))
        else:
            bare = h.removesuffix(".")
            parts = bare.split(".")
            if len(parts) < 2 or any(
                not x or len(x) > 63 or x.startswith("-") or x.endswith("-")
                or not all(c.isalnum() or c == "-" for c in x) for x in parts
            ):
                return None, "malformed_host_or_port"
        if (u.scheme, port) in {("http", 80), ("https", 443)}:
            port = None
        # A missing path and "/" share the same HTTP request target. Preserve query
        # ordering, percent encoding, URL scheme, non-default port, and fragment.
        base, sep, fragment = value.partition("#")
        key = (u.scheme, h, port, u.path or "/", "?" in base, u.query, bool(sep), fragment)
        return key, "ok"
    except ValueError:
        return None, "malformed_host_or_port"


RELEASE="https://raw.githubusercontent.com/DataPhish/PhishFuzzer/2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5/PhishFuzzer_emails_original_seed_v1.json"
WORDS=re.compile(r"\w+")
MASK=re.compile(r"(?i)https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\[\s*link\s*\]")
def norm(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())
def feat(s):
    t=norm(s)
    ws=WORDS.findall(MASK.sub(" linktoken ",t))
    return hashlib.sha256(t.encode()).digest(), set(zip(ws,ws[1:],ws[2:]))

def views(r):
    b=r.get("body",r.get("Body")) or ""
    s=r.get("subject",r.get("Subject")) or ""
    return (b, f"{s}\n{b}") if b else (s,)
def local_rows(root,name,rel):
    p=root/rel
    if p.suffix==".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(p).iter_batches(columns=["text"]):
            for t in batch.column(0).to_pylist():
                if isinstance(t,str) and t.strip(): yield t
        return
    csv.field_size_limit(10_000_000)
    with p.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if "text" in row: vals=(row["text"],)
            else: vals=views(row)
            for v in vals:
                if isinstance(v,str) and v.strip(): yield v

import argparse, ast, collections as C, csv, hashlib, html, importlib.util, itertools, json
from pathlib import Path


from urllib.parse import urlsplit

EXP42_SHA="bc9129ff28c8beaf3a4f4bb2f37b65a6617dcbfefade7e0703116c51857c8ab5"
def read_release(file):
    data=file.read_bytes()
    if hashlib.sha256(data).hexdigest()!=PIN: raise ValueError("Pinned release hash mismatch")
    return json.loads(data)

def text_blob(q):
    return f'{q.get("Subject") or ""}\n{q.get("Body") or ""}'
def natives(q):
    v=q.get("URL") or []
    if not isinstance(v,list): raise ValueError("Unexpected URL field")
    return [x.strip() for x in v if isinstance(x,str) and x.strip()]
def strict(x):
    return canonical(x)[0]
def labels_of(ids,y): return dict(C.Counter(y[i] for i in ids))
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--seed-file",type=Path,required=True)
    a.add_argument("--project",type=Path,required=True)
    a.add_argument("--integration",type=Path,required=True)
    args=a.parse_args()
    allrows=read_release(args.seed_file)
    q=[r for r in allrows if r.get("Source")=="Manual" and r.get("Language")=="en" and r.get("Type") in ("Phishing","Valid")]
    y=[r["Type"] for r in q]
    raw_native=[natives(r) for r in q]
    keys=[{k for v in us if (k:=strict(v)) is not None} for us in raw_native]
    idx=C.defaultdict(set)
    for i,ks in enumerate(keys):
        for k in ks:idx[k].add(i)
    text_arity=[[(h,t) for v in views(r) if v.strip() for h,t in [feat(v)]] for r in q]
    e1=set();e2=set();eu=set()
    for i,j in itertools.combinations(range(len(q)),2):
        if any(h1==h2 for h1,_ in text_arity[i] for h2,_ in text_arity[j]):e1.add((i,j))
        elif any(min(len(x),len(z))>=3 and 9*len(x&z)>=4*(len(x)+len(z))
                 for _,x in text_arity[i] for _,z in text_arity[j]):e2.add((i,j))
    for ids in idx.values():
        eu.update(itertools.combinations(sorted(ids),2))
    def group(edge_set):
        p=list(range(len(q)))
        def f(i):
            while i!=p[i]:p[i]=p[p[i]];i=p[i]
            return i
        for i,j in sorted(edge_set):p[f(j)]=f(i)
        d=C.defaultdict(list)
        for i in range(len(q)):d[f(i)].append(i)
        return d
    groups=group(e1|e2|eu)
    conflict={k for k,v in groups.items() if len({y[i] for i in v})!=1}
    grouped=dict(rows=len(q),text_exact_edges=len(e1),text_near_only_edges=len(e2),url_edges=len(eu),
       text_groups=len(group(e1|e2)),combined_groups=len(groups),url_edges_new_to_text_sets=len(eu-(e1|e2)),
       mixed_groups=len(conflict),provisional_strict_url_group_counts=dict(C.Counter(
          y[v[0]] for k,v in groups.items() if k not in conflict and any(keys[i] for i in v))))
    print(json.dumps({"grouping":grouped}),flush=True)
    p=args.integration/"src/models/url_features.py"
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if h!=EXP42_SHA:raise ValueError("Pinned historical extractor mismatch")
    # Same frozen source through message_features; nothing after that function is
    # loaded and no classifier modules, joblib, weights, or prompts are accessed.
    src=p.read_text(encoding="utf-8-sig")
    env={"__name__":"exp42_feature_only"}
    exec(compile(src[:src.index("def featurize(")],str(p),"exec"),env)
    extract=env["extract_urls"]; vector=env["message_features"]
    audit={}; artifact={}
    tests={}
    names=env["FEATURE_NAMES"]
    for j,r in enumerate(q):
        label=y[j]; ac=audit.setdefault(label,C.defaultdict(C.Counter))
        art=artifact.setdefault(label,C.Counter())
        body=text_blob(r)
        fl=[x for x in raw_native[j] if strict(x)]
        native="\n".join(fl)
        exp_body=extract(body)
        body_strict={k for v in exp_body if (k:=strict(v))}
        # Nonfunctional diagnostic representation, not a proposed benchmark payload.
        inert="\n".join("https://link.invalid/" for _ in fl)
        reps={"subject_body":body,"native_all":"\n".join(raw_native[j]),"native_strict_field":native,"same_count_inert":inert}
        for name,s in reps.items():
            vv,n=vector(s); cc=ac[name];cc["rows"]+=1;cc["exp42_detected"]+=bool(n);cc["total_tokens"]+=n;cc["all_zero"]+=not any(vv)
            tests[j,name]=vv
        cmp=ac["differences"]; vv=tests[j,"native_strict_field"]; zz=tests[j,"same_count_inert"]
        ww=tests[j,"subject_body"]
        if fl:
            cmp["strict_rows"]+=1
            cmp["native_vs_inert_vector_diff"]+=vv!=zz
            cmp["all_native_vs_strict_vector_diff"]+=tests[j,"native_all"]!=vv
            cmp["body_vs_native_vector_diff"]+=ww!=vv
            for pos,(u,v) in enumerate(zip(vv,zz)):cmp["inert_changed_feature_"+names[pos]]+=u!=v
        marker=bool(PLACEHOLDER.search(r.get("Body") or ""))
        if marker:
            art["body_literal_marker_rows"]+=1
            art["marker_with_native_strict"]+=bool(keys[j])
            art["marker_with_body_exp42"]+=bool(exp_body)
            art["marker_with_strict_link_in_body"]+=bool(body_strict)
        art["body_contains_literal_marker_count"]+=len(PLACEHOLDER.findall(r.get("Body") or ""))
        art["subject_literal_marker_rows"]+=bool(PLACEHOLDER.search(r.get("Subject") or ""))
        if body_strict and keys[j] and not body_strict & keys[j]:
            art["native_body_strict_both_disjoint"]+=1
    # Compare published source and language aggregate, not sender identities or items.
    by_source={}
    for name,rows in (("manual_en",q),("manual_other",[r for r in allrows if r.get("Source")=="Manual" and r.get("Language")!="en"]),
                      ("public_seed",[r for r in allrows if r.get("Source")!="Manual"])):
        o=C.defaultdict(C.Counter)
        for r in rows:
            k=r.get("Type") or "unknown";o[k]["n"]+=1
            o[k]["literal_body_marker_rows"]+=bool(PLACEHOLDER.search(r.get("Body") or ""))
        by_source[name]=o
    print(json.dumps(dict(exp42_sha256=h,exp42_feature_count=len(names),representation_counts=audit,
                          marker_associations=artifact,marker_by_partition=by_source)),flush=True)
    refs_file=args.integration/"benchmark_next/prepare_spanish_mixed.py"
    ref_ast=next(n for n in ast.parse(refs_file.read_text(encoding="utf-8-sig")).body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=="refs" for v in n.targets))
    refs={ast.literal_eval(k):ast.literal_eval(v) for k,v in zip(ref_ast.value.keys,ref_ast.value.values) if k is not None}
    for k in ("train","validation","test","original_exploratory"): refs["synthetic_"+k]=f"data/phishing_validation/processed/{k}.parquet"
    for k in ("train","validation","test"): refs["meajor_"+k]=f"data/phishing_benchmark/processed/meajor_{k}.parquet"
    refs.update(spanish_frozen="data/benchmark_candidates/spanish_mixed_v1_strict/inert_inputs.csv",
                exp43_dev_review="data/experiments/exp43/development_review.csv",exp43_eval_review="data/experiments/exp43/evaluation_review.csv")
    def compare_strings(strings):
        u=set();found_hosts=set(); n=0
        for value in strings:
            n+=1
            if (k:=strict(value)) is not None:u.add(k);found_hosts.add(k[1])
        overlap=u & idx.keys()
        cids={i for k in overlap for i in idx[k]}
        return dict(key_count=len(u),strings_inspected=n,matching_strict_keys=len(overlap),
                    matched_candidates=labels_of(cids,y),shared_hosts=len(found_hosts & {k[1] for k in idx}))
    hist={};missing=[]
    for k,rel in refs.items():
        if not (args.project/rel).is_file():missing.append(k);continue
        hist[k]=compare_strings(v for t in local_rows(args.project,k,rel) for v in BODY_URL.findall(t))
    pub=[r for r in allrows if r.get("Source")!="Manual"]
    hist["publisher_public_seed_native"]=compare_strings(v for r in pub for v in natives(r))
    hist["publisher_public_seed_text"]=compare_strings(v for r in pub for t in views(r) for v in BODY_URL.findall(t))
    print(json.dumps(dict(historical_strict_url_overlap=hist,historical_missing_refs=missing)),flush=True)
    print(json.dumps(dict(predictions=0,cohort_frozen=False,models_modified=False)),flush=True)
if __name__=="__main__":main()
