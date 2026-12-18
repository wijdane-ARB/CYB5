"""CYB-5 PhishFuzzer follow-up: data/representation audit only. No classifiers or network to message links."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen
import argparse, hashlib, html, ipaddress, json, re, unicodedata
PIN="394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765"
SEED="https://raw.githubusercontent.com/DataPhish/PhishFuzzer/2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5/PhishFuzzer_emails_original_seed_v1.json"
EXTRACTOR="bc9129ff28c8beaf3a4f4bb2f37b65a6617dcbfefade7e0703116c51857c8ab5"
LEX=re.compile(r"""(?i)(?:https?://|www\.)[^\s<>"']+""")
def hash_bytes(b):return hashlib.sha256(b).hexdigest()
def canonical(u):
    if not isinstance(u,str) or not u.strip():return None
    v=html.unescape(u.strip())
    if any(c.isspace() or ord(c)<32 or ord(c)==127 for c in v) or "\\" in v:return None
    if not re.match(r"(?i)^https?://",v):return None
    try:
        p=urlsplit(v);h=p.hostname;port=p.port
        if p.username is not None or p.password is not None or not h or "%" in h:return None
        h=h.lower()
        if ":" in h:h=str(ipaddress.IPv6Address(h))
        else:
            parts=h.removesuffix(".").split(".")
            if len(parts)<2 or any(not x or len(x)>63 or x.startswith("-") or x.endswith("-") or not all(c.isalnum() or c=="-" for c in x) for x in parts):return None
        if (p.scheme,port) in (("http",80),("https",443)):port=None
        base,sep,frag=v.partition("#")
        return p.scheme,h,port,p.path or "/","?" in base,p.query,bool(sep),frag
    except ValueError:return None
def keys(values):return {k for v in values if (k:=canonical(v)) is not None}
def body_lex(body):return keys(v.rstrip(".,;!)]}") for v in LEX.findall(body))
def native(q):return q.get("URL") or []
def extract_pin(path):
    raw=path.read_bytes()
    if hash_bytes(raw)!=EXTRACTOR:raise ValueError("Historical extractor changed")
    src=raw.decode("utf-8-sig")
    # Exact extraction definitions only; never load numpy/pandas or classifier code.
    env=dict(re=re)
    definitions=src[src.index("URL_RE ="):src.index("IP_RE =")]+src[src.index("_DEFANG_PATTERNS ="):src.index("# Families are")]+src[src.index("def reverse_defang("):src.index("def _entropy(")]
    exec(compile(definitions,str(path),"exec"),env)
    return env["extract_urls"]
def tf(s):
    n=" ".join(unicodedata.normalize("NFKC",s).casefold().split())
    z=re.findall(r"\w+",re.sub(r"(?i)https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\[\s*link\s*\]"," linktoken ",n))
    return hash_bytes(n.encode()),set(zip(z,z[1:],z[2:]))
def same_view(a,b):
    h,x=a;j,y=b
    return h==j or (min(len(x),len(y))>=3 and 9*len(x&y)>=4*(len(x)+len(y)))
def graph_keys(items):
    d=defaultdict(set)
    for i,s in enumerate(items):
        for k in s:d[k].add(i)
    return {p for v in d.values() for p in combinations(sorted(v),2)}
def dsu(n,edges):
    p=list(range(n))
    def find(i):
        while p[i]!=i:p[i]=p[p[i]];i=p[i]
        return i
    for i,j in sorted(edges):p[find(j)]=find(i)
    g=defaultdict(list)
    for i in range(n):g[find(i)].append(i)
    return list(g.values())
def cnt(idx,ys):return {k:sum(ys[i]==k for i in idx) for k in ("Phishing","Valid")}
def main():
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed",type=Path)
    source.add_argument("--fetch-pinned-seed",action="store_true")
    p.add_argument("--integration",type=Path,required=True)
    a=p.parse_args()
    if a.seed:raw=a.seed.read_bytes()
    else:
        with urlopen(SEED,timeout=40) as f:
            if f.geturl()!=SEED:raise ValueError("Pinned source redirected")
            raw=f.read(10_000_001)
    if hash_bytes(raw)!=PIN:raise ValueError("Pinned bytes differ")
    allrows=json.loads(raw)
    q=[r for r in allrows if r["Source"]=="Manual" and r["Language"]=="en" and r["Type"] in ("Phishing","Valid")]
    y=[r["Type"] for r in q]; n=len(q); inds=range(n)
    ext=extract_pin(a.integration/"src/models/url_features.py")
    texts=[(r.get("Subject") or "",r.get("Body") or "") for r in q]
    native_k=[keys(native(r)) for r in q]
    lex_b=[body_lex(b) for s,b in texts]
    lex_sb=[body_lex(s+"\n"+b) for s,b in texts]
    e42_b=[keys(ext(b)) for s,b in texts]
    e42_sb=[keys(ext(s+"\n"+b)) for s,b in texts]
    methods={"lexical_body":lex_b,"lexical_subject_body":lex_sb,"exp42_body":e42_b,"exp42_subject_body":e42_sb}
    disagree={}
    ids={}
    for label,vals in methods.items():
        both={i for i in inds if native_k[i] and vals[i]}
        dis={i for i in both if not native_k[i]&vals[i]}
        ids[label]=dis
        disagree[label]={"parsed_rows":cnt({i for i in inds if vals[i]},y),"both":cnt(both,y),"disjoint":cnt(dis,y)}
    rawviews=[tuple(tf(v) for v in (b,s+"\n"+b) if v.strip()) for s,b in texts]
    te={(i,j) for i,j in combinations(inds,2) if any(same_view(x,z) for x in rawviews[i] for z in rawviews[j])}
    ne=graph_keys(native_k)
    be=graph_keys(e42_sb)
    lexedge=graph_keys(lex_b)
    combined_keys=[native_k[i]|lex_b[i]|e42_sb[i] for i in inds]
    united=graph_keys(combined_keys)
    groups=dsu(n,te|united)
    pub_keys={k for r in allrows if r["Source"]!="Manual" for k in keys(native(r))}
    exact_hit={i for i in inds if native_k[i]&pub_keys}
    extra_hit={i for i in inds if combined_keys[i]&pub_keys}
    quarantined={i for g in groups if set(g)&extra_hit for i in g}
    kept=[g for g in groups if not set(g)&quarantined]
    conflict={i for g in groups if len({y[i] for i in g})>1 for i in g}
    group_stats={"candidate_rows":cnt(inds,y),"text_groups":len(dsu(n,te)),"text_native_groups":len(dsu(n,te|ne)),
        "combined_groups":len(groups),"text_edges":len(te),"native_url_edges":len(ne),"exp42_body_edges":len(be),
        "lex_body_edges":len(lexedge),"union_url_edges":len(united),"cross_representation_only_edges":len(united-(ne|be|lexedge)),
        "mixed_label_groups":sum(len({y[i] for i in g})>1 for g in groups),
        "mixed_label_rows":cnt(conflict,y),"publisher_native_exact_rows":cnt(exact_hit,y),
        "publisher_any_representation_exact_rows":cnt(extra_hit,y),"quarantine_family_rows":cnt(quarantined,y),
        "review_rows_after_quarantine":cnt(set(inds)-quarantined,y),
        "candidate_strict_native_groups_after_quarantine":cnt(
            [g[0] for g in kept if not set(g)&conflict and any(native_k[i] for i in g)],y)}
    print(json.dumps({"disagreement":disagree,"lexical_body_only_disagreements":cnt(ids["lexical_body"]-ids["exp42_subject_body"],y),
       "exp42_subject_body_only_disagreements":cnt(ids["exp42_subject_body"]-ids["lexical_body"],y),
       "grouping":group_stats}),flush=True)
    print(json.dumps(dict(predictions=0,cohort_frozen=False)),flush=True)
if __name__=="__main__":main()
