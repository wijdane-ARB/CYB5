"""Aggregate independent human agreement only; never exposes identifiers or writes decisions."""
import argparse, csv, json, math, unicodedata
from collections import Counter
from pathlib import Path
LABELS=("PHISHING","LEGITIME","SPAM_BULK","INCERTAIN")
def normalize(value):
    v=value.strip().upper()
    return "".join(c for c in unicodedata.normalize("NFKD",v) if not unicodedata.combining(c))
def read_rows(p):
    with p.open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def table(rows,key,field,allowed_ids=None):
    out={}
    for row in rows:
        i=row[key].strip(); lab=normalize(row[field])
        if not i or i in out or (allowed_ids is not None and i not in allowed_ids):raise ValueError("Duplicate, blank, or out-of-scope reviewer code")
        if lab and lab not in LABELS:raise ValueError("Unknown decision; do not silently drop it")
        out[i]=lab
    return out
def calculate(cross,left,right):
    if not cross or any(not a or not b for a,b in cross) or len({a for a,b in cross})!=len(cross) or len({b for a,b in cross})!=len(cross):
        raise ValueError("Crosswalk missing or non-bijective")
    A=table(left,"code_aveugle","decision",{a for a,b in cross})
    B=table(right,"code_aveugle","decision",{b for a,b in cross})
    pairs=[(A.get(a,""),B.get(b,"")) for a,b in cross]
    ct=Counter((a,b) for a,b in pairs if a and b)
    M=[[ct[a,b] for b in LABELS] for a in LABELS]
    n=sum(map(sum,M))
    agreements=sum(M[i][i] for i in range(4))
    # Chance numerator under independent empirical marginals. Algebra stays
    # exact for the degenerate case instead of comparing floating-point Pe to 1.
    numerator=sum(sum(M[i])*sum(row[i] for row in M) for i in range(4))
    denom=n*n-numerator
    return dict(expected_pairs=len(cross),complete_pairs=n,missing_A=sum(not a for a,b in pairs),
        missing_B=sum(not b for a,b in pairs),missing_either=len(cross)-n,
        labels=list(LABELS),matrix_rows_A_columns_B=M,agreements=agreements,
        observed_agreement=agreements/n if n else None,chance_agreement=numerator/(n*n) if n else None,
        cohen_kappa=(agreements*n-numerator)/denom if denom else None)
def self_test():
    cross=[("a"+str(i),"b"+str(i)) for i in range(5)]
    labs=["PHISHING","PHISHING","LEGITIME","LEGITIME","INCERTAIN"]
    other=["PHISHING","LEGITIME","LEGITIME","LEGITIME",""]
    d=calculate(cross,[dict(code_aveugle=a,decision=z) for (a,b),z in zip(cross,labs)],
        [dict(code_aveugle=b,decision=z) for (a,b),z in zip(cross,other)])
    assert d["complete_pairs"]==4 and d["observed_agreement"]==.75 and d["cohen_kappa"]==.5
    one=[dict(code_aveugle="a",decision="PHISHING")]
    assert calculate([("a","b")],one,[dict(code_aveugle="b",decision="PHISHING")])["cohen_kappa"] is None
    assert calculate([("a","b")],[],[])["observed_agreement"] is None
    try:calculate([("a","b")],one,[dict(code_aveugle="bogus",decision="PHISHING")])
    except ValueError:pass
    else:raise AssertionError("out-of-scope IDs not rejected")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--crosswalk",type=Path);p.add_argument("--review-a",type=Path);p.add_argument("--review-b",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();print("4 synthetic checks passed")
    else:
        if not all((a.crosswalk,a.review_a,a.review_b)):p.error("provide all three local files")
        print(json.dumps(calculate([(r["code_A"],r["code_B"]) for r in read_rows(a.crosswalk)],
            read_rows(a.review_a),read_rows(a.review_b)),indent=2,ensure_ascii=False))
