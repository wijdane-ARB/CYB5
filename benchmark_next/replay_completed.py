"""Replay only committed aggregate results. No datasets, model loads, network or fitting."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FILES={
    "exp31":"results/metrics/spaphish_distilbert_external.json",
    "exp38":"results/metrics/exp38_pilot_summary_public.csv",
    "exp40":"results/metrics/exp40_three_seed_summary_public.csv",
    "exp41":"results/metrics/exp41_three_seed_summary_public.csv",
    "exp42":"benchmark_next/historical_exp42_aggregates.json",
    "qwen":"benchmark_next/historical_qwen_aggregates.csv",
    "exp43":"benchmark_next/exp43_diagnostic_aggregates.json",
}

def check(row):
    measures={"tn","fp","fn","tp"}
    if not measures<=set(row) or any(row[k] in (None,"") for k in measures):
        return
    tn,fp,fn,tp=[int(row[k]) for k in ("tn","fp","fn","tp")]
    if row.get("n") or row.get("samples"):
        assert tn+fp+fn+tp==int(row.get("n") or row["samples"])
    for key,num,den in (("f1",2*tp,2*tp+fp+fn),("recall",tp,tp+fn),("precision",tp,tp+fp),("fpr",fp,fp+tn)):
        if den and row.get(key) not in (None,""):
            assert math.isclose(float(row[key]),num/den,abs_tol=.00051), key

def read(experiment):
    p=ROOT/FILES[experiment]
    with p.open(encoding="utf-8-sig",newline="") as f:
        d=list(csv.DictReader(f)) if p.suffix==".csv" else json.load(f)
    if isinstance(d,list):
        if not d: raise ValueError("Archive is empty")
        for row in d:check(row)
    elif experiment=="exp43":
        for row in d["per_seed"]:check(row)
    elif experiment=="exp42":
        for row in d["clean"]:check(row)
    else:check(d)
    return d

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment",choices=FILES,required=True)
    print(json.dumps(read(ap.parse_args().experiment),indent=2,allow_nan=False))
