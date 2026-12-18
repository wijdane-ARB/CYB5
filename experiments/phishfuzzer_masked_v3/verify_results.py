"""Validate the released aggregate results without accessing emails or models."""
import csv, json, math, statistics
from pathlib import Path
root=Path(__file__).resolve().parent/'evidence'
def read(name):
    with (root/name).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def need(condition,message):
    if not condition:
        raise ValueError(message)
rows=read('per_seed_metrics.csv')
summary=read('aggregate_metrics.csv')
report=json.loads((root/'execution_report.json').read_text())
systems=['tfidf_lr','distil_original_fixed','distil_original_calibrated','distil_adapted_fixed','distil_adapted_calibrated']
expected={(systems[0],'fixed')}|{(s,seed) for s in systems[1:] for seed in ('42','123','2026')}
need(len(rows)==13 and {(r['system'],r['seed']) for r in rows}==expected,'Trial roster')
need(report['status']=='complete' and report['class_counts']=={'0':71,'1':85},'Run completion/cohort')
need(report['scope']=='local_exploratory_masked_v3_not_formally_approved','Exploratory scope')
def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10)
for r in rows:
    tn,fp,fn,tp=[int(r[k]) for k in ('tn','fp','fn','tp')]
    need(min(tn,fp,fn,tp)>=0 and tn+fp==71 and tp+fn==85,'Confusion counts')
    need(r['status']=='complete' and int(r['evaluated'])==156 and int(r['failed'])==0,'Trial completion')
    vals={'accuracy':(tn+tp)/156,'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/85,'f1':2*tp/(2*tp+fp+fn),'fpr':fp/71}
    for k,v in vals.items(): need(close(r[k],v),f'{r["system"]}: {k}')
need(len(summary)==5 and {r['system'] for r in summary}==set(systems),'Summary roster')
for s in summary:
    rr=[r for r in rows if r['system']==s['system']]
    need(int(s['n_seeds'])==len(rr),'Seed count')
    for k in ('accuracy','precision','recall','f1','fpr'):
        v=[float(r[k]) for r in rr]
        need(close(s[k+'_mean'],statistics.mean(v)),f'{s["system"]}: mean {k}')
        if len(v)>1: need(close(s[k+'_sample_sd'],statistics.stdev(v)),f'{s["system"]}: SD {k}')
print('PASS: 13 complete trials, 156 records per trial, five configuration summaries; aggregate metrics match confusion counts.')
