"""CYB-5 local exploratory classification evaluation; not the approved project benchmark.
Run this on the Windows host with --work and --trust-own-joblib only if the
operator knows and trusts the locally produced TF-IDF archive. The Docker
child evaluates the exact previously inspected masked text; no approval
records are created, altered, or asserted.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
import uuid

IMAGE = 'sha256:34813436a071d1766b19f1523aaa15682bf9adb7f56e9e51059ce216fd3402c5'
LOCK = '1cd5c284097603ab645fdf77a70284f9546e077421b3ab524e8ec1967d1c7fba'
PAYLOAD = '51dad6ef1cc88d374045d3139a171b12af7a4deaba01674840b280a9d10d6df7'
TF = '0741bc11396811ce23a0aba489c569e67b6f1c29f27259f7d88464da6b0bad71'
SEEDS = ('42', '123', '2026')
CUTS = {'42': (.99,.55), '123': (.99,.70), '2026': (.98,.80)}
TOK_FILES = ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json')
SYSTEMS = {'tfidf_lr': ('fixed',), **{f'distil_{kind}_{mode}': SEEDS for kind in ('original','adapted') for mode in ('fixed','calibrated')}}
METRICS = ('accuracy','precision','recall','f1','fpr')
SCOPE = 'local_exploratory_masked_v3_not_formally_approved'
M = Path('/inputs/models')
D = Path('/inputs/draft/draft_payload_PRIVATE.csv')
F = Path('/inputs/final/proposed_v3_lock.json')
T = Path('/inputs/metadata/frozen_thresholds.json')
P = Path('/inputs/metadata/requirements-linux-amd64.lock')
OUT = Path('/output')

class CheckFailure(ValueError):
    pass

def need(ok, msg):
    if not ok:
        raise CheckFailure(msg)

def digest(path):
    need(path.is_file() and not path.is_symlink(),'Missing or redirected input')
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def pin(path, expected):
    need(digest(path)==expected, 'Frozen input differs: '+path.name)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def physical_checks():
    need(sys.platform=='linux' and platform.machine() in ('x86_64','amd64') and platform.python_version()=='3.11.9','Wrong pinned CPU runtime')
    need(os.geteuid()==10001,'Expected unprivileged user')
    status=dict(s.split(':',1) for s in Path('/proc/self/status').read_text().splitlines() if ':' in s)
    need(status['NoNewPrivs'].strip()=='1' and all(int(status[k],16)==0 for k in ('CapEff','CapPrm','CapAmb','CapBnd')),'Unexpected container privileges')
    need(set(os.listdir('/sys/class/net'))=={'lo'} and not Path('/proc/net/route').read_text().splitlines()[1:],'Not offline')
    ip6=Path('/proc/net/ipv6_route')
    need(not ip6.exists() or all(s.split()[-1]=='lo' for s in ip6.read_text().splitlines() if s.strip()),'Unexpected IPv6 route')
    need(not any(os.environ.get(k) for k in os.environ if k.lower() in ('http_proxy','https_proxy','all_proxy','ftp_proxy','docker_host','docker_context')),'Unexpected proxy')
    need(not any(Path(p).exists() for p in ('/var/run/docker.sock','/run/docker.sock','/run/containerd/containerd.sock')),'Host socket present')
    need(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in (Path('/'),M,D,F,T,P,Path(__file__))),'Inputs must be read-only')
    need(OUT.is_dir() and not list(OUT.iterdir()) and not os.statvfs(OUT).f_flag & os.ST_RDONLY,'Output directory must be empty and writable')

def verify():
    pin(F,LOCK); pin(D,PAYLOAD); lock=read(F)
    need(lock['primary']=={'0':71,'1':85} and lock['runtime_image_ref']==IMAGE and lock['label_origin']=='publisher_label_only','Wrong frozen scope')
    pin(T,lock['thresholds_sha256']);pin(P,lock['package_lock_sha256'])
    registry=M/'cyb5_integration_registry.json';pin(registry,lock['registry_sha256']);reg=read(registry)
    need(reg['tfidf']['path']=='models/phishing_template_lr.joblib' and reg['tfidf']['sha256']==TF and reg['tfidf']['cutoff']==.44,'Wrong TF-IDF config')
    pin(M/'phishing_template_lr.joblib',TF)
    ident=M/'exp43_clean_v1/benchmark_identity_lock.json';pin(ident,lock['distil_lock_sha256']);ident=read(ident)
    for seed in SEEDS:
        base=f'exp40/seed_{seed}'; patch=f'exp43_clean_v1/exp43_clean_v1_results/seed_{seed}.safetensors'
        need(ident['files'][f'models/{base}/model.safetensors']==lock['base_sha256'][seed] and ident['files'][f'models/{patch}']==lock['delta_sha256'][seed],'Checkpoint identity mismatch')
        # No unpinned files can influence the tokenizer/model loader.
        need({p.name for p in (M/base).iterdir()}==set(TOK_FILES),'Unexpected checkpoint directory contents')
        for rel in [*(f'{base}/{n}' for n in TOK_FILES),patch]: pin(M/rel,ident['files'][f'models/{rel}'])
        item=ident['checkpoints'][seed]
        need((item['original_calibrated'],item['adapted_calibrated'])==CUTS[seed],'Changed cutoff')
    packages={k:importlib.metadata.version(k) for k in lock['expected_runtime_packages']}
    need(packages==lock['expected_runtime_packages'],'Runtime packages differ')
    with D.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    need(len(rows)==156 and Counter(r['label'] for r in rows)=={'0':71,'1':85},'Wrong class counts')
    need(len({r['sample_id'] for r in rows})==156 and len({r['group'] for r in rows})==156,'Duplicate records or groups')
    for r in rows:
        need(r['label_origin']=='publisher_label_only' and r['representation_id']=='draft_text_privacy_mask_v3' and r['publisher_type']==({'0':'Valid','1':'Phishing'}[r['label']]) and hashlib.sha256(r['text'].encode()).hexdigest()==r['text_sha256'],'Row identity mismatch')
    # Input bytes are identical to the manually inspected/guard-passed v3 payload.
    rows.sort(key=lambda r:r['sample_id'])
    return [int(r['label']) for r in rows],[r['text'] for r in rows],packages

def metrics(y,p):
    need(len(y)==len(p) and set(y)=={0,1} and all(v in (0,1) for v in p),'Invalid prediction vector')
    tn,fp,fn,tp=(sum(a==i and b==j for a,b in zip(y,p)) for i,j in ((0,0),(0,1),(1,0),(1,1)))
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(y),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),fpr=fp/(fp+tn))

def summarize(trials):
    summary=[]
    for system,seeds in SYSTEMS.items():
        rr=[r for r in trials if r['system']==system]
        need(len(rr)==len(seeds),'Missing trial')
        row={'system':system,'n_seeds':len(seeds)}
        for k in METRICS:
            xs=[r[k] for r in rr]; valid=all(x is not None for x in xs)
            row[k+'_mean']=statistics.mean(xs) if valid else None
            row[k+'_sample_sd']=statistics.stdev(xs) if valid and len(xs)>1 else None
        summary.append(row)
    return summary

def bootstrap(y, predictions,draws=1000):
    expected={(s,t) for s,seeds in SYSTEMS.items() for t in seeds}
    need(set(predictions)==expected,'Incomplete trial roster')
    groups=[[i for i,v in enumerate(y) if v==c] for c in (0,1)]
    rng=random.Random(42); f={k:[] for k in expected}
    for _ in range(draws):
        idx=[rng.choice(g) for g in groups for _ in g]; yy=[y[i] for i in idx]
        for k,p in predictions.items(): f[k].append(metrics(yy,[p[i] for i in idx])['f1'])
    def ci(values):
        v=sorted(values); return [v[math.floor(.025*(len(v)-1))],v[math.ceil(.975*(len(v)-1))]]
    fmean={s:[statistics.mean(f[s,t][i] for t in seeds) for i in range(draws)] for s,seeds in SYSTEMS.items()}
    comparisons=[('distil_adapted_fixed','distil_original_fixed'),('distil_adapted_calibrated','distil_original_calibrated'),('distil_original_calibrated','distil_original_fixed'),('distil_adapted_calibrated','distil_adapted_fixed')]
    return {'draws':draws,'seed':42,'method':'class-stratified paired bootstrap; conditional on frozen seeds', 'per_trial':[{'system':s,'seed':t,'f1_ci95':ci(f[s,t])} for s,t in sorted(expected)],'configuration_mean':[{'system':s,'f1_ci95':ci(fmean[s])} for s in SYSTEMS],'paired_configuration_differences':[{'a':a,'b':b,'estimand':'mean F1(a) minus mean F1(b)','ci95':ci([u-v for u,v in zip(fmean[a],fmean[b])])} for a,b in comparisons]}

def write_csv(name, rows):
    with (OUT/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def dump(name, obj):
    with (OUT/name).open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,allow_nan=False)

def evaluate():
    physical_checks(); y,x,packages=verify()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import joblib,torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    from safetensors.torch import load_file
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    trials=[];predictions={}
    def score(fn,specs):
        # Warm-ups are fictional, not members of the evaluation cohort.
        for _ in range(2): fn('Fixture: a meeting agenda is available for our team.')
        probs=[];lat=[]
        for t in x:
            start=time.perf_counter_ns();p=fn(t);lat.append((time.perf_counter_ns()-start)/1e6)
            need(math.isfinite(p) and 0<=p<=1,'Invalid score');probs.append(p)
        for system,seed,cut in specs:
            pred=[int(p>=cut) for p in probs];predictions[system,seed]=pred
            trials.append({'scope':SCOPE,'system':system,'seed':seed,'threshold':cut,'status':'complete','eligible':len(y),'evaluated':len(y),'failed':0,**metrics(y,pred),'latency_n':len(lat),'latency_mean_ms':statistics.mean(lat),'latency_p50_ms':statistics.median(lat),'latency_p95_ms':statistics.quantiles(lat,n=100,method='inclusive')[94]})
        print('Completed '+', '.join(f'{s}/{t}' for s,t,_ in specs),flush=True)
    pipe=joblib.load(M/'phishing_template_lr.joblib');pos=list(pipe.classes_).index(1)
    score(lambda t:float(pipe.predict_proba([t])[0,pos]),[('tfidf_lr','fixed',.44)])
    del pipe
    for seed in SEEDS:
        for kind,i in [('original',0),('adapted',1)]:
            path=M/f'exp40/seed_{seed}';model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True)
            need(model.config.id2label[1]=='PHISHING','Label map mismatch')
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
            if kind=='adapted':
                patch=load_file(str(M/f'exp43_clean_v1/exp43_clean_v1_results/seed_{seed}.safetensors'))
                n=len(model.distilbert.transformer.layer)-1;prefixes=(f'distilbert.transformer.layer.{n}.','pre_classifier.','classifier.')
                expected={k for k,_ in model.named_parameters() if k.startswith(prefixes)}
                need(set(patch)==expected,'Adapted patch mismatch');need(not model.load_state_dict(patch,strict=False).unexpected_keys,'Unexpected patch keys')
            model.eval()
            def fn(t):
                with torch.inference_mode(): return float(model(**tok([t],truncation=True,max_length=256,return_tensors='pt')).logits.softmax(dim=-1)[0,1])
            score(fn,[(f'distil_{kind}_fixed',seed,.5),(f'distil_{kind}_calibrated',seed,CUTS[seed][i])])
            del fn,model,tok
    need(len(trials)==13,'Wrong trial count');agg=summarize(trials);intervals=bootstrap(y,predictions)
    # No per-message information or probabilities leave process memory.
    write_csv('per_seed_metrics.csv',trials);write_csv('aggregate_metrics.csv',agg)
    dump('aggregate_review.json',{'scope':SCOPE,'status':'complete','trials':trials,'seed_statistics':agg,'intervals':intervals})
    dump('execution_report.json',{'scope':SCOPE,'status':'complete','formal_protocol_approval':'not_established','independent_reviews':'not_attested','payload_sha256':PAYLOAD,'reference_lock_sha256':LOCK,'image_ref':IMAGE,'class_counts':{'0':71,'1':85},'publisher_labels_only':True,'exact_original_subset_evaluated':False,'clean_only':True,'model_updates':False,'runtime':{'packages':packages,'python':platform.python_version(),'device':'CPU','threads':4,'batch':1,'max_length':256},'completed_at_utc':datetime.now(timezone.utc).isoformat()})

def launch(work):
    work=work.resolve(strict=True);stage=work/'execution_stage_v1_1'
    args=['docker','run','--rm','--pull','never','--network','none','--read-only','--tmpfs','/tmp:rw,noexec,nosuid,nodev,size=512m,mode=1777','--cap-drop','ALL','--security-opt','no-new-privileges','--user','10001:10001']
    for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','FTP_PROXY','http_proxy','https_proxy','all_proxy','ftp_proxy','DOCKER_HOST','DOCKER_CONTEXT','docker_host','docker_context'): args+=['--env',key+'=']
    # Mount only required local inputs. No raw candidate bundle or approval files.
    mounts={Path(__file__).resolve():'/eval.py',work/'privacy_draft_v3'/'draft_payload_PRIVATE.csv':D.as_posix(),stage/'project'/'models':M.as_posix(),stage/'metadata'/'frozen_thresholds.json':T.as_posix(),stage/'metadata'/'requirements-linux-amd64.lock':P.as_posix(),work/'execution_stage_v3'/'metadata'/'proposed_v3_lock.json':F.as_posix()}
    need(all(p.exists() for p in mounts),'Staged input missing')
    output=work/'local_exploratory_results'/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]); output.mkdir(parents=True,exist_ok=False)
    for p,dest in mounts.items(): args+=['--mount',f'type=bind,source={p.resolve()},target={dest},readonly']
    args+=['--mount',f'type=bind,source={output},target=/output','--entrypoint','python',IMAGE,'-I','-B','/eval.py','--inside','--trust-own-joblib']
    print('Local exploratory scope; no formal benchmark approval asserted. Output: '+str(output),flush=True)
    rc=subprocess.run(args).returncode
    if rc: print('Run incomplete; do not use or rank partial output.',file=sys.stderr)
    else: print('Completed. Share only aggregate CSV/JSON results.',flush=True)
    return rc

def selftest():
    y=[0,0,1,1];p=[0,1,1,0];m=metrics(y,p)
    need(m=={'tn':1,'fp':1,'fn':1,'tp':1,'accuracy':.5,'precision':.5,'recall':.5,'f1':.5,'fpr':.5},'Metric test failed')
    rr=[{'system':s,'seed':t,**m} for s,seeds in SYSTEMS.items() for t in seeds]
    need(len(rr)==13 and len(summarize(rr))==5,'Roster test failed')
    z=bootstrap(y,{(s,t):p for s,seeds in SYSTEMS.items() for t in seeds},draws=100)
    need(all(q['ci95']==[0.0,0.0] for q in z['paired_configuration_differences']),'Paired test failed')
    print('PASS: synthetic metric, roster and paired-bootstrap checks (no real inference).')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path);p.add_argument('--inside',action='store_true',help=argparse.SUPPRESS);p.add_argument('--trust-own-joblib',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest: selftest();return 0
    need(a.trust_own_joblib,'Only use --trust-own-joblib if you know and trust the origin of your local Joblib model')
    if a.inside: evaluate();return 0
    need(a.work is not None,'Pass --work with your existing project folder'); return launch(a.work)

if __name__=='__main__':
    try: sys.exit(main())
    except Exception as exc:
        __import__('traceback').print_tb(exc.__traceback__)
        # Do not print exception values from libraries that might contain input text.
        print('STOP: '+(str(exc) if isinstance(exc,CheckFailure) else type(exc).__name__),file=sys.stderr)
        sys.exit(2)


