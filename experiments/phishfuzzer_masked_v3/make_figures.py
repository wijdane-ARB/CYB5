"""Regenerate scientific figures from aggregate-only CYB-5 exploratory results."""
from pathlib import Path
import csv,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
here=Path(__file__).resolve().parent
out=here/'figures';out.mkdir(exist_ok=True)
with (here/'evidence/aggregate_metrics.csv').open() as f: agg=list(csv.DictReader(f))
with (here/'evidence/per_seed_metrics.csv').open() as f: trials=list(csv.DictReader(f))
report=json.loads((here/'evidence/aggregate_review.json').read_text())
names=['TF-IDF + LR','Original DistilBERT','Original calibrated','Adapted DistilBERT','Adapted calibrated']
ids=[r['system'] for r in agg]
interval={r['system']:r['f1_ci95'] for r in report['intervals']['configuration_mean']}
colors=['#596D7D','#2357A6','#6494CB','#BD6C29','#E0A15A']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
def save(fig,n):
    for fmt in ['pdf','png']: fig.savefig(out/f'{n}.{fmt}',bbox_inches='tight',pad_inches=.14)
    plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(10.0,4.2),gridspec_kw={'width_ratios':[1.18,1]})
y=np.arange(5)
f=np.array([float(r['f1_mean']) for r in agg])*100
ci=np.array([interval[s] for s in ids])*100
a=ax[0];a.errorbar(f,y,xerr=[f-ci[:,0],ci[:,1]-f],fmt='none',ecolor='#2E3541',capsize=3,lw=1.3)
a.scatter(f,y,c=colors,s=55,zorder=3)
a.axvline(170/241*100,color='#777777',ls='--',lw=1.25,label='Always-phishing baseline (70.54%)')
a.set_xlim(25,83);a.set_yticks(y,names);a.set_ylim(4.55,-.55);a.set_xlabel('F1 score (%)');a.set_title('A. F1 with 95% bootstrap intervals',loc='left',fontweight='bold',fontsize=11)
for i,v in enumerate(f):a.text(max(ci[i,1]+1.0,72.0) if i==1 else ci[i,1]+1.0,i,f'{v:.1f}',va='center',fontsize=9)
a.legend(loc='lower left',bbox_to_anchor=(0,-.27),frameon=False,fontsize=8)
a.grid(axis='x',alpha=.22)
a=ax[1];fpr=np.array([float(r['fpr_mean']) for r in agg])*100;rec=np.array([float(r['recall_mean']) for r in agg])*100
a.barh(y-.17,rec,height=.30,color='#2357A6',label='Recall')
a.barh(y+.17,fpr,height=.30,color='#D17A3E',label='False-positive rate')
a.set_yticks(y,['']*5);a.set_ylim(4.55,-.55);a.set_xlim(0,103);a.set_xlabel('Rate (%)');a.set_title('B. Recall vs. false positives',loc='left',fontweight='bold',fontsize=11)
for i,(r,p) in enumerate(zip(rec,fpr)):
    a.text(r+1,i-.17,f'{r:.1f}',va='center',fontsize=8);a.text(p+1,i+.17,f'{p:.1f}',va='center',fontsize=8)
a.legend(loc='lower left',bbox_to_anchor=(0,-.27),frameon=False,ncol=2,fontsize=8)
a.grid(axis='x',alpha=.22);fig.suptitle('Exploratory evaluation on 156 masked PhishFuzzer emails',fontweight='bold',fontsize=13);fig.subplots_adjust(wspace=.15,top=.82,bottom=.23)
save(fig,'phishfuzzer_metrics')

pairs=report['intervals']['paired_configuration_differences']; lookup={r['system']:float(r['f1_mean']) for r in agg}
labels=['Adapted − original (fixed)','Adapted − original (calibrated)','Calibrated − fixed (original)','Calibrated − fixed (adapted)']
est=np.array([lookup[r['a']]-lookup[r['b']] for r in pairs])*100
ci=np.array([r['ci95'] for r in pairs])*100
fig,a=plt.subplots(figsize=(8.8,3.1));y=np.arange(4)
a.axvline(0,color='#4E5966',lw=1.2,ls='--');a.errorbar(est,y,xerr=[est-ci[:,0],ci[:,1]-est],fmt='none',ecolor='#414F60',capsize=4,lw=1.6);a.scatter(est,y,c=['#BD6C29' if n<0 else '#2357A6' for n in est],s=55,zorder=3)
a.set_yticks(y,labels);a.invert_yaxis();a.set_xlim(-34,15);a.grid(axis='x',alpha=.22)
for i,v in enumerate(est):
    a.text(max(ci[i,1]+.8,1.0) if i==3 else ci[i,1]+.8,i,f'{v:+.2f}',fontsize=9,va='center')
a.set_xlabel('Mean F1 difference (percentage points)');a.set_title('Paired F1 differences with 95% bootstrap intervals',loc='left',fontweight='bold',fontsize=12)
fig.text(.5,.005,'Conditional on the three frozen model seeds; exploratory masked cohort.',ha='center',fontsize=9,color='#4E5966')
fig.subplots_adjust(bottom=.23);save(fig,'phishfuzzer_paired_f1')

fig,axes=plt.subplots(2,3,figsize=(9.2,5.8),sharex=True,sharey=True)
for i,(s,label) in enumerate(zip(ids,names)):
    a=axes.flat[i];rs=[r for r in trials if r['system']==s];rate=np.array([[statistics.mean(int(r['tn'])/71 for r in rs),statistics.mean(int(r['fp'])/71 for r in rs)],[statistics.mean(int(r['fn'])/85 for r in rs),statistics.mean(int(r['tp'])/85 for r in rs)]])*100
    im=a.imshow(rate,cmap='Blues',vmin=0,vmax=100)
    for rr in range(2):
        for cc in range(2):a.text(cc,rr,f'{rate[rr,cc]:.1f}%',ha='center',va='center',color='white' if rate[rr,cc]>55 else '#15263A',fontweight='bold',fontsize=12)
    a.set_title(label,fontsize=10,fontweight='bold');a.set_xticks([0,1],['Legit.','Phishing']);a.set_yticks([0,1],['Legit.','Phishing']);a.tick_params(labelbottom=True,labelleft=True,length=0);a.set_xlabel('Predicted');a.set_ylabel('Publisher label')
    for spine in a.spines.values():spine.set_visible(False)
axes.flat[5].axis('off')
fig.suptitle('Class-normalized confusion matrices (%)',fontweight='bold',fontsize=13)
fig.text(.5,.02,'TF-IDF: one trial. DistilBERT: mean of three seed-specific class-normalized matrices.',ha='center',fontsize=9,color='#4E5966')
fig.subplots_adjust(wspace=.42,hspace=.48,top=.87,bottom=.13)
save(fig,'phishfuzzer_confusion')
