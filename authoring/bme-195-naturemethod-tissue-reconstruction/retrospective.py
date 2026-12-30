from check_r2 import e,read,root
from pathlib import Path
lims={}
exec((root.parents[1]/"tasks"/root.name/"tests"/"limits.py").read_text(),lims)
def assess(path):
    m=read(path)['meta']
    groups=list(m['regime_means'].values())+[m['pooled_metrics']]
    gates=lims['REGIME_CEILINGS']+[lims['POOLED_CEILINGS']]
    pct={(i,k):100*(1-a[k]/b[k]) for i,(a,b) in enumerate(zip(groups,gates)) for k in a}
    print(path.parent.name,path.stem,len(pct),round(min(pct.values()),4),round(max(pct.values()),4),
          [(k,round(v,3)) for k,v in pct.items() if v<15 or v>24])
for name in ('final/holdout','release/holdout','locked/holdout','verified/holdout','r2/holdout','r2/independent','handoff/holdout','handoff/dev'):
    assess(e.parent/(name+'.log'))
