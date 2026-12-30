import numpy as np, json, sys
from pathlib import Path
from prior import _refine_intervals
from phantom import build_specs
from ref_nets.readout import cycles,assemble
from verify_blind import evaluate_session_metrics
limits=json.load(open('/tests/limits.json'))
panels={}
for seed in (719483621,3452364507,1311096215,1889963327):
    f=Path('/estimates')/f'{seed}.npy'
    if not f.exists():continue
    data=np.load(f)
    specs=build_specs(seed)
    est=data[:,:,3:6].copy()
    truth=data[:,:,:3].copy()
    affected=np.zeros(160)
    for sid,epoch in enumerate(est):
        for k,e in enumerate(epoch.reshape(4,12,3)):
            before=e[:,0].copy()
            _refine_intervals(e, data[sid,k*12,7])
            affected[sid]+=int(not np.array_equal(e[:,0],before))
    print(seed,affected.reshape(4,40).sum(1))
    est[:,:,0]+=data[:,:,6]
    truth[:,:,0]+=data[:,:,6]
    ze=cycles(est.reshape(-1,3)).reshape(-1,48,200)
    zt=cycles(truth.reshape(-1,3)).reshape(-1,48,200)
    values=[evaluate_session_metrics(est[i],truth[i],int(data[i,-1,6:].sum()),ze[i],zt[i],assemble) for i in range(160)]
    panels[seed]={}
    for r,lim in limits.items():
        group=[sp.session_id for sp in specs if r in ('Pooled',sp.family, sp.pacing, sp.interference,sp.pacing+' '+sp.interference.lower())]
        m={ax:np.mean([values[i][ax] for i in group])for ax in lim}
        panels[seed][r]=m
        if r in ['Alternans','Long dense','Fast sparse','Pooled']:
            print(r,' '.join(f'{100-100*m[x]/l:.2f}' for x,l in lim.items()))
for r,row in limits.items():
    for ax,l in row.items():
        a=[p[r][ax] for p in panels.values()]
        if len(a)>0 and (max(a)/l>.85 or min(a)/l<.76):
            print(r,ax,' | '.join(f'{100-100*z/l:.2f}'for z in a), f'span {max(a)/min(a):.4f}')
Path('/estimates/analysis.json').write_text(json.dumps(panels,indent=2))
