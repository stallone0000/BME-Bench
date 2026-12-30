import json,sys,re
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[l.split() for l in (p/'severity.log').read_text().splitlines() if 'regime' in l]
t=[l for l in (p/'axispilot.log').read_text().splitlines() if l.startswith('regime')]
for idx,(seed,file) in enumerate(zip(['0','203086609','811375193','119312851','63902'],['dev1','fresh1','../calibration/correction','../calibration/fresh1','secondcal'])):
    group=[(float(a),float(b)) for s,n,a,b in rows if s==seed]
    if len(group)<12:continue
    data=json.JSONDecoder().raw_decode((p/(file+'.log')).read_text())[0]
    stats=[x['details']['metrics'] for x in data['cases'] if x['name'].startswith('regime')]
    print(seed)
    for k,denom in [(0,.008),(1,.006),(1,.004),(1,.003)]:
        err=[s['lost_rms' if k else 'active_diff_mae'] for s in stats] if k or idx<2 else [float(l.split('[')[1].split()[3]) for l in t[(idx-2)*12:(idx-1)*12]] if idx>2 else []
        if not err:continue
        vals=[v/(denom**2+d[k]**2)**.5 for v,d in zip(err,group)]
        print(k,denom,'avg',round(sum(vals)/len(vals),5),'max',round(max(vals),5),'where',vals.index(max(vals))+1)
