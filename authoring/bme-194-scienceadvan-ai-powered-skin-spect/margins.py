import json
from pathlib import Path
import sys
a = Path(__file__).resolve().parent
def read(name):
    folder = a/'logs/r1'/name
    if not (folder/'end').exists(): return
    report=json.loads((folder/'results.json').read_text())
    report['wall']=int((folder/'end').read_text())-int((folder/'start').read_text())
    return report

def gates(r):
    pool = r['metrics']['pooled']
    groups = r['metrics']['regimes']
    for label in ['pooled','worst']:
        for m,val in pool.items():
            group = max(groups,key=lambda x:groups[x][m]) if label=='worst' else 'pooled_slas'
            if label=='worst': val=groups[group][m]
            limit = next(c['limit'] for c in r['cases'] if c['id']==f'{group}/{m}')
            yield label,m,group,val,limit,100*(1-val/limit)

if __name__=='__main__':
    for name in sys.argv[1:]:
        r=read(name)
        if not r: print(name,'pending');continue
        print(name,r['wall'],r['reward'],r['counts'])
        for label,m,group,v,lim,h in gates(r):
            print(label, m, group[:3],f'{v:.8f}',lim,round(h,2), 'OK' if 15<=h<=24 else '*')
