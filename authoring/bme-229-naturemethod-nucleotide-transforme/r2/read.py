import sys, json, collections
from pathlib import Path
def read(name):
 path=Path(name)/'results.json'
 if not path.exists():return
 x=json.loads(path.read_text())
 print(name,x['reward'],x['counts'],round(x.get('elapsed_sec',0),2))
 for c in x['cases']:
    if not c['passed'] and 'fidelity' not in c['family']:print(c['name'],str(c['detail'])[:370])
 s=x.get('summary',{})
 for k in ['pooled','worst','conservation_max']: print(k,{a:round(v,6) if v else v for a,v in s.get(k,{}).items()})
 for n,r in s.get('regimes',{}).items():
    d=[(i['scan'],i['epoch'],i['admissions'],max(i['conservation'].values()),len(i['address_errors'])) for i in s.get('diagnostics',[]) if i['regime']==n]
    print(n[:2],r['calls_completed'],*[f'{v:.5f}' if v is not None else '-' for v in r['means'].values()],[(i,j,u,round(e,7),l) for i,j,u,e,l in d if e>1.e-6 or l][:6])
if __name__=='__main__':
 for n in sys.argv[1:]:read(n)
