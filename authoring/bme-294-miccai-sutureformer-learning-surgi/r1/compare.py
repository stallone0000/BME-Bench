from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent
def result(name):return json.loads((here/name/'results.json').read_text())
def values(r):
    s=r['summary']
    return {'pooled':s['pooled'],**{k:v['means'] for k,v in s['regimes'].items()}}
def caps(r):
    s=r['summary']
    return {'pooled':s['pooled_ceilings'],**s['regime_ceilings']}
def margins(r):
    return {(key,m):100*(1-val/caps(r)[key][m]) for key,row in values(r).items() for m,val in row.items()}
def duration(name):return int((here/name/'ms').read_text())/1000
if __name__=='__main__':
 for name in sys.argv[1:]:
    if not (here/name/'ms').exists():continue
    r=result(name)
    print(name,r['counts'],r['reward'],duration(name))
    if 'pooled' not in r['summary']:print(r['summary']);continue
    print([(k,round(v,3)) for k,v in margins(r).items() if v<15 or v>24])
    print(min(margins(r).values()),max(margins(r).values()))
