from pathlib import Path
import json, sys
root=Path(__file__).resolve().parent/'results/r2'
def result(n):
    return json.loads((root/n/'verifier/results.json').read_text())
def matrix(r):
    rows = list(r['metrics']['regimes'].values())
    values = [list(d['metrics'].values()) for d in rows]
    limits = [list(d['limits'].values()) for d in rows]
    pool = list(r['metrics']['pooled'].values())
    return values+[[p['value'] for p in pool]], limits+[[p['limit'] for p in pool]]
def margins(r):
    x,l=matrix(r)
    return [[100*(1-a/b) for a,b in zip(v,u)] for v,u in zip(x,l)]
def failed(r):
    return {c['family'] for c in r['cases'] if c['name'].startswith('metric_') and not c['passed']}
if __name__=='__main__':
    for n in sys.argv[1:]:
        if not (root/n/'verifier/results.json').exists():continue
        r=result(n)
        print(n,r['reward'],r['counts'],len(failed(r)),r['resources'],r['fatal_error'])
        v,l=matrix(r)
        for val,h in zip(v,margins(r)):
            print(' '.join('%9.6f'%x for x in val), '   ', ' '.join('%.2f'%x for x in h))
