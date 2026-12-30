"""Read raw verifier artifacts without rounding the decision inputs."""
import hashlib
import json
import sys
from pathlib import Path

def load(n):
    return json.loads((Path(__file__).parent/'results'/'r1'/n/'verifier'/'results.json').read_text())

def ratios(r,k):
    return {c['family']: c['detail']['metrics'][k]/c['detail']['limits'][k]
            for c in r['cases'] if c['name']=='accuracy_limits'}

def fingerprint(r):
    metrics=(r['pooled_metrics'],r['regime_metrics'],
             [c['detail'] for c in r['cases'] if c['name']=='physical_limits'])
    return hashlib.sha256(json.dumps(metrics,sort_keys=True).encode()).hexdigest()

def memory(r):
    return next(c['detail']['sum_peak_rss_mib'] for c in r['cases'] if c['name']=='memory_budget')

def margins(r):
    for k,x in r['pooled_metrics'].items():
        yield 100*(1-x/r['pooled_limits'][k])
        yield 100*(1-max(ratios(r,k).values()))

def failures(r):
    return [c['family'] for c in r['cases'] if c['name']=='accuracy_limits' and not c['passed']]

if __name__=='__main__':
    for n in sys.argv[1:]:
        r=load(n)
        print(n,r['elapsed_sec'],r['reward'],failures(r))
        for k,x in r['pooled_metrics'].items():
            v=ratios(r,k)
            print(k,'pooled',round(100*(1-x/r['pooled_limits'][k]),3), 'worst',max(v,key=v.get),round(100*(1-max(v.values())),3), 'least binding',round(100*(1-min(v.values())),3))
