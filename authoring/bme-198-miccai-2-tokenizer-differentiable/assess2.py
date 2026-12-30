"""Validate the private evidence, including paired repeats, for a fresh build."""
from pathlib import Path
import sys, json, re, hashlib
from collections import Counter
base=Path(__file__).resolve().parent
log=base/'logs/r2'
task=base.parents[1]/'tasks'/base.name
def read(name):
    r=json.loads((log/name/'results.json').read_text())
    assert r['reward']==float((log/name/'reward.txt').read_text())
    return r
def errors(data):
    ms=data['summary_metrics']
    return [v for k in ms['limits'] for v in (ms['pooled'][k],ms['worst'][k])]
def cons(data):
    return [c['metrics']['max_cons_err'] for c in data['cases'] if c['family']=='conservation' and 'metrics' in c]
def evaluate(data,limit):
    return [100*(1-x/y) for x,y in zip(errors(data),limit)]
def fails(data,limit):
    return [c['family'] for c in data['cases'] if c['family'].startswith('regime_') and 'metrics' in c and any(c['metrics'][k]>v for k,v in zip(data['summary_metrics']['limits'],limit[1::2]))]
def limits():
    return [float(v) for pair in re.findall(r'\| (0\.\d+) \| (0\.\d+) \|',(task/'environment/CONTRACT.md').read_text()) for v in pair]
if __name__=='__main__':
    labels = sys.argv[1:]
    if labels[0]=='fit':
        labels=labels[1:]
        rows=[errors(read(k)) for k in labels]
        lim=[round((max(v)+min(v))/1.61,5) for v in zip(*rows)]
        print(' '.join('%.5f'%v for v in lim))
        labels+=['strong-pre']
    else:
        lim=limits()
    for k in labels:
        d=read(k)
        print(k, d['reward'],d['summary_metrics']['elapsed_sec'], max(cons(d),default=None))
        print(' '.join('%5.2f'%v for v in evaluate(d,lim)))
        print(Counter(fails(d,lim)))
