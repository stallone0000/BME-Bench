import ast, json, sys, hashlib, re
from pathlib import Path
root=Path(__file__).resolve().parent.parent
status=json.loads((root/'r1/previous-status.json').read_text())
task=root.parent.parent/'tasks'/status['task_id']
def evidence(name):
    return json.loads((root/'r1'/f'{name}.json').read_text())
def log(name):
    return (root/'r1'/f'{name}.log').read_text()
def summary(name):
    return evidence(name)['summary']
def wall(name):
    return int(re.search('wall ([0-9]+)',log(name))[1])
def limits():
    source=ast.parse((task/'tests/verify_submission.py').read_text())
    values=[ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign) and n.targets[0].id in ('POOLED_LIMITS','REGIME_LIMITS')]
    public=[list(map(float,entry.split('|')[2:-1])) for entry in (task/'environment/CONTRACT.md').read_text().splitlines() if entry.startswith(('| Pooled |','| Each regime |'))]
    assert [list(d.values()) for d in values]==public
    return values
def errors(name):
    rows=summary(name)['regimes']
    assert len(rows)==12
    data=[[d[k] for d in rows.values()] for k in limits()[0]]
    weights=[5 if k.startswith("R12") else 1 for k in rows]
    means=[sum(x*w for x,w in zip(v,weights))/sum(weights) for v in data]
    worst=[max(v) for v in data]
    assert all(abs(x-y)<1e-10 for x,y in zip(means,summary(name)['pooled'].values()))
    assert worst==[v['value'] for v in summary(name)['max_regime'].values()]
    return means,worst
def margins(name):
    return [[100*(1-x/b) for x,b in zip(vals,bound.values())] for vals,bound in zip(errors(name),limits())]
def fails(name):
    return [k[:3] for k,v in evidence(name)['families'].items() if k.startswith('R') and v['fail']]
if __name__=='__main__':
    for name in sys.argv[1:]:
        data=evidence(name)
        print(name,data['counts'],wall(name),'s',fails(name))
        if 'regimes' in data['summary']:
            print('errors',errors(name))
            print('headroom',[[round(x,3) for x in v] for v in margins(name)])
        print('other failures', [k for k,v in data['families'].items() if not k.startswith('R') and v['fail']])
