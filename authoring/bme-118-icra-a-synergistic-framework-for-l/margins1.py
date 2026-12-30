from stats1 import *
from math import sqrt,isclose

axes = ['backbone','tracking','speed','acceleration','thermal','aim']
metrics = ['Pooled '+x for x in axes]+['Worst run '+x for x in axes]+['Minimum buffered gap','Peak tip error','Maximum cumulative dose','Trim fraction','Rate fraction','Command fraction']
contract = (folder.parents[2]/'tasks'/folder.parent.name/'environment/CONTRACT.md').read_text()
table = [line.split('|')[3:5] for line in contract.splitlines() if re.search(r'^\| .* \| [0-9.]+ \| [0-9.]+ \|$',line)]
def match(pattern):
    return float(re.search(pattern,contract)[1])
limits=[float(x) for group in zip(*table) for x in group]+[match('Sⱼ ≥ ([.0-9]+)'),match('must also be ≤ ([.0-9]+)'),match("D'ⱼ ≤ ([0-9]+)"),1.,1.,1.]
assert len(limits)==len(metrics)
def summary(cases):
    assert len(cases)==13
    runs=cases[:-1]
    n=sum(c['ticks'] for c in runs)
    for key,target in cases[-1]['rms'].items():
        observed=sqrt(sum(c['ticks']*c['rms'][key]**2 for c in runs)/n)
        assert isclose(observed,target,rel_tol=1e-12)
    return list(cases[-1]['rms'].values())+worst(cases)
def margins(values):
    return [(x/y-1)*(1 if i==12 else -1) for i,(x,y) in enumerate(zip(values,limits))]
if __name__=='__main__':
    for key in sys.argv[1:]:
        cases,t,r=read(key)
        values=summary(cases)
        print(key,t,r)
        print('      '+ ' '.join(f'{x*100:.1f}' for x in margins(values)))
        for axis,x,y,m in zip(metrics,values,limits,margins(values)):
            if not .15<=m<=.24: print(axis,round(x,6),y,round(100*m,2))
