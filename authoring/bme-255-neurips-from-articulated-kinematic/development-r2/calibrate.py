from pathlib import Path
import json
task = Path('../../tasks')/Path.cwd().name
def metrics(label):
    return json.loads((Path('r2-results')/label/'results.json').read_text())['metrics']
names=['transport','closure','queue','combined','pooled']
a,b=map(metrics,['calibration','cross'])
for name in names:
    x,y=a[name],b[name]
    target=0.818 if name=='pooled' else .8
    limits=[round((x[k]+y[k])/(2*target),6) for k in x]
    print(name,limits)
    for obs in (x,y):
        print(' '.join('%5.2f'%(100*(1-v/c)) for v,c in zip(obs.values(),limits)))
