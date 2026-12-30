import json, sys
from pathlib import Path
from statistics import mean
p=Path(__file__).parent/'r2-results'
def read(name):
    x=json.load(open(p/name/'results.json'))['metrics']
    return {**x['regimes'],'Pooled':x['pooled']}
if __name__=='__main__':
    runs=[read(n) for n in sys.argv[1:]]
    for group in runs[0]:
        print(group)
        for axis in runs[0][group]:
            x=[run[group][axis] for run in runs]
            print('%9s'%axis,*['%.5f'%v for v in x],round(100*(max(x)/min(x)-1),1))
    for name in sys.argv[1:]:
        r=json.load(open(p/name/'results.json'))['metrics']['experiments'].values()
        print(name)
        for l in range(4):
            print(l+1, *[round(mean([e['lanes'][l][axis] for e in r]),4) for axis in runs[0]['Pooled']])
