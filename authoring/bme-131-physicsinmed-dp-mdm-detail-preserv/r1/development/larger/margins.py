from pathlib import Path
import json,sys
root=Path(__file__).resolve().parent
task=root.parents[2]/'tasks'/root.parent.name
check=(task/'tests/check.py').read_text()
exec(check[check.index('names='):check.index('hashes=')])
limits={'aggregate':mean,**worst}
def summary(file):
    data=json.loads((root/file/'results.json').read_text())
    y={}
    for group in limits:
        rows=[r['metrics'] for r in data['cases'] if r['family']==group]
        assert len(rows)==(1 if group=='aggregate' else 3)
        y[group]=[max(r[n] for r in rows) for n in names]
    return y
def headroom(file):
    y=summary(file)
    return {g:[100*(1-v/k) for v,k in zip(y[g],limits[g])] for g in limits}
if __name__=='__main__':
    for file in sys.argv[1:]:
        print(file)
        if (root/file/'results.json').exists():
            for g,r in headroom(file).items():
                print(g,' '.join(('%5.2f'%v if 15<=v<=24 else '[%5.2f]'%v) for v in r))
