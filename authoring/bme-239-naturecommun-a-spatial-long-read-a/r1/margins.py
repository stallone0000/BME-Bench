from pathlib import Path
import json,sys,runpy
base=Path(__file__).resolve().parent
task=base.parents[2]/'tasks'/base.parent.name
metrics=runpy.run_path(str(task/'tests/metrics.py'))
axes=metrics['AXES']
limits=metrics['LIMITS']
def load(name):
    return json.loads((base/name/'results.json').read_text())
def scores(name):
    r=load(name)
    return {v['name']:v['metrics'] for v in r['regimes']}|{'pooled':r['aggregates']}
def margins(name):
    return {k:{axis:100*(1-row[axis]/limits[k][axis]) for axis in axes}
        for k,row in scores(name).items()}
if __name__=='__main__':
    for name in sys.argv[1:]:
        print(name)
        rows=margins(name)
        for k,row in rows.items():
            print(k,*[round(z,2) for z in row.values()])
        print('binding',*[min(rows[r][ax] for r in rows if r!='pooled') for ax in axes])
