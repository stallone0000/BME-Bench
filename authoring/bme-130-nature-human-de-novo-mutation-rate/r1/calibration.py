from pathlib import Path
import json,sys
r=Path(__file__).resolve().parent
runs=[json.loads(next(l for l in (r/'logs'/f'{name}.log').read_text().splitlines() if l.startswith('{'))) for name in sys.argv[1:]]
for g in runs[0]['families']:
    print(g)
    out=[]
    for j,axis in enumerate(['inheritance','crossover','event','call_error','rate']):
        values=[]
        for run in runs:
            data=[c['totals'][j] for c in run['cases'] if 'totals' in c and (g=='pooled' or c['name'].startswith(g+'/'))]
            val=sum(x[0] for x in data)/sum(x[1] for x in data)
            values.append(val if j in [2,3] else val**.5)
        target=sum(values)/len(values)/(.820 if g=='pooled' else .797)
        print(axis,*(f'{v:.6f}' for v in values),f'  {max(values)/.85:.6f} ... {min(values)/.76:.6f} target {target:.6f}')
