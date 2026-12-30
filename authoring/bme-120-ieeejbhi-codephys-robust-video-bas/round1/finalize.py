from pathlib import Path
import json, re, sys, math
w=Path(__file__).resolve().parent
a=w.parent
r=a/'a-controls'
def read(name,label='dev'):
    p=r/name/label
    return json.loads((p/'results.json').read_text())
receipts=[read('oracle',d.name) for d in sorted((r/'oracle').iterdir())]
def margins(receipt):
    v=[x for x in receipt['cases'] if 'ceiling' in x]
    return [100*(1-max(t['value']/t['ceiling'] for t in v[:-6][j::6])) for j in range(6)]+[100*(1-x['value']/x['ceiling']) for x in v[-6:]]
sec=max(x['stats']['worker_sec'] for x in receipts)
ver=max(float(re.search(r'verifier_nanoseconds (\d+)',f.read_text())[1])*1.e-9 for f in (r/'oracle').glob('*/run.log'))
assert all(x['counts']['fail']==0 for x in receipts)
intervals=[v for x in receipts for v in margins(x)]
print('min max all',min(intervals),max(intervals),sec,ver)
print('worker',500/sec,'verification',600/ver)
for d in sorted((r/'oracle').iterdir()):
    v=margins(read('oracle',d.name))
    print(d.name,min(v),max(v))
