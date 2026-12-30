from pathlib import Path
import json
lim=json.loads(Path('holdout0-tests/limits.json').read_text())
def summarize(fs):
    ds=[json.loads(f.read_text()) for f in fs]
    vals=[(100-100*sum(d['families'][r]['means'][x] for d in ds)/len(ds)/v,r,x)for r,row in lim.items() for x,v in row.items()]
    print(' '.join(f.parent.name for f in fs),[d['runtime_sec'] for d in ds],[d['counts']['pass'] for d in ds],min(vals),max(vals))
    if min(vals)[0]>0:print([v for v in vals if v[0]<15 or v[0]>24])
for f in sorted(Path().glob('final-*/results.json')):
    if json.loads(f.read_text())['counts']['pass']>12:summarize([f])
if len(list(Path().glob('final-h?a/results.json')))==3: summarize(sorted(Path().glob('final-h?a/results.json')))
for f in Path().glob('native/r2-oracle/bme*/verifier/results.json'): summarize([f])
