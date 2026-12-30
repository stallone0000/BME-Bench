from pathlib import Path
import json,datetime
base=Path(__file__).resolve().parent
task=base.parents[1].name
jobs=base.parents[3]/'synth/b-verify-jobs'
def read(f):return json.loads(f.read_text())
runs={}
for agent in ['oracle','nop']:
    folder=next((jobs/(task+'-'+agent)).glob('*/verifier'))
    trial=read(folder.parent/'result.json')
    assert trial['exception_info'] is None
    times=trial['verifier']
    def dt(key):return datetime.datetime.fromisoformat(times[key].replace('Z','+00:00'))
    runs[agent]=r=read(folder/'results.json')
    (base/(agent+'.json')).write_text(json.dumps(r,indent=2))
    print(agent,(folder/'reward.txt').read_text().strip(),r['counts'],(dt('finished_at')-dt('started_at')).total_seconds(),r['elapsed'],r['peak_bytes'])
for name in ['strong','archived','static','standalone-bypass','crash','nan','shape']:
    folder=base/name/'log'
    runs[name]=r=read(folder/'results.json')
    print(name,(folder/'reward.txt').read_text().strip(),r['counts'],r['complete'],r['pooled_failures'])
for name in ['oracle','archived','strong']:
    print(name,[(c['id'],c['errors']) for c in runs[name]['cases'] if c['errors']])
exec((base.parents[3]/'tasks'/task/'tests/score.py').read_text().split('def measure')[0].replace('import numpy as np',''))
for key,bounds in limits.items():
    for j,limit in enumerate(bounds):
        vals=[runs[n]['pooled'][key] if j==0 else max(c['metrics'][key] for c in runs[n]['cases']) for n in ('oracle','strong','archived')]
        print('|',key,'max' if j else 'mean','|',limit,'|',' | '.join('%.12g'%v for v in vals),'| %.3f%% |'%(100*(1-vals[0]/limit)))
