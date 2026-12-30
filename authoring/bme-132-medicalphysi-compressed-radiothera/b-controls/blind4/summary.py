import json
from pathlib import Path
from datetime import datetime
b=Path(__file__).resolve().parent
id=b.parents[1].name
read=lambda f:json.loads(f.read_text())
for agent in ['oracle','nop']:
 j=Path('synth/b-verify-jobs')/(id+'-'+agent)
 result=read(next(j.glob('*/result.json')))
 assert result['exception_info'] is None and read(j/'result.json')['stats']['n_errored_trials']==0
 v=result['verifier']
 dt=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
 logs=next(j.glob('*/verifier'))
 assert (logs/'results.json').read_bytes()==(b/agent/'log/results.json').read_bytes()
 print(agent,dt,result['verifier_result'],(logs/'test-stdout.txt').read_text())
names=['oracle','nop','standalone-bypass','static','strong','archived','witness','nan','shape','crash']
data={name:read(b/name/'log/results.json') for name in names}
for n,d in data.items():
 print(n,(b/n/'log/reward.txt').read_text().strip(),d['counts'],[v['passed'] for v in d['families'].values()],d['errors'])
for scope,limits in [('mean',[.0163,.00208,.00084,.00074,.0134,.548]),('max',[.0193,.0025,.001155,.00092,.0181,.555])]:
 for axis,limit in zip(data['oracle']['pooled'],limits):
  def val(d):
   return d['pooled'][axis] if scope=='mean' else max(row['scores'][axis] for row in d['cases'])
  values=[val(data[name]) for name in ['oracle','strong','archived','witness']]
  print('|',axis,scope,'|',limit,'|',' | '.join(map(str,values)),f'| {100*(1-values[0]/limit):.3f}% |')
