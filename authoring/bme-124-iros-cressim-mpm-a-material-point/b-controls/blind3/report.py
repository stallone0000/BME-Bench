from pathlib import Path
import json,datetime,os
b=Path(__file__).resolve().parent
a=b.parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
os.chdir(b)
def read(p):return json.loads(Path(p).read_text())
def result(k):return read(k+'.json')
def scores(k,axis):return [x for x in result(k)['cases'] if x['family']==axis]
def summary(k,axis,mean):
 rows=scores(k,axis)
 return rows[-1] if mean else max(rows[:-1],key=lambda x:x['value'])
def row(*args):print('|',' | '.join(map(str,args)),'|')
print('## Native Harbor 0.28.0\n')
row('Agent','Pass','Fail','Reward','Exceptions','Verifier seconds','Timeout multiple')
row(*['---']*7)
for k in ['oracle','nop']:
 path=jobs/(a.name+'-'+k)
 trial=next(path.glob('*/result.json'))
 v=read(trial)['verifier']
 seconds=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
 logs=trial.parent/'verifier'
 assert read(logs/'results.json')==result(k)
 r=result(k)['counts']
 row(k,r['pass'],r['fail'],(logs/'reward.txt').read_text().strip(),read(path/'result.json')['stats']['n_errored_trials'],seconds,round(600/seconds,2))
print('\n## Manual controls on the frozen suite\n')
row('Control','Pass','Fail','Reward','Peak bytes','Failed families')
row(*['---']*6)
for k in ['nop','bypass','static','archived','strong','cauchy']:
 r=result(k)
 logs=Path(k+'.control.log').read_text().splitlines()
 row(k,r['counts']['pass'],r['counts']['fail'],logs[-2],logs[-1],', '.join(f"{f} ({d['fail']})" for f,d in r['families'].items() if d['fail']) or 'none')
print('\n## Numerical comparison\n')
row('Gate','Axis','Ceiling','Oracle','Oracle margin','Strong Huber','Cauchy','Archived')
row(*['---']*8)
for mean in (True,False):
 for axis in 'tissue interface impulse moment markers deformation'.split():
  v=summary('oracle',axis,mean)
  pretty=lambda q:str(q['value'])+('' if mean else ' (#'+str(q['name'])+')')
  row('pooled' if mean else 'worst',axis,v['limit'],pretty(v),f"{100*(1-v['value']/v['limit']):.4f}%",*[pretty(summary(k,axis,mean)) for k in ['strong','cauchy','archived']])
print('\nSpecimen IDs are zero-based. Margin is 100 × (1 − error / ceiling). Pooled errors weight each specimen equally. All 12 midpoint discrepancy ratios are zero.')
assert max(z['ratio'] for z in scores('oracle','midpoint'))==0
assert result('measure')==result('oracle')
logs=Path('measure.log').read_text().strip().splitlines()
peaks=[float(x) for x in logs[:-5] if x]
assert len(peaks)==36,len(peaks)
print(f"An instrumented rerun with a 3 GiB cgroup reproduced every result, peaked at {logs[-1]} bytes and measured maximum contact residual {max(peaks)} mm/ms against 0.0002 across 36 processes.")
