from pathlib import Path
from datetime import datetime
import json
task=Path.cwd().parents[1].name
jobs=Path('../../../../synth/b-verify-jobs')
def load(p): return json.loads(Path(p).read_text())
s={};timing={}
for k in ['oracle','nop']:
 job=jobs/(task+'-'+k)
 t=next(job.glob('*/result.json'))
 assert load(job/'result.json')['stats']['n_errored_trials']==0
 v=load(t)['verifier']
 timing[k]=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
 s[k]=load(t.parent/'verifier/results.json')
 assert float((t.parent/'verifier/reward.txt').read_text())==float(k=='oracle')
for k in ['bypass','static','archived','cauchy','joint-fixed']:
 s[k]=load(k+'.json')
print('## Native Harbor and controls\n')
print('| Run | Pass | Fail | Reward | Verifier seconds |')
print('|---|---:|---:|---:|---:|')
for k,v in s.items():
 c=v['counts']
 print(f"| {k} | {c['pass']} | {c['fail']} | {float(c['fail']==0)} | {timing.get(k,v['elapsed']):.6f} |")
print(f"\nBoth Harbor 0.28.0 Docker trials completed with zero exceptions. The 600 s allowance is {600/timing['oracle']:.2f} times the oracle verifier interval. Native rows use Harbor timestamps. Other rows use grader elapsed time. The bypass stopped at the first digest failure.\n")
print('## Quantitative comparison\n')
print('| Axis | Gate | Ceiling | Oracle | Margin | Joint | Cauchy | Exact calibration and clock |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for j,key in enumerate('tissue interface linear moment marker deformation'.split()):
 for pooled in (True,False):
  def cases(k):return [c for c in s[k]['cases'] if (c['name']==key if pooled else c['name'].startswith(key+'-'))]
  def value(k):return max(c['value'] for c in cases(k))
  cap=cases('oracle')[0]['limit']
  o=value('oracle')
  assert o<=.85*cap
  tr=[r[j] for r in load('transfer.json')]
  print(f"| {key} | {'mean' if pooled else 'worst'} | {cap} | {o:.12g} | {100*(1-o/cap):.3f}% | {value('joint-fixed'):.12g} | {value('cauchy'):.12g} | {(sum(tr)/12 if pooled else max(tr)):.12g} |")
print('\nWorst means the largest individual error per method. The last column isolates preload transfer by replaying the known calibration vector and clock. It is a diagnostic, not a lower bound. The oracle midpoint maximum fraction of tolerance was',max(c['ratio'] for c in s['oracle']['cases'] if 'ratio' in c))
print('\n| Family | Oracle failures | Joint failures | Cauchy failures |')
print('|---|---:|---:|---:|')
for g in s['oracle']['families']:
 if g in ('build','infra'):continue
 print('|',g,'|',' | '.join(str(s[k]['families'][g]['fail']) for k in ['oracle','joint-fixed','cauchy']),'|')
