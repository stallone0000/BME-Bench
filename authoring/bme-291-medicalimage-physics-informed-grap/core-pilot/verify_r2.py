from pathlib import Path
from coverage_r2 import folds, aggregate, summary
import hashlib,json,re
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
runs=A/'runs-r2'
def read(run):return json.loads((runs/run/'results.json').read_text())
def validate(run):
 d=read(run)
 for pair in (runs/run/'inputs.sha256').read_text().splitlines():
  hash,name=pair.split('  ')
  if name.startswith('tests/'):
   raw=(T/name).read_bytes()
   if name.endswith('.py') and run.startswith(('fresh','holdout')):
    raw=re.sub(rb'(?m)^SEED = .*$',f'SEED = {d["seed"]}'.encode(),raw)
  else:
   root=T/'solution' if run.startswith(('dev','fresh','holdout')) else A/'a-controls'/run
   raw=(root/name[4:]).read_bytes()
  assert hashlib.sha256(raw).hexdigest()==hash,(run,name)
 assert d['reward']==float(run.startswith(('dev','fresh','holdout')))
 if run in ('nop','standalone_bypass'):
  assert ('NotImplementedError' if run=='nop' else 'modified fixed prefix') in str(d)
  return
 assert d['counts']['total']==50 and all(c['passed'] for c in d['cases'][:8]),run
 assert len(d['metrics'])==7
 margins=[]
 for group,metrics in d['metrics'].items():
  assert len(metrics)==6
  for name,metric in metrics.items():
   h=100*(1-metric['value']/metric['limit'])
   margins.append(h)
   if d['reward'] and not 15<=h<=24:print(group,name,h)
 print(run,d['runtime_sec'],min(margins),max(margins))
 if d['reward']:
  if run.startswith("dev"):
   assert min(margins)>=15 and max(margins)<=24
  assert max(d['runtime_sec'],int((runs/run/'ns').read_text())/1e9)<=145
 else:
  assert sum(d['families'][f'R{i:02}']['fail']>0 for i in range(1,7))>=4
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracle=['dev1','dev2','fresh1','fresh2']+folds[1:]
if __name__=='__main__':
 assert read('replay')['reward']==1.
 for run in controls+oracle:validate(run)
 for a,b in [oracle[:2],oracle[2:4]]:
  assert read(a)['metrics']==read(b)['metrics']
 assert read('dev1')['seed']!=read('fresh1')['seed']
 data=aggregate()
 assert len(data)==42 and min(data.values())>=15 and max(data.values())<=24
 print('Verified inputs, all rewards, repeatability, discrimination, development and five-fold validation means.')
 print('Full per-seed margin band met:',all(not summary(n)[-1] for n in folds))
