from metrics import *
from hashlib import sha256
import re
base=Path('r1')
seed=(base/'validation.seed').read_text().strip()
task=Path(os.environ['t'])
lim=limits()
public=(task/'environment/CONTRACT.md').read_text().strip().splitlines()[-5:]
assert [[float(x) for x in line.split('|')[2:-1]] for line in public]==lim
assert all(sum(xs)/4>p for xs,p in zip(zip(*lim[1:]),lim[0]))
def get(name):
 d=base/name
 data=json.loads((d/'results.json').read_text())
 log=(d/'run.log').read_text()
 test=(task/'tests/evaluate.py').read_text()
 if name.endswith('-'+seed):
  test=re.sub(r'^SUITE_SEED = .+', 'SUITE_SEED = '+seed, test, flags=re.M)
 assert sha256(test.encode()).hexdigest()+'  /tests/evaluate.py' in log
 assert sha256((task/'environment/CONTRACT.md').read_bytes()).hexdigest() in log
 if name.startswith("r0_winner"):
  assert sha256(Path("a-controls/r0_winner/norm_ms_quantizer.py").read_bytes()).hexdigest() in log
 data['reward']=(d/'reward.txt').read_text().strip()
 data['wall']=sum(float(n)*k for n,k in zip(re.search(r'real\s+(\d+)m([.\d]+)s',log).groups(),(60,1)))
 data['failed']=[c['name'] for c in data['cases'] if not c['passed']]
 data['nreg']=sum(n.startswith('R') for n in data['failed'])
 if name.startswith('oracle'):
  assert data['reward']=='1.0' and data['counts']['pass']==23 and data['wall']<=150
  h=headroom(scores(name),lim)
  lo,hi=min(map(min,h)),max(map(max,h))
  print(name,lo,hi)
  assert lo>=15 and hi<=24
 else:
  assert data['reward']=='0.0'
  if name!='nop-dev':
   assert data['nreg']==4 and all(c['passed'] for c in data['cases'][:12])
 return data
oracle=['oracle-dev','oracle-'+seed,'oracle_repeat-dev','oracle_repeat-'+seed]
wrong=[n+'-dev' for n in ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']]
if __name__=='__main__':
 checks={}
 for name in oracle+wrong:
  result=get(name)
  checks[name]={k:result[k] for k in ['reward','counts','wall','failed','nreg']}
  if name in oracle: checks[name]['headroom_pct']=headroom(scores(name),lim)
  print(name,checks[name]['reward'],result['wall'],result['nreg'])
 for x,y in zip(oracle[:2],oracle[2:]):
  assert scores(x)==scores(y)
 (base/'verified.json').write_text(json.dumps(checks,indent=2)+'\n')
