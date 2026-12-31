from verify_r2 import *
from summarize import stats,validation
def check():
 seeds=list(map(int,(A/'validation.seeds').read_text().split()))
 assert len(set(seeds))==4 and [read(x)['seed'] for x in validation]==seeds
 assert read('dev1')['seed'] not in seeds
 for name in validation:
  d=read(name)
  assert d['reward']==1 and d['counts']['pass']==50
  assert int((runs/name/'ns').read_text())/1e9<=145
  for pair in (runs/name/'inputs.sha256').read_text().splitlines():
   hash,path=pair.split('  ')
   if path.startswith('src/'):
    raw=(T/'solution'/path[4:]).read_bytes()
   else:
    raw=re.sub(rb'(?m)^SEED = .*$',f'SEED = {d["seed"]}'.encode(),(T/path).read_bytes())
   assert hashlib.sha256(raw).hexdigest()==hash
 return stats(validation)
if __name__=='__main__':
 vals=check()
 print('Across four independent validation populations',min(vals.values()),max(vals.values()))
