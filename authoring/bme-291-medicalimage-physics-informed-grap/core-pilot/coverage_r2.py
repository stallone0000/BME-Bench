"""Recompute headroom over independent, equally sized unseen validation folds."""
from pathlib import Path
import json
root = Path(__file__).resolve().parent
def read(n):
 return json.loads((root/'runs-r2'/n/'results.json').read_text())
seeds=list(map(int,(root/'validation.seeds').read_text().split()))
folds=['fresh1']+['holdout'+str(i) for i in range(2,len(seeds)+1)]
def percentages(n):
 return {(g,k):100*(1-v['value']/v['limit']) for g,row in read(n)['metrics'].items() for k,v in row.items()}
def aggregate():
 assert len(set(seeds))==len(seeds)==5 and [read(n)['seed'] for n in folds]==seeds
 assert read('dev1')['seed'] not in seeds
 mean={}
 for g,row in read('dev1')['metrics'].items():
  for k,v in row.items():
   vals=[read(n)['metrics'][g][k] for n in folds]
   assert all(w['limit']==v['limit'] for w in vals)
   mean[g,k]=100*(1-sum(w['value'] for w in vals)/len(vals)/v['limit'])
 return mean
def ranges(d):
 return [min(d.values()),max(d.values())]
def summary(n):
 d=read(n)
 margins=percentages(n)
 return (n,d['seed'],d['reward'],d['runtime_sec'],*ranges(margins),[(g+'.'+k,round(v,3)) for (g,k),v in margins.items() if not 15<=v<=24])
if __name__=='__main__':
 for n in ['dev1','dev2','fresh2']+folds:
  if (root/'runs-r2'/n/'results.json').exists(): print(*summary(n))
 if all((root/'runs-r2'/n/'results.json').exists() for n in folds):print('Independent validation set',ranges(aggregate()))
