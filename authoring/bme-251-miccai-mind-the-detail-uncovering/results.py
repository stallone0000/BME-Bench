import ast
from pathlib import Path
import json,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
src=(t/'tests'/'grade.py').read_text()
pool,bands,hard=[ast.literal_eval(src.split(x+' = np.array(')[1].split(')')[0].strip()) for x in ['POOL','BANDS','SAFETY']]
limits=[bands[i] for i in [1,0,1,0,2,0,1,1,1,1,1,0]]
axes=['Detail','Edge','Spill','Bracket','Residual']
def read(name):
 lines=(a/name).read_text().splitlines()
 d=json.loads(next(l for l in lines if l.startswith('{')))
 d['memory']=int(lines[-1])/2**30
 d['worst']=[max(g[k]/u[k] for g,u in zip(d['groups'],limits)) for k in range(5)]
 d['failed']=[[i for i,(x,y) in enumerate(zip(g,u)) if x>y] for g,u in zip(d['groups'],limits)]
 return d
def margin(x,y):
 return round(100*(1-x/y),2)
if __name__=='__main__':
 for name in sys.argv[1:]:
  d=read(name)
  print(name,d['reward'],d['elapsed'],d['memory'])
  print('pooled',[margin(x,y) for x,y in zip(d['mean'],pool)])
  print('worst',[margin(x,1) for x in d['worst']])
  print('hard',d['peak'],[margin(x,y) for x,y in zip(d['peak'],hard)])
  print('failed',d['failed'])
