from pathlib import Path
import sys,json
for folder in sys.argv[1:]:
 for i in range(12):
  d=json.loads((Path(folder)/f'{i}.json').read_text())
  T=len(d['phase'])
  assert all(.02<=q<=.48 for q in d['phase'])
  y=list(map(float,d['fit'].split()))[-84*T:]
  for t in range(T):
   assert any(0<=t+lag<T and y[84*(t+lag)+j*6]!=-999 for j,lag in enumerate([(i*3)%5-2,2-(i*3)%5])),(folder,i,t)
 print(folder,'clock bounds and coverage OK')
