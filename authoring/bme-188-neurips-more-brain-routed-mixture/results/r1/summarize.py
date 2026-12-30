from pathlib import Path
import json
p=Path(__file__).parent
def read(f):
 return [r['subjects'] for r in json.loads((p/f'{f}.json').read_text())['regimes'].values()]
a=read('pilot3')
b=read('calibration2')
for k in ('W','X','dX','state','BOLD','C'):
 for n in (0,1,2):
  v=[sum(s[k] for s in x+y[:n])/(2+n) for x,y in zip(a,b)]
  print(k, n+2, *(round(z,6) for z in (sum(v)/12,max(v))))
