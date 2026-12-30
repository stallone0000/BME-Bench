from pathlib import Path
import sys, json
data=[json.loads((Path(__file__).parent/f'oracle-{f}'/'results.json').read_text()) for f in sys.argv[1:]]
metrics='Identity State Context Expression Contrast'.split()
for m in metrics:
 print(m)
 mx=0
 mn=10.
 for k in list(data[0]['regimes'])+['pooled']:
  a=[j['pooled'][m] if k=='pooled' else j['regimes'][k][m] for j in data]
  print(k, *(f'{x:.5f}' for x in a),'target',round(max(a)/.846,5),round(min(a)/.76,5),'slack',round(100-84.6*min(a)/max(a),1))
  if k!='pooled':
   mx=max(mx,max(a))
   mn=min(mn,min(a))
 print('common',round(mx/.847,5),round(mn/.76,5),round(100-84.7*mn/mx,1))
