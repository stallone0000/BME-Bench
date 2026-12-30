import sys,json,math
from pathlib import Path
def values(label):
 r=json.loads((Path(__file__).parent/label/'results.json').read_text())
 return [x['value'] for x in r['cases'] if 'value' in x]
if __name__=='__main__':
 for arg in sys.argv[1:]:
  v=values(arg)
  print(arg)
  for i in range(0,len(v),6):print(*['%.5f'%x for x in v[i:i+6]])
