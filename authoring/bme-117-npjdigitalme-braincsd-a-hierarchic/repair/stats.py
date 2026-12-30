import sys,json,math,statistics as st
from pathlib import Path
def data(p):
 return [c['error'] for c in json.loads((Path(__file__).parent/p/'result.json').read_text())['cases'] if 'error' in c]
if __name__=='__main__':
 ds=[data(p) for p in sys.argv[1:]]
 for i in range(0,78,6):
  print(i//6+1,' '.join(f'{st.mean(v):.5f}({min(v):.5f}-{max(v):.5f})' for v in zip(*(x[i:i+6] for x in ds))))
 for p,d in zip(sys.argv[1:],ds):print(p,*map(lambda x:round(x,6),d[-6:]))
