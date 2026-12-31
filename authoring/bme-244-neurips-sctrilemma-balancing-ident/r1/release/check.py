from pathlib import Path
import sys,json,statistics
here=Path(__file__).resolve().parent
def get(n):
 return json.loads((here/('oracle-'+n)/'results.json').read_text())
axes='Identity State Context Expression Contrast'.split()
def matrix(d):
 return {**d['regimes'],'pooled':d['pooled']}
if __name__=='__main__':
 ds=[get(n) for n in sys.argv[1:]]
 for k in matrix(ds[0]):
  for m in axes:
   x=[matrix(d)[k][m] for d in ds]
   print(k,m,*(round(e,5) for e in x), 'ideal', round(statistics.mean(x)/.805,5),'bounds',round(max(x)/.85,5),round(min(x)/.76,5))
