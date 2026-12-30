import sys,json
from pathlib import Path
def read(f):
 h,r=Path(f).read_text().split('RESULT\n')
 body,score,mem=r.strip().rsplit('\n',2)
 d=json.loads(body)
 d.update(sec=float(h.split()[-1])/1e9,score=score,mem=int(mem)/2**20)
 return d
def rows(d):
 return d['pooled']+[max(a) for a in zip(*(v['mean'] for v in d['families'].values()))]+[max(a) for a in zip(*(v['metrics'][5:] for v in d['cases']))]
if __name__=='__main__':
 for f in sys.argv[1:]:
  d=read(f)
  print(f,d['counts'],d['score'],d['worker_error'],d['sec'])
  if d['pooled']:print(*[round(v,6) for v in rows(d)])
