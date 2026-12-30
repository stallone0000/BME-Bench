from pathlib import Path
import json,sys
root=Path(__file__).resolve().parent
axes='tissue interface linear moment marker deformation'.split()
def read(suite,control):
 path=root/(suite+'-results')/control
 log=path.with_suffix('.log').read_text()
 d=json.loads(path.with_suffix('.json').read_text())
 data=dict(line.split() for line in log.splitlines() if line.startswith(('peak_bytes ','elapsed_ns ','reward ')))
 assert len(d['cases'])==115
 assert int(data['peak_bytes'])<3*1024**3
 return d['cases'],data
def summary(cases):
 return {(f,a):max(c['value'] for c in cases if c['family']==f and c['name'].split('/')[-1]==a) for f in sorted(set(c['family'] for c in cases)-{'host'}) for a in axes}
def stable(cases):
 return [{k:v for k,v in c.items() if k!='sec'} for c in cases]
for suite in ['final','fresh']:
 cases,log=read(suite,'oracle1')
 assert stable(cases)==stable(read(suite,'oracle2')[0])
 vals=summary(cases)
 limits={(c['family'],c['name'].split('/')[-1]):c['limit'] for c in cases if 'limit' in c}
 margins=[100*(1-v/limits[k]) for k,v in vals.items()]
 print(suite,min(margins),max(margins))
 assert all(.15<=1-v/limits[k]<=.24 for k,v in vals.items())
 assert all(c['pass'] for c in cases)
 for f in sorted({k[0] for k in vals}):
  print('|',suite,'|',f,'|',' | '.join(f"{vals[f,a]:.8g} ({100*(1-vals[f,a]/limits[f,a]):.2f}%)" for a in axes),'|')
