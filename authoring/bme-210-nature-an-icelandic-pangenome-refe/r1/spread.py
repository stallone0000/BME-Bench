import json,runpy
from pathlib import Path
a=Path(__file__).resolve().parents[1]
v=runpy.run_path(str(a.parents[1]/'tasks'/a.name/'tests/verify.py'))
def spread(f):
 data=json.loads((a/'r1'/(f+'.json')).read_text())
 results=[(round(100*(1-c['metrics'][m]/cap),3),i,m) for i,c in enumerate(data['cases'][-7:]) for cap,m in zip(v['CEILINGS'][i],v['AXES'])]
 return min(results),max(results)
if __name__=='__main__':
 for f in ['dev','calibration','fresh','calibration2/fresh_final','calibration3/fresh_final','fresh_sealed','fresh_validation','fresh_blind']:
  try:print(f,*spread(f))
  except Exception:pass
