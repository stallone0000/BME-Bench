from pathlib import Path
import numpy as np,sys,time
t=Path('../../../tasks')/Path.cwd().parent.name
sys.path.insert(0,str(t/'tests'))
from phantom import session
exec((t/'environment/core/probe.py').read_text().split('# EDIT BELOW')[0].replace("import torch",""))
for source in sys.argv[1:]:
 for file in ['encoder','probe']:
  exec((Path(source)/(file+'.py')).read_text())
 measures=[]
 for i in range(12):
  x,v,o,c,g=session(241905,i)
  r=Recovery(x,6)
  p=Readout(x,v,6)
  y=np.stack([r.step(frame) for frame in o.transpose(1,0,2)],1)
  u=np.stack([p.step(frame) for frame in y.transpose(1,0,2)],1)
  dif=u-g
  nan=np.isnan(o)
  rms=lambda x:np.sqrt((x*x).mean())
  m=[rms((y-c)[nan]),rms((y-c)[~nan]),rms(dif/g.std((0,1))),rms(dif[np.linalg.norm(g,axis=2)<=.75]),rms(np.diff(dif,axis=1))]
  measures.append(m)
  print(i,np.round(m,5),flush=True)
 print(source,'means',np.mean(measures,0),'max',np.max(measures,0))
