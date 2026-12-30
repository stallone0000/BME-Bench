from phantom import *
import sys,time
src=Path('solution/inverse.py').read_text()
if 'baseline' in sys.argv:src=src.replace('alpha = min(1.,max(0.,(it-5)/4))','alpha = 0.')
import numpy
exec(src)
for seed in map(int,sys.argv[2:]):
 t=time.time()
 d,th,x=build(seed)
 print(seed,x[...,0].max(),flush=True)
 t1=identify(d)
 y=paired(d,t1)
 scores=metrics(d,th,x,t1,y)
 print(time.time()-t,np.round(scores,5),np.round(scores.mean(0),6),np.round(scores.max(0),6),flush=True)
