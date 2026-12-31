import numpy as np,sys,time
from phantom import record
from pathlib import Path
for name in ['spatial','temporal']:
    exec('class A:\n'+Path(sys.argv[1],name+'.inc').read_text())
    if name=='spatial': spatial=A.separate
    else: temporal=A.align
for i in range(12):
    p,g,d=record(8193,i)
    start=time.time()
    w,m=spatial(p)
    y=temporal(p,w,m)**1.6
    def rms(x):return np.mean(x*x)**.5
    print(i,np.round([rms(y-g)/rms(g),rms(np.log((y+.05)/(g+.05))),rms(np.diff(y-g))/rms(np.diff(g)),rms(y[:,g.max(0)<.05]),rms(m-d),time.time()-start],5),flush=True)
