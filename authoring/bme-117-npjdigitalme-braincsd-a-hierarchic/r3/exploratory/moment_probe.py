import sys,numpy as np
sys.path.insert(0,'/tests')
sys.path.insert(0,'/entry')
from phantom import generate
from Connect_gen_f import generator
for i in range(0,30,3):
 s,_,_,(x,sub,pop)=generate(i)
 z=np.linalg.lstsq(s['basis'],x,rcond=None)[0]
 pred=generator().forward(sub,s,x,z)[1]
 print(i,round(np.mean((pred-pop)**2)**.5,6),flush=True)
