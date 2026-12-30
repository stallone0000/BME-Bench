import sys, time
sys.path[:0]=['/workspace','/tests']
import numpy as np
from phantoms import make
from Simulations.SimuPT import Environment
from WeightOptimisation.Optimisation import Optimisation
from TimeCalculation.SVB import OrderPoints_SVB
from measures import measure
for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 1):
    t=time.monotonic()
    c=make(i,84311)
    points=OrderPoints_SVB().get_time_point(c)
    beams=Environment().breath_shift(c,points)
    mid=time.monotonic()
    idx,w=Optimisation().otimizing_weights(c,beams)
    d=w@beams[:,idx]
    print(i,*np.round(measure(d,c["lab"]),5), 'weight',w.max().round(3),'sec',round(mid-t,2),round(time.monotonic()-mid,2),flush=True)
