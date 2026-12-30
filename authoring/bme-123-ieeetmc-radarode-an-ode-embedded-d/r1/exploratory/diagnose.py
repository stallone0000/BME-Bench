from phantom import *
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
import time
t=time.time()
for k in range(4):
    allerr=[]
    for j in range(SESSIONS):
        first=CNNLSTMDecoder().eval()
        second=ECGParameterEstimator().eval()
        for e,(x,q,h,y) in enumerate(session(k,j)):
            z=second(first(x,q,h,12))
            m=abs(z-y)*[5,1,1]
            allerr.extend(m)
            if m[:,0].max()>12: print(k,j,e,m.max(0),np.round(m[:,0],1))
    print(k, np.mean(allerr,0), np.max(allerr,0),time.time()-t,flush=True)
