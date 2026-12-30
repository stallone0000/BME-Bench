import numpy as np
from phantom import heart,REGIMES,arrivals,Simulator
from predict import Field,fit
from integral_transform import project
def measure(c,B,d,g):
    sim = Simulator(c,B,d,g)
    prev = arrivals(c,B,d,c['probes'][-1])
    state=np.zeros(len(prev))
    data = []
    for site,dt in zip(c['train'],c['gaps']):
        state,prev = sim.step(prev,state,dt,site)
        data.append(prev)
    return np.stack(data)
for start in [176150,860320,441930,628410]:
 result=[]
 for n in range(40):
    c,(f,d,y,B,g,*_)=heart(list(REGIMES)[n//10],start+n,project)
    w=Field(c,B)
    _,a,b,*_=fit(w)
    truth=measure(c,B,d,g)
    pred=measure(c,B,d,b)
    together=measure(c,B,a,b)
    result.append([np.abs(pred-truth).mean(),np.mean((pred-truth)**2)**.5,np.abs(together-truth).mean(),np.mean((together-truth)**2)**.5,np.mean(abs(g-b))*100])
 print(start,np.mean(result,0),np.max(result,0),flush=True)
 np.savetxt('/out/recovery%d.txt'%start,result)
