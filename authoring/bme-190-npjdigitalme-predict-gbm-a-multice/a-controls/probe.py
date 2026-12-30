from phantom import case
from quality import assess, targets, coverage, occupancy
from pipeline import evaluate
import time,sys,numpy as np
t=time.monotonic()
data=[]
for rep in range(int(sys.argv[1])):
    for r in range(12):
        d,f0,g0=case(int(sys.argv[2]),r,rep)
        st=time.monotonic()
        out=evaluate(**d)
        assert np.array_equal(out['plans'],targets(d))
        assert np.allclose(out['coverage'],coverage(out['plans'],occupancy(d,out['f'])))
        metrics=assess(d,f0,g0,out['f'],out['g'])
        data.append(metrics)
        print(r, np.round(metrics,5), round(time.monotonic()-st,3),flush=True)
    print('mean',np.mean(data,0),'max',np.amax(data,0),'time',time.monotonic()-t,flush=True)
