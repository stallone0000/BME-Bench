import time,sys,numpy as np
import native,motion,phantom
lib=native.compile_grid()
seed=int(sys.argv[1])
total=[]
start=time.monotonic()
for i in range(int(sys.argv[2])):
    c,y=phantom.generate(i,seed)
    d,s,a=motion.fit(c,lib)
    x=phantom.state(c,d,s,a)
    m=phantom.metrics(x,y)
    print(i,m.round(6),np.round([x[2].min(),x[2].max(),s.min(),s.max(),np.abs(d).max()],3),round(time.monotonic()-start,2),flush=True)
    total.append(m)
print('mean',np.mean(total,0),'max',np.max(total,0))
