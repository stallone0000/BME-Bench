import numpy as np, sys,time
sys.path[:0]=['/workspace','/tests']
import wall,pipeline
st=time.perf_counter()
for i in range(12):
    scores=[]
    for j in range(int(sys.argv[1])):
        c,d,r,y=wall.make(19284,i,j)
        a,b,z=pipeline.reconstruct(c)
        x=wall.forward(c,a,b)
        assert np.max(abs(x-z))<1e-8, np.max(abs(x-z))
        l,h=wall.edges(c)
        e=a+b-d-r
        rms=lambda u:np.sqrt(np.mean(u**2))
        scores.append([rms(a-d),rms(b-r),rms(e[l]-e[h]),1000*rms(z[:4]-y[:4]),1000*rms(z[4]-y[4])])
    print(i,np.round(np.mean(scores,axis=0),4),np.round(np.max(scores,axis=0),4),round(time.perf_counter()-st,2),flush=True)
