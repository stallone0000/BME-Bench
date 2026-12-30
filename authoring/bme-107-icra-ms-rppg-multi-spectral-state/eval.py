import sys,time,phantom,numpy as np, reader,metrics
alg=__import__(sys.argv[1])
net = reader.calibrated()
out=[]
for i in range(12):
 for j in range(3):
    start=time.time()
    s,q,f=phantom.record(i,j)
    p=alg.recover(s)
    r=alg.read_rate(p)
    clean=reader.response_of(net,s,q)
    y=reader.response_of(net,s,p)
    e=metrics.errors(p,r,y,q,f,clean)
    out.append(e)
    print(i,j,e.round(5),round(time.time()-start,2),flush=True)
print('mean',np.mean(out,axis=0),'worst',np.array(out).reshape(12,3,-1).mean(1).max(0))
