import sys,phantom,numpy as np,reader,inversion
exec(open("/tests/verify.py").read().split("def grade")[0])
net=reader.calibrated()
out=[]
for i in map(int,sys.argv[1:]):
 for j in range(3):
    s,q,f=phantom.generate(i,j)
    p=inversion.recover(s)
    r=inversion.read_rate(p)
    clean=reader.response_of(net,s,q)
    y=reader.response_of(net,s,p)
    e=errors(p,q,r,f,y,clean)
    out.append(e)
    print(i,j,e.round(5))
print('mean',np.mean(out,axis=0),'worst',np.array(out).reshape(-1,3,6).mean(1).max(0))
