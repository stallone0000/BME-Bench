import sys
sys.path.insert(0,'/tests')
from phantom import *
out=[]
for i in range(12):
    gen=session(i)
    for j,(p,x,g) in enumerate(gen):
        env=gen.gi_frame.f_locals
        h,U,V,d,b=[env[k] for k in ('h','U','V','delay','base')]
        M=p['modes']
        assert np.max(abs(x-M@M.T@x))<1e-8
        f=np.fft.rfft(x)
        f[:,16:161]=0
        assert abs(f).max()<1e-7
        active=(j in [0,2+i%3])&(n%512<128)
        assert np.allclose(p['pilot'],active*2.8*np.sin(np.pi*n/2))
        A=np.eye(20)+edges.T@np.diag(h)@edges
        assert np.allclose(A@U-x,p['pilot']+active*9*np.sin(np.pi*(76+2*np.arange(20)[:,None])*n/128))
        if active.any(): last=np.zeros(20); knot=b
        pickup=V-U+d*(U-np.column_stack((last,U[:,:-1])))
        design=(p['aux'][:,None]*B).reshape(18,-1)
        assert np.allclose(pickup,pickup@np.linalg.pinv(design)@design)
        last=U[:,-1]
        for v,w in zip(np.split(V,8,1),np.split(g,8,1)):
            nxt=.42*knot+.58*b*(.60+.69/(1+(v*v).mean(1)/36))
            assert np.allclose(w,np.linspace(knot,nxt,128,endpoint=False).T)
            knot=nxt
        noise=np.sort(p['sigma'].ravel()/x.std())
        assert .015<=noise[0]<=noise[11]<=.0165 and .12<=noise[12]<=noise[-1]<=.135
        assert np.all(p['y'][~p['valid']]==0)
        out.append([x.std(),np.linalg.cond(np.linalg.solve(A,M)),1-p['valid'].mean(),g.min(),g.max()])
print(len(out),np.min(out,0),np.max(out,0))
assert len(out)==72
low,high=np.min(out,0),np.max(out,0)
assert np.all(low>=[3.85,1.5,.18,.45,.45]) and np.all(high<=[4.15,3.5,.26,1.6,1.6])
