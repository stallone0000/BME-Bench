import sys
sys.path.insert(0,'/tests')
import numpy as np
import bench as b
rows=[]
for s in range(12):
    seq=b.session(s)
    for j,(p,x,g) in enumerate(seq):
        state=seq.gi_frame.f_locals
        L,U,V=map(state.get,('L','U','V'))
        m=p['modes']
        assert np.allclose(m.T@m,np.eye(8))
        assert np.max(abs(x-m@(m.T@x)))<1e-9
        f=np.fft.rfft(x)
        f[:,16:161]=0
        assert np.max(abs(f))<1e-8,(s,j,np.max(abs(f)),np.unravel_index(abs(f).argmax(),f.shape),x.shape)
        assert np.max(abs(L@U-x-b.drive*state['reset']))<1e-9
        old=0 if state['reset'] else tail
        delta=state['delta']
        predicted=(1-delta)*U+delta*np.roll(U,1,axis=1)
        predicted[:,0]+=delta[:,0]*(old-U[:,-1])
        tail=U[:,-1]
        diff=V-predicted
        A=(p['aux'][:,None]*p['basis']).reshape(18,-1)
        assert np.max(abs(diff-diff@np.linalg.pinv(A)@A))<1e-8
        base=state['base']
        if state['reset']: last=base
        knots=g@np.linalg.pinv(b.B)
        for k in range(8):
            assert np.max(abs(last-knots[:,k]))<1e-10
            last=.42*last+.58*base*(.60+.69/(1+np.mean(V[:,128*k:128*k+128]**2,1)/36))
        assert np.max(abs(last-knots[:,8]))<1e-10
        sig=np.sort(p['sigma'].ravel()/b.rms(x))
        assert sig[0]>=.015 and sig[11]<=.02 and sig[12]>=.12 and sig[-1]<=.16
        rows.append([b.rms(x),np.linalg.cond(np.linalg.solve(L,m)),1-p['valid'].mean(),state['length'],g.min(),g.max()])
print(np.min(rows,0),np.max(rows,0))
