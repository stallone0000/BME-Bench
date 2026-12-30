"""Offline forward and workload checks on scored and held-out sessions."""
import sys
sys.path.insert(0,'/tests')
import phantom as ph
import numpy as np
from pathlib import Path
for seed in (97021,8317259):
    rows=[]
    ns=vars(ph).copy()
    source=Path('/tests/phantom.py').read_text()
    assert source.count('[97021,f,s]')==1
    exec(source.replace('[97021,f,s]',f'[{seed},f,s]'),ns)
    for f in range(1,13):
        session=ns['session'](f,0)
        for j,(p,x,g) in enumerate(session):
            state=session.gi_frame.f_locals
            m=p['modes']
            L=state['bridge']@m
            mask=~p['valid']
            edges=np.diff(np.r_[0,mask.all(0),0])
            length=max(np.where(edges==-1)[0]-np.where(edges==1)[0])
            ratio=p['sigma']/x.std()
            assert 3.85<=x.std()<=4.15 and 1.5<=np.linalg.cond(L)<=3.5
            assert 6<=length<=8 and .18<=mask.mean()<=.26
            assert np.count_nonzero((ratio>=.015)&(ratio<=.020))==12
            assert np.count_nonzero((ratio>=.12)&(ratio<=.16))==8
            assert np.max(abs(x-m@(m.T@x)))<1e-10
            spectrum=np.fft.rfft(x)
            spectrum[:,16:161]=0
            assert np.max(abs(spectrum))<1e-9
            u,v,b,d=[state[k] for k in ('U','V','b','delay')]
            if p['pilot'].any():
                tail=np.zeros_like(b)
                prior=b
            assert np.max(abs(u+ph.edges.T@(state['h'][:,None]*(ph.edges@u))-x-state['drive']))<1e-10
            pickup=v-u-d*(np.column_stack((tail,u[:,:-1]))-u)
            design=(p['aux'][:,None]*ph.B).reshape(18,-1)
            assert np.max(abs(pickup-pickup@np.linalg.pinv(design)@design))<1e-9
            tail=u[:,-1:]
            knots=g@np.linalg.pinv(ph.B)
            assert np.max(abs(knots@ph.B-g))<1e-10
            assert np.max(abs(knots[:,:1]-prior))<1e-10
            q=np.mean(v.reshape(20,8,128)**2,2)
            assert np.max(abs(knots[:,1:]-.42*knots[:,:-1]-.58*b*(.60+.69/(1+q/36))))<1e-10
            prior=knots[:,-1:]
            rows.append([x.std(),np.linalg.cond(L),length,mask.mean(),ratio.min(),ratio.max(),abs(x).max(),g.min(),g.max()])
    print(seed,len(rows),'rms, condition, longest blackout, missing, min/max noise ratio, peak, min/max gain')
    print(np.min(rows,0),np.max(rows,0))
