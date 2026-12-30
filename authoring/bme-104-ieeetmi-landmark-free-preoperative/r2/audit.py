"""Independent checks on the generative model, commitments and midpoint scores."""
import sys, hashlib
sys.path[:0]=['/tests','/workspace']
import views as ac
import numpy as np
import engine
from scipy.spatial.transform import Rotation
norm=np.linalg.norm
close=lambda x,y:np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-10)

def rejected(fn,*args):
    try: fn(*args)
    except ValueError:return
    raise AssertionError('invalid packet accepted')

def fan(X,F):
    return np.linalg.det((X-X.mean(0))[F])

def audit(seed):
    ac.SEED=seed
    digest=hashlib.sha256()
    report=[]
    for g in range(6):
        for j in range(3):
            series=ac.patient(g,j)
            assert len(series)==7
            state=engine.Sequence()
            drag=np.zeros(3)
            h=np.zeros(22)
            probes=[]
            for e,(raw,truth) in enumerate(series):
                for key in sorted(raw):digest.update(raw[key].tobytes())
                v,m,b,l,gate,k,f,D,load=(raw[s] for s in ('V','material','bulk','local','gate','K','F','depth','load'))
                X,p,s,i,w,edges,(records,c,rate,gamma,r,t,G)=truth
                if e==0:
                    previous=v
                    gain=G
                    assert len(f)==2*len(v)-4 and len(edges)==3*len(v)-6
                    sides=np.sort(np.concatenate([f[:,[z,z-1]] for z in range(3)]),1)
                    assert (np.unique(sides,axis=0,return_counts=True)[1]==2).all()
                    assert abs(np.linalg.det(np.stack([row[0]['load'] for row in series[:2]])))>=.94
                frame=state.frame(raw)
                close(h,frame['memory'])
                close(G,gain)
                assert .7<=s<=1.4 and abs(G).max()<=.70 and abs(rate).max()<=.5 and abs(gamma)<=.02
                assert abs(c[:16]).max()<=1.1 and abs(c).max()<=4
                assert abs(raw['pressure'])<=1 and norm(load)<=1.25
                if e<2:close(norm(load),1.)
                u=np.r_[load,raw['pressure']]+.56*rate+.92*drag+.24*np.tanh(c[:3])
                probes.append(u)
                close(c[-6:]*(1+.24*c[-6:]**2),G@u+.42*np.tanh(c[3:9]-h[-6:]))
                sv=np.linalg.svd(probes[:3],compute_uv=False)[-1]
                if e>=2: assert sv>=.58
                h+= (1-raw['retention'])*(c-h)
                drag=.74*drag+.26*rate
                _,_,decoded=engine.reconstruct(frame,(s,r,t),(s,np.zeros(3),np.zeros(3),c[:6],c[6:]))
                E=(p-decoded)@r
                for axis in range(3):
                    q=6*m[:,axis]
                    A=np.stack([np.sin(q),np.cos(q)],1)
                    a=np.linalg.lstsq(A,E[:,axis],rcond=None)[0]
                    close(norm(a),.055)
                    close(A@a,E[:,axis])
                close(p,X@r.T+t)
                assert ac.geometry(v,p,f,r,edges) and ac.swept(v,f,previous,X)
                fan_values=[fan(previous*(1-q)+X*q,f)/fan(v,f) for q in np.linspace(0,1,5)]
                assert np.min(fan_values)>=.32 and np.max(fan_values)<=2.1
                clean,ii,ww,_=ac.render(p,f,k)
                close(ii,i)
                close(ww,w)
                val,_=ac.errors(raw,truth,(s,r,t),(s,r,p),X,0.,previous)
                close(val[1:],0.)
                previous=X
                support=norm(l[:,:,10:],axis=(1,2))>0
                assert not support[m[:,0]>=-.42].any()
                assert ((D>0)<=raw['mask']).all()
                shifts=[]
                turns=[]
                assert len(np.unique(raw['sample']))==800
                for tau,(pt,rt,beta,count,bounds) in zip((-1,1),records):
                    turns.append(Rotation.from_matrix(rt@r.T).as_rotvec())
                    shift=pt-(X+tau*b[:,:,:3]@rate)@rt.T-t
                    close(shift-shift[0],0.)
                    shifts.append(shift[0])
                    assert norm(shift[0])<=1.75 and norm(turns[-1])<=.022 and abs(beta).max()<=.85
                    assert count>=150 and bounds[0]>=1.5 and bounds[1]>=.0005
                    assert ac.geometry(v,pt,f,rt,edges)
                    pix,tri,bc,depth=ac.render(pt,f,k)
                    mask=raw['mask']&(raw['line'][:,None]==tau)
                    seen=mask.ravel()[pix]
                    assert mask.sum()==seen.sum()
                    exposed=support[tri[seen]].any(1).sum()
                    assert (e<3)==bool(exposed)
                    hit=np.flatnonzero(D)[raw['sample']]
                    assert mask.ravel()[hit].sum()==400
                    uv=ac.interp(pt,tri,bc)@k.T
                    close(uv[:,:2]/uv[:,2:],np.c_[pix%180,pix//180])
                    close(uv[:,2],depth)
                    ok=seen&(D.ravel()[pix]>0)
                    assert ok.sum()>=1600
                    a=(pix%180-k[0,2])/90
                    d=(pix//180-k[1,2])/66
                    sensor=np.c_[a+.18*np.sin(12*a),d+.18*np.sin(11*d),a*d+.12*np.cos(9*(a-d)),a*a+d*d+.16*np.sin(10*(a+d))]
                    err=(D.ravel()[pix]*(s*np.exp(tau*gamma))-depth-sensor@beta)[ok]
                    assert (abs(err)>.15).mean()<=.2 and abs(err).max()<=18.15
                    report.append([count,*bounds,ok.sum(),exposed,np.min(fan_values),np.max(fan_values),sv])
                close(np.sum(shifts,axis=0),0.)
                close(np.sum(turns,axis=0),0.)
                if g==j==e==0:
                    rejected(state.frame,series[1][0])
                    packed=np.r_[1.,np.arange(800),np.ones(800),1.,np.zeros(28)]
                    engine.replay(frame,packed)
                    for idx,bad in [(0,np.nan),(6,len(v)),(803,1.3),(-1,4.1),(-29,.1)]:
                        other=packed.copy()
                        other[idx]=bad
                        rejected(engine.replay,frame,other)
                    rejected(engine.replay,frame,packed[:-1])
                    # A proper 180 degree rotation has valid endpoint volumes,
                    # yet interpolating the material rows collapses at halfway.
                    flip=v@np.diag([-1.,-1.,1.])
                    close(fan(flip,f),fan(v,f))
                    assert not ac.swept(v,f,v,flip)
                state.commit(raw,c)
    print(seed,len(report),'exposures',digest.hexdigest())
    print('joint reliable, anchor, rank, positive, visible bed, min J, max J, drive rank')
    print('min',np.min(report,0))
    print('max',np.max(report,0))
for key in sys.argv[1:]:audit(int(key))
