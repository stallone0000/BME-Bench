"""Joint block reliability and sparse strain-mode inference."""
import sys
import numpy as np
from scipy.linalg import solve
from scipy.io import loadmat, savemat


def fit(G,h):
    return solve(G,h,assume_a='pos',check_finite=False)


def select(G,h,ng,active):
    # Eliminate the broad tissue and probe terms. Evaluate conditional
    # evidence for each two-component inclusion, allowing support swaps.
    A=G[:ng,:ng]
    B=G[:ng,ng:]
    R=G[ng:,ng:]-B.T@fit(A,B)
    v=h[ng:]-B.T@fit(A,h[:ng])
    ids=np.arange(len(v)).reshape(-1,2)
    def best(keep):
        if keep:
            ix=ids[keep].ravel()
            Q=R[:,ix]
            P=Q@fit(Q[ix],Q.T)
            y=v-Q@fit(Q[ix],v[ix])
        else:
            P=0
            y=v
        T=R-P
        a,b,c=T[::2,::2].diagonal(),T[::2,1::2].diagonal(),T[1::2,1::2].diagonal()
        det=np.maximum(a*c-b*b,1e-12)
        u,w=y[::2],y[1::2]
        score=(c*u*u-2*b*u*w+a*w*w)/det-np.log(det)
        score[keep]=-np.inf
        j=score.argmax()
        return j,score[j]
    active=list(active)
    for _ in range(3):
        old=sorted(active)
        for j in old:
            active.remove(j)
            i,val=best(active)
            if val>7:
                active.append(i)
        while len(active)<6:
            j,val=best(active)
            if val<7:
                break
            active.append(j)
        if sorted(active)==old:
            break
    use=np.r_[np.arange(ng),ng+ids[active].ravel()]
    beta=np.zeros_like(h)
    beta[use]=fit(G[np.ix_(use,use)],h[use])
    return beta,active


def estimate(a):
    mean,modes=a['meanU'],a['modes']
    focal=a['focal'].reshape(*mean.shape,-1)
    beam=a['beam']
    B,V=beam.shape[:2]
    ng0=modes.shape[-1]
    drift=np.einsum('ij,vc->ivjc',np.eye(B),a['drift']).reshape(B*V,-1)
    ng=ng0+drift.shape[1]
    project=lambda x: np.einsum('bvc,vcp->bvp',beam,x).reshape(B*V,-1)
    X=np.ascontiguousarray(np.column_stack((project(modes),drift,project(focal))))
    reg=np.ones(X.shape[1])
    reg[ng:]=.5
    group=(a['block']-1+np.arange(B)[:,None]*int(a['block'].max())).ravel().astype(int)
    out=[]
    for obs,noise in zip(a['y'],a['sigma']):
        y=(obs-np.sum(beam*mean,axis=2)).ravel()
        sig=noise.ravel()
        base=np.isfinite(y)/sig**2
        y=np.nan_to_num(y)
        w=base.copy()
        support=[]
        offset=0
        for it in range(9):
            G=(X.T*w)@X
            h=X.T@(w*(y-offset))
            G.flat[::len(G)+1]+=reg
            if it<4:
                G.flat[::len(G)+1][ng:]+=9
                beta=fit(G,h)
            else:
                beta,support=select(G,h,ng,support)
            r=y-X@beta
            # Tracking jumps displace a whole sector. Estimate within-sector
            # agreement before deciding whether a large residual is isolated.
            sw=np.bincount(group,weights=w)
            center=np.bincount(group,weights=w*r)/(sw+.25)
            jump=np.abs(center)*np.sqrt(sw)>4.25
            offset=(jump*center)[group]
            z=(r-offset)/sig
            w=base/(1+(z/(3.4 if it<3 else 3.05))**4)
        u=mean+modes@beta[:ng0]+focal@beta[ng:]
        out.append(u)
    return np.array(out)


if __name__=='__main__':
    savemat(sys.argv[2],{'U':estimate(loadmat(sys.argv[1]))})
