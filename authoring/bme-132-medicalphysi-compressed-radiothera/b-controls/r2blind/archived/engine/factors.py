# Modified under Apache-2.0. Quiet positive-rank path and calibration interface.
import numpy as np
import scipy

from sklearn.utils.extmath import randomized_svd


def split(A: np.ndarray, threshold_perc: float = 1, rank: int = 5):
    tol = np.max(A) * threshold_perc * 0.01
    S = np.where(A > tol, A, 0)
    if rank == 0:
        S = scipy.sparse.csr_matrix(S)
        return S
    else:
        [U, svd_S, V] = randomized_svd(A - S, n_components=rank + 1, random_state=0)
        H = U[:, :rank]
        W = np.diag(svd_S[:rank]) @ V[:rank, :]
        S = scipy.sparse.csr_matrix(S)
        return S, H, W


# Extension point
def calibrate(c,S,H,W,residual):
    A=S.toarray()+H@W+residual
    mask=S.toarray()>0
    for _ in range(40):
        completed=np.where(mask,H@W,A)
        H=np.linalg.qr(completed@W.T)[0]
        W=H.T@completed
    b,h,w=c['shape']
    y,x=np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    profiles=np.stack([np.ones_like(x),np.exp(-1.8*(x*x+y*y)),x,y],axis=-1).reshape(-1,4)
    P=np.kron(np.eye(b),profiles/np.linalg.norm(profiles,axis=0))
    columns=[]
    for k in range(4):
        v=c['cc']*(c['region']==k)
        center=np.average(c['xyz'],axis=0,weights=v)
        columns.append(v[:,None]*np.column_stack([np.ones(len(v)),c['xyz']-center]))
    G=np.hstack(columns)
    G/=np.linalg.norm(G,axis=0)
    goal=A-H@W
    D=np.maximum(0,goal)*mask
    for _ in range(55):
        E=goal-D
        grad=.01*E+(E@P)@P.T+G@(G.T@E)
        D=np.maximum(0,D+.54*grad)*mask
    return D[mask],H,W
