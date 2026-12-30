import numpy as np
import cvxpy as cp
from sklearn.utils.extmath import randomized_svd
from engine.optimization import neighbors

def solve(c,B):
    R = c['rx']
    u = R/c['fractions']
    masks = [c['region']==k for k in range(4)]
    T = B[masks[0]]
    Qx,Qy,ny,nx = neighbors(c['shape'])
    Q = 55*T.T@T/len(T)+1.2*(Qx.T@Qx).toarray()/nx+.8*(Qy.T@Qy).toarray()/ny
    z = cp.Variable(B.shape[1])
    rules = [z>=0,z<=c['cap']/u]
    for k,w in enumerate([.4,.32,.28],1):
        D = B[masks[k]]
        Q += w*D.T@D/len(D)
        if k<3:
            rules.append(np.average(D,axis=0,weights=c['cc'][masks[k]])@z<=c['mean_gy'][k-1]/R-.004)
    for _ in range(50):
        p = cp.Problem(cp.Minimize(cp.quad_form(z,cp.psd_wrap(Q))-110*T.mean(0)@z),rules)
        p.solve(solver="CLARABEL")
        lim = c["max_gy"][c["region"]]/R-.004
        hot = B@z.value>lim+1e-7
        cold = T@z.value<.85-1e-7
        if not hot.any() and not cold.any(): break
        if hot.any(): rules.append(B[hot]@z<=lim[hot])
        if cold.any(): rules.append(T[cold]@z>=.85)
    return np.clip(z.value*u,0,c['cap'])

def fit(c,S,H,W,residual):
    A = S.toarray()+H@W+residual
    rows,cols = S.nonzero()
    for i in range(12):
        L = H@W
        D = A.copy()
        D[rows,cols] = np.minimum(A[rows,cols],L[rows,cols])
        H,s,V = randomized_svd(D,c['rank'],random_state=45,n_iter=5)
        W = s[:,None]*V
    data = np.maximum(0,(A-H@W)[rows,cols])
    # Match the planned response using minimum-norm row corrections
    C = S.copy()
    C.data = data
    x = solve(c,C.toarray()+H@W)
    residual = (A-C.toarray()-H@W)@x
    den = np.bincount(rows,x[cols]**2,minlength=len(A))
    return np.maximum(0,data+(residual/(den+1e-6))[rows]*x[cols]),H,W
