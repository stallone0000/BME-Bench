
def compress(F,prob):
    k=min(6,len(F))
    norm=np.einsum('ij,ij->i',F,F)
    best=np.inf
    rng=np.random.default_rng(748)
    for rep in range(5):
        ids=[]
        residual=np.zeros(F.shape[1],np.float32)
        for j in range(k):
            loss=norm+2*(F@residual)
            loss[ids]=np.inf
            a=loss.argmin() if j or rep==0 else rng.choice(len(F),p=prob)
            ids.append(a)
            residual+=F[a]
        w=np.ones(k)/k
        for it in range(10):
            H=F[ids].astype(float)
            M=H@H.T
            # Active-set solve on the simplex.
            active=list(range(k))
            while True:
                J=M[np.ix_(active,active)]+1e-9*np.eye(len(active))
                h=np.linalg.solve(J,np.ones(len(active)))
                if h.min()>=0:
                    w[:]=0
                    w[active]=h/h.sum()
                    break
                del active[h.argmin()]
            loss=w@M@w
            if loss<best:
                best=loss
                result=ids.copy(),w.copy()
            diff=0
            res=(w@H).astype('f')
            for i in rng.permutation(k):
                wi=float(w[i])
                if wi<1e-8:continue
                res-=wi*F[ids[i]]
                a=(wi*norm+2*(F@res)).argmin()
                diff+=a!=ids[i]
                ids[i]=a
                res+=wi*F[a]
            if not diff:break
    return result
