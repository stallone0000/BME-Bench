
def evidence():
    # Precompute the normalized inner product on the observation tree.
    result=[]
    for t in range(4):
        for prefix in range(1<<t):
            signs=[prefix>>j&1 for j in range(t)]
            order=[2,0,1] if prefix&1 else [2,1,0]
            joint=np.tile([.72,.28],(8,1))
            for j,y in enumerate(signs):
                truth=(np.arange(8)>>order[j])&1
                p=np.array([[.04,.12],[.95,.54]])[truth]*(.74**sum(signs[:j]))
                joint*=p if y else 1-p
            result.append((joint.sum(1),.25/(1<<t)))
    return np.stack([a for a,_ in result]),np.array([b for _,b in result])

def partition(seed):
    code=np.zeros(len(seed),int)
    for _ in range(3):
        onehot=np.eye(8)[code]
        count=onehot.T@seed
        split=(count*(onehot.sum(0)[:,None]-count)).sum(0)
        code=code*2+seed[:,split.argmax()]
    return code

def options(blocks,Y,q):
    h,n=Y.shape
    k=blocks[0].shape[2]
    flags=blocks[1]
    cells,group=np.unique(partition(flags),return_inverse=True)
    group=group.ravel()
    m=len(cells)
    mass=np.bincount(group,q)
    L,P=evidence()
    R=L[:,cells]
    R/= (R@mass)[:,None]
    C=R.T@(P[:,None]*R)
    diag=np.sqrt(C.diagonal())
    C/=np.outer(diag,diag)

    # Subtracting cell means leaves all feasible residuals unchanged.
    blocks.append(flags[:,:,None]&flags[:,None,:])
    scales=[.10,.065,.10,.085,.045]
    pieces=[]
    for arr,d,s in zip(blocks,[n,n,k,n,n*n],scales):
        A=arr.reshape(h,-1)
        pieces.append(A[:,A.max(0)!=A.min(0)]/(s*np.sqrt(d)))
    F=np.hstack(pieces)
    rows=[np.flatnonzero(group==a) for a in range(m)]
    for a,r in enumerate(rows):
        F[r]=(F[r]-(q[r]/mass[a])@F[r])*(mass[a]*diag[a])
    F=np.ascontiguousarray(F)
    sq=np.einsum('ij,ij->i',F,F)
    ids=np.array([r[sq[r].argmin()] for r in rows])
    w=np.ones(m)

    def fit(idx):
        # Equality-constrained least squares on each active face.
        while True:
            g=group[idx]
            S=np.eye(m)[g]
            A=F[idx]
            B=(A@A.T)*C[g[:,None],g]
            B.flat[::len(g)+1]+=1e-12
            K=np.block([[B,S],[S.T,np.zeros((m,m))]])
            v=np.linalg.solve(K,np.r_[np.zeros(len(g)),np.ones(m)])[:len(g)]
            if v.min()>1e-10:
                return idx,v
            idx=np.delete(idx,v.argmin())

    def residual(ids,w):
        return (C[:,group[ids]]*w)@F[ids]

    menu={}
    rng=np.random.default_rng(6519)
    for start in range(3):
        if start:
            ids=np.array([rng.choice(r,p=q[r]/mass[a]) for a,r in enumerate(rows)])
            w=np.ones(m)
        for size in range(m,min(20,h)+1):
            if size>m:
                # For each cell compare a line search toward every unselected atom.
                H=residual(ids,w)
                center=(np.eye(m)[:,group[ids]]*w)@F[ids]
                gains=np.zeros(h)
                for a,r in enumerate(rows):
                    U=F[r]
                    v=center[a]
                    slope=(v@H[a])-U@H[a]
                    curve=np.maximum(sq[r]-2*(U@v)+v@v,1e-15)
                    t=np.clip(slope/curve,0,1)
                    gains[r]=t*(2*slope-t*curve)
                gains[ids]=-1
                j=gains.argmax()
                if gains[j]<1e-14:break
                ids,w=fit(np.append(ids,j))
            for sweep in range(4):
                H=residual(ids,w)
                changed=False
                for i in np.argsort(-w):
                    j=ids[i]
                    a=group[j]
                    r=rows[a]
                    score=w[i]*sq[r]+2*(F[r]@(H[a]-w[i]*F[j]))
                    b=r[score.argmin()]
                    if b!=j and b not in ids:
                        H+=C[:,a,None]*(w[i]*(F[b]-F[j]))
                        ids[i]=b
                        changed=True
                if not changed:break
                ids,w=fit(ids)
            err=np.sqrt(max(0.,w@np.einsum('ij,ij->i',F[ids],residual(ids,w)[group[ids]])))
            rows_out=[(Y[j].tolist(),float(v*mass[group[j]])) for j,v in zip(ids,w)]
            if len(ids) not in menu or menu[len(ids)][0]>err:
                menu[len(ids)]=err,rows_out
    return menu

def allocate(menus):
    # One report per patient under the shared capacity.
    states={0:(0,[])}
    for menu in menus:
        new={}
        for used,(cost,path) in states.items():
            for size,(err,panel) in menu.items():
                n=used+size
                if n<=12*len(menus) and (n not in new or new[n][0]>cost+err):
                    new[n]=(cost+err,path+[panel])
        states=new
    return min(states.values(),key=lambda z:z[0])[1]
