from pathlib import Path
s=Path('pilot.py').read_text()
s=s.replace('s = (d.z[j]', 's = (d.z').replace('    cols = []','''    cols, axial_map = [], []
    width = 0
    def add(disk, poly, new=True):
        nonlocal width
        cols.append(disk)
        if new:
            width += poly.shape[1]
        axial_map.append((width-poly.shape[1],width,poly))''')
s=s.replace('cols.append(flow[:,:,None]*(U*R/.0032)[:,None,None]*z[:,None,:])','add(flow*(U*R/.0032)[:,None],z)')
i=s.index('            val = vec')
k=s.index('def demix',i)
s=s[:i]+'''            add(vec,z)
            lateral = np.zeros_like(vec)
            lateral[:,axis] = U*R/span*b*b*m
            add(lateral,dz,new=False)
    radial = centered(U*b*r2**2)
    add(np.column_stack((d.slope,np.ones(len(x))))*radial[:,None],z[:,:3])

    # Factor the design into per-section disk modes and axial coefficients.
    # Accumulate small local Gram matrices before coupling the sections.
    K = len(d.z)
    keep = np.flatnonzero(~d.wall)
    order = keep[np.argsort(j[keep])].reshape(K,-1)
    disk = np.stack(cols,axis=2)[order].reshape(K,-1,len(cols))
    T = np.zeros((K,len(cols),width))
    for index,(a,b,poly) in enumerate(axial_map):
        T[:,index,a:b] = poly
    normalized = disk/np.repeat(U[order],3,axis=1)[:,:,None]
    normal = normalized.transpose(0,2,1)@normalized
    amp = np.sqrt(np.sum(T*(normal@T),axis=(0,1))/(3*len(j)))
    decay = np.resize([.13,.075,.046,.028,.014,.007],width)
    T *= decay/np.maximum(amp,1.e-5)
    return baseline, disk, T, order


'''+s[k:]
s=s.replace('baseline,D = transport(d)','baseline,A,T,order = transport(d)').replace('    n,p = len(field),D.shape[2]\n    A = D.reshape(n*3,p)','''    K,_,p = T.shape
    At = A.transpose(0,2,1)
    Tflat = T.reshape(-1,p)''')
s=s.replace('''        gram = A.T@(mass[:,None,None]*D).reshape(n*3,p)
        rhs = A.T@target.ravel()''','''        gram0 = At@(np.repeat(mass[order],3,axis=1)[:,:,None]*A)
        gram = Tflat.T@(gram0@T).reshape(-1,p)
        rhs = Tflat.T@(At@target[order].reshape(K,-1,1)).ravel()''')
s=s.replace('''        cross = np.zeros((n,len(scale)))
        cross[np.arange(n)[:,None],group] = weight*rate
        H = cross.T@np.einsum('nik,ni->nk',D,field)''','''        cross = field[:,:,None]*(weight*rate)[:,None,:]
        Hk = T.transpose(0,2,1)@(At@cross[order].reshape(K,-1,2))
        H = np.zeros((len(scale),p))
        np.add.at(H,group[order[:,0]],Hk.transpose(0,2,1))''')
s=s.replace('        field = baseline+(A@coef).reshape(n,3)','''        field = baseline.copy()
        field[order] += (A@(T@coef)[:,:,None]).reshape(K,-1,3)''')
Path('../../tasks/'+Path.cwd().name+'/solution/reconstruct.py').write_text(s)
