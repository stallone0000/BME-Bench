from pathlib import Path
p=Path("solution/fit.py")
s=p.read_text().replace('    def residual(x):','''    # Use a reduced mesh to locate the coupling and registration losses.
    model=dict(case,n=min(8,case['n']))
    def residual(x):''').replace('wall.sweep(case,np','wall.sweep(model,np').replace("z[:,case['n']//2]","z[:,model['n']//2]").replace('        for k in range(10):','''        J[:,0:2,7]=1/np.array(case['sigma'][:2])
        J[:,0:2,8]=t[:,None]*J[:,0:2,7]
        J[:,2,6]=np.isfinite(data[:,2])/(case['sigma'][2]*x[6])
        for k in [0,1,2,3,4,5,9]:''').replace('    active=np.r_', '    model=case\n    active=np.r_')
s=s.replace('    ans=least_squares(fun,np.r_[clean.x,bend,freq,1.415,phases],jac=jac,','''    def refine(start):
        return least_squares(fun,start,jac=jac,''').replace('    return transfer(case,np.r_[ans.x[:7],mode])','''    ans=refine(np.r_[clean.x,bend,freq,1.415,phases])
    if ans.cost > 1e-5:
        # Remove the first-order material, drift and load subspace before
        # phase retrieval. Useful when the gauge phase aliases material bias.
        A=derivative(unpack(clean.x)).reshape(N,6,-1)[good][mask][:,active]
        Q=np.linalg.qr(A,mode='reduced')[0]
        def project(M):
            return M-Q@(Q.T@M)
        target=project(-R[mask])
        def profiled(f,b):
            theta=f*good+b*(good-7)**2
            basis=np.c_[np.sin(theta),np.cos(theta)]
            B=(basis[:,None,:,None]*np.eye(6)[None,:,None,:])[mask].reshape(len(target),12)
            B=project(B)
            co=np.linalg.lstsq(B,target,rcond=None)[0]
            return np.linalg.norm(B@co-target),b,f,np.arctan2(co[6:],co[:6])
        _,b,f,phi=min(profiled(f,b) for f in np.linspace(fmin,fmax,45)
                      for b in np.linspace(-.025,.025,13))
        alt=refine(np.r_[clean.x,b,f,1.415,phi])
        if alt.cost<ans.cost:
            ans=alt
    return transfer(case,np.r_[ans.x[:7],mode])''')
p.write_text(s)
