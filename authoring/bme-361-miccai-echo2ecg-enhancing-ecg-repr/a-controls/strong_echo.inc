        theta,q,ld,ad,ls,ass = views.transpose(2,0,1)
        length = np.stack([ld,ls],2).clip(1)
        area = np.stack([ad,ass],2).clip(1)
        mono = 8*area**2/(3000*np.pi*length)
        # Robust angular regression of log area-length volumes.
        A = np.stack([np.ones_like(q),np.sin(2*theta),np.cos(2*theta)],2)
        z = np.log(mono.clip(1)) + .08*(1-q[:,:,None])
        w0 = (~pad)*(.15+q**2)
        w = w0
        for _ in range(8):
            At = A.transpose(0,2,1)*w[:,None,:]
            b = np.linalg.solve(At@A+np.diag([1e-6,.04,.04]),At@z)
            e = np.sqrt(np.mean((A@b-z)**2,axis=2))
            w = w0*np.minimum(1,.05/e.clip(1e-8))
        corrected = np.exp(z-A[:,:,1:]@b[:,1:]+.25*np.sum(b[:,1:]**2,axis=1,keepdims=True))
        d = np.clip(corrected[:,:,0],45,285)
        s = np.clip(corrected[:,:,1],.12*d,.86*d)
        out = np.stack([np.log(w.clip(1e-9)),d,s],2)
        out[pad] = 0
        return out
