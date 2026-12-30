    def calibrate(self, scan):
        from scipy.ndimage import gaussian_filter
        from transform import integrate_svf, SpatialTransform
        v,nav,valid = scan["raw"],scan["nav"],scan["valid"]
        S,T,_,L,H,W = v.shape
        D = nav.shape[2]
        z,y,x = np.mgrid[tuple(slice(-1,1,complex(0,n)) for n in (L,H,W))]
        design = np.stack([np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z],-1).reshape(-1,10)
        calibrated = np.empty_like(v)
        correction = np.zeros_like(nav)
        scale = torch.from_numpy(scan["spacing"])[None,:,None,None,None]
        stn = SpatialTransform((D,H,W))
        for cycle in range(4):
            accum = np.zeros_like(nav)
            norm = np.zeros(D)
            for k in range(S):
                start = k*L//2
                m = min(D-start,L)
                region = slice(start,start+m)
                for t in range(T):
                    idx = np.flatnonzero(valid[t,region])
                    A = design[idx]
                    b = v[k,t].reshape(3,-1)[:,idx].T - (nav[t,:,region]-correction[t,:,region]).reshape(3,-1)[:,idx].T
                    weights = np.ones(len(idx))
                    for _ in range(6):
                        At = A.T*weights
                        beta = np.linalg.solve(At@A+.06*np.eye(10),At@b)
                        weights = np.minimum(1,.50/np.maximum(1.e-7,np.linalg.norm(A@beta-b,axis=1)))
                    calibrated[k,t] = v[k,t]-(design@beta).T.reshape(3,L,H,W)
                window = np.sin((np.arange(m)+.5)*np.pi/L)**2
                accum[:,:,region] += calibrated[k,:,:,:m]*window[:,None,None]
                norm[region] += window
            if cycle < 3:
                accum /= norm[:,None,None]
                estimate = torch.from_numpy(self.predict(accum,scan["ct"],scan["lung"],scan["code"],scan["code"],scan["spacing"]))
                correction = (integrate_svf(estimate/scale,stn,6)*scale-estimate).numpy()
        self.measurements = nav,valid
        return calibrated

    def residual(self, canvas):
        half = canvas.shape[2]//3
        out = torch.zeros_like(canvas[:,:3])
        alpha = .5*torch.cos(torch.pi*(torch.arange(half)+.5)/(2*half))
        sl = slice(half,2*half)
        out[:,:,sl] = (canvas[:,:3,sl]-canvas[:,3:6,sl])*alpha[:,None,None]
        return out

    def predict(self, merged, ct, lung, code, query, spacing):
        from scipy.ndimage import gaussian_filter
        data = merged.reshape(len(code),3,-1).transpose(2,0,1)
        design = code.astype(float)
        fit = np.linalg.pinv(design) @ data
        for _ in range(3):
            r = np.linalg.norm(design @ fit - data,axis=-1)
            W = design.T*np.minimum(1,.34/np.maximum(r[:,None],1.e-7))
            fit = np.linalg.solve(W@design,W@data)
        modes = fit.transpose(1,2,0).reshape(3,3,*lung.shape).astype('f')
        if not hasattr(self,"measurements"):
            modes = gaussian_filter(modes,(0,0,.78,.82,.82))
        else:
            from transform import integrate_svf, SpatialTransform
            def guided(width):
                def mean(x):
                    return gaussian_filter(x,(0,)*(x.ndim-3)+(width,)*3)
                mu = mean(lung)
                base = mean(modes)
                slope = (mean(modes*lung)-base*mu)/(mean(lung**2)-mu**2+.002)
                return base+(lung-mu)*slope
            modes = 1.35*guided(1.25)-.35*guided(2.3)
            nav,valid = self.measurements
            grid = np.mgrid[tuple(slice(-1,1,complex(0,n)) for n in lung.shape)]
            z,y,x = grid
            B = np.stack([np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z,z**3,z**4,x*z*z,y*z*z],-1)
            t,i,j,k = np.nonzero(valid)
            design = (code[t,:,None]*B[i,j,k,None,:]).reshape(len(t),-1)
            v = torch.from_numpy(np.einsum("ti,icdhw->tcdhw",code,modes))
            scale = torch.from_numpy(spacing)[None,:,None,None,None]
            disp = (integrate_svf(v/scale,SpatialTransform(lung.shape),7)*scale).numpy()
            error = (nav-disp)[t,:,i,j,k]
            weight = np.ones(len(t))
            for _ in range(5):
                adj = design.T*weight
                coeff = np.linalg.solve(adj@design+np.eye(design.shape[1]),adj@error)
                weight = 1/(1+np.sum((error-design@coeff)**2,axis=-1)/.36**2)
            modes += np.einsum("dhwp,tpc->tcdhw",B,coeff.reshape(3,-1,3))
        return np.einsum("qi,icdhw->qcdhw",query,modes)
