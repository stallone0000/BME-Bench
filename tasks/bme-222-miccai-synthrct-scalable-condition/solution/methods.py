    @staticmethod
    def polynomial(shape):
        z,y,x = np.mgrid[tuple(slice(-1,1,complex(0,n)) for n in shape)]
        return np.stack([np.ones_like(x),z,y,x,z*z,y*y,x*x,z*y,z*x,y*x], -1)

    @staticmethod
    def smooth(data, guide, width):
        from scipy.ndimage import gaussian_filter
        def avg(x):
            return gaussian_filter(x, (0,)*(x.ndim-3)+(width,)*3, mode='reflect')
        mu = avg(guide)
        mean = avg(data)
        gain = (avg(data*guide)-mean*mu)/(avg(guide**2)-mu**2+.002)
        return mean + gain*(guide-mu)

    def modes(self, data, code, lung, final=False):
        # Vector reweighting treats a corrupted frame as one observation.
        q = code.astype(float)
        a = data.reshape(len(code),3,-1).transpose(2,0,1)
        beta = np.linalg.pinv(q) @ a
        for delta in (.53,.36):
            diff = a - q @ beta
            weights = 1/(1+np.sum(diff**2,axis=2)/delta**2)
            adj = weights[:,None,:]*q.T
            beta = np.linalg.solve(adj @ q, adj @ a)
        planes = beta.transpose(1,2,0).reshape(3,3,*lung.shape).astype('f')
        if final:
            return self.regress(planes,lung)
        # Extrapolate the wide estimate to reduce curvature bias.
        return 1.46*self.smooth(planes,lung,1.03)-.46*self.smooth(planes,lung,1.82)

    def calibrate(self, scan):
        from transform import integrate_svf, SpatialTransform
        raw, nav, valid = scan["raw"], scan["nav"], scan["valid"]
        self.nav = nav,valid
        count,batch,_,L,H,W = raw.shape
        D = nav.shape[2]
        step = L//2
        code,lung = scan["code"],scan["lung"]
        poly = self.polynomial((L,H,W)).reshape(-1,10)
        size = count*10
        slots = [slice(k*10,(k+1)*10) for k in range(count)]
        ranges = [slice(k*step,min(k*step+L,D)) for k in range(count)]
        # Equality of reconstructed velocities on shared support.
        overlap = step*H*W
        take = np.arange(0,overlap,7)
        pair = np.column_stack((poly[overlap+take],-poly[take]))
        diff = (raw[:-1,:,:,step:]-raw[1:,:,:,:step]).reshape(count-1,batch,3,-1)
        diff = diff[:,:,:,take].transpose(0,1,3,2)
        obs = []
        for t in range(batch):
            for k,r in enumerate(ranges):
                i = np.flatnonzero(valid[t,r])
                obs.append((t,k,i,poly[i],raw[k,t].reshape(3,-1)[:,i]))
        coeff = np.zeros((batch,size,3))
        correction = np.zeros_like(nav)
        stn = SpatialTransform(lung.shape)
        pitch = torch.from_numpy(scan["spacing"])[None,:,None,None,None]
        for it,cut in enumerate((1.6,.68,.43,.38,.38)):
            A = np.zeros((batch,size,size))
            b = np.zeros_like(coeff)
            for k,y in enumerate(diff):
                s = slice(10*k,10*k+20)
                error = y-pair @ coeff[:,s]
                wt = 1/(1+(error**2).sum(-1)/.9**2)
                adj = pair.T*(2.5*wt[:,None,:])
                A[:,s,s] += adj @ pair
                b[:,s] += adj @ y
            target = nav-correction
            for t,k,i,p,u in obs:
                s = slots[k]
                y = (u-target[t,:,ranges[k]].reshape(3,-1)[:,i]).T
                error = y - p @ coeff[t,s]
                wt = 1/(1+(error**2).sum(1)/cut**2)
                adj = p.T*wt
                A[t,s,s] += adj @ p
                b[t,s] += adj @ y
            coeff = np.linalg.solve(A+.003*np.eye(size),b)
            calibrated = np.empty_like(raw)
            merged = np.zeros_like(nav)
            mass = np.zeros(D,'f')
            for k,r in enumerate(ranges):
                bias = (coeff[:,slots[k]].transpose(0,2,1) @ poly.T).reshape(raw[k].shape)
                calibrated[k] = raw[k]-bias
                m = r.stop-r.start
                taper = np.sin((np.arange(m)+.5)*np.pi/L)**2
                merged[:,:,r] += calibrated[k,:,:,:m]*taper[:,None,None]
                mass[r] += taper
            if it == 4:
                return calibrated
            merged /= mass[:,None,None]
            modes = self.modes(merged,code,lung)
            v = torch.from_numpy(np.einsum("ti,icdhw->tcdhw",code,modes))
            correction = (integrate_svf(v/pitch,stn,steps=5)*pitch-v).numpy()

    def residual(self, canvas):
        n = canvas.shape[2]//3
        w = torch.cos((torch.arange(n)+.5)*np.pi/(2*n))*.5
        out = torch.zeros_like(canvas[:,:3])
        out[:,:,n:2*n] = w[:,None,None]*(canvas[:,:3,n:2*n]-canvas[:,3:6,n:2*n])
        return out

    def predict(self, merged, ct, lung, code, query, spacing):
        from transform import SpatialTransform, integrate_svf
        modes = self.modes(merged,code,lung,True)
        # Re-anchor global and long axial modes using the actual endpoint map.
        nav, valid = self.nav
        t,z,y,x = np.nonzero(valid)
        stn = SpatialTransform(ct.shape)
        pitch = torch.tensor(spacing)[None,:,None,None,None]
        grid = self.polynomial(ct.shape)
        a,b,c = np.moveaxis(grid[...,1:4],-1,0)
        extra = np.stack([a**3,a**4,b*a*a,c*a*a,a*b*b,a*c*c,a*b*c],-1)
        P = np.concatenate([grid,extra],-1)
        M = (code[t,:,None]*P[z,y,x,None,:]).reshape(len(t),-1)
        v = torch.from_numpy(np.einsum('ti,icdhw->tcdhw',code,modes))
        pred = (integrate_svf(v/pitch,stn,7)*pitch).numpy()
        error = (nav-pred)[t,:,z,y,x]
        offset = np.zeros((M.shape[1],3))
        for _ in range(4):
            w = 1/(1+(np.sum((error-M@offset)**2,axis=1)/.46**2)**2)
            adj = M.T*w
            offset = np.linalg.solve(adj@M+np.eye(M.shape[1])*1.2,adj@error)
        drift = np.einsum('dhwp,tpc->tcdhw',P,offset.reshape(3,-1,3))
        modes += drift
        return np.einsum("qi,icdhw->qcdhw",query,modes)

    def regress(self, planes, lung):
        # Smooth continuation on each side of a soft tissue interface.
        from numpy.polynomial.legendre import legvander
        z,y,x = [legvander(np.linspace(-1,1,n),10).T for n in lung.shape]
        columns = []
        penalty = []
        for i in range(8):
            for j in range(8-i):
                for k in range(11-i-j):
                    degree = i+j+k
                    if degree > 7 and i+j>2:
                        continue
                    term = z[i,:,None,None]*y[j,None,:,None]*x[k,None,None,:]
                    columns.append(term)
                    penalty.append(.001+.12*(degree/6)**4)
                    if degree <= 5 or (i+j<=1 and degree<=9):
                        columns.append(term*lung)
                        penalty.append(.06+.17*(degree/5)**4)
        design = np.array(columns,dtype='f').reshape(len(columns),-1).T
        Y = planes.reshape(9,-1).T
        w = np.ones(len(Y),'f')
        for cycle in range(2):
            adj = design.T*w
            fit = np.linalg.solve(adj@design + np.diag(penalty),adj@Y).astype('f')
            output = design @ fit
            w = 1/(1+(np.sum((output-Y)**2,axis=1)/.27)**2)
        return output.T.reshape(planes.shape)
