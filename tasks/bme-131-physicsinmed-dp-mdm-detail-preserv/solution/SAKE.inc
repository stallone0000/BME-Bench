class Tracking:
    """Fit affine shot trajectories using both navigators and imaging data."""
    def __init__(self, scan, basis):
        self.scan = scan
        self.basis = basis
        self.mask = scan['shot']>0
        self.index = np.where(self.mask)
        self.which = scan['shot'][self.mask]
        self.y = scan['y'][self.mask]
        self.sd = scan['noise'][self.index[0]]
        self.B = basis[self.index[1:]]
        tau = scan['times']/scan['times'][-1]
        self.T = np.stack((1-tau,tau),1)
        h,w = basis.shape[:2]
        tile = np.s_[h//2-2:h//2+3,w//2-2:w//2+3]
        a = basis[tile].reshape(25,3)
        D = (self.T[:,None,:,None]*a[None,:,None,:]).reshape(-1,6)
        base = scan['y'][(slice(None),)+tile]
        W = 1/(scan['nav_noise'][:,None]**2 + scan['noise']**2)
        info = (abs(base)**2*W[:,None,None,:]).sum(-1).ravel()
        self.anchor = (D.T*info)@D
        self.groups = []
        self.p = np.zeros((scan['nav'].shape[1],6))
        self.limit = np.tile([1.5,2.,2.],2)
        for s in range(1,len(self.p)):
            cross = (scan['nav'][:,s]*base.conj()*W[:,None,None,:]).sum(-1)
            self.p[s,::3] = np.angle(cross[[0,-1]].sum((1,2)))
            for _ in range(7):
                err = (cross.ravel()*np.exp(-1j*(D@self.p[s]))).imag
                self.p[s] += np.linalg.solve(self.anchor+np.eye(6)*1e-6,D.T@err)
            rows = np.flatnonzero(self.which==s)
            design = (self.T[self.index[0][rows],:,None]*self.B[rows,None,:]).reshape(-1,6)
            self.groups.append((rows,design))
        self.start = self.p.copy()
        self.p = np.clip(self.p,-self.limit,self.limit)

    def align(self):
        self.params = np.einsum('ek,skj->esj',self.T,self.p.reshape(-1,2,3))
        phase = (self.params[self.index[0],self.which]*self.B).sum(-1)
        return self.y*np.exp(-1j*phase[:,None])

    def measure(self, gen, step, stage, correct):
        pred = gen[self.mask]
        data = self.align()
        floor = .045*.67**step
        scale = np.hypot(self.sd,floor)
        if step and not correct:
            weight = 1/(scale**2*(1+(abs(data-pred)/(4.5*scale))**4))
            energy = (weight*abs(pred)**2).sum(-1)
            grad = (weight*(data*pred.conj()).imag).sum(-1)
            for s,(rows,D) in enumerate(self.groups,1):
                H = (D.T*energy[rows])@D+self.anchor
                g = D.T@grad[rows]+self.anchor@(self.start[s]-self.p[s])
                self.p[s] += 1.25*np.linalg.solve(H+np.eye(6)*1e-6,g)
            self.p = np.clip(self.p,-self.limit,self.limit)
            data = self.align()
        gain = np.ones(gen.shape,dtype='f')
        gain[self.mask] = np.minimum(1,4.4*scale/(abs(data-pred)+1e-9))**(1 if step<5 else 5)
        sd = self.scan['noise']
        gain *= (np.hypot(sd.min(),floor)/np.hypot(sd,floor))[:,None,None,:]**1.4
        self.gain = gain * min(1.,.025+.975*.59**max(step-19,0))


class Receiver:
    def __init__(self, scan, basis):
        self.view = scan
        self.e = scan['echo']
        if not self.e:
            scan['shared']['tracking'] = Tracking(scan['train'],basis)
        self.model = scan['shared']['tracking']

    def update(self, gen, sigma, step, stage, correct):
        if not self.e:
            self.model.measure(self.view['proposals'],step,stage,correct)
        return self.model.params[self.e],self.model.gain[self.e]
