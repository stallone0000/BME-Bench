

class Receiver:
    def __init__(self, scan, basis):
        self.scan = scan
        self.p = np.zeros((len(scan['nav']),3))
        self.basis = basis
        self.live = scan['shot']>0
        self.ind = scan['shot'][self.live]
        self.B = basis[self.live]
        self.raw = scan['y'][self.live]
        self.noise = scan['noise']
        self.anchor = []
        h,w = self.live.shape
        mid = np.s_[h//2-2:h//2+3,w//2-2:w//2+3]
        d = basis[mid].reshape(-1,3)
        base = scan['y'][mid].reshape(25,-1)
        # Fit the navigator to the cleaner reference and keep its information matrix.
        self.groups = []
        for j,nav in enumerate(scan['nav'][1:],1):
            self.groups.append(np.where(self.ind==j)[0])
            cross = (nav.reshape(25,-1)*base.conj()).sum(-1)
            H = d.T@((abs(base)**2).sum(-1)[:,None]*d)
            self.p[j,0] = np.angle(cross.sum())
            for _ in range(6):
                v = np.imag(cross*np.exp(-1j*(d@self.p[j])))
                self.p[j] += np.linalg.solve(H+1.e-10*np.eye(3),d.T@v)
            self.anchor.append(H/scan['nav_noise']**2)
        self.p = np.clip(self.p,[-1.5,-2,-2],[1.5,2,2])
        self.init = self.p.copy()

    def align(self):
        angle = (self.B*self.p[self.ind]).sum(-1)
        return self.raw*np.exp(-1j*angle[:,None])

    def update(self, gen, sigma, step, stage, correct):
        pred = gen[self.live]
        data = self.align()
        floor = .04*(.77**step)
        scale = np.hypot(self.noise,floor)
        # Re-estimate shot parameters as the image improves, suppressing spikes.
        if step>=1 and not correct:
            err = abs(data-pred)
            weights = 1/(scale**2*(1+(err/(4.2*scale))**4))
            energy = (weights*abs(pred)**2).sum(-1)
            direction = (weights*np.imag(data*pred.conj())).sum(-1)
            for j,rows in enumerate(self.groups,1):
                b = self.B[rows]
                h = self.anchor[j-1]
                mat = b.T@(b*energy[rows,None])+h
                rhs = b.T@direction[rows]+h@(self.init[j]-self.p[j])
                self.p[j] += 1.3*np.linalg.solve(mat+1.e-8*np.eye(3),rhs)
            self.p = np.clip(self.p,[-1.5,-2,-2],[1.5,2,2])
            data = self.align()
        gain = np.ones(gen.shape,dtype='f')
        gain[self.live] = np.minimum(1,4.2*scale/(abs(data-pred)+1.e-10))**(1 if step<10 else 4)
        # Temper coil precision until the model error falls below receiver noise.
        precision = (scale.min()/scale)**.55
        gain *= np.minimum(1., (.075+sigma*52)*precision)
        return self.p,gain
