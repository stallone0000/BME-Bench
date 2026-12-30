import numpy as np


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

    def update(self, gen, sigma, step, stage, correct):
        return self.p,np.full(gen.shape,.82)
