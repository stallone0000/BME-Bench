    def calibrate(self, flashes, eeg, cues):
        def design(f):
            x = 2.*f-1
            t = np.zeros((len(x),504))
            t[:,::2] = x
            return np.lib.stride_tricks.sliding_window_view(np.pad(t,((0,0),(25,0))),26,axis=1)
        d = design(flashes[np.arange(10),cues]).reshape(-1,26)
        self.h = np.linalg.solve(d.T@d+30*np.eye(26),d.T@np.clip(eeg,-4,4).reshape(-1,8))
        self.design = design
        self.templates = design(self.run(self.sequences,4.2,np.arange(252))) @ self.h

    def begin(self):
        self.score = np.zeros(63)
        self.n = 0

    def observe(self, flashes, eeg):
        t = self.templates[:,self.n:self.n+12]
        self.score += np.einsum('ijk,ijk->i',t,np.clip(eeg,-4,4)-.5*t)
        self.n+=12
        p = np.exp(.6*(self.score-self.score.max()))
        p /= p.sum()
        if self.n<504:
            return p,-1,None,None
        k = int(p.argmax())
        out = self.templates[k]
        return p,k,out,np.sqrt(np.mean(out**2))
