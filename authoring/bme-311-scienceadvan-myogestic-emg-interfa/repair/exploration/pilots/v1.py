class Controller:
    def __init__(self, records, targets):
        quiet = targets.max(axis=1) == 0
        cov = records[:,32:1056].reshape(-1,32,32)
        self.noise = np.maximum(np.median(cov[quiet].diagonal(axis1=1,axis2=2),axis=0),1e-10)
        self.hf = np.maximum(np.median(records[quiet,1056:],axis=0),1e-10)
        self.floor = np.median(self.noise)
        rest = np.diag(self.noise)
        fields = np.linalg.lstsq(targets**2,(cov-rest).reshape(-1,1024),rcond=None)[0]
        eig, vec = np.linalg.eigh(fields.reshape(4,32,32))
        modes = eig > np.maximum(eig[:,-1:]*.008, self.floor*1.5)
        modes[:,-1] = True
        basis = vec.transpose(0,2,1)[modes] * np.sqrt(np.maximum(eig[modes,None],1e-10))
        self.digit = np.where(modes)[0]
        self.groups = np.eye(4)[self.digit].T
        self.scale = np.mean(np.sum(basis**2,axis=1))
        self.positions = np.linspace(-2,2,33)
        phase = np.exp(-2j*np.pi*self.positions[:,None]*np.fft.rfftfreq(16))
        spec = np.fft.rfft(basis.reshape(-1,2,16))
        self.bank = np.fft.irfft(spec*phase[:,None,None,:],n=16).reshape(len(phase),-1,32)
        self.shift = 0.
        self.last = np.zeros(4)
        self.level = np.zeros(4)
        self.bad = np.zeros(32)
        self.rebuild(np.zeros(32,bool))

    def rebuild(self, mask):
        self.mask = mask
        good = (~mask).astype(float)
        self.center = np.diag(good)-np.outer(good,good)/good.sum()
        b = self.bank @ self.center
        self.b = b
        gram = b @ b.transpose(0,2,1)
        self.gram = gram
        reg = max(self.floor*5, self.scale*.035)
        dual = np.linalg.solve(gram + np.eye(len(self.digit))*reg, b)
        self.match = (b.transpose(0,2,1) @ dual).reshape(len(b),-1)
        self.power = np.stack([(m.transpose(0,2,1) @ m).reshape(len(b),-1)
                               for d in range(4) for m in [dual[:,self.digit==d]]],axis=1)
        self.power /= self.groups.sum(1)[None,:,None]

    def step(self, record):
        q = record[32:1056].reshape(32,32)
        h = record[1056:]
        diag = np.diag(q)
        # Broadband impedance spikes contain energy well above the muscle band.
        ratio = h / (self.hf + .02*diag)
        suspect = ratio > max(10., 7*np.median(ratio))
        self.bad = np.where(suspect, 3., np.maximum(0,self.bad-1))
        mask = self.bad > 0
        if mask.sum()>4:
            mask[np.argsort(ratio)[:-4]] = False
        if not np.array_equal(mask,self.mask):
            self.rebuild(mask)
        q = self.center @ q @ self.center
        # Estimate independent background via high spatial frequencies.
        noise = self.floor
        total = np.trace(q)
        if total < 100*noise or self.level.max()<.06:
            observed = np.median(np.diag(q)[~mask])
            self.floor = .8*noise+.2*min(observed,noise*4)
        clean = q-self.center*self.floor
        mass = max(np.trace(clean),self.floor*16)
        response = self.match @ clean.ravel()
        power = np.maximum(0, self.power @ clean.ravel())
        amps = np.sqrt(power)
        penalty = np.sum((amps-self.level)**2,axis=1)
        score = response/mass - .05*penalty/(.02+np.sum(self.level**2)+np.sum(power,axis=1))
        score -= .012*np.minimum(abs(self.positions-self.shift),1)
        k = score.argmax()
        if np.trace(clean)>8*self.floor:
            self.shift = self.positions[k]
        b = self.b[k]
        prior = (.09**2 + .55*self.level**2 + .45*power[k])[self.digit]
        reg = self.floor*1.5 + .002*mass
        dual = np.linalg.solve(self.gram[k]+np.diag(reg/prior),b)
        response = dual @ b.T
        weights = self.groups @ (response**2)
        cross = weights @ self.groups.T
        observed = self.groups @ ((dual @ clean)*dual).sum(1)
        raw = np.linalg.solve(cross+np.eye(4)*.001,observed)
        instant = np.sqrt(np.maximum(raw,0))
        diff = abs(instant-self.level)
        alpha = np.clip(.19 + .36*(diff/(.085+.22*self.level))**2,.21,.87)
        alpha = np.where(instant < .70*self.level,np.maximum(.86,alpha),alpha)
        self.level += alpha*(instant-self.level)
        goal = 1.025*self.level
        low = np.maximum(0,self.last-.2)
        u = np.clip(goal,low,np.minimum(1,self.last+.2))
        if u.sum()>2.6:
            u = low + (u-low)*((2.6-low.sum())/(u-low).sum())
        self.last = u
        return u
