class Controller:
    def __init__(self, records, targets):
        neutral = targets.max(axis=1)==0
        cov = records[:,32:].reshape(-1,32,32)
        quiet = cov[neutral].mean(axis=0)
        self.rest_level = np.median(np.linalg.norm(records[neutral,:32],axis=1))
        self.background = quiet.ravel()
        self.floor = max(1e-12,np.trace(quiet))
        self.noise = np.diag(quiet)
        design = targets**2
        templates = np.linalg.lstsq(design,(cov-quiet).reshape(-1,1024),rcond=None)[0]
        templates = templates.reshape(4,32,32)
        # Fit a low-rank muscle manifold per drive from the isolated trials.
        values, vectors = np.linalg.eigh(templates)
        basis = vectors[:,:,-2:]*np.sqrt(np.maximum(values[:,None,-2:],1e-10))
        basis = basis.transpose(0,2,1).reshape(8,32)
        self.b = np.stack([np.roll(basis.reshape(8,2,16),k,axis=2).reshape(8,32)
                           for k in range(-2,3)])
        self.fields = (self.b**2).reshape(5,4,2,32).sum(axis=2)
        self.score = np.zeros(5)
        self.score[2] = .1
        self.last = np.zeros(4)
        self.power = np.zeros(4)
        self.t = 0
        self.bad = np.zeros(32)
        self.rebuild(np.zeros(32,dtype=bool))

    def rebuild(self, mask):
        self.mask = mask
        candidates = self.b*(~mask)
        gram = candidates@candidates.transpose(0,2,1)
        inv = np.linalg.solve(gram + np.eye(8)*self.floor*.028, candidates)
        transfer = inv@candidates.transpose(0,2,1)
        self.match = (candidates.transpose(0,2,1)@inv).reshape(5,-1)
        blocks = inv.reshape(5,4,2,32)
        maps = (blocks.transpose(0,1,3,2)@blocks/2).reshape(5,4,-1)
        response = np.diagonal((transfer**2).reshape(5,4,2,4,2).sum((2,4))/2,axis1=1,axis2=2)
        self.maps = maps/np.maximum(response,.01)[:,:,None]
        self.offset = self.maps @ self.background

    def step(self, record):
        self.t += 1
        q = record[32:] - self.background
        diag = q[::33]
        strength = diag[~self.mask].sum()
        vote = self.match@q / max(strength, self.floor*.6)
        self.score = .45*self.score + vote
        k = self.score.argmax()
        raw = self.maps[k]@q
        # Accumulate evidence of missing or corrupted contacts, comparing
        # the inferred recruitment with the power seen at each electrode.
        expected = np.maximum(raw,0)@self.fields[k]
        silent = (expected > 2*self.noise) & (diag < .13*expected)
        noisy = diag > 6*expected+6*self.noise
        self.bad = np.clip(self.bad*.94 + (silent|noisy) - .42*(diag>.35*expected)*(~noisy),0,8)
        mask = self.bad > np.where(self.mask,1.,2.45)
        if np.any(self.mask!=mask):
            self.rebuild(mask)
            raw = self.maps[k]@q
        # Involuntary diffuse bursts inflate apparent activity.
        residual = max(0., strength - self.match[k]@q)
        uncertainty = self.offset[k]*(.50 + 1.5*residual/self.floor)
        raw = np.maximum(raw-uncertainty,0)
        # Suppress diffuse bursts when little of the signal matches
        # voluntary patterns, relative to recruitment plus the noise floor.
        coherence = (strength-residual)/max(strength, self.floor*.25)
        if residual > .35*self.floor and coherence < .76:
            raw *= np.clip((coherence-.46)/.30,0.,1.)**2
        if np.linalg.norm(record[:32]) < 1.25*self.rest_level:
            raw *= .25
        gain = 1.035+.00013*self.t
        instant = np.sqrt(raw)*gain
        ratio = np.abs(instant-self.last)/(.10+.24*self.last)
        alpha = np.clip(.22+.34*ratio**2,.26,.82)
        # Decay promptly on a confirmed release, without following
        # single small fluctuations during sustained contractions.
        dropping = instant < .76*self.last
        alpha = np.where(dropping, np.maximum(.86,alpha),alpha)
        self.power = (1-alpha)*self.power + alpha*raw
        estimate = np.sqrt(self.power)*gain
        goal = np.where(estimate>.115, estimate, estimate*.24)
        goal = np.clip(goal,0,1)
        low = np.maximum(0,self.last-.20)
        drive = np.clip(goal,low,self.last+.20)
        if drive.sum()>2.6:
            drive = low + (drive-low)*(2.6-low.sum())/(drive-low).sum()
        self.last = drive
        return drive
