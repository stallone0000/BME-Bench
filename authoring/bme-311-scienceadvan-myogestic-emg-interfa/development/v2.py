class Controller:
    def __init__(self, records, targets):
        cov = records[:,32:].reshape(-1,32,32)
        quiet = cov[targets.max(axis=1)==0].mean(axis=0)
        design = targets**2
        templates = np.linalg.lstsq(design,(cov-quiet).reshape(-1,1024),rcond=None)[0]
        templates = templates.reshape(4,32,32)
        # Fit a low-rank muscle manifold per drive from the isolated trials.
        values, vectors = np.linalg.eigh(templates)
        basis = vectors[:,:,-2:]*np.sqrt(np.maximum(values[:,None,-2:],1e-10))
        basis = basis.transpose(0,2,1).reshape(8,32)
        # Candidate placements of the bracelet share a circular geometry.
        candidates = np.stack([np.roll(basis.reshape(8,2,16),k,axis=2).reshape(8,32)
                               for k in range(-2,3)])
        gram = candidates@candidates.transpose(0,2,1)
        inv = np.linalg.solve(gram + np.eye(8)*np.trace(quiet)*.10, candidates)
        self.match = (candidates.transpose(0,2,1)@inv).reshape(5,-1)
        blocks = inv.reshape(5,4,2,32)
        maps = (blocks.transpose(0,1,3,2)@blocks/2).reshape(5,4,-1)
        response = (maps[2]*templates.reshape(4,-1)).sum(1)
        self.maps = maps/np.maximum(response,.01)[None,:,None]
        self.background = quiet.ravel()
        self.floor = np.trace(quiet)
        self.offset = self.maps @ self.background
        self.prev = np.zeros(4)
        self.score = np.zeros(5)
        self.score[2] = .1
        self.last = np.zeros(4)
        self.power = np.zeros(4)
        self.t = 0
        self.rest_level = np.median(np.linalg.norm(records[targets.max(axis=1)==0,:32],axis=1))

    def step(self, record):
        self.t += 1
        q = record[32:] - self.background
        strength = np.trace(q.reshape(32,32))
        vote = self.match@q / max(strength, self.floor*1.25, 1e-10)
        self.score = .52*self.score + vote
        k = self.score.argmax()
        raw = self.maps[k]@q
        # Discard weak evidence when energy is predominantly outside
        # calibrated subspaces. Noise sensitivity rises in weak modes.
        residual = max(0., strength - self.match[k]@q)
        uncertainty = self.offset[k]*(.45+1.5*residual/self.floor)
        raw = np.maximum(raw-uncertainty,0)
        if np.linalg.norm(record[:32]) < 1.28*self.rest_level:
            raw *= .25
        self.power = .52*self.power+.48*raw
        estimate = np.sqrt(self.power)*(1.035+.00013*self.t)
        # Faster release if the current measurement corroborates a fall.
        falling = np.sqrt(raw)*1.06 < .67*self.prev
        goal = np.where(falling, .32*estimate+.68*np.sqrt(raw),estimate)
        goal = np.where(goal>.125, goal, goal*.20)
        self.prev = estimate
        goal = np.clip(goal,0,1)
        low = np.maximum(0,self.last-.20)
        drive = np.clip(goal,low,self.last+.20)
        if drive.sum()>2.6:
            drive = low + (drive-low)*(2.6-low.sum())/(drive-low).sum()
        self.last = drive
        return drive
