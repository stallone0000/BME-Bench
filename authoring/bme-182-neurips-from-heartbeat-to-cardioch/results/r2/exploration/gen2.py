from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def old(rel):
    return (a.parents[1]/'easy-pool'/(a.name+'__round-1')/rel).read_text()
s=old('tests/regimes.py')
s=s.replace('and high-load rules','and sensor rules').replace('T=16,','T=20,')
s=s.replace('POOLED_LIMITS =', 'MASTER_SEED = 618433179325\n\nPOOLED_LIMITS =')
s=s.replace('np.random.default_rng(int(cfg["seed"]))','np.random.default_rng([int(cfg["seed"]), MASTER_SEED])')
s=s.replace('        self.x_prev =', '''        # Fixed optical head, static surveyed planar target locations.
        random = self.rng
        alpha, beta = random.uniform(-np.pi, np.pi, (2, 24))
        self.marker = random.uniform(8., 15., (24, 1))*np.column_stack((np.cos(alpha), np.sin(alpha)))
        self.ray = np.column_stack((np.cos(beta), np.sin(beta)))
        self.pitch = random.uniform(.67, 1.08, 24)
        self.index = np.zeros(self.B, dtype=int)
        self.echo = random.uniform(.48, .84, 12)
        self.tap = random.integers(9, 24, 12)
        self.x_prev =''')
s=s.replace('        c = a[:, None] * self.c_prev', '''        unlock = (self.rng.random(B) < cfg['p_unlock']) | (tick == 0)
        last = self.index.copy()
        self.index[unlock] = self.rng.integers(-3, 4, unlock.sum())
        theta = np.pi*self.index/12
        cs, sn = np.cos(theta), np.sin(theta)
        rot = np.zeros((B, 3, 3))
        rot[:, 0, 0] = rot[:, 1, 1] = cs
        rot[:, 0, 1] = -sn
        rot[:, 1, 0] = sn
        rot[:, 2, 2] = 1.
        # Eccentric cable strain impulse in fixed coordinates.
        impulse = 1.85*np.column_stack((cs-np.cos(np.pi*last/12),
                                        sn-np.sin(np.pi*last/12), np.zeros(B)))
        c = impulse + a[:, None] * self.c_prev''')
s=s.replace('''        x_obs4 = x[:, :4, :] + np.einsum("bij,bj->bi", self.response, c).reshape(B, 4, 5)
        f_obs = (rm.H @ x_obs4.swapaxes(-1, -2)) * rm.SCALE[:4]''','''        contact_basis = rm.basis(rm.ANGLE[None, :] + theta[:, None])
        local = np.einsum("bji,bj->bi", rot, c)
        artifact = np.einsum("bij,bj->bi", self.response, local).reshape(B, 4, 5)
        f_obs = (contact_basis @ x[:, :4].transpose(0, 2, 1)
                 + rm.H @ artifact.transpose(0, 2, 1))*rm.SCALE[:4]''')
s=s.replace('            tick=np.array', '''            echo=self.echo.copy(),
            tap=self.tap.astype(float),
            tick=np.array''')
s=s.replace('        # Baseline variation','''        delayed = (np.arange(600)-self.tap[:, None]) % 600
        trace = (trace + self.echo[:, None]*trace[:, np.arange(12)[:, None], delayed])/(1+self.echo[:, None])

        # Baseline variation''')
s=s.replace('        study_mut = dict(','''        # In-plane interferometer only fires during a clutch event.
        motion = self.marker @ (rot[:, :2, :2]-np.eye(2)).transpose(0, 2, 1) + u[:, None, :2]
        length = (self.ray*motion).sum(-1) + self.rng.normal(0., .048, (B, 24))
        fringe = (length + .5*self.pitch) % self.pitch - .5*self.pitch
        spurious = self.rng.random((B, 24)) < .085
        fringe[spurious] = (self.rng.uniform(-.5, .5, (B, 24))*self.pitch)[spurious]
        fringe[~unlock] = np.nan

        study_mut = dict(
            marker=self.marker.copy(), ray=self.ray.copy(), pitch=self.pitch.copy(),
            fringe=fringe, unlocked=unlock.astype(float),''')
s=s.replace('        ideal = rm.tracks(x, phase_true, study_mut)', '''        registered = dict(study_mut, vertex=vertex//24*24+(vertex+self.index[:, None])%24)
        ideal = rm.tracks(x, phase_true, registered)''')
s=s.replace('            x=x,','            x=x, index=self.index.copy(), u=u, c=c,')
s=s.replace('def is_high_electrical_load(cfg):','''for cfg, rate in zip(GRADED_REGIMES + STRESS_RUNS, (.22, .38, .27, .33, .30, .45, .55, .65)):
    cfg['p_unlock'] = rate


def is_high_electrical_load(cfg):''')
(t/'tests/regimes.py').write_text(s)
s=old('environment/smoke.py')
s=s.replace('cal = dict(', 'cal = dict(echo=np.full(12, .5), tap=np.full(12, 12.),\n           ')
s=s.replace('s = dict(**cal,', '''az = np.arange(24)*2*np.pi/24
xy = np.column_stack([np.cos(az), np.sin(az)])
s = dict(**cal, marker=9*xy, ray=xy, pitch=np.ones(24),
         fringe=np.zeros((b,24)), unlocked=np.ones(b),''')
s=s.replace('a, d = measure', '''trace = (trace+.5*np.roll(trace,12,axis=2))/1.5
a, d = measure''')
(t/'environment/smoke.py').write_text(s)
