from pathlib import Path
p=Path('workloads.py')
s=p.read_text().replace('def _gen_vibration(', 'def _drive(')
i=s.index('    u0:',s.index('def _drive'))
j=s.index('    f0:',i)
s=s[:i]+s[j:]
s=s.replace('    beta_init: float,','    secondary: bool,')
i=s.index('    # Instantaneous direction')
j=s.index('    # Second harmonic',i)
s=s[:i]+s[j:]
i=s.index('    return scalar_vib')
j=s.index('def _gen_impacts',i)
s=s[:i]+'''    return scalar_vib * (rng.uniform(.72, 1.) if secondary else 1.)


def _gen_vibration(rng, t, fs, u0, e1, e2, f0, phi_mov, beta_init, spec, seating):
    """Two compliant shear modes of a moving contact patch."""
    turns = rng.uniform(*spec.vib_regrip_swing_deg, 2) * rng.choice([-1,1],2)
    change = np.zeros_like(t)
    for center, swing in zip((rng.uniform(4,9), rng.uniform(12,17)), turns):
        width = rng.uniform(*spec.vib_regrip_tau_range)
        change += .5 * swing * (1+np.tanh((t-center)/width))
    az = beta_init + np.radians(change + 15*_smooth_wave(rng,t,.06,.2))
    tilt = np.radians(seating + rng.uniform(-2,2) + 4*_smooth_wave(rng,t,.05,.24))
    radial = np.cos(az)[:,None]*e1 + np.sin(az)[:,None]*e2
    along = np.cos(tilt)[:,None]*radial - np.sin(tilt)[:,None]*u0
    across = np.cross(u0, radial)
    twist = rng.uniform(0, 2*np.pi) + np.radians(.45*change + 25*_smooth_wave(rng,t,.06,.25))
    skew = rng.uniform(-15,15) + 9*_smooth_wave(rng,t,.04,.23)
    out = np.zeros_like(along)
    for k, angle in enumerate([twist, twist + np.radians(90 + skew)]):
        direction = np.cos(angle)[:,None]*along + np.sin(angle)[:,None]*across
        drive = _drive(rng,t,fs,f0,phi_mov,k,spec)
        out += drive[:,None]*direction
    return out


'''+s[j:]
s=s.replace('    seed = spec.seed_base','    seed = 279200000 + spec.seed_base')
s=s.replace('    base_beta =','    seating = rng.uniform(24, 37)\n    base_beta =')
s=s.replace('beta_inits[slot], spec)', 'beta_inits[slot], spec, seating)').replace('6.28)), REGIMES[0])','6.28)), REGIMES[0], 30.)')
s=s.replace('        raw_tf, _ = generate_triplet(0, 900 + fs, fs)\n','')
p.write_text(s)
p=Path('verify.py')
s=p.read_text().replace('        self.sum_A =', '        self.sum_D = 0.0\n        self.sum_A =')
s=s.replace('            self.sum_A +=', '''            # Component orthogonal to the instantaneous target. Cross product
            # weights phase errors at high signal levels most heavily.
            cross = np.cross(wx[a_mask], wy[a_mask])
            self.sum_D += float(np.sum(np.mean(np.linalg.norm(cross,axis=-1),axis=1)/rx[a_mask]))
            self.sum_A +=''')
s=s.replace('            "A": self.sum_A','            "D": self.sum_D / self.cnt_A if self.cnt_A else float("inf"),\n            "A": self.sum_A').replace('return {"E": self.cnt_E,','return {"D": self.cnt_A, "E": self.cnt_E,').replace('        out.sum_A +=','        out.sum_D += a.sum_D\n        out.sum_A +=')
s=s.replace('"A", "C", "P"', '"A", "C", "P", "D"').replace('{"E": 0.', '{"D": 0.1, "E": 0.').replace('pooled 25 limits','pooled 30 limits')
s=s.replace('TRIPLETS_PER_REGIME = 256','TRIPLETS_PER_REGIME = 384').replace('4x256','4x384').replace('4 regimes x 256 triplets (128@100Hz, 128@200Hz)','4 regimes x 384 triplets (192 at each rate)')
p.write_text(s)
