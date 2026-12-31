from pathlib import Path
import sys
base=Path(sys.argv[1])/'tests/phantom.py'
s=base.read_text().replace('88421037','63819527')
s=s.replace('        self.ms1 =', '''        # Centroid bias of an anisotropic insert with respect to its
        # mechanical mount. Its quadrupole rotates with the insert axis.
        phi = rng.uniform(0, 2*math.pi, 2)
        self.bias = np.stack((np.cos(phi), np.sin(phi)), 1) * rng.uniform(1.35, 1.95, (2,1))

        self.ms1 =''').replace('        out = np.column_stack([cx, cy,', '''        bx, by = self.bias[(side > 0).astype(int)].T
        ecc = (s1-s2)/(s1+s2)
        u2, v2 = np.cos(2*th), np.sin(2*th)
        cx += 2*ecc*(bx*u2 + by*v2)
        cy += 2*ecc*(bx*v2 - by*u2)
        out = np.column_stack([cx, cy,''')
s='\n'.join(l for l in s.split('\n') if ' g_range = ' not in l)
s=s[:s.index('        rad = rng.uniform(*shift_range)')]+'''        # Interleaved trajectories, anonymized and randomly permuted.
        mode = (rng.permutation(64) < rng.integers(24,41)).astype(int)
        direction = np.array([ang, ang+math.pi+rng.uniform(-.58,.58)])
        rad = rng.uniform(*shift_range, size=2)
        dx_pkt = (rad*np.cos(direction))[mode,None]
        dy_pkt = (rad*np.sin(direction))[mode,None]
        stroke = direction + rng.uniform(.82,2.32,2)
        half = rng.uniform(2.5,3.75,2)
        motion = np.column_stack([half*np.cos(stroke), half*np.sin(stroke)])[mode]
        gains = rng.permutation([rng.uniform(.7,.86),rng.uniform(1.14,1.30)])
        g = gains[mode,None,None]
        b = b_signs[pkt_idx] * rng.uniform(*b_mag_range,size=2)[mode,None,None]
        # Trigger jitter common to all current inserts of one study.
        drift = rng.normal(0,.82,(64,1,2))
''' +s[s.index('        p_reports = sample_reports'):]
s=s.replace(' + dx_pkt + rng',' + dx_pkt + drift[...,0] + rng').replace(' + dy_pkt + rng',' + dy_pkt + drift[...,1] + rng')
s=s.replace('        img_T = p_T.sum(axis=1)','''        # Two registered log frames averaged by the reconstruction.
        # Scale to the same physical insert strength as the sharp target.
        t_p[...,5] *= np.minimum(1.,27.5/np.maximum(masses,1e-12)) * cur_mask
        img_T = np.zeros_like(img_R)
        for sign in (-1,1):
            pulse = t_p.copy()
            pulse[...,:2] += sign*motion[:,None]
            img_T += .5 * render_gaussians_batch(pulse).sum(axis=1)''')
s=s.replace(' + clutter',' + 1.25 * clutter')
Path(sys.argv[2],'tests/phantom.py').write_text(s)
