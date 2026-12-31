from pathlib import Path
p=Path("tests/phantom.py")
s=p.read_text().replace("741900","54397832").replace("918273","12248621")
s=s.replace('def generate_stream(rng, spec):','''
def detector(rng, sigma, strength):
    # A camera-specific RGB mixing stage. Row normalization keeps the
    # requested marginal variances. Color noise can add or cancel.
    q = rng.normal(size=(10, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    strength = rng.uniform(.55, 1., (10, 1, 1)) * strength
    mix = np.eye(3) + strength * q[:, :, None] * q[:, None, :]
    return sigma.reshape(10, 3, 1) * mix / np.linalg.norm(mix, axis=2, keepdims=True)


def tracking(rng, count, activity):
    # Local displacements across a color boundary. Brief tracking losses
    # in the preview become sustained jitter during the second exposure.
    cal, meas = np.zeros((2, N_FRAMES, 10, 3))
    for r in rng.choice(8, count, replace=False):
        axis = rng.normal(size=3) + rng.normal() * .72
        axis /= np.linalg.norm(axis)
        hits = rng.choice(N_FRAMES, rng.integers(11, 22), replace=False)
        jump = rng.choice([-1., 1.], len(hits)) * rng.uniform(19, 41, len(hits))
        cal[hits, r] = jump[:, None] * axis
        amp = activity * rng.uniform(3.8, 6.8)
        wave = gen_disturbance_wave(rng, amp, rng.uniform(.24, .68), True)
        meas[:, r] = wave[:, None] * (axis + rng.normal(0., .009, 3))
    return [(a - a.mean(0)).reshape(N_FRAMES, -1) for a in (cal, meas)]


def generate_stream(rng, spec):''')
s=s.replace('    drift_state =', '''    for camera in setups:
        camera["mix"] = detector(rng, camera["sigma"], spec["correlation"])
    drift_state =''').replace('        sig = st["sigma"]','        mix = st["mix"]')
s=s.replace('rng.normal(0.0, 1.0, (N_FRAMES, N_CHANNELS)) * sig[None, :]', 'np.einsum("tri,rji->trj", rng.normal(size=(N_FRAMES, 10, 3)), mix).reshape(N_FRAMES, -1)')
s=s.replace('        L_cal =', '''        count = int(rng.integers(spec["patches"] - 1, spec["patches"] + 1))
        slip_cal, slip_meas = tracking(rng, count, spec["activity"])
        L_cal =''').replace('M_cal = sM_cal @ U_cal[:, 2:].T','M_cal = sM_cal @ U_cal[:, 2:].T + slip_cal').replace('M_meas = sM_meas @ U_meas[:, 2:].T','M_meas = sM_meas @ U_meas[:, 2:].T + slip_meas')
for i,(cor,n,activity) in enumerate([(1.8,5,1),(2.4,6,1),(2.2,6,1.1),(2,5,1),(2.4,6,1),(2.6,6,1.05),(3.5,6,1),(2.5,7,1.3),(2.2,6,1),(2.2,5,1),(2.6,6,1),(3,7,1.15)]):
    k='        "id": "R%02d_'%(i+1)
    s=s.replace(k,f'        "correlation": {cor}, "patches": {n}, "activity": {activity},\n'+k)
s=s.replace('nominal_persistent','persistent_local_jitter')
s=s.replace('    suite = []\n','').replace('        suite.append((spec, streams))\n    return suite','        yield spec, streams')
p.write_text(s)
