from pathlib import Path
p=Path('tests/generator.py')
s=p.read_text()
i=s.index('def generate_subject(')
s=s[:i]+'''def vigilance(rng, activity):
    # Alternating bouts with variable lengths and no observed boundaries.
    # The shared network can be rotated or reversed between subjects.
    n = len(activity)
    axis = np.roll(np.array([1.,1.,1.,-1.,-1.,-1.]), rng.integers(6))
    axis *= rng.uniform(.78, 1.22, 6)
    state = np.empty(n)
    for run in np.split(state, 3):
        low = max(2, len(run)//8)
        high = max(low, len(run)//4)
        for _ in range(100):
            value = rng.choice([-1, 1])
            start = 0
            while start < len(run):
                stop = start + rng.integers(low, high + 1)
                run[start:stop] = value
                start, value = stop, -value
            if abs(run.mean()) <= .21:
                break
    magnitude = rng.uniform(.126,.167)
    strength = magnitude*state + rng.normal(0, .079, n)
    env = np.array([1.,1.,.93,.72,.38,.11,0.,0.,0.,0.])
    marker = strength[:,None,None]*axis[None,:,None]*env
    A = np.clip(activity + marker, -2., 2.).astype(np.float32)
    vascular = rng.uniform(.44,.54)*state
    return A, vascular


def recorder(rng, n):
    # Unlogged changes in the spectral contrast scale, independent of physiology.
    low = rng.uniform(.43,.63)
    for _ in range(100):
        changes = rng.random(n) < rng.uniform(.16,.41)
        mode = (rng.integers(2) + changes.cumsum()) % 2
        if .30 <= mode.mean() <= .70:
            break
    return np.where(mode,low,1.) * rng.uniform(.956,1.044,n)


'''+s[i:]
s=s.replace('    spectra_f32 =','    A_f32, vascular = vigilance(rng, A_f32)\n    spectra_f32 =')
s=s.replace('power[s_idx:e_idx] = P_run','power[s_idx:e_idx] = P_run * recorder(rng,n_per_run)[:,None,None,None]')
s=s.replace('D = gain[:, None]', 'D = ((1. + vascular)*gain)[:, None]')
s=s.replace('    max_c =','    np.testing.assert_allclose(C.sum(1), D.sum(1), atol=1e-12, rtol=1e-12)\n    max_c =')
s=s.replace('20260711','75239881')
# Keep coverage changes from dominating severity differences.
s=s.replace('base_noise_std=0.125','base_noise_std=0.112').replace('base_noise_std=0.115,\n        hetero_ratio=2.5','base_noise_std=0.109,\n        hetero_ratio=2.5')
s=s.replace('interf_amp=3.8','interf_amp=3.25').replace('interf_burst_mult=4.5','interf_burst_mult=3.9')
s=s.replace('base_noise_std=0.115,','base_noise_std=0.128,').replace('base_noise_std=0.118','base_noise_std=0.126')
s=s.replace('base_noise_std=0.102','base_noise_std=0.108')
p.write_text(s)
