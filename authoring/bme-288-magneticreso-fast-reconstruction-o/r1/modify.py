from pathlib import Path
p=Path('tests/workloads.py')
s=Path('tests/workloads.py').read_text()
s='"""Multichannel GRE with separate receiver pilot and bipolar navigator."""\n'+s[s.index('import numpy'):s.index('# 12 distinct')]
s=s.replace('0.5 * np.arctan2(dy, dx)','0.7 * np.arctan2(dy, dx)') if False else s
# Avoid branch discontinuities in receive phase.
s=s.replace('0.5 * np.arctan2(dy, dx)','np.arctan2(dy, dx)')
s=s.replace('    patch_dropout=False,','''    patch_dropout=False,
    burst=.04, pilot_noise=.027, gain_sd=.24, rho=.56, polarity=1.,
    stratum=0,''')
s=s.replace('    # Alias-free','    # Nonuniform').replace('0.0070, 0.0148, 0.0202, 0.0395','0.0060, 0.0125, 0.0252, 0.0380')
s=s.replace('    nav = np.empty','''    # An eddy-current phase offset plus a ramp in object coordinates.
    def driver():
        level = rng.uniform(-1, 1)
        drift = np.sin(np.linspace(0, 7, N_SHOTS) + rng.uniform(0, 6))
        jumps = rng.uniform(-1, 1, N_SHOTS)
        return .25*level + .75*(jumps if abrupt else drift)
    ramp = polarity * (2.5*driver()[:,None,None] +
                       4*driver()[:,None,None]*x[::2,::2] +
                       4*driver()[:,None,None]*y[::2,::2])
    nav = np.empty''')
s=s.replace('        sig_n = amp[None] * np.exp(1j * phase)','''        phase[1::2] += ramp[l_idx]
        decay = rng.uniform(4, 15, amp.shape)
        sig_n = amp[None] * np.exp(1j * phase - times[:,None,None]*decay)''')
s=s.replace('    # Exact forward','''    # Receive chain drifts after sensitivity mapping. Common mode is tracked.
    def fluctuations(scale):
        slow = np.stack([driver() for _ in range(N_COILS)], axis=1)
        flicker = rng.normal(size=slow.shape)
        raw = scale*(1.6*slow + .45*flicker)
        raw -= raw.mean(axis=1, keepdims=True)
        return raw / np.maximum(1, abs(raw).max(axis=1,keepdims=True)/(2.7*scale))
    gain = np.exp(fluctuations(.46*gain_sd) + 1j*fluctuations(gain_sd))
    assert abs(np.log(gain).mean(1)).max() < 1e-12
    def circular(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    # Independent rapid low-flip pilot with impulsive channel contamination.
    contrast = (.28*x_dil + .75*x_sub)[None]*rng.uniform(.8,1.25,(N_SHOTS,1,1))
    magnetization = contrast * np.exp(1j*rng.uniform(-np.pi,np.pi,contrast.shape))
    pilot = moving[:,:,::2,::2]*gain[:,:,None,None]*magnetization[:,None]
    pilot += pilot_noise*circular(pilot.shape)
    pilot += (rng.random(pilot.shape)<burst)*.32*circular(pilot.shape)
    missing = (rng.random(contrast.shape)<dropout_rate) | (np.max(abs(nav),axis=1)==0)
    pilot *= ~missing[:,None]
    # Two common receiver noise modes. Covariance is in digitizer units.
    modes = np.exp(2j*np.pi*rng.random((N_COILS,2)))
    cov = (1-rho)*np.eye(N_COILS) + rho*(modes @ modes.conj().T)/2
    # Exact forward''')
s=s.replace('mov_l = moving[l_idx].reshape(N_COILS, -1)','mov_l = moving[l_idx].reshape(N_COILS, -1)*gain[l_idx,:,None]')
s=s.replace('y_noisy = y_clean + y_noise','y_noisy = y_clean + np.einsum("ab,bil->ail",np.linalg.cholesky(cov),y_noise)')
s=s.replace('        "nav": nav,','''        "nav": nav,
        "pilot": pilot,
        "cov": cov,''')
s=s.replace('        "F": f_true,','        "F": f_true,\n        "gain": gain,')
s=s.replace('    rng = np.random.default_rng(seed)','''    rng = np.random.default_rng(seed)
    # Balanced sequence prescription within each acquisition family.
    rot_deg *= .90 + .20 * (stratum % 5)/4
    te *= .94 + .12 * ((stratum * 3) % 5)/4
    if stratum % 2:
        phantom_kind = "fine"
        traj_mode = "asym"''')
p.write_text(s)
