from pathlib import Path
old=Path(__file__).parent/'previous/tests'
s=(old/'generator.py').read_text().replace('Independent adversarial hidden workload generator strictly from CONTRACT.md.', 'Mixed-array phantom with local movement calibration and auxiliary pickups.')
s=s[:s.index('REGIME_SPECS')] + '''REGIME_SPECS = []
# Different movement dynamics, contaminating sources and recorder stressors.
for i, name in enumerate(("slip", "ocular", "burst", "memory")):
    REGIME_SPECS.append(dict(
        name=name, kind_counts=(22,21,21), absent_counts=(6,5,5), row_scale=1.12,
        n_switches=(2,3), b_g=(.23,.31), b_a=(.12,.19),
        r_amp=(4.,12.), r_bb=(2.5,7.), tap=(.29,.44) if i==3 else (.10,.34),
        lags=(2,3,4) if i==3 else (1,2,3),
        sigma=[(.050,.075),(.048,.076),(.044,.068),(.043,.067)][i],
        erasure_rate=(.08,.12), fault_rate=(.20,.25) if i==2 else (.12,.17),
        fault_std=(.6,1.8), fault_burst=i in (1,2), interval_drop=i==2,
        psd_mode="broad_neuro", budget=(1140,1260), force_switch_in_window=i in (0,3),
        inertia=[.52,.90,.80,.96][i], motion=[.054,.035,.04,.048][i],
        pickup=[.38,.80,.46,.55][i],
    ))


''' + s[s.index('def _fib_sphere'):]
s=s.replace('np.ndarray, np.ndarray]:\n    for _attempt','np.ndarray, np.ndarray, np.ndarray]:\n    for _attempt')
s=s.replace('        L = np.zeros((C, S), dtype=np.float64)','''        # Magnetic lead Jacobian for translations of the head in helmet coordinates.
        # Scalp electrodes move with the head.
        deriv = np.zeros((3,C,S))
        L = np.zeros((C, S), dtype=np.float64)''')
s=s.replace('        # Clean within-type','''            if kind[c]:
                for scale, sign in ([(1.,1.), (1.16,-1.)] if kind[c]==1 else [(1.,1.)]):
                    d = scale*sen_pos[c]-src_pos
                    h = np.linalg.norm(d,axis=1)[:,None]
                    v = np.cross(sen_ori[c],src_ori)
                    deriv[:,c] += sign*(-v/(h+.16)**3 +
                        3*(v*d).sum(1)[:,None]*d/(h*(h+.16)**4)).T

        # Clean within-type''')
s=s.replace('            L[idx] *= k_scale / rms_row','''            deriv[:,idx] -= deriv[:,idx].mean(axis=1,keepdims=True)
            deriv[:,idx] *= k_scale / rms_row
            L[idx] *= k_scale / rms_row''').replace('            L *= row_scale / global_rms','            L *= row_scale / global_rms\n            deriv *= row_scale / global_rms')
s=s.replace('query, gain, L_auth\n','query, gain, L_auth, deriv\n').replace('query, gain, L = _build','query, gain, L, deriv = _build')
s=s.replace('    M = np.empty_like(Y)','''    rho = spec.get("inertia",.85)
    pose = rng.normal(size=(3,N_BLOCKS))
    for b in range(1,N_BLOCKS):
        pose[:,b] = rho*pose[:,b-1] + np.sqrt(1-rho*rho)*pose[:,b]
    pose = np.clip(pose*spec.get("motion",.04),-.10,.10)
    moving = Y + np.sum((deriv @ J)*np.repeat(pose,16,axis=1)[:,None,:],axis=0)
    # Auxiliary monitors contain an independent transient and band-limited activity.
    aux = np.empty((2,T))
    for u, hi in enumerate((12.,45.)):
        f = np.arange(T)/4
        acoef = rng.normal(size=T)*((f>=1)&(f<=hi))
        wave = idct(acoef,norm="ortho")
        wave /= wave.std()
        tau = (np.arange(T)-rng.integers(40,T-40))/rng.uniform(8.,26.)
        aux[u] = wave + rng.choice([-1,1])*3*np.exp(-tau*tau/2)
        aux[u] /= np.sqrt(np.mean(aux[u]**2))
    M = np.empty_like(Y)''').replace('tap[c]) * Y[c] + tap[c] * Y[c, prev_idx]','tap[c]) * moving[c] + tap[c] * moving[c, prev_idx]')
s=s.replace('    x[~valid] = 0.0','''        width = spec.get("pickup",.5)
        coupling = rng.uniform(-width,width,(C,2))
        x[:,t0:t1] += coupling @ aux[:,t0:t1]
    x[~valid] = 0.0''',1)
s=s.replace('        "x": x.astype','        "jac": deriv, "aux": aux,\n        "x": x.astype').replace('        "x": np.zeros((12','        "jac": np.zeros((3,12,16)), "aux": np.zeros((2,32)),\n        "x": np.zeros((12')
s=s.replace('2026123101','7321702').replace('2026123199','7321799').replace('8 regimes x 10 independent recordings = 80','4 regimes x 16 independent recordings = 64').replace('r_ss.spawn(10)','r_ss.spawn(16)')
Path('tests/generator.py').write_text(s)
s=(old/'verifier.py').read_text().replace('Independent adversarial hidden verifier strictly implementing CONTRACT.md.', 'Private evaluation for moving mixed-array telemetry.')
s=s.replace('"mae_d": 0.060,','"mae_d": 0.060,\n    "mae_base": 0.20,').replace('"mae_d": 0.068,','"mae_d": 0.068,\n    "mae_base": 0.22,')
s=s.replace('    return {\n        "rms_z": rms_z,','''    prefix = words.copy()
    prefix[:,:,2:] = -1
    with torch.no_grad():
        base = rvq_decoder.decode(torch.from_numpy(prefix)).double().numpy()
    i, j = pairs.T
    norms = np.linalg.norm(L[i]-L[j],axis=1,keepdims=True)
    error = L @ base - Y
    mae_base = float(np.mean(np.abs((error[i]-error[j])/norms)))
    return {
        "mae_base": mae_base,
        "rms_z": rms_z,''')
s=s.replace('8 regimes','4 regimes').replace('== 10 and reg_hard','== 16 and reg_hard').replace('/ 8.0 for k in POOLED','/ 4.0 for k in POOLED').replace('== 8 and not early','== 4 and not early').replace('if elapsed_total > 180.0:', 'if elapsed_total > 0.0:')
Path('tests/verifier.py').write_text(s)
