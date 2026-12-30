from pathlib import Path
root=Path(__file__).resolve().parents[1]
task=root.parents[1]/'tasks'/root.name
orig=root.parents[1]/'easy-pool'/(root.name+'__round-1')
s=(orig/'tests/verify.py').read_text()
s=s.replace('Independent blind hidden verifier','Hidden verifier').replace('def generate_workload(cfg):','DRAW_SEED = 818231\n\n\ndef generate_workload(cfg):')
s=s.replace('    e = rng.standard_normal((N, D))','''    # Calibrated common-mode pickup. A pulse train tied to the command
    # clock enters the chain through four reproducible filter responses.
    drive = rng.standard_normal((R, J, 4, D)) * 0.48
    pickup = np.zeros((R, 4, C, T))
    for r in range(R):
        memory = np.zeros((4,D))
        for j in range(J):
            st = 40 + j*isi
            raw = polarity[r,j]*drive[r,j]
            pickup[r,:,:,st:st+200] += ((raw-depth*memory) @ h.reshape(D,-1)).reshape(4,C,200)
            memory = decay*memory + raw
        pickup[r] *= gain[r,:,None]
    mixing = rng.normal(size=(R,4))
    mixing *= 1.8 / np.linalg.norm(mixing,axis=1,keepdims=True)
    # A controller bank handoff is most likely when the order reverses.
    order = PAIR_Z < PAIR_F
    handoff = order[:,None] != order
    flip = np.where(handoff, rng.uniform(.78,.96,(5,1,1)), rng.uniform(.05,.22,(5,1,1)))
    sigma = 1.55
    rng = np.random.default_rng([DRAW_SEED, cfg["seed"]])
    common = rng.normal(size=(N,4))
    e = rng.standard_normal((N, D))''')
s=s.replace('    a = math.sqrt(1.0 - scatter ** 2)','''    phase = np.ones((R,N))
    for r in range(1,R):
        p_flip = flip[r-1,S[:,r-1],S[:,r]]
        phase[r] = phase[r-1] * np.where(rng.random(N)<p_flip,-1.,1.)
    diode = phase + mixing @ common.T + sigma*rng.normal(size=(R,N))
    a = math.sqrt(1.0 - scatter ** 2)''')
s=s.replace('v = x * polarity','v = x * phase[r,:,None,None] * polarity')
s=s.replace('        eta = rng.standard_normal','''        sig += (common @ pickup[r].reshape(4,-1)).reshape(N,C,T)
        eta = rng.standard_normal''')
s=s.replace('        "seen": 6,','''        "flip": flip, "diode": diode, "sigma": sigma, "pickup": pickup, "mixing": mixing,
        "seen": 6,''')
s=s.replace('truth = {"e": e','truth = {"phase":phase, "e": e')
s=s.replace('        gain_tail = p6["gain"][4:].copy()', '        gain_tail = p6["gain"][4:].copy()\n        diode_tail = p6["diode"][4:].copy()')
s=s.replace('        p6["gain"][4:] = 0.0','        p6["gain"][4:] = 0.0\n        p6["diode"][4:] = 0.0').replace('            p6["gain"][4:] = 0.0\n        p6["diode"]','            p6["gain"][4:] = 0.0\n            p6["diode"]')
s=s.replace('        p6["gain"][4:] = gain_tail','        p6["gain"][4:] = gain_tail\n        p6["diode"][4:] = diode_tail')
s=s.replace('    return cfgs','''    for k,cfg in enumerate(cfgs):
        cfg["h_amp"] *= [1.25,1.35,1.28,1.29,1.26,1.31][k]
        cfg["att_amp"] *= [1.06,1.08,1.07,1.07,1.04,1.09][k]
    return cfgs''')
s=s.replace('np.einsum("nd,dct->nct", d_eff[:, j], h)','(d_eff[:,j] @ h.reshape(D,-1)).reshape(N,C,200)').replace('np.einsum("nk,kct->nct", eta, nuisance[r])','(eta @ nuisance[r].reshape(K,-1)).reshape(N,C,T)').replace('np.einsum("ntc,dc->ndt", z_all, L_cov)','(z_all @ L_cov.T).transpose(0,2,1)')
s=s.replace('check_consistency=(ci in check_chunk_ids)','check_consistency=True').replace('        n_chunks = (N * 6 + 95) // 96\n        check_chunk_ids = {0, n_chunks // 2, n_chunks - 1}\n','')
s=s.replace('        regime_metrics.append(metrics)','        print(fam, metrics, flush=True)\n        regime_metrics.append(metrics)')
(task/'tests/verify.py').write_text(s)
