from pathlib import Path
p=Path('regimes.py')
src=p.read_text()
src=src[:src.index('def sample_ar1')]+src[src.index('def sample_record'):]
src=src.replace('def sample_record(rng, spec, alphas_cumprod, t_idx, P=30):','def sample_record(rng, spec, process, t_idx, P=30):')
src=src[:src.index('    L_prior =')]+'''    # The same neural and artifact coordinates drive both measurement paths.
    import torch
    polarity = np.zeros(P, int)
    states = np.empty((P,16))
    age = 0
    for p in range(P):
        if p == 0:
            polarity[p] = rng.choice(2,p=spec["relay"][a[p],b[p]])
        else:
            polarity[p] = polarity[p-1]
            if rb[p-1]==1 and rng.random()<spec["flip"][a[p-1],b[p-1],b[p]]:
                polarity[p] ^= 1
        innovation = rng.normal(size=16)
        if p==0 or min(ra[p-1],rb[p-1])==1:
            states[p] = innovation
            age = 0
        else:
            T = spec["drift"][a[p],b[p],age]
            states[p] = T @ states[p-1] + np.linalg.cholesky(np.eye(16)-T@T.T) @ innovation
            age += 1
    s = (np.linalg.cholesky(prior)[a] @ states[:,:12,None])[...,0]
    z = np.einsum("ckd,pd->pck", B, s)
    Y = z @ basis
    eps_true = rng.normal(size=z.shape)
    x = process.q_sample(torch.from_numpy(z[None]),torch.tensor([int(t_idx)]),
                         torch.from_numpy(eps_true[None]))[0].numpy()
    noise = rng.standard_normal((P,V,C,200))*sigma[None,:,:,None]
    noise[...,1:] *= np.sqrt(1-rho**2)[...,None]
    for i in range(1,200):
        noise[...,i] += rho*noise[...,i-1]
'''+src[src.index('    views = np.zeros'):]
src=src.replace('u = rng.normal(size=R)','u = states[p,12:]')
src=src[:src.index('            noise_term =')]+'''            raw = (1-2*polarity[p])*sig_term + art_term + noise[p,v]
'''+src[src.index('            valid = masks'):]
src=src.replace('    B = make_zero_sum_B', '''    from model import PCAEmbedder
    # Independent calibration bank of 8 nonoverlapping seconds.
    bank = (rng.normal(size=(64,K)) @ basis).reshape(8,8,200).transpose(1,0,2).reshape(8,-1)
    _, cal, _ = PCAEmbedder(200,512,K).pca_encoder(bank)
    basis = cal.components_.copy()
    B = make_zero_sum_B''')
src=src.replace('    return spec, t_idx','''    # Prolonged activity and intermittent amplifier outages.
    long = np.array([.012,.023,.065,.26,.64])
    spec["duration"] = .19*spec["duration"]+.81*long
    masks[3] = False
    pattern[:] = rng.integers(0,3,size=P)
    for i in range(int(rng.integers(1,5)),P,6):
        pattern[i:i+2] = 3
    # Rotation in standardized burst/motion coordinates. Each new age
    # has different damping, coupling and phase advance.
    A = rng.normal(size=(4,4,4,16,16))
    rot = np.linalg.qr(A)[0]
    decay = rng.uniform(.987,.998,size=(4,4,4,1,16))
    spec["drift"] = rot*decay
    f = rng.uniform(.02,.12,(4,4,4))
    spec["flip"] = np.where(rng.random((4,4,4))<.35,1-f,f)
    e = rng.uniform(.15,.85,(4,4))
    spec["relay"] = np.stack([e,1-e],axis=2)
    return spec, t_idx + 36''')
src=src.replace('    noise = float(np.mean((eps - truth["eps_true"]) ** 2))','    gap = float(np.mean((W[spec["pattern"]==3] - W_true[spec["pattern"]==3]) ** 2))')
src=src.replace('"noise":', '"gap":').replace('"gap": noise,','"gap": gap,')
p.write_text(src)
p=Path('run_verifier.py')
src=p.read_text().replace('RECORDS_PER_REGIME = 48','RECORDS_PER_REGIME = 20').replace('71810000 + r * 1009','int(os.environ.get("SUITE_SEED",32792411)) + r * 1009')
src=src.replace('alphas_cumprod, ', 'process, ').replace('    alphas_cumprod = process.alphas_cumprod\n','').replace('float(alphas_cumprod[','float(process.alphas_cumprod[')
src=src.replace('576_records','240_records').replace('48/48 ok','20/20 ok').replace('48 Records (576 total)','20 Records (240 total)').replace('{7, 31}','{4, 15}').replace('"noise"','"gap"')
p.write_text(src)
