from pathlib import Path
p=Path("tests/verify_worker.py")
s=Path("../../easy-pool/"+Path.cwd().name+"__round-0/tests/verify_worker.py").read_text()
def replace(a,b,t):
    global s
    i=s.index(a)
    s=s[:i]+t+'\n\n'+s[s.index(b,i):]
replace("CAPS_POOLED","A_STAB",'''SEED = 913017
CAPS = np.ones((5,5))''')
s=s.replace("GENES_PER_REGIME = 128","GENES_PER_REGIME = 256\nWAVES = 6")
replace("# Twelve distinct","_ALLOC_CACHE",'''REGIMES = [
    _rc(n=3, sigma=.066, rho_cov=.50, burst=.12, hmm_mode='sticky',
        retention=.62, scatter=.36, shift=.31, smooth=4.0),
    _rc(n=4, sigma=.060, rho_cov=.83, burst=.22, hmm_mode='cyclic_drift',
        retention=.73, scatter=.43, shift=.37, smooth=7.0, dir_aligned=True,
        dir_mixed_sign=True, motif_mode='dense', cov_hetero=True),
    _rc(n=3, sigma=.055, rho_cov=.67, burst=.15, hmm_mode='block_zero',
        retention=.56, scatter=.28, shift=.28, smooth=5.0, motif_mode='isolated',
        dropout_obs=.31, dropout_eval=.22, rho_tf=.57, cov_hetero=True),
    _rc(n=4, sigma=.072, rho_cov=.72, burst=.19, hmm_mode='nonstationary',
        retention=.69, scatter=.32, shift=.43, smooth=8.0, motif_mode='block',
        dir_aligned=True, dir_mixed_sign=True, dropout_obs=.17, b_shift=.05)
]
PANELS = [(6,2),(7,2),(8,2),(6,3),(9,2),(7,2),(5,2),(8,2)]''')
replace('def make_paired_profiles','def make_hmm','')
replace('    z_star = Z[','def validate_z', '''    truths = Z[rng.choice(len(Z), 2, p=probs)].copy()
    # Conditional accessibility model. Isolated nodes retain residual variability.
    load = motif.T.copy()
    load /= np.maximum(1e-12, np.linalg.norm(load, axis=0))
    scatter = rng.uniform(.8, 1.2, r) * cfg.get("scatter", .4)
    scatter[~load.any(0)] = 1.
    case.update(load=load, scatter=scatter)
    return case, truths


def stream(rng, cfg):
    base, truth = generate_gene(rng, cfg)
    t, r = base['load'].shape
    def profiles(count, dropout):
        rho = cfg.get('rho_tf', .3)
        tf = rng.normal(size=(count,t))*np.sqrt(1-rho) + rng.normal(size=(count,1))*np.sqrt(rho)
        re = tf @ base['load'] + rng.normal(size=(count,r))*base['scatter']
        re[rng.random(re.shape) < dropout] = 0.
        return np.hstack((tf,re))
    tank = outlet = 0.
    lane = sign = None
    state = {}
    for epoch in range(WAVES):
        source = epoch % 2
        n = cfg['n'] if epoch else cfg.get('prime',cfg['n'])
        start, chain = make_hmm(rng,n+1,cfg.get('hmm_mode','sticky'))
        retain = np.clip(cfg.get('retention',.6)+rng.uniform(-.14,.14,(n,2)),.05,.95)
        keep = rng.uniform(.75,.99,n)
        shift = cfg.get('shift',.35) * rng.normal(size=(n,3))
        panel = profiles(3*n, cfg.get('dropout_obs',.11))
        tf = panel[:,:t].reshape(n,3,t).copy()
        re = np.empty((n,3,r))
        means = [forward_np(base['w']+base['direction']*z, base['b'], base['v'],
                            base['c'],base['u'],base['h'],panel).reshape(n,3) for z in truth]
        cov = make_cov(rng,n,cfg['sigma'],cfg.get('rho_cov',.4),cfg.get('cov_hetero',False))
        burst = cfg.get('burst',.15)
        y = np.empty((n,3))
        for g,(a,b) in enumerate(retain):
            # Serial mixing with unit mass in each compartment.
            tank = a*tank+(1-a)*source
            outlet = b*outlet+(1-b)*tank
            old = lane
            lane = rng.choice(6,p=start if old is None else chain[g,old])
            if lane != old:
                sign = rng.choice([-1,1])
            elif rng.random() >= keep[g]:
                sign *= -1
            re[g,PERMS[lane]] = panel[3*g:3*g+3,t:]
            noise = np.linalg.cholesky(cov[g]) @ rng.normal(size=3)
            y[g] = ((1-outlet)*means[0][g]+outlet*means[1][g]+sign*shift[g]
                    + noise*(4 if rng.random()<burst else 1))
        query = profiles(4,cfg['dropout_eval'])
        probes = profiles(20,cfg['dropout_eval'])
        yield dict(base,tf=tf,re=re,y=y,cov=cov,burst=np.array(burst),start=start,
                   bridge=chain[0],move=chain[1:],query=query,source=source,epoch=epoch,
                   keep=keep,shift=shift,retain=retain,state=state), truth[source], probes


def snapshot_case(case):
    return {k:(v.shape,v.dtype,v.tobytes()) if isinstance(v,np.ndarray) else v
            for k,v in case.items() if k!='state'}


def check_unmodified(case, snap):
    if 'state' not in case or snap != snapshot_case(case):
        return 'mutated input'
    return None''')
s=s.replace('chk_case, _ = generate_gene(rng_chk,','chk_case, _, _ = next(stream(rng_chk,').replace('hmm_mode="sticky"))\n        z_test','hmm_mode="sticky")))\n        z_test')
s=s.replace('case, _ = generate_gene(rng_b, b_cfg)','case, _, _ = next(stream(rng_b, b_cfg))').replace('transfer.infer(case_b)','transfer.infer(dict(case_b,state={}))').replace('transfer.infer(case_a)','transfer.infer(dict(case_a,state={}))')
replace('    # Families 1..12','    # Family 14', '''    if any(not c["passed"] for c in cases_log):
        return _finalize(cases_log, families_summary, t_start)

    losses = []
    def ceilings(family, values, limits):
        for name, loss, cap in zip(READOUT_NAMES,values,limits):
            margin = 100*(1-loss/cap)
            record(f"{family}_{name}",family,np.isfinite(loss) and loss<=cap,
                   f"{loss:.6f} vs {cap:.6f} ({margin:+.2f}%)",
                   dict(loss=loss,cap=cap,headroom_pct=margin))

    for ri, config in enumerate(REGIMES):
        family = f"regime_{ri+1:02d}"
        sums = np.zeros((2,5))
        peak = 0.
        try:
            for i in range(GENES_PER_REGIME):
                d,k = PANELS[i % len(PANELS)]
                rng = np.random.default_rng([SEED,ri,i])
                for case, target, probes in stream(rng,dict(config,d=d,k=k)):
                    snap = snapshot_case(case)
                    state = case["state"]
                    z, err = validate_z(transfer.infer(case),d,k)
                    if err or check_unmodified(case,snap) or case['state'] is not state:
                        raise ValueError(err or "input mutated")
                    z = z.copy()
                    got, exact = compute_readouts(case,z,probes)
                    ref, _ = compute_readouts(case,target,probes)
                    atlas, _ = compute_readouts(case,np.zeros(d),probes)
                    net = transfer.model(case,z)
                    with torch.no_grad():
                        output = edges.contributions(net, case['query'])
                    error, err = validate_alloc(output,exact,d)
                    if err or check_unmodified(case,snap):
                        raise ValueError(err or "input mutated")
                    peak = max(peak,error)
                    delta = np.array([[np.sum((x-y)**2) for x,y in zip(row,ref)]
                                      for row in (got,atlas)])
                    sums += (case['epoch']+1)*delta/(delta[1]+A_STAB)
            record(f"{family}_stream", family, True,
                   f"{GENES_PER_REGIME*WAVES} releases, max allocation error {peak:.3g}")
            losses.append(np.sqrt(sums[0]/sums[1]))
            ceilings(family,losses[-1],CAPS[ri])
        except Exception as exc:
            record(f"{family}_stream", family, False, f"target {i}: {exc}\\n{traceback.format_exc()}")
    if len(losses)==len(REGIMES):
        ceilings("pooled_sla",np.mean(losses,axis=0),CAPS[-1])
    else:
        record("incomplete","pooled_sla",False,"incomplete evaluation")''')
s=s.replace('    # Family 14:', '    #')
p.write_text(s)
