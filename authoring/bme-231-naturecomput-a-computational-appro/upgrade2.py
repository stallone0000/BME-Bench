from pathlib import Path
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
old=a.parents[1]/'easy-pool'/(a.name+'__round-1')
p=(old/'tests/phantom.py').read_text()
p=p.replace('def sim_conditioning_exact','''def bind(i, free, bound, trapped):
    # Site fractions and bath inventory are expressed per regional site capacity.
    transfer = (1.0-bound-trapped) * free * (-np.expm1(-0.009 * i))
    detach = 0.016 * bound
    lock = 0.009 * bound
    return (free + np.mean(detach-transfer, axis=-1, keepdims=True),
            bound+transfer-detach-lock, trapped+lock)


def check_pools(x,y,d,free,bound,trapped,dose):
    if (min(v.min() for v in (x,y,d,free,bound,trapped,1-bound-trapped)) < -1e-12
            or np.max(np.abs(free+(bound+trapped).mean(-1,keepdims=True)-dose)) > 1e-12
            or np.max(np.abs(x+y+d-1)) > 1e-12):
        raise RuntimeError("Reference pool violation")


def sim_conditioning_exact''')
p=p.replace('    for ep in range(r):','''    free = np.zeros((b,1))
    bound, trapped = np.zeros_like(x), np.zeros_like(x)
    for ep in range(r):
        free += batch['dose'][:,ep,None]''').replace('            e, i, w = ref_advance((e, i, w), pars, net_drive)','''            effective = (pars[0],pars[1]+1.15*(bound+trapped),*pars[2:])
            free,bound,trapped = bind(i,free,bound,trapped)
            e, i, w = ref_advance((e, i, w), effective, net_drive)
            check_pools(xn,yn,dn,free,bound,trapped,batch['dose'][:,:ep+1].sum(1,keepdims=True))''')
p=p.replace('return signal, x, y, d_res, w','return signal, x, y, d_res, w, free, bound, trapped').replace('d_res, w_cond =','d_res, w_cond, free, bound, trapped =')
p=p.replace('    # Reconnection boundary rule','''    free, bound, trapped = [v[:,None,:] for v in (free,bound,trapped)]
    inventory = batch['dose'].sum(1)[:,None,None]
    # Reconnection boundary rule''').replace('        e, i, w = ref_advance((e, i, w), pars, u)','''        effective = (pars[0],pars[1]+1.15*(bound+trapped),*pars[2:])
        free,bound,trapped = bind(i,free,bound,trapped)
        e, i, w = ref_advance((e, i, w), effective, u)
        check_pools(xn,yn,dn,free,bound,trapped,inventory)''')
p=p.replace('q = 0.19','q = 0.115').replace('3, 16, 6, 120','3, 16, 7, 120').replace('0.022 * rng','0.009 * rng').replace('0.24, 0.54','0.08, 0.31')
p=p.replace('    batch = dict(','''    # Matched preparation within each optrode bundle.
    initial,drive,use,recovery = [v[:,np.arange(n)//4*4] for v in (initial,drive,use,recovery)]
    dose = rng.dirichlet([2.,3.,2.],size=b) * setting(.51,.65,.43,.57)[:,None]
    if edge:
        dose[1] = [0.,0.,0.]
        dose[2] = [0.,0.,1.]
    batch = dict(
        dose=dose,''')
p=p.replace('    partner = np.arange(n) ^ 1','''    wiring = rng.random((b,n//4,4)).argsort(axis=-1) + np.arange(0,n,4)[None,:,None]
    raw_sig = raw_sig[np.arange(b)[:,None],wiring.reshape(b,n)]
    partner = np.arange(n) ^ 1''')
(d/'tests/phantom.py').write_text(p)
v=(old/'tests/verify_blind.py').read_text().replace('472931','2537291').replace('715209','7513802').replace('839417','6312509').replace('Blind independent grader','Development grader').replace('Fresh blind hidden seeds (distinct from any public/calibration seeds)','Private development seeds')
(d/'tests/verify_blind.py').write_text(v)
s=(old/'environment/smoke.py').read_text().replace('1,2,1,3,4','1,4,1,3,4').replace('dict(mean','dict(dose=np.array([[.3]]),mean').replace('np.array([[[0.,.04],[.04,0.]]])','np.zeros((b,n,n))')
(d/'environment/smoke.py').write_text(s)
