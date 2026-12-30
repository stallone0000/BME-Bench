"""Independent hidden workload generator and reference atlas calibration."""
import sys
import numpy as np
import torch as th

REF_DIR = "/opt/panel"
def load_reference_model():
    """Load the immutable reference modules and weights from /opt/panel."""
    old_path = list(sys.path)
    old_mods = {k: sys.modules.pop(k) for k in ("engine", "network", "diffusion") if k in sys.modules}
    try:
        sys.path.insert(0, REF_DIR)
        import engine as ref_engine
        return ref_engine.load()
    finally:
        sys.path[:] = old_path
        for k in ("engine", "network", "diffusion"):
            sys.modules.pop(k, None)
        sys.modules.update(old_mods)


def estimate_center(model):
    sd = model.state_dict()
    w1 = sd["encoder.fc1.weight"].detach().cpu().numpy()
    b1 = sd["encoder.fc1.bias"].detach().cpu().numpy()
    rm1 = sd["encoder.bn1.running_mean"].detach().cpu().numpy()
    center, *_ = np.linalg.lstsq(w1, rm1 - b1, rcond=None)
    return center.astype(np.float64)


@th.no_grad()
def reference_atlas(model, clock, start_np, finish_np):
    """Compute exact calibrated float32 atlas matching CONTRACT.md."""
    n_wells = start_np.shape[0]
    start = th.from_numpy(np.ascontiguousarray(start_np, dtype=np.float32)).reshape(3 * n_wells, 24)
    finish = th.from_numpy(np.ascontiguousarray(finish_np, dtype=np.float32)).reshape(3 * n_wells, 24)
    z0 = model.encoder(start)
    z1 = model.encoder(finish)
    w = th.linspace(0.0, 1.0, 11, dtype=th.float32)
    codes = z0[:, None, :] * (1.0 - w[None, :, None]) + z1[:, None, :] * w[None, :, None]

    def wrapped(x, t, **kw):
        return model(x, (t * 40).to(th.int64), **kw)

    x = start.clone()
    for j in range(12):
        tj = th.full((3 * n_wells,), j, dtype=th.int64)
        x = clock.ddim_reverse_sample(
            wrapped,
            x,
            tj,
            clip_denoised=False,
            denoised_fn=None,
            model_kwargs={"z_mod": codes[:, 0, :]},
            eta=0.0,
        )["sample"]

    x_all = x[:, None, :].expand(3 * n_wells, 11, 24).reshape(3 * n_wells * 11, 24).clone()
    z_all = codes.reshape(3 * n_wells * 11, 60)
    for j in range(12, -1, -1):
        tj = th.full((3 * n_wells * 11,), j, dtype=th.int64)
        x_all = clock.ddim_sample(
            wrapped,
            x_all,
            tj,
            clip_denoised=False,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs={"z_mod": z_all},
            eta=0.0,
        )["sample"]

    return x_all.reshape(n_wells, 3, 11, 24).cpu().numpy().astype(np.float64)


def _make_step_matrix(
    p_adv_active=(0.02, 0.58, 0.40),
    p_adv_quiescent=(0.93, 0.06, 0.01),
    p_back_quiescent=0.0,
    v_persist=(0.905, 0.905),
    non_absorbing_end=False,
):
    mat = np.zeros((22, 22), dtype=np.float64)
    for p in range(11):
        for v in (0, 1):
            row = 2 * p + v
            stay_v = v_persist[v]
            v_probs = (stay_v, 1.0 - stay_v) if v == 0 else (1.0 - stay_v, stay_v)
            phase_dist = np.zeros(11, dtype=np.float64)
            if v == 1:
                s0, s1, s2 = p_adv_active
                if p == 10 and non_absorbing_end:
                    phase_dist[10] += 0.65
                    phase_dist[9] += 0.25
                    phase_dist[8] += 0.10
                else:
                    phase_dist[p] += s0
                    phase_dist[min(10, p + 1)] += s1
                    phase_dist[min(10, p + 2)] += s2
            else:
                s0, s1, s2 = p_adv_quiescent
                sb = p_back_quiescent
                rem = 1.0 - sb
                if p == 10 and non_absorbing_end:
                    phase_dist[10] += 0.45
                    phase_dist[9] += 0.35
                    phase_dist[8] += 0.20
                else:
                    phase_dist[max(0, p - 1)] += sb
                    phase_dist[p] += rem * s0
                    phase_dist[min(10, p + 1)] += rem * s1
                    phase_dist[min(10, p + 2)] += rem * s2
            for p2 in range(11):
                if phase_dist[p2] > 0.0:
                    mat[row, 2 * p2] += phase_dist[p2] * v_probs[0]
                    mat[row, 2 * p2 + 1] += phase_dist[p2] * v_probs[1]
            mat[row] /= mat[row].sum()
    return mat


def _sample_anchors(rng, n_wells, center, mode="standard"):
    start = np.empty((n_wells, 3, 24), dtype=np.float32)
    finish = np.empty((n_wells, 3, 24), dtype=np.float32)
    shared_up = np.array([0, 4, 8, 12, 16, 20])
    shared_dn = np.array([2, 6, 10, 14, 18, 22])
    for n in range(n_wells):
        base = center + rng.normal(0.0, 0.20, size=24)
        for c in range(3):
            s = base + rng.normal(0.0, 0.22, size=24)
            f = base + rng.normal(0.0, 0.22, size=24)
            up_idx = np.arange(c * 8, c * 8 + 8)
            dn_idx = np.arange(((c + 1) % 3) * 8, ((c + 1) % 3) * 8 + 8)
            if mode == "collinear":
                amp = 1.18
                s[shared_up] -= 0.72 * amp
                f[shared_up] += 0.88 * amp
                s[shared_dn] += 0.72 * amp
                f[shared_dn] -= 0.62 * amp
                s[up_idx] -= 0.48 * amp
                f[up_idx] += 0.58 * amp
                s[dn_idx] += 0.42 * amp
                f[dn_idx] -= 0.38 * amp
            elif mode == "curved":
                amp = 1.32
                s[up_idx] -= 0.82 * amp
                f[up_idx] += 1.02 * amp
                s[dn_idx] += 0.75 * amp
                f[dn_idx] -= 0.70 * amp
                s[shared_up] -= 0.45
                f[shared_up] += 0.55
            else:
                amp = 1.24
                s[up_idx] -= 0.70 * amp
                f[up_idx] += 0.88 * amp
                s[dn_idx] += 0.65 * amp
                f[dn_idx] -= 0.58 * amp
                s[shared_up] -= 0.45
                f[shared_up] += 0.55
                s[shared_dn] += 0.45
                f[shared_dn] -= 0.40
            start[n, c] = np.clip(s, 0.05, 4.7).astype(np.float32)
            finish[n, c] = np.clip(f, 0.05, 4.7).astype(np.float32)
    return start, finish


AXES=('expression','phase','activity','capture','state')
POOLED_LIMITS=dict.fromkeys(AXES,1.24)
REGIME_LIMITS=dict.fromkeys(AXES,1.30)
SEED=1605589009

def regime_specs():
    return [dict(name=name, family=family, index=i, seed=SEED+109*i)
            for i,(name,family) in enumerate([
                ('switchback','flow'), ('trapped_dye','carryover'),
                ('fast_draw','depletion'), ('late_quench','arrest'),
                ('split_panel','rotating'), ('sparse_meter','integration')])]


def assignments(routing):
    out=[]
    def extend(path):
        if len(path)==len(routing):
            out.append(path)
            return
        for j in np.flatnonzero(routing[len(path)]):
            if j not in path:
                extend(path+[int(j)])
    extend([])
    return np.array(out)


def generate_regime(model,clock,center,spec,n_wells=9,n_visits=8,K=6):
    rng=np.random.default_rng(spec['seed'])
    i=spec['index']
    N,T=n_wells,n_visits
    Q=[8,9,6,7,10,9][i]
    start,finish=_sample_anchors(rng,N,center,['standard','curved','collinear'][i%3])
    atlas=reference_atlas(model,clock,start,finish)
    prior=np.exp(-.5*((np.arange(11)-rng.uniform(.5,4,(N,3,1)))/1.7)**2)
    prior/=prior.sum(-1,keepdims=True)
    prior=(prior[...,None]*np.array([.54,.46])).reshape(N,3,22)
    initial=np.array([.31,.28,.41])
    step=np.empty((T,3,22,22))
    switch=np.empty((T,3,3))
    panel=np.stack([rng.choice(24,K,replace=False) for _ in range(T)])
    gain=rng.uniform(2.6,5.1,(T,K))
    background=rng.uniform(.2,1.7,(T,K))
    mix=np.empty((T,3,3))
    accept=np.empty((T,Q+1,3,8))
    signal=np.empty((T,Q+1,3,3,2,8,2))
    bits=(np.arange(8)[:,None]>>np.arange(2,-1,-1))%2
    for t in range(T):
        late=t>=T//2
        switch[t]=np.roll(np.eye(3),int((i==0 and late) or (i==4 and t%2)),1)*.55+.15
        mix[t]=np.roll(np.array([[.65,.25,.10],[.10,.65,.25],[.25,.10,.65]]),
                       int(late and i in (0,3,4)),axis=0)
        if i==4:
            panel[t]=(np.arange(K)+12*(t%2))%24
        if i in (1,3,5) and t in (2,3,6):
            gain[t]*=.18
        for c in range(3):
            step[t,c]=_make_step_matrix(
                v_persist=(.57+.08*((c+t)%3),.8 if i!=3 or not late else .4),
                p_adv_active=(.04,.24,.72) if (c+t)%2 else (.15,.65,.20),
                p_back_quiescent=.13 if late else .02,non_absorbing_end=True)
            # End-stage lineages have lower re-entry and persistence.
            step[t,c,14:,1::2]*=.4
            step[t,c]/=step[t,c].sum(-1,keepdims=True)
        for r in range(Q+1):
            for m in range(3):
                odds=np.array([.29,.76,4.8])
                odds=np.roll(odds,(m+1+int(late))%3)*(1.6 if i==2 else 1.)*(1-.68*r/Q)
                accept[t,r,m]=np.prod(odds**bits,1)*np.exp(-.2*bits.sum(1)**2)
                for j in range(3):
                    for h in range(2):
                        signal[t,r,m,j,h,:,0]=1.3+(90-34*r/Q)*(bits@mix[t,j])+h*(43 if i==1 else 17)
                        signal[t,r,m,j,h,:,1]=1.1+51*(bits@mix[t,m])+h*24+24*(m!=j)+9*r/Q
    meter=np.full((N,T),-1,dtype=np.int64)
    pulse=np.empty((N,T,2),dtype=np.int64)
    y=np.empty((N,T,K),dtype=np.int64)
    for n in range(N):
        s=np.array([rng.choice(22,p=p) for p in prior[n]])
        m=rng.choice(3,p=initial)
        r=0
        for t in range(T):
            rows=step[t,np.arange(3),s]
            prob=rows.reshape(3,11,2).sum(1)
            pk=accept[t,r,m]*np.prod(prob[np.arange(3),bits],1)*(r+bits.sum(1)<=Q)
            k=rng.choice(8,p=pk/pk.sum())
            j=rng.choice(3,p=switch[t,m])
            pulse[n,t]=rng.poisson(signal[t,r,m,j,s[m]%2,k])
            for c,flag in enumerate(bits[k]):
                row=rows[c,flag::2]
                s[c]=2*rng.choice(11,p=row/row.sum())+flag
            m=j
            r+=bits[k].sum()
            if t==T-1 or (i!=5 and t==(n+i)%max(1,T-1)):
                meter[n,t]=r
            x=np.expm1(atlas[n,np.arange(3),s//2][:,panel[t]])
            y[n,t]=rng.poisson(background[t]+gain[t]*(mix[t,m]@x))
    # One-to-one barcode ambiguity during a reader handover.
    window=np.zeros(T,dtype=np.int64)
    lo=min(i%3,T-1)
    window[lo:min(T,lo+2+i%4)]=1
    order=rng.permutation(N)
    routing=np.zeros((N,N))
    for d in range(min(3,N)):
        routing[np.arange(N),np.roll(order,d)]=rng.uniform(.4,1.5,N)
    options=assignments(routing)
    weights=np.prod(routing[np.arange(N),options],1)
    ix=options[rng.choice(len(weights),p=weights/weights.sum())]
    observed=pulse.copy()
    observed[ix[:,None],np.where(window)[0]]=pulse[:,window>0]
    pulse=observed
    return dict(window=window,routing=routing,start=start,finish=finish,prior=prior,initial=initial,step=step,
                switch=switch,mix=mix,panel=panel,gain=gain,background=background,
                y=y,accept=accept,signal=signal,pulse=pulse,meter=meter),atlas


def generate_edge_cases(model,clock,center):
    cases=[]
    for i,(name,N,T,K) in enumerate([('edge_min_dims',1,1,1),
            ('edge_full_panel',2,2,24),('edge_determinism',3,3,4)]):
        b,x=generate_regime(model,clock,center,regime_specs()[i],N,T,K)
        if i==0:
            b['y'][:]=0
            b['meter'][:]=0
        cases.append((name,b,x))
    return cases
