"""Independent float32 atlas calibration and float64 exact posterior reference solver."""
import numpy as np
import torch as th
from scipy.special import gammaln

B_BITS = np.array([[(b >> 2) & 1, (b >> 1) & 1, b & 1] for b in range(8)], dtype=np.int64)
B_SUM = B_BITS.sum(axis=1)


def ref_atlas(model, clock, start_np, finish_np):
    """Independent float32 calibration strictly following CONTRACT.md."""
    with th.no_grad():
        start = th.from_numpy(np.asarray(start_np, dtype=np.float32)).flatten(0, 1)
        finish = th.from_numpy(np.asarray(finish_np, dtype=np.float32)).flatten(0, 1)
        z0 = model.encoder(start)
        z1 = model.encoder(finish)
        alpha = th.linspace(0.0, 1.0, 11, dtype=th.float32)[None, :, None]
        codes = z0[:, None, :] * (1.0 - alpha) + z1[:, None, :] * alpha
        B = start.shape[0]
        scaled_model = lambda x, t, **kw: model(x, t * 40, **kw)
        x = start.clone()
        for j in range(12):
            tj = th.full((B,), j, dtype=th.int64)
            x = clock.ddim_reverse_sample(
                scaled_model, x, tj, clip_denoised=False, model_kwargs={"z_mod": codes[:, 0]}
            )["sample"]
        xb = x[:, None, :].expand(B, 11, 24).reshape(B * 11, 24).clone()
        cb = codes.reshape(B * 11, 60)
        for j in range(12, -1, -1):
            tj = th.full((B * 11,), j, dtype=th.int64)
            xb = clock.ddim_sample(
                scaled_model, xb, tj, clip_denoised=False, model_kwargs={"z_mod": cb}, eta=0.0
            )["sample"]
        out = xb.reshape(start_np.shape[0], 3, 11, 24).cpu().numpy().astype(np.float64)
    return out


def outside(local, total):
    """Coefficients of products for all other wells, excluding both used rows."""
    from functools import lru_cache
    N = len(local)
    unit = np.zeros(total+1)
    unit[0] = 1.
    full = (1<<N)-1

    def choices(n,a,b):
        for (i,j),f in local[n].items():
            x,y = 1<<i,1<<j
            if a&x and b&y:
                yield (i,j),f,(a-x,b-y)

    @lru_cache(None)
    def suffix(n,a,b):
        if n==N:
            return unit
        p = np.zeros_like(unit)
        for _,f,dest in choices(n,a,b):
            p += np.convolve(f,suffix(n+1,*dest))[:total+1]
        return p

    answer = []
    prefix = {(full,full):unit}
    for n,table in enumerate(local):
        cavity = {e:np.zeros_like(f) for e,f in table.items()}
        layer = {}
        for (a,b),p in prefix.items():
            for e,f,dest in choices(n,a,b):
                q = suffix(n+1,*dest)
                if not q.any():
                    continue
                layer.setdefault(dest,np.zeros_like(unit))[:] += np.convolve(p,f)[:total+1]
                count = min(len(f),total+1)
                cavity[e][:count] += np.convolve(p,q)[total::-1][:count]
        answer.append(cavity)
        prefix = layer
    suffix.cache_clear()
    return answer


def solve_exact(profiles,batch):
    b = batch
    N,T,K = b['y'].shape
    R = b['accept'].shape[1]
    cut = int(b['cut'][0])
    stages = b['step'][:,:,None]*b['flow']
    # In flow order, each conditional matrix consumes the first index
    # of a rotating triple. Its last index selects the upstream slice.
    def circuit(v,t,transpose):
        i,j,k = b['order'][t]
        axes = [i+2,j+2,k+2]
        v = v.transpose(0,1,*axes)
        for c in ([k,j,i] if transpose else [i,j,k]):
            if transpose:
                # [a,b,c] -> [old_c,a,b], upstream b
                v = (v.transpose(3,0,1,2,4).reshape(22,-1,22)
                     @ stages[t,c].transpose(0,2,1)).reshape(22,R,6,22,22).transpose(1,2,4,3,0)
            else:
                # [a,b,c] -> [b,c,new_a], upstream c
                v = (v.transpose(4,0,1,3,2).reshape(22,-1,22)
                     @ stages[t,c]).reshape(22,R,6,22,22).transpose(1,2,3,0,4)
        return v.transpose(0,1,*(np.argsort(axes)+2))

    flags = np.indices((22,)*3)%2
    pattern = flags[0]*4+flags[1]*2+flags[2]
    residue = np.stack([flags[m]==h for m in range(3) for h in range(2)])
    inv = []
    for t in range(T):
        w = b['accept'][t].copy()
        w *= np.arange(R)[:,None,None]+B_SUM<R
        z = circuit(np.repeat(w[:,:,pattern],2,axis=1),t,True)
        inv.append(1/z[:,::2])

    def calculate(n,save):
        start = np.zeros((R,3,22,22,22))
        start[0] = np.einsum('m,i,j,k->mijk',b['initial'],*b['prior'][n])
        emission = []
        for t in range(T):
            expr = np.expm1(profiles[n])[...,b['panel'][t]]
            mean = np.broadcast_to(b['background'][t],(3,11,11,11,K)).copy()
            for c in range(3):
                shape = [3,1,1,1,K]
                shape[c+1] = 11
                mean += (b['mix'][t,:,c,None,None]*expr[c]*b['gain'][t]).reshape(shape)
            ll = (np.log(mean)*b['y'][n,t]-mean).sum(-1)
            prob = np.exp(ll-ll.max())
            for a in range(1,4):
                prob = prob.repeat(2,axis=a)
            emission.append(prob)

        def operator(t,q):
            counts = b['pulse'][q if b['window'][t] else n,t]
            means = b['signal'][t]
            logp = (counts*np.log(means)-means-gammaln(counts+1.)).sum(-1)
            mx = logp.max()
            rate = np.exp(logp-mx)*b['switch'][t,None,:,:,None,None]
            rate *= b['accept'][t,:,:,None,None,:]
            rates = rate.transpose(0,4,2,1,3).reshape(R,8,3,6)
            valid = b['meter'][n,t]
            def apply(v,transpose):
                if transpose:
                    src = v*emission[t]
                    dst = np.zeros((R,6,22,22,22))
                else:
                    src = circuit(np.repeat(v*inv[t],2,axis=1)*residue,t,False)
                    dst = np.zeros_like(v)
                for h,activity in enumerate(B_BITS):
                    spend = int(B_SUM[h])
                    lo,hi = (0,R-spend) if valid<0 else (valid-spend,valid-spend+1)
                    if lo<0 or hi<=lo:
                        continue
                    ix = tuple(slice(int(s),None,2) for s in activity)
                    old = (slice(lo,hi),slice(None),*ix)
                    new = (slice(lo+spend,hi+spend),slice(None),*ix)
                    mat = rates[lo:hi,h]
                    if transpose:
                        v1 = src[new].reshape(hi-lo,3,-1)
                        dst[old] = (mat.transpose(0,2,1)@v1).reshape(dst[old].shape)
                    else:
                        v1 = src[old].reshape(hi-lo,6,-1)
                        dst[new] = (mat@v1).reshape(dst[new].shape)
                if transpose:
                    v1 = circuit(dst,t,True)*residue
                    return (v1[:,::2]+v1[:,1::2])*inv[t]
                return dst*emission[t]
            return apply,mx

        def segment(reader,right):
            v = np.ones_like(start) if right else start
            score = 0.
            saved = []
            for t in (range(T-1,cut,-1) if right else range(cut+1)):
                op,offset = operator(t,reader)
                after = op(v,right)
                scale = after.max()
                after /= scale
                score += offset+np.log(scale)
                if save:
                    saved.append((t,op,v if right else after))
                v = after
            return v,score,saved

        return [{int(i):segment(i,right) for i in np.flatnonzero(b[key][n])}
                for right,key in enumerate(('routing','reset'))]

    def pairs(n):
        f,g = calculate(n,False)
        score = {}
        for i,(u,l,_) in f.items():
            for j,(v,r,_) in g.items():
                z = np.einsum('rmabc,rmabc->r',u,v)*b['seal'][i,j]
                with np.errstate(divide='ignore'):
                    score[i,j] = np.log(z)+l+r+np.log(b['routing'][n,i]*b['reset'][n,j])
        offset = np.max(list(score.values()))
        return {e:np.exp(x-offset) for e,x in score.items()}

    local = [pairs(n) for n in range(N)]
    weights = outside(local,int(b['balance'][0]))
    P = np.zeros((N,T,3,22))
    H = np.zeros((N,T,3))
    for n in range(N):
        f,g = calculate(n,True)
        # Integrate out the other reader before propagating each half.
        responses = [{k:np.zeros_like(val[0]) for k,val in half.items()} for half in (f,g)]
        offset = max(v[1] for v in f.values())+max(v[1] for v in g.values())
        for (i,j),w in weights[n].items():
            u,l,_ = f[i]
            v,r,_ = g[j]
            w = w*b['routing'][n,i]*b['reset'][n,j]*b['seal'][i,j]*np.exp(l+r-offset)
            responses[0][i] += v*w[:,None,None,None,None]
            responses[1][j] += u*w[:,None,None,None,None]
        for side,half in enumerate((f,g)):
            for key,(entry,_,saved) in half.items():
                v = responses[side][key]
                scale = (entry*v).sum()
                if not scale:
                    continue
                for t,op,a in reversed(saved):
                    if side:
                        v = op(v,False)
                    x = v*a
                    x *= scale/x.sum()
                    H[n,t] += x.sum((0,2,3,4))
                    P[n,t,0] += x.sum((0,1,3,4))
                    P[n,t,1] += x.sum((0,1,2,4))
                    P[n,t,2] += x.sum((0,1,2,3))
                    if not side and t:
                        v = op(v,True)
                    v /= v.max()
        del f,g,responses
    P /= P.sum(-1,keepdims=True)
    H /= H.sum(-1,keepdims=True)
    assert np.isfinite(P).all() and np.isfinite(H).all()
    return P.reshape(N,T,3,11,2),H


def compute_scores(X, P_sub, H_sub, P_ref, H_ref):
    """Exact conditional expected losses per CONTRACT.md."""
    q_sub = P_sub.sum(axis=-1)
    q_ref = P_ref.sum(axis=-1)

    mu_hat = np.einsum("ntcp,ncpg->ntcg", q_sub, X)
    diff2 = (mu_hat[:, :, :, None, :] - X[:, None, :, :, :]) ** 2
    expr = float(np.mean((q_ref[:, :, :, :, None] * diff2).sum(axis=3)))

    F_sub = np.cumsum(q_sub, axis=-1)[..., :10]
    F_ref = np.cumsum(q_ref, axis=-1)[..., :10]
    phase = float(np.mean((F_ref * (F_sub - 1.0) ** 2 + (1.0 - F_ref) * (F_sub ** 2)).sum(axis=-1)))

    a_sub = P_sub[..., 1].sum(axis=-1)
    a_ref = P_ref[..., 1].sum(axis=-1)
    act = float(np.mean(a_ref * (1.0 - a_sub) ** 2 + (1.0 - a_ref) * (a_sub ** 2)))

    cap = float(np.mean((H_ref * (H_sub - 1.0) ** 2 + (1.0 - H_ref) * (H_sub ** 2)).sum(axis=-1)))

    state = float(np.mean(-(P_ref * np.log(np.maximum(1e-12, P_sub))).sum(axis=(-2, -1))))

    return {"Expression": expr, "Phase": phase, "Activity": act, "Capture": cap, "State": state}
