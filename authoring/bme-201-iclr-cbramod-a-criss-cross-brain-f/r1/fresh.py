"""Sequential electrical head phantom with replayed trial banks."""
import math
import numpy as np
import torch

SEED = 280898476427646
# C, P, G, H, S, R, M0, M, number of contact modes, correlation
REGIMES = {
    "synchronous": (14, 4, 112, 5, 15, 4, 56, 32, 5, .92),
    "contact_dropout": (16, 4, 120, 6, 14, 5, 60, 31, 7, .65),
    "ocular_memory": (15, 5, 128, 8, 16, 6, 64, 36, 6, .70),
    "crowded_fast": (18, 4, 156, 6, 21, 6, 68, 38, 8, .78),
    "line_interference": (16, 5, 144, 7, 17, 7, 60, 36, 6, .80),
}
EPOCHS = 5
K = 768


def _make_electrodes(C: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.arange(C, dtype=np.float64)
    z = np.linspace(0.95, 0.15, C)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = idx * 2.399963229728653 + rng.uniform(-0.08, 0.08, size=C)
    elec = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)
    elec /= np.linalg.norm(elec, axis=-1, keepdims=True)
    return elec


def _make_dipole_leadfields(elec: np.ndarray, G: int, rng: np.random.Generator, clustered_pairs: int = 0) -> np.ndarray:
    dips = []
    while len(dips) < G:
        r = rng.uniform(0.58, 0.80)
        z = rng.uniform(0.05, 0.92)
        rho = math.sqrt(max(1.0 - z * z, 0.0))
        phi = rng.uniform(0.0, 2.0 * math.pi)
        pt = np.array([r * rho * math.cos(phi), r * rho * math.sin(phi), r * z])
        dips.append(pt)
        if clustered_pairs > 0 and len(dips) < G and len(dips) <= 2 * clustered_pairs:
            delta = rng.normal(size=3)
            delta = delta / (np.linalg.norm(delta) + 1e-12) * rng.uniform(0.12, 0.18)
            pt2 = pt + delta
            nrm = np.linalg.norm(pt2)
            pt2 = pt2 / nrm * np.clip(nrm, 0.56, 0.82)
            pt2[2] = max(pt2[2], 0.05)
            dips.append(pt2)
    dip = np.stack(dips[:G], axis=0)
    diff = elec[None, :, :] - dip[:, None, :]
    dist = np.linalg.norm(diff, axis=-1, keepdims=True)
    lf = diff / (dist ** 3 + 1e-6)
    lf = lf - lf.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(lf ** 2, axis=(1, 2), keepdims=True)) + 1e-12
    return lf / rms


def _make_waveforms(G: int, P: int, rng: np.random.Generator, shared_wav: int = 0, fast_transients: bool = False) -> np.ndarray:
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    wavs = np.zeros((G, T), dtype=np.float64)

    n_templates = shared_wav if shared_wav > 0 else 0
    templates = []
    for _ in range(n_templates):
        t0 = rng.uniform(0.25, P - 0.35)
        bw = rng.uniform(0.06, 0.22)
        freq = rng.uniform(4.0, 18.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        w = np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + phase)
        t1 = rng.uniform(0.25, P - 0.35)
        bw1 = rng.uniform(0.08, 0.25)
        w = w + 0.55 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.sin(2.0 * math.pi * rng.uniform(3.0, 14.0) * (t - t1))
        w = w / (np.max(np.abs(w)) + 1e-12) * 8.0
        templates.append(w)

    for g in range(G):
        if n_templates > 0 and g < min(G, n_templates * 6):
            wavs[g] = templates[g % n_templates]
        else:
            t0 = rng.uniform(0.2, P - 0.25)
            if fast_transients:
                bw = rng.uniform(0.025, 0.10)
                freq = rng.uniform(18.0, 52.0)
                t1 = rng.uniform(0.25, P - 0.25)
                bw1 = rng.uniform(0.04, 0.14)
                freq1 = rng.uniform(8.0, 28.0)
                w = (
                    np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + rng.uniform(0, 6.28))
                    + 0.7 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.sin(2.0 * math.pi * freq1 * (t - t1))
                )
            else:
                bw = rng.uniform(0.07, 0.28)
                freq = rng.uniform(2.5, 22.0)
                t1 = rng.uniform(0.25, P - 0.25)
                bw1 = rng.uniform(0.10, 0.30)
                freq1 = rng.uniform(2.0, 15.0)
                w = (
                    np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + rng.uniform(0, 6.28))
                    + 0.5 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.cos(2.0 * math.pi * freq1 * (t - t1) + rng.uniform(0, 6.28))
                )
            wavs[g] = w / (np.max(np.abs(w)) + 1e-12) * 8.0
    return wavs


def _make_nuisance(elec: np.ndarray, H: int, P: int, rng: np.random.Generator) -> np.ndarray:
    C = elec.shape[0]
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    out = np.zeros((H, C, P, 200), dtype=np.float64)
    for h in range(H):
        if h % 2 == 0:
            x0 = rng.uniform(-0.4, 0.4)
            topo = np.exp(-2.2 * ((elec[:, 1] - 0.92) ** 2 + (elec[:, 0] - x0) ** 2))
            t0 = rng.uniform(0.3, P - 0.3)
            bw = rng.uniform(0.15, 0.45)
            wav = np.exp(-0.5 * ((t - t0) / bw) ** 2) * (1.0 + 0.3 * np.sin(2.0 * math.pi * rng.uniform(0.8, 3.5) * t))
            if h % 4 == 2:
                topo = elec[:, 0] * np.exp(-1.5 * (elec[:, 1] - 0.8) ** 2)
                wav = np.tanh((t - t0) / 0.12) * np.exp(-0.5 * ((t - t0) / 0.6) ** 2)
        else:
            side = 1.0 if (h // 2) % 2 == 0 else -1.0
            topo = np.exp(-2.8 * ((elec[:, 0] - 0.88 * side) ** 2 + (elec[:, 2] - 0.25) ** 2))
            t0 = rng.uniform(0.25, P - 0.25)
            bw = rng.uniform(0.18, 0.55)
            f1 = rng.uniform(22.0, 48.0)
            f2 = rng.uniform(35.0, 65.0)
            wav = np.exp(-0.5 * ((t - t0) / bw) ** 2) * (
                np.sin(2.0 * math.pi * f1 * t + rng.uniform(0, 6.28))
                + 0.6 * np.cos(2.0 * math.pi * f2 * t + rng.uniform(0, 6.28))
            )
        topo = topo - topo.mean()
        topo = topo / (np.sqrt(np.mean(topo ** 2)) + 1e-12)
        wav = wav / (np.max(np.abs(wav)) + 1e-12) * 10.0
        out[h] = (topo[:, None] * wav[None, :]).reshape(C, P, 200)
    return out


def _make_pilot(C: int, P: int, rng: np.random.Generator, zero_unmasked_patches=None) -> np.ndarray:
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    freqs = np.fft.rfftfreq(T, d=1.0 / 200.0)
    scale = 1.0 / np.maximum(freqs, 0.8) ** 0.75
    scale[0] = 0.0
    spec = (rng.normal(size=(C, len(freqs))) + 1j * rng.normal(size=(C, len(freqs)))) * scale[None, :]
    sig = np.fft.irfft(spec, n=T, axis=-1)
    sig = sig / (np.std(sig) + 1e-12) * 18.0
    alpha_amp = rng.uniform(4.0, 9.0, size=(C, 1))
    alpha_ph = rng.uniform(0.0, 2.0 * math.pi, size=(C, 1))
    sig = sig + alpha_amp * np.sin(2.0 * math.pi * rng.uniform(9.0, 11.5) * t[None, :] + alpha_ph)
    sig = sig.reshape(1, C, P, 200)
    if zero_unmasked_patches:
        for (c_idx, p_idx) in zero_unmasked_patches:
            if c_idx is None:
                sig[0, :, p_idx, :] = 0.0
            else:
                sig[0, c_idx, p_idx, :] = 0.0
        for p_idx in range(P):
            pinned = [c for (c, p) in zero_unmasked_patches if p == p_idx and c is not None]
            if pinned:
                free = [c for c in range(C) if c not in pinned]
                if free:
                    sig[0, free, p_idx, :] -= sig[0, free, p_idx, :].mean(axis=0, keepdims=True)
            else:
                sig[0, :, p_idx, :] -= sig[0, :, p_idx, :].mean(axis=0, keepdims=True)
    else:
        sig -= sig.mean(axis=1, keepdims=True)
    return sig.astype(np.float32)


def reference_pullback(model, embedded: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
    """Independently differentiated float32 pullback through TransformerEncoder."""
    M = probes.shape[0]
    emb = embedded.detach().clone().requires_grad_(True)
    enc_out = model.encoder(emb)
    out_list = []
    for m in range(M):
        g = torch.autograd.grad((enc_out[0] * probes[m]).sum(), emb, retain_graph=(m < M - 1))[0][0]
        out_list.append(g.detach())
    return torch.stack(out_list, dim=0)


def reference_gradient(model, pilot: torch.Tensor, mask: torch.Tensor, cotangent: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Independently differentiated float32 -> float64 transfer through PatchEmbedding."""
    M = cotangent.shape[0]
    D = basis.shape[0]
    p = pilot.detach().clone().requires_grad_(True)
    pe_out = model.patch_embedding(p / 100.0, mask)
    gp_list = []
    for m in range(M):
        g = torch.autograd.grad((pe_out[0] * cotangent[m]).sum(), p, retain_graph=(m < M - 1))[0][0]
        gp_list.append(g.detach())
    g_pilot = torch.stack(gp_list, dim=0)
    return g_pilot.double()


def reference_transfer(model, pilot, mask, cotangent, basis):
    grad = reference_gradient(model, pilot, mask, cotangent, basis)
    return grad.flatten(1) @ basis.flatten(1).double().T


def session(family, replica, bench):
    C, P, G, H, S, R, M0, M1, L, corr = REGIMES[family]
    rng = np.random.default_rng([SEED, list(REGIMES).index(family), replica])
    model_seed = int(rng.integers(2**31))
    model = bench.sensor(model_seed)
    elec = _make_electrodes(C, rng)
    lf = _make_dipole_leadfields(elec, G, rng, G//4)
    wav = _make_waveforms(G, P, rng, 3 if family == 'synchronous' else 0, family == 'crowded_fast')
    neural = (lf.transpose(0,2,1)[...,None]*wav[:,None,None,:]).reshape(3*G,C,P,200)
    nuis = _make_nuisance(elec, H, P, rng)
    basis = torch.from_numpy(np.concatenate([neural, nuis]).astype('f'))
    # Each nuisance drive also loads an RC relaxation mode on the cap.
    topo = rng.normal(size=(H,C))
    topo -= topo.mean(axis=1,keepdims=True)
    topo /= topo.std(axis=1,keepdims=True)
    tau = rng.uniform(.32, 1.45, size=(H,1))
    tail = topo[:,:,None] * np.exp(-np.arange(P*200)[None,:]/(200*tau))[:,None,:]
    tail *= 17 if family == 'ocular_memory' else 10
    tail = torch.from_numpy(tail.reshape(H,C,P,200).astype('f'))
    state = np.zeros((H,K))
    for e in range(EPOCHS):
        M = M1 if e else M0
        mask = np.zeros((1,C,P),bool)
        if family == 'contact_dropout':
            mask[0,rng.choice(C,3,replace=False)] = True
        spots = np.flatnonzero(~mask)
        mask.flat[rng.choice(spots,int(C*P*rng.uniform(.19,.30)),replace=False)] = True
        zeros = [tuple(np.argwhere(~mask[0])[0])] if family == 'crowded_fast' else None
        pilot = torch.from_numpy(_make_pilot(C,P,rng,zeros))
        mask = torch.from_numpy(mask)
        size = int(mask.sum())*200
        readout = torch.zeros((M,C,P,200))
        q = np.linalg.qr(rng.normal(size=(size,M)))[0]
        readout[:,mask[0]] = torch.from_numpy((q.T * math.sqrt(size/M)).reshape(M,-1,200).astype('f'))
        with torch.no_grad():
            pe = model.patch_embedding(pilot/100,mask)
            probes = readout @ model.proj_out[0].weight
        cot = reference_pullback(model,pe,probes)
        grad = reference_gradient(model,pilot,mask,cot,basis).numpy()
        response = grad.reshape(M,-1) @ basis.numpy().reshape(len(basis),-1).astype(float).T
        if e == 0:
            # Reject poorly observable directions in the initial survey.
            blocks = response[:,:3*G].reshape(M,G,3).transpose(1,0,2)
            _, sv, vt = np.linalg.svd(blocks,full_matrices=False)
            eligible = np.flatnonzero(sv[:,1] > np.quantile(sv[:,1],.32))
            ids = rng.choice(eligible,S,replace=False)
            if family == 'synchronous':
                subset = eligible[eligible<18]
                ids = np.r_[rng.choice(subset,min(5,len(subset)),replace=False),
                            rng.choice(eligible[eligible>=18],S-min(5,len(subset)),replace=False)]
            cols = (3*ids[:,None]+np.arange(3)).ravel()
            d = rng.normal(size=(S,3))*[1,.9,.48]
            d /= np.linalg.norm(d,axis=1,keepdims=True)
            d = np.einsum('ij,ijk->ik',d,vt[ids])
            w = rng.normal(size=(S,K))*math.sqrt(1-corr)
            w += rng.normal(size=((S+2)//3,K))[np.arange(S)//3]*math.sqrt(corr)
            x = (d[:,:,None]*w[:,None]).reshape(3*S,K)
            peak = np.max(abs(neural[cols].reshape(3*S,-1).T @ x))
            w *= min(1., 65/peak)
            sigma = float(np.median(np.linalg.norm((blocks[ids] @ d[...,None])[...,0],axis=1))
                          * np.std(w) / 65)
            prev = np.zeros(C)
        stim = rng.uniform(.64,1.18,G) if e else np.ones(G)
        decay = float(rng.uniform(.72,.93)) if e else 0.
        modes = np.linalg.qr(np.column_stack([np.ones(C),elec,rng.normal(size=(C,L))]))[0][:,1:L+1]
        if not e:
            modes = np.empty((C,0))
            beta = np.empty(0)
        else:
            beta = rng.normal(size=L) + (.0 if e==3 else 1.8)*modes.T @ prev
            beta *= rng.uniform(.13,.32)/np.max(abs(modes @ beta))
        prev = modes @ beta
        if not e:
            cov = np.eye(M)
        else:
            q = np.linalg.qr(rng.normal(size=(M,M)))[0]
            spread = 240 if family=='line_interference' else 120
            ev = np.geomspace(1,spread,M)
            cov = (q*(ev/ev.mean())) @ q.T
        frame = bench.Frame(e,torch.from_numpy(stim),decay,tail,torch.from_numpy(modes),torch.from_numpy(cov))
        x = (d[:,:,None]*(stim[ids,None]*w)[:,None]).reshape(3*S,K)
        X = np.zeros((3*G,K))
        X[cols] = x
        U = rng.normal(size=(H,K)) + (.85 if family=='ocular_memory' else .4)*w[:H]/w.std()
        U *= (1.8 if family=='ocular_memory' else .85)/U.std()
        # Independent real-space re-reference of perturbed fields for the true design.
        fields = np.concatenate([basis.numpy()[cols],basis.numpy()[3*G:],tail.numpy()]).astype(float)
        J = grad.reshape(M,-1)
        def apply(weights):
            p = fields*weights[None,:,None,None]
            p -= p.mean(axis=1,keepdims=True)
            return J @ p.reshape(len(p),-1).T
        nominal = np.column_stack([response[:,cols],response[:,3*G:],J @ fields[-H:].reshape(H,-1).T])
        change = np.array([apply(v) for v in modes.T]).reshape(len(beta),M,len(fields))
        actual = nominal + apply(prev)
        coeff = np.vstack([x,U,state])
        clean = actual @ coeff
        Y = clean + sigma*np.linalg.cholesky(cov) @ rng.normal(size=(M,K))
        bad = rng.choice(M,R,replace=False)
        if family == 'line_interference':
            bad[:]=np.argsort(np.linalg.norm(actual[:,3*S:3*S+H],axis=1))[-R:]
        spikes = rng.normal(size=(R,K))
        spikes += .55*U[np.arange(R)%H]/U.std()
        spikes /= spikes.std(axis=1,keepdims=True)
        Y[bad] += sigma*rng.permutation(np.geomspace(9.,42.,R))[:,None]*spikes
        assert np.max(abs(neural[cols].reshape(3*S,-1)[:,mask.numpy().ravel().repeat(200)].T @ x)) < 100
        def extra(ix, J=J, prev=prev):
            a = basis.numpy()[ix].astype(float)*prev[None,:,None,None]
            a -= a.mean(axis=1,keepdims=True)
            return J @ (a+basis.numpy()[ix]).reshape(len(ix),-1).T
        yield dict(seed=model_seed,frame=frame,pilot=pilot,mask=mask,readout=readout,basis=basis,
                   cot=cot,response=response,Y=Y,sigma=sigma,ids=ids,cols=cols,d=d,w=w,X=X,U=U,
                   bad=bad,actual=actual,change=change,coeff=coeff,clean=clean,other_response=extra)
        state = decay*state + U
