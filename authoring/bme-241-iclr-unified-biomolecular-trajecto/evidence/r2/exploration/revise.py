from pathlib import Path
a=Path(__file__).resolve().parent
v=a.parents[1]/'tasks'/a.name/'tests/verify_hidden.py'
s=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'tests/verify_hidden.py').read_text()
s=s.replace('2026123099','92381297').replace('[-114:]','[-64:]')
s=s.replace('0.78, 0.98','0.69, 0.89').replace('< 0.65','< 0.38').replace('0.042,','0.036,')
i=s.index('        # Schedule reversible')
j=s.index('        # Build record-level',i)
s=s[:i]+'''        # At least one private switch and one concerted response per case.
        X_phys = X_rest.copy()
        exc_intervals = schedule_disjoint_intervals(
            rng, 4, spec["exc_len"], t_min=8, t_max=F_FRAMES - 8, min_gap=5
        )
        exc_episodes = []
        paired = rng.permutation([True, True, False, False])
        for (es, ee), coupled in zip(exc_intervals, paired):
            available = np.flatnonzero(~chain_missing[es-1:ee+1].any(0))
            if len(available) < 1 + int(coupled):
                break
            for _ in range(16):
                chains = rng.choice(available, size=1+int(coupled), replace=False)
                sign = rng.choice([-1., 1.])
                trial = X_rest[es:ee].copy()
                for c in chains:
                    d = sign * rng.uniform(2.15, 3.4)
                    pitch = rng.uniform(.11, .175)
                    sub = trial[:, 13*c:13*c+13]
                    mu = sub.mean(axis=1, keepdims=True)
                    u = helix_axis(sub)
                    sub[:] = (sub-mu) @ rodrigues_row(pitch*d*u) + mu + (d*u)[:,None]
                    sign *= -1
                if min_pairwise_dist_frames(trial) >= 3.20:
                    X_phys[es:ee] = trial
                    exc_episodes.append((es, ee, chains))
                    break
        if len(exc_episodes) != 4:
            continue

'''+s[j:]
s=s.replace('es0, ee0, c_exc0, _, _','es0, ee0, _').replace('c != exc_episodes[0][2]', 'c not in exc_episodes[0][2]')
s=s.replace('        bridge_std = sigma * np.sqrt(t_arr * (1.0 - t_arr))\n        A_t = (1.0 - t_arr) * A + t_arr * G + rng.normal(size=G.shape) * bridge_std','''        import torch
        from interpolant_matcher import INTERP_MATCHER
        # Local RNG scope so generation does not alter the caller's torch state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(rng.integers(2**62)))
            sample, _ = INTERP_MATCHER.sample_xt(
                torch.from_numpy(A.reshape(-1,3)), torch.from_numpy(G.reshape(-1,3)),
                torch.from_numpy(t_vals.repeat(N_SITES)), sigma)
            A_t = sample.numpy().reshape(G.shape)''')
s=s.replace('Persistent axial registration fault (NO spin)','Persistent screw-like registration fault')
i=s.index('            for k in range(ps, pe):')
j=s.index('        # Acquisition Step 5',i)
s=s[:i]+'''            # Local coordinate registration is wrong in both views.
            # The same affine map applies even on a transition boundary.
            u = helix_axis(G[ps:pe, sl])
            pitch = rng.uniform(.105, .18) if rng.random() < (.95 if regime_idx == 2 else .70) else 0.
            rot = rodrigues_row(pitch*d_pf*u)
            pivot = G[ps:pe,sl].mean(1,keepdims=True)
            for view in (A, A_t):
                sub = view[ps:pe,sl]
                sub[:] = (sub-pivot) @ rot + pivot + (d_pf*u)[:,None]

        # Two independently changing detector calibrations.
        def blocks(count):
            rest = F_FRAMES - 18*count
            lengths = 18 + rng.multinomial(rest, np.full(count,1/count))
            return np.repeat(np.arange(count), lengths)

        count = spec["g_blocks"]
        idx = blocks(count)
        bases = random_so3_batch(rng,count)
        scales = rng.uniform(*spec["g_range"],size=(count,3))
        scales[:,0] = rng.uniform(.82,.90,count)
        scales[:,1] = rng.uniform(1.10,1.18,count)
        H = (bases * scales[:,None,:]) @ bases.transpose(0,2,1)
        H = H[idx]
        count = [4, 4, 3, 3, 4, 5][regime_idx]
        idx = blocks(count)
        basis = random_so3_batch(rng,count)
        stretches = rng.uniform(.89,1.11,(count,3))
        W = (basis * stretches[:,None,:]) @ basis.transpose(0,2,1)
        axes = random_so3_batch(rng,count)[:,0]
        D = (W @ rodrigues_row(axes*rng.uniform(.07,.23,(count,1))))[idx]
        offsets = random_so3_batch(rng,count)[:,0]*rng.uniform(.6,2.6,(count,1))
        b = b_rec[:,None,:]
        y0 = b + (A-b) @ H
        yt = b + (A_t-b) @ H @ D + offsets[idx,None,:]

'''+s[j:]
import re
s=re.sub('^        "(n_exc|g_min_jump|g_extreme)":.*\n','',s,flags=re.M)
s=s.replace('for _outer in range(25)','for _outer in range(100)').replace('R1_gain_jumps_anisotropic','R1_multiaxial_recalibration').replace('R2_screw_vs_axial_fault','R2_counterfeit_screw')
v.write_text(s)
