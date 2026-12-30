from pathlib import Path
a=Path(__file__).resolve().parents[1]
base=a.parents[1]
t=base/'tasks'/a.name
s=(base/'easy-pool'/(a.name+'__round-1')/'tests/verify_worker.py').read_text()
s=s.replace("896","768").replace('232101','7232101').replace('232202','7232202').replace('232303','7232303').replace('232404','7232404').replace('14  # 64 streams * 6 releases = 384 live calls per regime (1536 total)','1')
s=s.replace('n_range=(2, 4)','n_range=(4, 5)').replace('n_range=(3, 5)','n_range=(4, 6)')
s=s.replace('    H = 0.0\n    O = 0.0','''    H = np.zeros(6)
    H[0] = 1.
    O = H.copy()
    history = []
    delay = [np.zeros(3), np.zeros(3)]
    pulse = 0''')
s=s.replace('    w1_0 = w + direction * z0[None, :]\n    w1_1 = w + direction * z1[None, :]\n','')
s=s.replace('        re_recorded =', '''        # The challenge response depends on binding before exposure.
        programs = np.stack([np.eye(d)] * 3)
        for mode in (1, 2):
            perm = np.r_[rng.permutation(t), t + rng.permutation(r)]
            programs[mode] = programs[mode, perm] * rng.choice([-1., 1.], (d, 1))
        drive = rng.normal(0, 3.8 / np.sqrt(t*r), (3,t,r))
        bias = rng.normal(0, .45, (3,3)) + np.eye(3)*.65
        if epoch >= 2:
            B = ref_cosine_binding(w + direction*z_true[source], t)
            scores = bias[pulse] + np.sum(drive*B, axis=(1,2))
            p = np.exp(scores-scores.max())
            pulse = int(rng.choice(3, p=p/p.sum()))
            z_true[source] = programs[pulse] @ z_true[source]
        history.append(z_true[source])
        # Different residence times for the three exposure states
        dwell = np.stack([retain, rng.uniform(.78,.94,(n,2)), rng.uniform(.42,.69,(n,2))])
        rho = rng.uniform(.947,.992,n)
        scale = rng.uniform(.65,1.25,n)
        tap_shift = rng.normal(0,cfg["shift_scale"]*.6,(n,3))
        echo = np.empty((n,3))
        re_recorded =''')
s=s.replace('float(retain[g, 0]), float(retain[g, 1])','dwell[pulse,g]').replace('H = a_ret * H + (1.0 - a_ret) * source','H *= a_ret\n            H[epoch] += 1.0 - a_ret')
i=s.index('            f0 = ref_eval_net_np(w1_0')
j=s.index('        rel = dict(fixed)',i)
s=s[:i]+'''            F = np.stack([ref_eval_net_np(w + direction*z, b, v, c, u, h, X_matched) for z in history])
            assert min(H.min(), O.min()) >= 0 and max(abs(H.sum()-1), abs(O.sum()-1)) < 1.e-12
            C = cov[g] * (16. if rng.random() < burst_val else 1.)
            noise = rng.multivariate_normal(np.zeros(3), C, size=2)
            y[g] = O[:epoch+1] @ F + S * shift[g] + noise[0]
            tap = (H[:epoch+1] @ F + S * tap_shift[g] +
                   scale[g]*(rho[g]*noise[0] + np.sqrt(1.-rho[g]**2)*noise[1]))
            echo[g] = delay.pop(0)
            delay.append(tap)

'''+s[j:]
s=s.replace('            query=query,','''            query=query, programs=programs, bias=bias, drive=drive,
            alternate=dwell[1:].copy(), rho=rho, scale=scale, tap_shift=tap_shift, echo=echo,''')
s=s.replace('    return z_true, releases','    return history, releases').replace('z_true[src]', 'z_true[ep]')
s=s.replace('                        query=rng_f2.standard_normal((4, d_b)),','''                        query=rng_f2.standard_normal((4, d_b)),
                        programs=np.stack([np.eye(d_b),-np.eye(d_b),np.eye(d_b)]),
                        drive=np.zeros((3,t_b,r_b)), bias=np.zeros((3,3)),
                        alternate=np.full((2,n_b,2),bspec["retain"]),
                        rho=np.linspace(-.9,.9,n_b), scale=np.ones(n_b),
                        tap_shift=-shift_m, echo=np.zeros((n_b,3)),''')
s=s.replace('                        z_raw = transfer_mod.infer(case_in)','''                        snap = snapshot_case(case_in)
                        z_raw = transfer_mod.infer(case_in)
                        intact, msg = check_case_unchanged(case_in, snap)
                        if not intact or case_in.get("state") is not state or len(case_in)!=len(snap)+1:
                            raise ValueError(msg or "mutated packet")''')
s=s.replace('np.asarray(transfer_mod.infer(c), dtype=np.float64)', 'np.array(transfer_mod.infer(c), dtype=np.float64, copy=True)')
s=s.replace('case_in = dict(rel)','case_in = copy.deepcopy(rel)')
(t/'tests/verify_worker.py').write_text(s)
