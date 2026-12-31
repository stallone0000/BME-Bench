from pathlib import Path
import sys
t=Path(sys.argv[1])
s=(Path('r0grade.py')).read_text()
s=s.replace('mae_d','mae_event').replace('217000','940117').replace('219000','942117')
i=s.index('# Thirteen')
j=s.index('WIN_F32',i)
r=[l for l in s[i:j].splitlines() if 'dict(' in l]
spec=[(1,2,.26,.16),(2,3,.23,.12),(3,2,.2,.08),(4,2,.27,.15),(6,2,.27,.18),(7,3,.22,.20),(9,3,.3,.14),(13,2,.31,.12)]
s=s[:i]+'''REPEATS = 10
REGIMES = [
'''+''.join(r[k-1].replace(f'R{k:02}',f'R{ix:02}').replace('dict(',f'dict(switches={m}, sensitivity={g}, leakage={a}, ').replace('fr=0.38','fr=0.32').replace('er=0.28','er=0.23')+'\n' for ix,(k,m,g,a) in enumerate(spec,1))+']\n\n'+s[j:]
i=s.index('    x = np.where(valid')
j=s.index('    budget =',i)
s=s[:i]+'''    # Range changes affect both the field path and common-mode rejection.
    # Residual mismatch is centered over the connected bank after each reset.
    m = cfg.get("switches", 2)
    spans = 6 + rng.multinomial(n_blocks - 6*(m+1), np.ones(m+1)/(m+1))
    measured = np.empty_like(Y_mem)
    for left, right in zip(np.r_[0, spans.cumsum()[:-1]], spans.cumsum()):
        seg = slice(16*left, 16*right)
        response = rng.uniform(-1, 1, (2,C))
        response *= np.array([cfg.get("sensitivity", .25), cfg.get("leakage", .15)])[:,None]
        for k in range(3):
            live = obs_idx[kind[obs_idx] == k]
            response[:, live] -= response[:, live].mean(axis=1, keepdims=True)
        g, a = 1 + response
        measured[:,seg] = g[:,None]*Y_mem[:,seg] + a[:,None]*ref[kind,seg]
    x = np.where(valid, measured + noise, 0.0)

    # Four requested same-modality bipolar derivations on missing leads.
    pairs = []
    for k in range(3):
        h = rng.permutation(H_idx[kind[H_idx] == k])
        pairs.extend(h[:len(h)//2*2].reshape(-1,2))
    pairs = np.asarray(pairs)[rng.choice(len(pairs),4,replace=False)]
    start = 8*int(rng.integers(49))
''' +s[j:]
s=s.replace('x=x, valid=valid,','x=x, valid=valid, pairs=pairs, start=np.int64(start),')
s=s.replace('def compute_metrics(z, words, J, L, H_idx):','def compute_metrics(z, words, J, L, H_idx, p):')
i=s.index('    mae_event =')
j=s.index('    return dict(rms_z',i)
s=s[:i]+'''    i, j = p["pairs"].T
    event = slice(int(p["start"]), int(p["start"])+128)
    scale = np.linalg.norm(L[i]-L[j], axis=1, keepdims=True)
    mae_event = float(np.mean(np.abs(((P[i]-P[j]) - (Y[i]-Y[j]))[:,event] / scale)))
''' +s[j:]
s=s.replace('J_true, L_auth, H_idx)','J_true, L_auth, H_idx, p_in)').replace('range(6):\n                seed','range(REPEATS):\n                seed').replace('len(rec_metrics) == 6','len(rec_metrics) == REPEATS').replace('len(regime_means) == 13','len(regime_means) == len(REGIMES)').replace('13 regimes x 6','eight regimes x ten').replace('all 78','all 80').replace('13-regime','eight-regime')
s=s.replace('if len(cls_body) != 1','if len(tree.body) != 1 or len(cls_body) != 1')
s=s.replace('                    worker = UnprivilegedWorker(code_dir, io_dir)','                    worker.close()\n                    worker = UnprivilegedWorker(code_dir, io_dir)').replace('False, emsg)\n                worker =','False, emsg)\n                worker.close()\n                worker =')
s=s.replace('        regime_means = []','''        for probe in (probe_res1,):
            hard_limit_ok, detail = validate_outputs(probe["z"], probe["words"], probe_in["budget"])
            if not hard_limit_ok:
                hard_limit_msgs.append(detail)
            any_printed |= bool(probe["printed_len"])
            any_mutated |= bool(probe["mutated"])
        regime_means = []''').replace('            z1, w1 =','''            any_printed |= bool(probe_res2["printed_len"])
            any_mutated |= bool(probe_res2["mutated"])
            if not validate_outputs(probe_res2["z"], probe_res2["words"], probe_in["budget"])[0]:
                hard_limit_ok = False
                hard_limit_msgs.append("invalid repeat")
            z1, w1 =''')
(t/'tests/grade.py').write_text(s)
