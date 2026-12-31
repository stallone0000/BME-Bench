from pathlib import Path
w=Path("tests/workloads.py")
s=w.read_text().replace("20261230","184031295")
s=s[:s.index("POPULATION_COUNTS")] + '''POPULATION_COUNTS = dict.fromkeys(("mobile", "frontal", "sparse", "traction"), 32)

''' + s[s.index("REGIME_CFGS"):]
s=s.replace("M=(6, 8), g=(4, 6)", "M=(5, 5), g=(5, 7)").replace("M=(6, 7), g=(4, 6)", "M=(5, 5), g=(5, 7)").replace("M=(5, 7), g=(4, 6)", "M=(5, 5), g=(6, 8)")
s=s.replace('K=(4, 6)', 'K=(4, 5)')
s=s.replace('def generate_recording(', 'def _stream(')
s=s.replace('    cur_D = _build_tree_leads(rng, C, M)', '    trees = np.stack([_build_tree_leads(rng, C, M) for _ in range(3)])')
s=s.replace('    for b in range(B):','''    mains = float(rng.choice([50., 60.]))
    phase = 2 * math.pi * mains / 200
    quadrature = np.array([[math.cos(phase), -math.sin(phase)],
                           [math.sin(phase), math.cos(phase)]])
    line = rng.normal(size=2)
    coupling = rng.normal(size=(3, C))
    coupling -= coupling.mean(axis=1, keepdims=True)
    coupling *= rng.uniform(.42, .87) / coupling.std(axis=1, keepdims=True)
    route = int(rng.integers(3))
    rails = rng.uniform(2.25, 3.25, M)
    yield dict(regime=regime, C=C, K=K, M=M, g=g, X=X, G=G, true_d=true_d,
               true_e=true_e, xyz=xyz, target=target)
    for b in range(B):''')
s=s.replace('        D = cur_D.copy()', '''        changed = b > 0 and rng.random() < (.52 if prev_e != C else .18)
        if changed:
            route = (route + int(rng.integers(1, 3))) % 3
        hint = (route + rng.choice(3, p=[.60, .20, .20])) % 3
        D = trees[route]
        retentions = np.array([alpha, alpha**2.8, alpha**.36])
        alpha = retentions[route]''')
s=s.replace('        if b == 0:\n            retain', '        if b == 0 or changed:\n            retain')
s=s.replace('            V = F_cap', '''            if t_abs:
                line = .995 * (quadrature @ line) + math.sqrt(1-.995**2)*rng.normal(size=2)
            V = F_cap''').replace('drive[:, i, :] @ w','drive[:, i, :] @ w + coupling[route]*line[0]')
s=s.replace('        y = np.zeros', '        Z = np.clip(Z, -rails[:, None], rails[:, None])\n        y = np.zeros')
s=s.replace('            leads=D[None, :, :].copy(),','''            leads=trees[:1].copy(), reserve=trees[1:].copy(),
            hint=np.array([hint], dtype=np.int64), rails=rails.copy(),
            mains=np.array([mains]), coupling=coupling.copy(),''')
s=s[:s.index('        packets.append')] + '''        yield pkt


def generate_recording(rng, regime, overrides=None):
    # Save the initial RNG state, so replay can regenerate a prefix lazily.
    import copy
    start = copy.deepcopy(rng)
    stream = _stream(rng, regime, overrides)
    meta = next(stream)
    # Boundary fixtures share an RNG. Reserve disjoint streams at the caller.
    meta['packets'] = stream
    meta['replay'] = lambda: generate_recording(copy.deepcopy(start), regime, overrides)
    return meta


''' + s[s.index('def build_calibration'):]
s=s.replace('    packets = []\n','')
i=s.index('def build_boundary')
s=s[:i]+s[i:].replace('generate_recording(rng,','generate_recording(np.random.default_rng(rng.integers(2**62)),')
w.write_text(s)
v=Path("tests/verify.py")
s=v.read_text().replace('    for b in range(min(max_gates, len(rec["packets"]))):\n        pkt = rec["packets"][b]', '''    for b in range(min(max_gates, 40)):
        pkt = next(rec["packets"])''').replace('CandBias, distractor_rec,','CandBias, distractor_rec["replay"](),').replace('CandBias, ref_rec)','CandBias, ref_rec["replay"]())')
s=s.replace('320 Independent Recordings (128 mobile, 64 frontal, 64 sparse, 64 traction)','Independent recordings').replace('/320','/{len(schedule)}').replace('all_320_recordings','all_scored_recordings').replace('all 320 recordings (12,800 gates) valid','all scored gates valid').replace('"pooled": 320','"pooled": len(schedule)')
s=s.replace('        res = net.recover(ro_pkt, G_ro)','''        res = net.recover(ro_pkt, G_ro)
        if (set(ro_pkt) != set(pkt) or any(not np.array_equal(ro_pkt[k], v)
                                             for k, v in pkt.items())
                or not np.array_equal(G_ro, G_cand)):
            return False, f"gate {b}: mutated input", None, None, None''')
v.write_text(s)
p=Path('environment/smoke.py')
p.write_text(p.read_text().replace('             dynamics=', '''             reserve=np.stack([-leads, leads[::-1]]), hint=np.array([0]),
             mains=np.array([50.]), rails=np.full(M, 4.), coupling=np.zeros((3, C)),
             dynamics='''))
