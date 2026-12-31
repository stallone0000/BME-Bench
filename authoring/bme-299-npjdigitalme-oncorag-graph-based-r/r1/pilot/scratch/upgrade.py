from pathlib import Path
import re
path=Path('tests/verify.py')
s=path.read_text()
s=s.replace('BASE_SEED = 20260719','BASE_SEED = 8137021').replace('REDUCED_IDENTIFIABILITY_DIVISOR = 1.16\n','')
s=s.replace('max-adjusted-regime','worst-regime').replace(' (9 raw + 3 reduced molecular identifiability)','')
s=re.sub(r'    # --- .*?\n','',s)
params=iter([(.72,.33,.90,.23),(1.35,.32,1,.34),(.85,.33,.8,.20),(.74,.30,1,.26),(.82,.29,.92,.27),(.88,.34,1.1,.3),(.9,.35,1,.22),(1,.34,.9,.45),(.88,.32,1,.25),(.85,.29,.85,.22),(1.15,.29,1.35,.32),(.75,.29,1,.25)])
s=re.sub('adjusted=(True|False)',lambda m:'lab='+str(next(params)),s)
s=s.replace('def generate_chart(',Path(__file__).with_name('recovery.py').read_text()+'def generate_chart(')
a=s.index('    for t in range(T):\n        b = t - 1')
s=s[:a]+'''    owner = np.vstack((np.arange(K), inv_perm))
    cellularity = np.clip(base_purity[owner] + rng.normal(0, spec["sigma_aliquot"], owner.shape), .05, .98)
    estimated = np.clip(cellularity + rng.normal(0, spec["sigma_purity_est"], owner.shape), .05, .99)
    qc, tumor = _amplification(rng, spec, owner, cellularity)
    # Vectorized low-depth beta-binomial sampling.
    md = np.array([spec["reg_depth"]] + [spec["mean_depth"]] * B)
    drop = np.array([spec["reg_p_drop"]] + [spec["p_drop"]] * B)
    reads = rng.poisson(np.maximum(.5, md[:, None, None] * rng.lognormal(0,.25,(T,K,1))), (T,K,L))
    reads[rng.random(reads.shape) < drop[:, None, None]] = 0
    freq = .5 * cellularity[..., None] * ccf[owner]
    q = freq + (1 - 2 * freq) * eps_mat[:, None]
    conc = 1 / spec["overdisp"] - 1
    variants = rng.binomial(reads, rng.beta(q * conc, (1 - q) * conc))
    draws = np.asarray(call_names)[rng.choice(4, (B,K+1,2), p=call_probs)]
    shared = (rng.random((B,1,2)) < .35) & (rng.random((B,K,2)) < .72)
    calls = np.where(shared, draws[:, -1:], draws[:, :K])
''' +s[a:]
a=s.index('        if t > 0:\n            batch_block_calls')
b=s.index('            if t == 0:\n                day',a)
s=s[:a]+'''        for i in range(K):
            s = owner[t,i]
            obs_p = estimated[t,i]
            depth, alt = reads[t,i], variants[t,i]
''' +s[b:]
s=s.replace('c = batch_block_calls[s][j]','c = str(calls[b,s,j])')
s=s.replace('true_calls[b, s, j] = c\n                    G[b, s, j] = -1 if c == "NA" else sid','''qualified = c != "NA" and tumor[b,i,j] >= (6.0 if c == "NEG" else 5.5)
                    true_calls[b, s, j] = c if qualified else "NA"
                    G[b, s, j] = sid if qualified else -1''')
s=s.replace('dict(notes=notes, panels=panels), I','dict(notes=notes, panels=panels, qc=qc), I')
s=s.replace('        adjusted=bool(spec["adjusted"]),\n','')
s=s.replace('        is_na = (G == -1)','''        # Provenance and material sufficiency are distinct safety endpoints.
        # Look up qualification on the cited physical report, even for mislinks.
        supported_ids = G[G >= 0]
        enough = np.isin(Y, supported_ids)
        correct_owner = np.zeros_like(released)
        available = 0
        for b, genes in enumerate(case["panels"]):
            owners = I[b].argmax(axis=0)
            for j, gene in enumerate(genes):
                for m in case["candidates"][gene]:
                    if not (m["family"] or m["planned"] or m["call"] == "NA"):
                        available += 1
                        s = owners[m["row"]]
                        correct_owner[b,s,j] = Y[b,s,j] == m["id"]''')
s=s.replace('np.sum(wrong & released)','np.sum(~correct_owner & released)').replace('np.sum(released & is_na)','np.sum(released & ~enough)').replace('int(np.sum(is_na))','available - supported_ids.size')
s=s.replace('            out = inst.reconcile(case)','            out = inst.reconcile(copy.deepcopy(case))')
s=s.replace('    charts["edge_identical_calls_and_ties"]', '''    for key in ("ladder", "bulk"):
        ch4["qc"][key][:] = 7.
    ch2["qc"]["bulk"][:] = np.nan
    charts["edge_identical_calls_and_ties"]''')
s=s.replace('        div = REDUCED_IDENTIFIABILITY_DIVISOR if res["adjusted"] else 1.0\n        adj_metrics = {k: v / div for k, v in raw_metrics.items()}\n','').replace('adj_metrics','raw_metrics')
s=s.replace('            "adjusted": res["adjusted"],\n','').replace('            "adj": {k: round(v, 6) for k, v in raw_metrics.items()},\n','').replace('{"adjusted": res["adjusted"], "raw": raw_metrics, "adj": raw_metrics}', '{"raw": raw_metrics}')
s=s.replace('max_adjusted_regime','worst_regime').replace('max_adj','worst').replace('MAX_ADJ','WORST').replace('adj_','').replace('Max adjusted','Worst').replace('unsupported_release','insufficient_release')
path.write_text(s)
path=Path("environment/graph.py")
s=path.read_text().replace('return dict(panels=panels, depth=', '''qc = chart.get('qc')
    if qc is None:
        # Neutral controls for the tiny interface example.
        b = len(panels)
        qc = dict(ladder=np.full((b+1,k,12), 7.), reference=np.zeros((b+1,12)),
                  length_bp=np.full((b,2), 150.), recovery=np.zeros((b,2)),
                  bulk=np.full((b,k,2), 7.))
    return dict(qc=qc, panels=panels, depth=''')
path.write_text(s)
