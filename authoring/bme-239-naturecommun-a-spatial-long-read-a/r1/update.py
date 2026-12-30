from pathlib import Path
p=Path('grade.py')
s=p.read_text().replace('"""Blind independent hidden verifier for spatial long-read reconstruction."""','"""Causal verification of spatial molecule calls."""')
s=s.replace('sim.generate_whitelist(rng3, 8, "standard")','[sim.random_dna(rng3,14) for _ in range(8)]').replace('sim.generate_whitelist(rng4, 128, "combined")','[sim.random_dna(rng4,14) for _ in range(128)]')
i=s.index('        def run_panel(')
j=s.index('        # Step 3',i)
s=s[:i]+'''        def run_panel(wl, reads=None, *, catalog=None, waves=None):
            if waves is None:
                waves = [reads]
            calls = []
            for epoch, wave in enumerate(waves):
                req = {"cmd":"next", "reads":wave}
                if not epoch:
                    req.update(cmd="begin", whitelist=wl, catalog=catalog or {})
                send_msg_timeout(req_w, req, deadline)
                resp = recv_msg_timeout(resp_r, deadline)
                if resp.get("status") != "ok":
                    raise RuntimeError(resp.get("error", "worker error"))
                calls.append(resp["output"])
            return metrics.merge(wl, waves, calls)

'''+s[j:]
s=s.replace('        # Step 4: Suite B - 12 Regimes x 3 Independent Panels = 36 Hidden Panels','        # Each batch is sent only after the preceding one has been committed.')
s=s.replace('cfg["name"]','cfg[0]').replace('range(3):\n                seed = 20261230 + r_idx * 100 + p_idx','range(sim.PANELS):\n                seed = 4187110 + r_idx * 100 + p_idx')
s=s.replace('wl, reads, truth = sim.generate_panel(cfg, seed)','wl, short, waves, truth = sim.generate_panel(cfg, seed)\n                reads = sum(waves, [])').replace('                    out = run_panel(wl, reads)','                    out = run_panel(wl, catalog=short, waves=waves)')
s=s.replace('/ 3.0','/ sim.PANELS').replace('for k, (_, reg_lim) in metrics.LIMITS.items():','for k, reg_lim in metrics.LIMITS[rname].items():').replace('== 12:', '== len(sim.REGIMES):').replace('for k, (agg_lim, _) in metrics.LIMITS.items():','for k, agg_lim in metrics.LIMITS["pooled"].items():').replace('Not all 12 regimes','Not all regimes')
p.write_text(s)
p=Path('metrics.py')
s=p.read_text()
s=s[:s.index('LIMITS =')]+'''AXES = ("spatial","identity","family","phantom","lost_rep")
LIMITS = {k:dict.fromkeys(AXES,.15) for k in ("wash","burst","dropout","crowd","short","reload","pooled")}


'''+s[s.index('def is_valid_umi'):]
s=s[:s.index('def aggregate_regimes')]+'''def aggregate_regimes(regime_means):
    return {k:sum(row[k] for row in regime_means)/len(regime_means) for k in AXES}


def merge(wl, waves, calls):
    """Validate local decisions, union by gene and key, then reduce local winners."""
    families = defaultdict(list)
    winners = defaultdict(list)
    blocks = []
    offset = 0
    for wave, out in zip(waves, calls, strict=True):
        blocks.extend(r[1] for r in wave)
        seen = set()
        keys = set()
        if type(out) is not list:
            raise ValueError("expected family list")
        for rep, (tag,u), ids in out:
            if type(tag) is not str or tag not in wl or not is_valid_umi(u):
                raise ValueError("invalid key")
            if type(ids) is not list or not ids or any(type(i) is not int or
                    not offset <= i < len(blocks) for i in ids):
                raise ValueError("membership outside current epoch")
            if ids != sorted(set(ids)) or seen.intersection(ids):
                raise ValueError("duplicate or unordered read")
            seen.update(ids)
            genes = {wave[i-offset][0] for i in ids}
            if len(genes) != 1 or type(rep) is not int or rep != choose_rep(blocks, ids):
                raise ValueError("gene or local rank mismatch")
            k = genes.pop(),tag,u
            if k in keys:
                raise ValueError("duplicate local family")
            keys.add(k)
            families[k].extend(ids)
            winners[k].append(rep)
        offset += len(wave)
    return [(choose_rep(blocks, winners[k]), k[1:], ids) for k,ids in families.items()]
'''
p.write_text(s)
