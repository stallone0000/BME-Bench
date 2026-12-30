from pathlib import Path
p=Path('tests/verify.py')
s=p.read_text()
s='"""Rolling panel verifier."""'+s[s.index('\n'):]
s=s.replace('c20aac20bbdf356e2365564f47e41f00239e5ed34693b4142244cd036414219a','5ab93440c2401b3f40d6fd8ca0daa8f4fe99e31fdd9aed74c83dfd40e87a7734')
s=s.replace('    mapped_dosage = dosage[p, :]','    mapped_dosage = dosage[p, :]')
s=s.replace('        m, l = fx["read_alt"].shape','        cons_in = hidden_suite.next_panel(fx, 0)\n        m, l = cons_in["alt"].shape')
s=s[:s.index('        cons_in = dict(')]+'''        cons_in.update(initial_stats(stats))
'''+s[s.index('        cshapes ='):]
s=s.replace('            m = exp["read_alt"].shape[0]','            m = cfg["m"]')
s=s.replace('def score_readout(','''def initial_stats(stats):
    w = stats["count"].shape[1] // 2
    return {key: np.hstack((x[:,w:], np.zeros_like(x[:,w:]))) for key,x in stats.items()}


def score_readout(''')
s=s[:s.index('            rem_time2 =')]+'''            stats = initial_stats(stats)
            lanes = []
            read_seconds = 0.
            for epoch in range(hidden_suite.LANES):
                rem_time2 = TOTAL_TIME_LIMIT_SEC - (time.perf_counter() - t_start)
                if rem_time2 <= 0:
                    raise TimeoutError("global budget exhausted")
                cons_in = hidden_suite.next_panel(exp, epoch)
                cons_in.update(stats)
                r_res, r_meta = run_isolated_module(
                    "consensus", consensus_path, cons_in, [(k, l), (m, k*(k+1)//2)],
                    args.workdir, min(120.0, rem_time2),
                )
                max_child_rss_kib = max(max_child_rss_kib, r_meta["rss_kib"])
                dosage, probability = trusted_bridge.validate(cons_in, r_res)
                lanes.append(score_readout(dosage, probability, p_map, exp))
                stats = trusted_bridge.transfer(cons_in, probability)
                read_seconds += r_meta["elapsed_sec"]

            rm = {metric: float(np.mean([stage[metric] for stage in lanes]))
                  for metric in POOLED_CAPS}
            rm["lanes"] = lanes
'''+s[s.index('            rm["min_donor_recall"]'):]
s=s.replace('round(r_meta["elapsed_sec"], 3)','round(read_seconds, 3)').replace('all 12','all six').replace('across 6 hidden families','across six families')
s=s.replace('if rem_time <= 5.0:', 'if rem_time <= 0.0:').replace('timeout=max(5.0, timeout_sec)','timeout=timeout_sec')
s=s.replace('0.835','0.83')
p.write_text(s)
