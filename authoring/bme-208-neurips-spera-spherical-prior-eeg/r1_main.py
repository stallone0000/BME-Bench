        def check(group, metric, passed, **details):
            cases.append(dict(name=group+"."+metric, passed=bool(passed), **details))

        def grade(group, rows):
            values = aggregate(rows)
            print(group, [round(v, 6) for v in values], flush=True)
            for key, value, limit in zip(METRICS, values, LIMITS[group]):
                check(group, key, value <= limit, value=round(value, 7), ceiling=limit,
                      headroom_pct=round(100*(1-value/limit), 3))

        all_rows = []
        for i, name in enumerate(REGIMES):
            rows = []
            for k in range(PER_GROUP):
                args = (cand_net, cand_config, cand_spatial, ref_config, ref_spatial,
                        name, SEED + 10000*i + k)
                packet, hidden, outputs = acquire(*args)
                if k == 0:
                    repeat = acquire(*args)[2]
                    check("contract", name+"_replay", all(
                        a.shape == b.shape and np.allclose(a, b, atol=tol, rtol=0)
                        for a, b, tol in zip(outputs, repeat, (1e-5, 1e-6, 1e-6))))
                rows.append(evaluate_recording(ref_views, ref_teacher, packet, hidden, *outputs))
            grade(name, rows)
            all_rows.extend(rows)
        grade("pooled", all_rows)
        check("contract", "probe", module_state_digest(cand_net) == probe_digest_before)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        check("resource", "memory", rss <= MAX_RSS_KIB)
        for group in sorted({c["name"].split(".")[0] for c in cases}):
            subset = [c["passed"] for c in cases if c["name"].startswith(group+".")]
            families[group] = {"passed": all(subset), "pass": sum(subset), "total": len(subset)}
        write_results(cases, families, dict(elapsed_sec=round(time.perf_counter()-t_start, 2),
                      peak_rss_mib=round(rss/1024, 2), recordings_evaluated=len(all_rows),
                      pooled_scores=dict(zip(METRICS, aggregate(all_rows)))))
