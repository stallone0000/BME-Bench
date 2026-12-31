from pathlib import Path
p=Path("tests/verify_b.py")
s=p.read_text().replace("6 distinct","4 distinct").replace("<= 600s","<= 240s")
s=s[:s.index('CEILINGS_MEAN =')]+'''METRIC_KEYS = ("suppression", "subject", "change", "lateralization", "reconstruction", "quiet")
LIMITS = {
    "pooled": [.12,.034,.065,.095,.06,.06],
    "wet": [.12,.034,.065,.095,.06,.06],
    "motion": [.12,.034,.065,.095,.06,.06],
    "overlap": [.12,.034,.065,.095,.06,.06],
    "rapid": [.12,.034,.065,.095,.06,.06],
}
''' + s[s.index('MAX_RUNTIME_SEC ='):]
s=s.replace('MAX_RUNTIME_SEC = 600.0','MAX_RUNTIME_SEC = 240.0').replace('PER_COHORT_TIMEOUT_SEC = 180.0','PER_COHORT_TIMEOUT_SEC = 70.0')
s=s.replace('    metrics = {','''    quiet = np.abs(C64[:,3:14]) < .05
    metrics = {
        "quiet": float(np.sqrt(np.mean(D[:,3:14][quiet]**2))),
        "quiet_n": int(quiet.sum()),
        "suppression_n": int(sup_mask.sum()),''')
s=s.replace('                viol = [','                limits = dict(zip(METRIC_KEYS, LIMITS[spec.family]))\n                viol = [').replace('CEILINGS_SINGLE[k]', 'limits[k]')
s=s.replace('round(metrics[k], 6)','metrics[k]')
s=s[:s.index('        # 5. Global')]+'''        # Micro-average over selected scalars. Within each stratum the
        # binding session is allowed to differ from one axis to the next.
        summary_metrics = {}
        if len(cohort_metrics) == len(COHORT_SPECS):
            for group, ceilings in LIMITS.items():
                summary_metrics[group] = {}
                members = [spec.name for spec in COHORT_SPECS if group in ("pooled",spec.family)]
                for k,cap in zip(METRIC_KEYS,ceilings):
                    values = [cohort_metrics[name][k] for name in members]
                    counts = [cohort_metrics[name].get(k+"_n",1) for name in members]
                    if group == "pooled":
                        score = float(np.sqrt(np.average(np.square(values),weights=counts)))
                    else:
                        score = max(values)
                    passed = score <= cap
                    summary_metrics[group][k] = dict(value=score, ceiling=cap,
                        headroom_pct=100*(1-score/cap),passed=passed)
                    if group == "pooled":
                        record_case("pooled_"+k,"pooled",passed,f"{score:.7f} vs {cap}")
        else:
            record_case("pooled_all","pooled",False,"Incomplete cohort scores")

''' + s[s.index('        # 6. Resource'):]
s=s.replace('                r2 = w2.run_cohort(in_last, out_last)','''                r2 = w2.run_cohort(in_last, out_last)
                max_worker_rss_mib = max(max_worker_rss_mib,float(r2.get("peak_rss_mib",0)))''')
s=s.replace('        # 5. Micro','        # 5. Micro').replace('        # Micro-average','''        record_case("workspace_after_replay","contract_and_integrity",
                    _snapshot_workspace(workspace)==ws_before,"Compared workspace after replay")
        # Micro-average''')
s=s.replace('round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)','resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0').replace('round(verifier_rss_mib + max_worker_rss_mib, 2)','verifier_rss_mib + max_worker_rss_mib')
p.write_text(s)
p=Path('tests/worker_b.py')
p.write_text(p.read_text().replace('round(elapsed, 4)','elapsed').replace('round(peak_rss_kb / 1024.0, 2)','peak_rss_kb / 1024.0'))
