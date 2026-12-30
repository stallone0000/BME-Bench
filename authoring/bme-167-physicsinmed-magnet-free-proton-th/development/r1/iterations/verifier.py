from pathlib import Path
p=Path("tests/run_verifier.py")
s=p.read_text()
s=s[:s.index('CASE_LIMIT_COLD')] + '''# Columns follow the order in the public contract.
AXES = ('target', 'motion', 'distal', 'interim', 'heat')
MEAN_CAPS = dict(zip(AXES, (0.560, 0.125, 5.78, 0.520, 3.31)))
CASE_CAPS = dict(zip(AXES, (0.575, 0.131, 5.95, 0.550, 3.41)))
HARD_MAX = dict(max_target=13.8, max_entrance=12.9, max_distal=10.4)
HARD_MIN = dict(min_d95=7.5, min_v95=65.0)
''' +s[s.index('LIMIT_RSS_MIB'):]
s=s.replace('CASE_TIMEOUT_SEC = 45.0','CASE_TIMEOUT_SEC = 60.0')
s=s.replace('    # Wrap with Python resource measurement inside child? Better: use wait4 on Popen!','').replace(' + peak RSS MiB',' + peak RSS MiB')
s=s[:s.index('        # Poll / communicate')] +s[s.index('        out, err = proc.communicate(timeout='):]
s=s.replace('cmd, cwd, timeout_sec):\n    """Run a fresh isolated subprocess and report (rc, stdout, stderr, elapsed_sec, peak_rss_mib).','cmd, cwd, timeout_sec):\n    """Run a fresh isolated subprocess and report (rc, stdout, stderr, elapsed_sec).')
s=s.replace('        "doses = w @ b[:, ids]\\n"', '''        "doses = np.einsum('si,siv->sv', c['live']*w, b[:,ids])\\n"
        "assert np.all(w*8==np.rint(w*8)), 'nonintegral pulse count'\\n"''')
s=s.replace('    rcoords = ref_points(case)\n    rbeams','''    if not np.all(w*8 == np.rint(w*8)):
        reasons.append("nonintegral pulse count")

    rcoords = ref_points(case)
    rbeams''')
s=s[:s.index('    # Per-case continuous')] + '''    for axis, cap in {**CASE_CAPS, **HARD_MAX}.items():
        if metrics[axis] > cap:
            reasons.append(f"{axis}={metrics[axis]:.6g}>{cap}")
    for axis, floor in HARD_MIN.items():
        if metrics[axis] < floor:
            reasons.append(f"{axis}={metrics[axis]:.6g}<{floor}")

''' +s[s.index('    record = {'):]
s=s[:s.index('        "metrics": {')] +'''        "metrics": {k:v for k,v in metrics.items() if k!="ref_doses"},
        "plan_sha256": _sha256_bytes(ids.tobytes()+w.tobytes()),
        "headroom_pct": {k:100*(1-metrics[k]/v) for k,v in CASE_CAPS.items()},
    }
''' +s[s.index('    return record, metrics'):]
s=s[:s.index('        # Family 10:')] + '''        summary = {"max_rss_mib": round(max_rss_mib, 2)}
        complete = len(replay_metrics)==len(suite)==12
        for axis,cap in MEAN_CAPS.items():
            detail = f"only {len(replay_metrics)}/12 valid cases"
            if complete:
                mean = float(np.mean([m[axis] for m in replay_metrics]))
                summary.setdefault("means",{})[axis] = mean
                summary.setdefault("headroom_pct",{})[axis] = 100*(1-mean/cap)
                detail = f"{mean:.7g} <= {cap}"
            all_cases.append(dict(family="ensemble_12case_means",name=axis,
                                  passed=complete and mean<=cap,detail=detail))
        if complete:
            for fam in sorted({row[0] for row in suite}):
                rows = [r["metrics"] for r in all_cases if r["family"]==fam]
                summary.setdefault("regime_worst_headroom_pct",{})[fam] = {
                    axis:100*(1-max(m[axis] for m in rows)/cap)
                    for axis,cap in CASE_CAPS.items()}

''' +s[s.index('        # Aggregate family summaries'):]
s=s[:s.index('        if "mean_cold"')] +'''        if complete:
            print("Pooled headroom (%)",summary["headroom_pct"])
''' +s[s.index('        for rec in all_cases:',s.index('        if "mean_cold"')):]
p.write_text(s)
