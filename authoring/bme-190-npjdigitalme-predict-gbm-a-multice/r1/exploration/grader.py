from pathlib import Path
import hashlib,re
p=Path('tests/b_grader.py')
s=p.read_text().replace('Independent Blind Hidden Verifier','Coupled acquisition and target verifier')
for file in ['pipeline.py','evaluation/metrics.py']:
 s=re.sub(f'"{file}": "[a-f0-9]+"',f'"{file}": "{hashlib.sha256((Path("environment")/file).read_bytes()).hexdigest()}"',s)
s=s.replace('evaluate_pair_metrics, transport_recurrence','evaluate_pair_metrics, mass_reference')
s=s[:s.index('POOLED_LIMITS =')]+'''AXES = ("disp_mm", "target_disp_mm", "log_vol", "rec_transport")
CAPS = {
    "pooled": (.25,.25,.025,.06),
    "motion": (.25,.25,.025,.06),
    "distortion": (.25,.25,.025,.06),
    "resection": (.25,.25,.025,.06),
    "compound": (.25,.25,.025,.06),
}
POOLED_LIMITS = dict(zip(AXES, CAPS["pooled"]))

'''+s[s.index('SAFEGUARD_MAX_ABS_DISP'):]
s=s.replace('CASES_PER_REGIME = 6','CASES_PER_REGIME = 24').replace('MASTER_SEED = 20260419','MASTER_SEED = 7319462')
s=s.replace('all 12 hidden regimes x 6 pairs = 72 pairs','all acquisition strata').replace('all 72 cases','all cases').replace('all 72 pairs','all pairs')
s=s.replace('    if not np.issubdtype(arr.dtype, np.number):','    if arr.dtype.kind not in "iuf":')
s=s.replace('                and np.all(np.isfinite(cov))','                and cov.dtype.kind in "iuf"\n                and np.all(np.isfinite(cov))')
s=s.replace('or not np.issubdtype(cov_out.dtype, np.number)','or cov_out.dtype.kind not in "iuf"')
s=s.replace('            if schema_errs:', '''            for key, shape in (("mass", (2,)+S), ("volume_coverage", (2,2))):
                v = out.get(key)
                if (not isinstance(v, np.ndarray) or v.shape != shape or
                        v.dtype.kind not in "iuf" or not np.all(np.isfinite(v))):
                    schema_errs.append(f"{key} invalid")
            if schema_errs:''')
s=s.replace('            if not p0_exact:', '''            mass = mass_reference(case["follow"], g_out, case["spacing"])
            truth = mass_reference(case["follow"], case["g_star"], case["spacing"])
            plans = (case["plan0_true"], case["plan1_true"])
            v_cov = compute_coverage(plans, mass)
            expected = np.array([(case["follow"] == 3).sum(), np.isin(case["follow"], [1,3]).sum()])
            if (np.min(out["mass"]) < 0 or np.max(np.abs(out["mass"]-mass)) > 1e-9
                    or np.max(np.abs(out["mass"].sum(axis=(1,2,3))-expected)) > 1e-9):
                safeguard_errs.append("nonconservative volume transfer")
            if np.max(np.abs(out["volume_coverage"]-v_cov)) > SAFEGUARD_COV_TOL:
                safeguard_errs.append("volume coverage mismatch vs g")
            m["cov_max_diff"] = max(m["cov_max_diff"], float(np.max(np.abs(v_cov-compute_coverage(plans, truth)))))
            push = (np.abs(mass-truth).sum(axis=(1,2,3))/expected).mean()
            m["rec_transport"] = .5*(m["rec_transport"]+push)
            if not p0_exact:''')
s=s.replace('r_idx in (0, 7)','r_idx in (0, 3)').replace('Family 5 & 6: Per-Regime SLAs (Low-noise regimes vs High-noise regimes)','Family 5: Per-regime SLAs')
s=s[:s.index('        fam = "per_regime')]+'''        fam = "regime_" + spec.name
        limits = dict(zip(AXES, CAPS[spec.name]))
'''+s[s.index('        rm = regime_metrics'):]
s=s.replace('round(val, 6)','val').replace('        "detail": detail','        "detail": detail')
s=s.replace('        for c_idx in range(CASES_PER_REGIME):','        print(spec.name, round(time.monotonic()-t0,2), flush=True)\n        for c_idx in range(CASES_PER_REGIME):')
s=s.replace('            compact_m = {','            compact_m = {')
p.write_text(s)
