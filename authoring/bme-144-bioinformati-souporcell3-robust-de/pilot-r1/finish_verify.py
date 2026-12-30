from pathlib import Path
p=Path('tests/verify.py')
s=p.read_text()
s=s.replace('import math\n','')
s=s[:s.index('EXP_CAPS =')]+'''AXES = ("dosage_rms", "singlet_rms", "escape_rms", "doublet_loss", "pair_error")
REGIME_CAPS = {
    "Skew":        (.205, .233, .50, 2.65, .62),
    "Sibships":    (.195, .226, .47, 2.42, .58),
    "Coincidence": (.197, .245, .52, 2.63, .63),
    "Expression":  (.196, .210, .46, 2.06, .48),
    "Background":  (.200, .225, .53, 2.48, .58),
    "Compound":    (.199, .230, .49, 2.72, .65),
}
POOLED_CAPS = dict(zip(AXES, (.194, .219, .48, 2.38, .57)))
'''+s[s.index('TOTAL_TIME_LIMIT_SEC'):]
s=s[:s.index('    singlet_loss =')]+'''    singlet_rms = float(np.sqrt(np.mean((1-p_sing)**2)))
    leakage = probability[dub_mask,:k].sum(axis=1)
    escape_rms = float(np.sqrt(np.mean(leakage**2)))

'''+s[s.index('    # Doublet metrics'):]
s=s.replace('        "escape_loss": escape_loss,\n        "singlet_loss": singlet_loss,','        "escape_rms": escape_rms,').replace('        "false_doublet_mass": false_doublet_mass,\n','')
s=s.replace('    # 3. Run all six independent biomedical experiments across six families','    # 3. Run independent experiments within each regime.').replace('    exp_metrics = []','    exp_metrics = []\n    regimes = {name: [] for name in REGIME_CAPS}')
s=s.replace('            exp_metrics.append(rm)','            exp_metrics.append(rm)\n            regimes[fam_name].append(rm)')
s=s[:s.index('            for metric_key, cap in EXP_CAPS')]+s[s.index('            add_case(\n                cases, families, fam_name, exp_name,'):]
s=s.replace('    # 4. Pooled SLA caps across all six experiments + resource/workspace budget checks','''    # 4. Require both the regime-specific and the pooled caps.
    regime_summary = {}
    for family, caps in REGIME_CAPS.items():
        subset = regimes[family]
        if len(subset) != 3:
            add_case(cases, families, family, "regime_caps", False, "incomplete regime")
            continue
        values = {key: float(np.mean([trial[key] for trial in subset])) for key in AXES}
        regime_summary[family] = values
        failures = [f"{key}={values[key]:.6f}>{cap}" for key,cap in zip(AXES,caps)
                    if values[key] > cap]
        add_case(cases, families, family, "regime_caps", not failures,
                 "; ".join(failures) or "PASS", metrics=values)
''')
s=s.replace('        "pooled": {k_: round(v_, 6) for k_, v_ in pooled_summary.items()},','        "regimes": regime_summary,\n        "pooled": pooled_summary,')
s=s.replace('stats["count"][:, :5]', 'stats["count"][:, -5:]').replace('stats["total"][:, :5]', 'stats["total"][:, -5:]')
p.write_text(s)
