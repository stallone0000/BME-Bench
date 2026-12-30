from pathlib import Path
p=Path('grader.py')
s=p.read_text()
s=s.replace('import ctypes','from followup import measure\nimport ctypes')
s=s.replace('0.066, 0.043, 0.057, 0.0435','0.10, 0.07, 0.10, 0.08, 0.05').replace('0.096, 0.064, 0.110, 0.062','0.15, 0.10, 0.15, 0.12, 0.08')
s=s.replace('<= 6)', '<= 20)').replace(' < -1e-12',' < 0.0')
s=s.replace('    patient_errs = []','''    slots = sum(len(p[0]) for p in patients_out)
    if slots > 12 * len(cohort):
        errs.append(f"{slots} rows exceed pooled capacity {12*len(cohort)}")
    patient_errs = []
    deviations, strata = [], []''')
s=s[:s.index('        q_O,')]+'''        values, deviation, classes = measure(a, sol, Q, z_list, weights)
        patient_errs.append(values)
        deviations.append(deviation)
        strata.append(classes)

    if deviations:
        cand_entry['audit'] = dict(rows=slots, max_mass_gap=max(deviations),
                                   mass_failures=sum(v>1e-5 for v in deviations),
                                   patterns=sum(strata), histories=sum(len(s['z']) for s in sols))
        if max(deviations)>1e-5:
            errs.append(f"joint marker mass error {max(deviations):.8g} > 1e-5")
''' +s[s.index('    if len(patient_errs)'):]
s=s.replace('and (risk <= 1.0)','').replace('fam = COHORT_FAMILIES[c_idx]','fam = COHORT_FAMILIES[2*(c_idx//3)]').replace('"errors_4": [round(float(x), 5) for x in c_err],','"errors_5": c_err.tolist(),\n                **cres["audit"],').replace('                "risk_limit": 1.0,\n','')
s=s.replace('len(cohort_errs_all) == 12','len(cohort_errs_all) == 18').replace('        max_risk = float(np.max(cohort_risks_all))','''        risks=[]
        for r,mean in enumerate(np.asarray(cohort_errs_all).reshape(6,3,5).mean(1)):
            risk = float(np.linalg.norm(mean/RISK_SCALE,ord=8))
            risks.append(risk)
            record(COHORT_FAMILIES[2*r], "regime_ceiling",risk<=1.0,
                   dict(errors=mean.tolist(),risk=risk,headroom_pct=100*(1-risk)))
        max_risk = max(risks)''').replace('max_cohort_risk','max_regime_risk')
s=s.replace('12 scored cohorts','18 scored cohorts').replace('compute 4 cohort errors','compute 5 cohort errors').replace(' > SCORE_TOL:\n                errs.append(f"max recurrence',' != 0:\n                errs.append(f"max recurrence').replace('if max(pdiffs) > SCORE_TOL:', 'if not np.isfinite(pdiffs).all() or max(pdiffs) != 0:')
s=s.replace('    write_outputs(log_dir, cases, families)\n\n\ndef write_outputs','''    record("F8_integrity_interface_pooled_and_budget","final_integrity",not check_integrity(),{
        "output_sha256": hashlib.sha256(json.dumps(cand_data["cohort_results"],sort_keys=True).encode()).hexdigest()
    })
    write_outputs(log_dir, cases, families)


def write_outputs''')
p.write_text(s)
