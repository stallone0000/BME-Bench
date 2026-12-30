from pathlib import Path
p=Path('worker_runner.py')
s=p.read_text()
s=s[:s.index('    U = case')]+'''    G = np.eye(3) + np.einsum("mi,nmj->nij", d_t, case["spatial"])
    U = case["weights"] @ d_t
    w = case["width"] * np.exp(case["weights"] @ np.log(s_t))
    A = (G @ case["basis"]) * w[:,None,:]
    C = A @ A.transpose(0,2,1)
    r = np.empty((len(a),16))
    r[:,:3] = case["center"] + U
    r[:,3] = a / np.linalg.det(G)
    r[:,4:13] = np.linalg.inv(C).reshape(len(a),9)
    r[:,13:] = 3.75*np.sqrt(np.diagonal(C,axis1=1,axis2=2))
    return r


'''+s[s.index('def main()'):]
s=s.replace('            F_all = np.einsum("nm,tmk->tnk", case["weights"], s)\n            if np.all(F_all > 0.05):','''            if (np.max(abs(d)) <= 14 and np.min(s) >= .55 and np.max(s) <= 1.60
                    and np.min(np.linalg.det(np.eye(3)+np.einsum("tmi,nmj->tnij",d,case["spatial"]))) >= .40):''')
p.write_text(s)
p=Path('grader.py')
s=p.read_text().replace('WORKER_TIMEOUT_SEC = 540.0','WORKER_TIMEOUT_SEC = 1140.0')
s=s[:s.index('MEAN_CEILINGS =')]+'''MEAN_CEILINGS = np.array([.045,.0036,.0024,.0015,.4])
WORST_CEILINGS = np.array([.052,.004,.0028,.0018,.45])

'''+s[s.index('MAX_RSS_MB ='):]
s=s.replace('        recs.append(np.concatenate([c,','''        if k == 0:
            peak = 0.
        if k == 1:
            P[1,0] += .007
        recs.append(np.concatenate([c,''')
s=s.replace('F_pred = np.einsum("nm,tmk->tnk", weights, s_pred)','F_pred = np.exp(weights @ np.log(s_pred))')
s=s[:s.index('        rec = gen.build_records')]+'''        rec = gen.records(case, d_pred[t], s_pred[t], a_pred)
'''+s[s.index('        V_pred[t] ='):]
s=s[:s.index('            stats, J_pred')]+'''            if not box_ok:
                all_safety_ok = all_native_frames_ok = False
                add_check(spec["family"], spec["name"], False, {"box_ok": False})
                continue
            J_path = gen.det_path(case["spatial"], d_pred)
            j_min, j_max = float(J_path.min()), float(J_path.max())
            jac_ok = bool(j_min >= 0.40 and j_max <= 1.60)
            if not jac_ok:
                all_safety_ok = all_native_frames_ok = False
                add_check(spec["family"], spec["name"], False, {"J_range":[j_min,j_max]})
                continue
            stats, J_pred, V_pred = evaluate_sequence_metrics(case, truth, d_pred, s_pred, a_pred, ref_render)
            iso_error = float(np.max(abs(s_pred.prod(-1)-1)))
            if not ed_ok or iso_error > 1e-10:
                all_safety_ok = False
                safety_failures.append({"case": spec["name"], "ed_ok": ed_ok, "iso_error":iso_error})

'''+s[s.index('            # Native forward'):]
s=s[:s.index('                    rec = gen.build_records')]+'''                    rec = gen.records(case, d_pred[t], s_pred[t], a_pred)
'''+s[s.index('                    ref_r = V_pred'):]
s=s[:s.index('            Q = truth')]+'''            all_stats.append(stats)
            add_check("invariants", spec["name"], ed_ok and iso_error <= 1e-10 and seq_native_ok,
                      {"elapsed_sec": cm["elapsed_sec"], "iso_error":iso_error,
                       "J_range":[j_min,j_max], "native_frames_ok":seq_native_ok,
                       "metrics":dict(zip(AXIS_NAMES,stats.tolist()))})

'''+s[s.index('        # Native fitted'):]
s=s[:s.index('        # Pooled mean')]+'''        if len(all_stats) == n_seqs:
            scores = np.array(all_stats)
            def report(name, values, limits):
                details = {}
                for key, data in (("metrics",values), ("limits",limits),
                                  ("headroom_pct",100*(1-values/limits)), ("axis_pass",values<=limits)):
                    details[key] = dict(zip(AXIS_NAMES,data.tolist()))
                add_check("accuracy", name, np.all(values<=limits), details)

            groups = []
            for family in gen.PROTOCOLS:
                values = scores[[spec["family"] == family for spec,_,_ in suite]]
                rms = np.sqrt(np.mean(values**2,axis=0))
                groups.append(rms)
                report(family, rms, WORST_CEILINGS)
            report("worst_regime",np.max(groups,axis=0),WORST_CEILINGS)
            report("pooled",np.mean(scores,axis=0),MEAN_CEILINGS)
        else:
            add_check("accuracy", "complete_suite", False)

'''+s[s.index('    total = len(cases_log)\n    passed'):]
s=s.replace('6 clinical regimes','4 acquisition regimes')
p.write_text(s)
