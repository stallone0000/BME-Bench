from pathlib import Path
p=Path('../../../tasks')/Path.cwd().parent.name/'tests/verify.py'
s=(Path('../../../easy-pool')/(Path.cwd().parent.name+'__round-1')/'tests/verify.py').read_text()
def replace(start,end,x):
    global s
    a=s.index(start)
    s=s[:a]+x+s[s.index(end,a):]
s=s.replace('Independent blind hidden verifier','Causal bench verifier').replace('MASTER_SEED = 20261230168','MASTER_SEED = 86233174')
s=s.replace('["Oblique", "Split", "Shadow", "Late", "Memory", "Dropout"]','["Oblique", "Shadow", "Memory", "Dropout"]').replace('SESSIONS_PER_REGIME = 72','SESSIONS_PER_REGIME = 100')
s=s.replace('["commission", "delay", "transmission", "field", "half_max", "exposure"]','["commission", "tracking", "peak", "field", "half_max", "thermal"]')
replace('    "Split": {','    "Shadow": {','')
replace('    "Late": {','    "Memory": {','')
s=s.replace('regime == "Split"', 'regime == "Dropout"')
s=s.replace('    # Trajectory','    # Trajectory')
replace('    # Trajectory','    def rand_weights','')
replace('    # Requested therapeutic','    # Epoch 0','')
s=s.replace('        "drive": drives[0],','        **thermal_parameters(rng,axis,regime),')
replace('    # Epochs 1..8 monitor','def serialize_packet','''    stream = sequence(rng, ep0, K, regime, rand_weights, rho, beta, sd, lag, N, ms, X0)
    return f_args, K, stream


''' + Path('physics.py').read_text())
s=s.replace('            os.setgid(65534)','            os.setgroups([])\n            os.setgid(65534)')
s=s.replace('6 * 72 = 432','4 * 100 = 400').replace('6 regimes × 6 metrics = 36','4 regimes × 6 metrics = 24')
replace('                sess = generate_session','                rec_bytes:', '''                ref_args, K_ref, stream = generate_session(ref_net, reg, s_idx)
                initial, state, truth, heat = next(stream)
                sess = {"ep0": initial, "updates": []}
                Q = initial["drive"].shape[1]

''')
s=s.replace('zip(sess["ref_args"], args_sub)','zip(ref_args, args_sub)').replace('                    err = float(np.max(np.abs(sub_arr','                    all_finite &= bool(np.isfinite(sub_arr).all())\n                    err = float(np.max(np.abs(sub_arr').replace('                k_err = float','                all_finite &= bool(np.isfinite(K_sub).all())\n                k_err = float')
replace('                E_sub =', '                derrs =', '''                estimated_heat = np.zeros((12,)*3)
                worst_peaks = []
                pkt = initial
''')
s=s.replace('                        pkt = sess["updates"][e - 1]','                        pkt, state, truth, heat = next(stream)\n                        sess["updates"].append(pkt)')
s=s.replace('X_true[e, :16]', 'state[:16]').replace('X_true[e, 16:]','state[16:]')
replace('                    T_e = truths','                if not all_finite:', '''                    p, t = V_e.reshape(-1,1728), truth.reshape(-1,1728)
                    submitted_pk, actual_pk = p.max(1), t.max(1)
                    positive_peaks &= bool(np.all(submitted_pk > 0.))
                    worst = float(np.max(abs(submitted_pk/actual_pk - 1.)))
                    worst_peaks.append(worst)
                    max_peak_rel_err = max(worst, max_peak_rel_err)
                    field_ep.append(np.mean(np.linalg.norm(p-t,axis=1)/np.linalg.norm(t,axis=1)))
                    mp, mt = p >= .5*submitted_pk[:,None], t >= .5*actual_pk[:,None]
                    hm_ep.append(np.mean(1. - 2.*(mp & mt).sum(1)/(mp.sum(1)+mt.sum(1))))
                    estimated_heat = heat_update(initial,pkt,V_e,estimated_heat)
                    exp_ep.append(np.linalg.norm(estimated_heat-heat)/np.linalg.norm(heat))

''')
s=s.replace('                    float(np.mean(derrs)),\n                    float(np.mean(aerrs)),','                    float(np.mean(np.hypot(2*np.pi*.4*np.array(derrs[1:]), aerrs[1:]))),\n                    float(np.mean(worst_peaks)),')
s=s.replace('        peak_rel_violations = 0\n','')
replace('            ("invariants.peak_relative_error"', '        ]\n        for cid', '')
s=s.replace('    ms = cfg["ms"].copy()','    ms = .80 * cfg["ms"]')
s=s.replace('    sd = float(rng.uniform(*cfg["sd"]))','    sd = 1.25 * float(rng.uniform(*cfg["sd"]))')
s=s.replace('if regime == "Oblique":\n        elev','if regime == "Oblique":\n        elev')
s=s.replace('tmpdir_path = pathlib.Path','tmpdir_path = pathlib.Path')
p.write_text(s)
