from pathlib import Path
p=Path('tests/verify.py')
s=p.read_text().replace('sys.path.insert(0, str(WORKSPACE))','sys.path.append(str(WORKSPACE))').replace('SCANS_PER_REGIME = 4','SCANS_PER_REGIME = 6').replace('710400','810703').replace('"loads"', '"exchange"')
i=s.index('    # 2. Spectrum')
j=s.index('    # 6. Response')
k=s.index('    return {\n        "gain"')
s=s[:i]+'''    n = mask.shape[0]
    both = np.tile(mask, (2,1))

    def indices(P):
        Ht = P[..., 2] + P[..., 3]
        return np.stack([P[..., 2]/Ht, Ht, P[..., 4]], axis=-1)

    def rms(field):
        return float(np.sqrt(np.mean(field**2)))

    def normalized(R):
        return R / R.sum(-1, keepdims=True)

    e_spec = 100*rms((normalized(R_est)-normalized(R_true))[both])
    error = indices(P_est)-indices(P_true)
    e_oxy = rms(error[both, 0])
    e_change = rms((error[:n,:,0] - error[n:,:,0])[mask])
    edges = []
    for plane in np.split(error, 2):
        edges.extend([np.diff(plane,axis=1)[mask[:, :-1] & mask[:, 1:]],
                      np.diff(plane,axis=0)[mask[:-1] & mask[1:]]])
    e_detail = rms(np.concatenate(edges))
    e_resp = float(np.mean([response(rt,re,mask,model,imaging_mod)
                            for rt,re in zip(np.split(R_true,2), np.split(R_est,2))]))

'''+s[k:s.index('def validate_outputs')].replace('e_loads','e_change')+'''def response(R_true, R_est, mask, model, imaging_mod):
'''+s[j:k]+'''    return e_resp


def balance_error(P):
    start, end = np.split(P, 2)
    change = end-start
    return max(float(np.max(np.abs(change[..., [0, 1, 4]]))),
               float(np.max(np.abs(change[..., 2]+change[..., 3]))),
               float(np.max(change[..., 2])), float(np.max(-change[..., 3])))


'''+s[s.index('def validate_outputs'):]
s=s.replace('48 hidden scans across 12','36 hidden pairs across 6').replace('48 outputs','36 outputs').replace('all_48_scans','all_36_pairs').replace('48 scans','36 pairs').replace('[4, 47]  # one from R02, one from R12','[6, 35]')
s=s.replace('                # Determinism', '''                if all_valid:
                    drift = max(balance_error(P) for _, P in outputs.values())
                    add_case("physical_balance", "closed_exchange", drift <= 1e-7,
                             f"max violation={drift:.9g}", {"value":drift, "limit":1e-7})

                # Determinism''')
s=s.replace('if Gp is None:', 'if Gp is None or balance_error(Pp) > 1e-7:').replace('if Gp is None or balance_error(Pp) > 1e-7:', 'if Gp is None:')
s=s.replace('                rc_p, _, _, msg_p', '                rc_p, elapsed_p, peak_p, msg_p')
s=s.replace('det_ok = rc_p == 0 and all_valid','det_ok = rc_p == 0 and all_valid and peak_p <= MEM_LIMIT_BYTES').replace('f"max_abs_diff={max_diff:.3e}" if det_ok else f"rc={rc_p}, {msg_p}",','f"max_abs_diff={max_diff:.3e}" if det_ok else f"rc={rc_p}, {msg_p}",\n                    {"elapsed_sec": elapsed_p, "peak_rss_bytes":peak_p},')
s=s.replace('    total = len(cases)','''        add_case("integrity_and_anti_bypass", "protected_after",
                 all(sha256_file(WORKSPACE/name) == value
                     for name, value in IMMUTABLE_SHA256.items())
                 and check_ast_file("DataPath.py", "DataPath", "estimate_gain")[0]
                 and check_ast_file("run_parameter_images.py", "ParameterImages", "recover")[0])
    total = len(cases)''')
s=s[:s.index('    # Require full')]+'''    expected = 10 + (1 + len(phantoms.REGIMES))*len(LIMITS_POOLED)
    all_ok = n_fail == 0 and total == expected
'''+s[s.index('    reward = 1.0'):]
p.write_text(s)
