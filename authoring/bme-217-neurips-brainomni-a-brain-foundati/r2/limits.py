from pathlib import Path
v=Path('tests/verifier.py')
s=v.read_text()
s=s[:s.index('POOLED_LIMITS =')] + '''METRICS = ("rms_recovery", "mae_p", "mae_f", "mae_d", "mae_base")
POOLED_LIMITS = dict(zip(METRICS, (.082, .210, .118, .076, .264)))
CEILINGS = {
    name: dict(zip(METRICS, (recovery, .214, .121, playback, .271)))
    for name, recovery, playback in (
        ("slip", .080, .077),
        ("ocular", .084, .077),
        ("burst", .087, .080),
        ("memory", .085, .080),
    )
}

''' + s[s.index('CALL_TIMEOUT_SEC ='):]
s=s.replace('    rms_z = float(np.sqrt(np.mean(dz * dz)))\n','').replace('    rms_h = float(np.sqrt(np.mean(lh_dz * lh_dz)))','    stacked = np.vstack((dz,lh_dz))\n    rms_recovery = float(np.sqrt(np.mean(stacked**2)))')
s=s.replace('        "rms_z": rms_z,\n        "rms_h": rms_h,','        "rms_recovery": rms_recovery,')
s=s.replace('                    reg_name = reg["regime"]','                    reg_name = reg["regime"]\n                    limits = CEILINGS[reg_name]').replace('REGIME_LIMITS','limits')
s=s.replace('                s_errs = check_hard_limits(smoke_p, s_resp)\n                max_rss_mib = max(max_rss_mib, s_resp.get("rss_kib", 0) / 1024.0)','                s_errs = check_hard_limits(smoke_p, s_resp)')
s=s.replace('    if len(cls_node.body) != 1','    if len(tree.body) != 1 or len(cls_node.body) != 1')
s=s.replace('                            "means": reg_mean,','                            "means": reg_mean,\n                            "limits": limits,')
v.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s[:s.index('| Error per recording')] + '''The regimes emphasize rapid movement (slip), strong monitor pickup (ocular), persistent contact faults with interval losses (burst), and delayed response (memory). Each contains all nuisance processes. The recovery error stacks the 16 current errors and 16 missing-channel field errors vertically in their calibrated units. Compute one RMS across all 32 rows and all 512 samples. All limits below are upper bounds.

| Error per recording | Pooled | Slip | Ocular | Burst | Memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMS of stacked Z − J and L[H,:] (Z − J) | 0.082 | 0.080 | 0.084 | 0.087 | 0.085 |
| MAE(P − Y) | 0.210 | 0.214 | 0.214 | 0.214 | 0.214 |
| MAE of abs(F(P)) − abs(F(Y)) | 0.118 | 0.121 | 0.121 | 0.121 | 0.121 |
| MAE of D(P) − D(Y) | 0.076 | 0.077 | 0.077 | 0.080 | 0.080 |
| MAE of D0(P0) − D0(Y) | 0.264 | 0.271 | 0.271 | 0.271 | 0.271 |

''' + s[s.index('F multiplies'):]
s=s.replace('all six pooled and twenty-four regime','all five pooled and twenty regime')
p.write_text(s)
p=Path('tests/worker_runner.py')
s=p.read_text().replace('        if "L" in p_in:', '        if "L" not in p_in:\n            mutated.append("deleted:L")\n        else:')
p.write_text(s)
