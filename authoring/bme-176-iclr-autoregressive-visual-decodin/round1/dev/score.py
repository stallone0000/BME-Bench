from pathlib import Path
p=Path('tests/verify.py')
s=p.read_text()
import re
params={1:(9.32,.72,.26),3:(10.5,.33,.28),4:(4.95,.72,.25),7:(6.8,.5,.20),8:(5.,.22,.53),11:(14.6,.72,.36)}
lines=[x for x in s.splitlines() if 'dict(name=' in x]
specs=[]
for i,(snr,cue,sc) in params.items():
    line=lines[i]
    line=re.sub('snr=[.0-9]+,',f'snr={snr}, cue={cue},',line)
    line=re.sub('scatter=[.0-9]+,',f'scatter={sc},',line)
    specs.append(line)
s=s[:s.index('REGIME_SPECS =')]+'REGIME_SPECS = [\n'+'\n'.join(specs)+'\n]\n\n\n'+s[s.index('def sha256_bytes'):]
s=s.replace('N: int = 384','N: int = 640').replace('N = 320','N = 640').replace('Twelve Quantitative Regimes (N=320 each)','Six quantitative regimes (N=640 each)').replace('12 regimes','6 regimes').replace('len(regime_results) == 12','len(regime_results) == len(REGIME_SPECS)').replace('import copy\n','').replace('copy.deepcopy(model)','calibration.instrument()')
s=s.replace('            out_inf = inverse.infer(p)','''            early = prefix(p)
            snap_early = snapshot_payload(early)
            valid, reason, pe, me = validate_infer_output(inverse.infer(early), N)
            if not valid or snap_early != snapshot_payload(early):
                raise ValueError("Early readout invalid or input changed: " + reason)
            # Irrevocable first release. Only frozen arrays enter the risks.
            pe, me = pe.copy(), me.copy()
            out_inf = inverse.infer(p)''')
s=s.replace('            # Render all N','            P, M = P.copy(), M.copy()\n            # Render all N')
s=s[:s.index('            m_brier =')] + '''            preview = np.einsum("nj,njd->nd", pe[:,0], me)
            m_early = float(np.sqrt(np.mean((preview - e_true)**2)))
            def loss(x):
                return -np.log(np.maximum(1e-12,(x*H[:,:x.shape[1]]).sum(-1))).mean()
            m_logloss = float((loss(pe[:,:4]) + loss(P)) / 2)
''' + s[s.index('            Y = np.einsum'):]
s=s[:s.index('            rmet =')] + '''            rmet = dict(early=m_early, coord=m_coord, logloss=m_logloss,
                        contrast=m_contrast, loc=m_loc, false=m_false,
                        infer_sec=round(t_inf,3), render_sec=round(t_rnd,3))
            regime_results.append(rmet)

''' + s[s.index('            failed_keys ='):]
s=s.replace('brier','early').replace('    "early": 0.385','    "early": 0.765').replace('    "early": 0.459','    "early": 0.797')
s=s.replace('        out1 = inverse.infer(dp)','        dp = prefix(dp)\n        out1 = inverse.infer(dp)').replace('        out2 = inverse.infer(dp)\n        ok1, msg1, P1, M1 = validate_infer_output(out1, 8)','        ok1, msg1, P1, M1 = validate_infer_output(out1, 8)\n        if ok1:\n            P1, M1 = P1.copy(), M1.copy()\n        out2 = inverse.infer(dp)')
s=s.replace('                ok_r2,','                out1 = out1.clone()\n                ok_r2,')
s=s.replace('    monitor = RenderMonitor(model)','    monitor = RenderMonitor(model)')
s=s.replace('f"Only {len(regime_results)}/6','f"Only {len(regime_results)}/6')
s=s.replace('for spec in REGIME_SPECS:', 'for spec in REGIME_SPECS:')
s=s.replace('    if max_diff > CONSISTENCY_TOL:', '    if not np.isfinite(max_diff) or max_diff > CONSISTENCY_TOL:')
s=s.replace('    all_regimes_executed = True','    all_regimes_executed = True')
p.write_text(s)
