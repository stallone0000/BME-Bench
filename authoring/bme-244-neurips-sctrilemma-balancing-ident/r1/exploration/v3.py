from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[2]/'tasks'/here.parent.name
s=(here/'v2-eval.py').read_text()
s=s.replace('REPS = 7','REPS = 10').replace('7 independent cohorts = 42','10 independent cohorts = 60').replace('all 42','all 60')
s=s.replace('.76, .60, .19, .14, .65, .22, .17, .075, 6.78, 38.', '.84, .71, .19, .14, .65, .22, .17, .075, 6.83, 38.')
s=s.replace('.62, .70, .33, .12, .57, .32, .18, .065, 6.86, 38.', '.70, .76, .35, .12, .57, .31, .18, .068, 6.80, 38.')
s=s.replace('.61, .54, .18, .23, .82, .28, .27, .073, 6.92, 38.', '.74, .69, .18, .23, .74, .25, .25, .067, 6.98, 38.')
s=s.replace('.63, .64, .21, .17, 1.1, .42, .16, .075, 6.74, 40.', '.73, .76, .21, .17, 1.0, .35, .16, .075, 6.82, 40.')
s=s.replace('.63, .56, .18, .16, .76, .28, .15, .110, 6.85, 40.', '.72, .72, .18, .16, .76, .28, .15, .105, 6.91, 40.')
s=s.replace('.56, .66, .24, .22, .75, .26, .18, .079, 6.80, 22.', '.69, .71, .24, .22, .75, .26, .18, .072, 6.92, 22.')
s=s.replace('        donor_lin =','        base_logits *= reg["lin_skew"]/base_logits.std()\n        donor_lin =')
s=s.replace('    indiv_act =','    cond_act *= reg["cond_act"]/np.sqrt(np.mean(cond_act**2))\n    indiv_act =')
s=s.replace('    mode = (1 + lot)', '    mode = (1 + lot)')
s=s.replace('shift * (rng.normal(size=6)[lin]', 'shift * (rng.normal(size=6).clip(-1.5,1.5)[lin]')
s=s.replace('shift * (rng.normal(size=B)[block]', 'shift * (rng.normal(size=B).clip(-1.5,1.5)[block]')
s=s.replace('    cond_act *= reg["cond_act"]/np.sqrt','    cond_act *= reg["cond_act"]/np.sqrt')
s=s.replace('    # 5. Contrast','    # 5. Contrast')
(root/'tests/run_eval.py').write_text(s)
