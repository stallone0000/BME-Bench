from measure import *
t=r.parents[2]/'tasks'/r.parent.name
q=r/'qualification'
p=t/'tests/b_metrics.py'
s=(q/'tests/b_metrics.py').read_text()
caps=get('dev1')['aggregates']
c={k:v['ceilings'] for k,v in caps.items()}
for k,vals in {
    'Resection':[.142,.157,.01425,.01725,.02635],
    'Pooled':[.162,.166,.01598,.01942,.02887],
    'Distortion':[.182,.167,.01795,.022,.0291],
    'Compound':[.194,.206,.01752,.02242,.0357],
    'Motion':[.139,.135,.0147,.0172,.02535]
}.items():
    c[k]=dict(zip(c[k],vals))
for metric,cap in c['Pooled'].items():
    assert cap<sum(row[metric] for k,row in c.items() if k!='Pooled')/4
s=s[:s.index('CEILINGS = ')]+'CEILINGS = '+json.dumps(c,indent=4)+s[s.index('\n\nSAFEGUARD_MAX_DISP_MM'):]
s=s.replace('SAFEGUARD_TARGET_MM = 0.38','SAFEGUARD_TARGET_MM = 0.48\nSAFEGUARD_GLOBAL_MM = 0.40')
s=s.replace('patient_risk = float(np.hypot(max_cov_err/SAFEGUARD_MAX_COV_ERR,\n                                  target_disp_mm/SAFEGUARD_TARGET_MM))','''patient_risk = float(np.sqrt((max_cov_err/SAFEGUARD_MAX_COV_ERR)**2
                            + (target_disp_mm/SAFEGUARD_TARGET_MM)**2
                            + (disp_mm/SAFEGUARD_GLOBAL_MM)**2))''')
assert 'disp_mm/SAFEGUARD_GLOBAL' in s
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=(q/'environment/CONTRACT.md').read_text()
table=s[:s.index('| Pooled |')]
for name,row in c.items():
    table+='| '+name+' | '+' | '.join(map(str,row.values()))+' |\n'
p.write_text(table+s[s.index('\nUse the baseline brain'):].replace('and T the target displacement RMS in mm for this pair.', 'T the target displacement RMS and D the two-direction displacement RMS in mm for this pair.').replace('T/0.38)²','T/0.48)² + (D/0.40)²').replace('both localization and coverage','global correspondence, target localization and coverage'))
p=t/'solution/refine.py'
s=(q/'solution/refine.py').read_text().replace('    g = np.clip(g,-20.,20.)','    # Bound extrapolation beyond the skull, where there is no MRI support.\n    g = np.clip(g,-16.,16.)')
p.write_text(s)
(r/'fresh.py').write_text((t/'tests/b_grader.py').read_text().replace('MASTER_SEED = 684127','MASTER_SEED = 965129371'))
