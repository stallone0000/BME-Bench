from pathlib import Path
p=Path('check.py')
s=p.read_text().replace("    margin={k:[100*(1-means[k]/limits[k][0]),100*(1-worst[k]/limits[k][1])] for k in means}", """    def cap(i, k):
        if k=='heldout_proj_nrmse_pct' and scans[i]['metrics'].get('half_fan'):
            return 1.32
        return limits[k][1]
    margin={k:[100*(1-means[k]/limits[k][0]),100*(1-max(v/cap(i,k) for i,v in enumerate(phys[k])))] for k in means}""").replace('sum(v>limits[k][1] for v in vals)','sum(v>cap(i,k) for i,v in enumerate(vals))')
p.write_text(s)
s=Path('experiments/audits/single_cohort_target.py').read_text().replace('oracle/dev','oracle/final').replace('oracle/validation','oracle/heldout').replace("k+'/scored'","k+'/final'").replace("w/'validation'","w/'fresh'").replace("w/'validation.offset'","w/'fresh.offset'")
s=s.replace('    def check_sources():', '''    assert (w/run/'image.txt').read_text()==(w/'oracle/final/image.txt').read_text()
    def check_sources():''')
Path('acceptance.py').write_text(s)
p=Path('report.py')
s=p.read_text().replace('oracle/dev','oracle/final').replace('oracle/validation','oracle/heldout').replace('/scored','/final').replace('validation.offset','fresh.offset').replace('PWD/validation','PWD/fresh').replace('lock.sh','final_lock.sh')
s=s.replace("for k in ('dev','validation')","for k in ('final','heldout')")
s=s.replace('with no half-fan or attenuation exceptions.', 'with a stricter projection ceiling of 1.32% for displaced half-fan panels. For the individual margin the verifier uses the largest error-to-ceiling ratio, which can occur on a different scan from the raw maximum.')
s=s.replace('## Reproducibility and paired validation','## Reproducibility and validation')
s=s.replace('para(f\'The acceptance limits', '''para('In the first calibration, the largest held-out projection error of a new subject cohort had 37.52% margin under a single 1.89% limit. A panel with substantial lateral displacement sees more low-attenuation background, which can dilute whole-panel RMSE. The revised contract keeps the mean and general projection ceiling and imposes the extra half-fan ceiling. I also tightened the individual volume, live and Jacobian limits. These changes preceded a new independent seed draw. First-pass artifacts and preliminary paired acquisitions have no role in the final reward.')
para(f'The acceptance limits''')
s=s.replace("para('## Scope and reproduction')", """ablation=json.loads((w/'dose_history/diagnostic/logs/ablation.json').read_text())['summary']
para('## Causal history ablation')
para('For a separate detector study the same inverse started with empty state on each sliding prefix of length at most 1, 2, 5 or 10. For each frame the study retained only the last estimate. A full-state replay used all previous committed exposures. The acquisition and live metric are identical to the final task. This diagnostic is outside the five controls.')
md += ['| History length | Mean peak-window MAE | Worst scan | Scans above final ceiling |','|---|---:|---:|---:|']
for key, row in ablation.items():
    vals=json.loads((w/'dose_history/diagnostic/logs/ablation.json').read_text())['windows']
    md.append(f'| {key} | {row["mean"]:.6f} | {row["max"]:.6f} | {sum(v[key]>limits["preview_peak5"][1] for v in vals)} |')
md.append('')
para('## Scope and reproduction')""")
s=s.replace('commit_sha=json.loads','''repo_url=json.loads((a/'seed_spec.json').read_text())['repo_url'],
    real_system_mechanisms=['Lag, column coupling and dose-dependent charge collection','Material-conserving Gaussian transport and continuous FFD','Independent off-trajectory CUDA views and voxelization','Causal five-exposure window and peak memory gates'],
    commit_sha=json.loads''')
p.write_text(s)
