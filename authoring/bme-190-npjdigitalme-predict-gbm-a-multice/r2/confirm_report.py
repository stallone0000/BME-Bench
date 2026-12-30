from pathlib import Path
r=Path(__file__).resolve().parent
p=r/'measure.py'
p.write_text(p.read_text().replace('in (160,640)','in (160,640,800)'))
p=r/'verify.py'
s=p.read_text().replace("'panel4-']","'panel4-','confirm-']").replace('len(all_margins)==250','len(all_margins)==300').replace('# Keep per-cohort',"""assert (r/'confirm_validation/output.log').read_text().count('40 validated')==4
for trial,run in zip(('small_dev','small_first','small_second','small_third','small_fourth'),('dev1','fresh1','panel2-1','panel3-1','panel4-1')):
    assert records(get(trial))==records(cases[run])
# Keep per-cohort""")
p.write_text(s)
p=r/'report.py'
s=p.read_text().replace(',593725217]',',593725217,1545331978]')
s=s[:s.index('The first independent seed')]+'''The initial holdout after freezing the grader was 965129371. Three additional independent offsets (20495183, 472021611 and 593725217) were fixed together before further testing. The original fixed small-cavity expansion left only 14.32% headroom on distortion transport over these 640 patients. In a paired sensitivity experiment, the reference used an expansion amplitude varying from 0.15 to 0.17 with equivalent cavity radius. All five pooled errors decreased. Across these four comparison cohorts the minimum population margin increased to 16.53%, with the maximum at 22.79%. Both variants had 12 individual cohort margins outside 15–24% in 100 comparisons. The full comparison is in r2/prior_comparison.log.

I adopted the size-dependent prior and drew an additional independent seed, 1545331978, after this change. The earlier four panels were used in reference selection. Only this last cohort was entirely unseen by the final reference design. All five cohorts are included separately below. No grader, cap, generator or public file changed during these comparisons. The final reference was rerun twice per cohort. The standalone control was repeated with the final reference. The other four controls are independent of solution files. The validation driver changes only the master seed. All generated patient seeds, including retry ranges, are disjoint across the development, calibration and validation populations. Each graded cohort contains 40 patients in each of four regimes. Cohort-level accuracy uses unrounded float64 means. No case is dropped after inference.
''' + s[s.index("\n'''"+ "+(r/'controls.md')"):]
s=s.replace('The fresh column covers 640 new patients, 160 in each regime.', 'The combined column covers all 800 non-development patients in the five panels, 200 per regime. The blind column covers the separate 160-patient confirmation.').replace('average the four per-cohort means','average the five per-cohort means').replace('Dev | Margin | Fresh | Margin |\n|---|---|---:|---:|---:|---:|---:|','Dev | Margin | Combined | Margin | Blind | Margin |\n|---|---|---:|---:|---:|---:|---:|---:|---:|').replace('for d in [dev,fresh]:','for d in [dev,fresh,cases["confirm-1"]]:').replace('Dev | Margin | Fresh | Margin |\n|---|---:|---:|---:|---:|---:|','Dev | Margin | Combined | Margin | Blind | Margin |\n|---|---:|---:|---:|---:|---:|---:|---:|').replace('of the 100 validation comparisons','of the 125 non-development comparisons').replace('ten final oracle','twelve final oracle').replace('all 800 truth inverses including the three additional panels in r2/extra_validation/output.log','all 960 truth inverses across r2/validation, r2/extra_validation and r2/confirm_validation')
s=s.replace('`bash r2/panels.sh panel4` `bash run2.sh check validation`','`bash r2/panels.sh panel4`, `bash r2/panels.sh confirm`, `bash run2.sh confirm_check confirm_validation`, `bash run2.sh check validation`')
s=s.replace('fresh_seeds=seeds,fresh_pairs=640,','fresh_seeds=seeds,fresh_pairs=800,independent_confirmation_seed=1545331978,independent_confirmation_pairs=160,').replace("'original','validation','extra_validation'","'original','validation','extra_validation','confirm_validation'")
s=s.replace("files.extend([r/'panels.sh'", "files.extend([r/'confirm.py',r/'confirm.sha256',r/'prior_comparison.log',r/'panels.sh'")
p.write_text(s)
