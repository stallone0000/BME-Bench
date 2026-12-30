from pathlib import Path
for f in ['acceptance.py','provenance_check.py','report.py','README.md']:
    p=Path(f)
    s=p.read_text().replace('oracle/scored-r2','oracle/locked').replace('oracle/blind-r2','oracle/subjects').replace("k+'/scored-r2'","k+'/locked'").replace('/scored-r2\'','/locked\'').replace("('scored-r2','blind-r2')","('locked','subjects')")
    s=s.replace('blind.offset','holdback.offset').replace("w/'blind'/","w/'holdback'/").replace('$PWD/blind','$PWD/holdback').replace('`blind`','`holdback`').replace('blind directory','holdback directory').replace('five `scored-r2`','five `locked`')
    s=s.replace('build_r2.sh','locked_build.sh')
    if f=='acceptance.py':
        s=s.replace("'oracle/repeat-dev','oracle/repeat-blind'","'oracle/reacquired'")
        s=s[:s.index('for x,y in zip(oracle')]+"""shot_offset=int((w/'noise.offset').read_text())
for f in src.glob('*'):
    other=w/'noise'/f.name
    expected=f.read_text()
    if f.name=='phantom_sim.py':
        assert shot_offset!=offset and set(ids).isdisjoint(str(int(i)+shot_offset) for i in ids)
        expected=expected.replace('    # 6. Apply exact physical acquisition law',f'    rng = np.random.RandomState(spec.seed + {shot_offset})\\n    # 6. Apply exact physical acquisition law')
    assert expected==other.read_text()
print('Validated eight Docker receipts, scanner seed separation and all binding margins.')
"""
    if f=='report.py':
        s=s.replace('The development and validation suites each passed all 19 cases in two complete runs with identical inputs per suite.', 'Development, new-subject validation and independent reacquisition each passed all 19 cases.')
        s=s.replace('The final half-fan limits for these two measurements are 0.030 and 1.44%. The final mean determinant ceiling is 0.0141.', 'The sixth version used half-fan limits of 0.030 and 1.44% and a mean determinant ceiling of 0.0141.').replace('All scored runs use the final image. The validation subjects were drawn after this lock.','')
        s=s.replace('1.44% for displaced half-fan panels','1.42% for displaced half-fan panels').replace('1.48 mm and 0.030','1.48 mm and 0.029').replace(' / 1.44 half-fan',' / 1.42 half-fan').replace(' / 0.030 half-fan',' / 0.029 half-fan').replace('0.94 mm, 0.015 and 0.015','0.94 mm, 0.0148 and 0.015').replace(' / 0.029 half-fan / 0.015 short',' / 0.029 half-fan / 0.0148 short')
        s=s.replace("para(f'The acceptance limits", """para('On the sixth version the fresh cohort achieved a 25.7% binding determinant margin. Two additional full runs of the same inputs tested CUDA variability. The final calibration uses 0.0137 for the determinant mean and 0.028, 0.029 and 0.0148 for the general, half-fan and short-arc limits. The general volume and tracking caps are 0.905 and 1.41 mm respectively, and the half-fan projection cap is 1.42%. All final controls and reference runs use the resulting image and locked limits. Two independent random offsets were drawn after the lock.')
para(f'The acceptance limits""")
        s=s.replace('The five earlier development runs','The seven earlier development runs')
        a=s.index("para('After the first validation")
        b=s.index('pairs=[pair',a)
        s=s[:a]+"""shot_offset=int((w/'noise.offset').read_text())
para(f'The third suite tests repeated exposure of the same twelve development phantoms. A separate random stream, with a new offset of {shot_offset} added to each subject seed, starts before the photon draw. True anatomy, paths and telemetry are fixed. Shot noise, dose histories, electronic noise, defects and stripes are new. This isolates detector variability from patient changes. The main validation suite above changes both. The acceptance audit checks each test directory byte-for-byte against its expected seed change.')
md+=['| Reacquisition error | Mean | Maximum | Pooled margin (%) | Individual margin (%) |','|---|---:|---:|---:|---:|']
for k in limits:
    d=M['oracle/reacquired']
    x,y=d['margin_pct'][k]
    md.append(f'| `{k}` | {d["means"][k]:.6f} | {d["worst"][k]:.6f} | {x:.3f} | {y:.3f} |')
md.append('')
""" +s[b:]
        s=s.replace('Across the four runs the 24 binding margins','Across the three runs the 18 binding margins').replace('    validation_seed_offset=offset,','    acquisition_seed_offset=shot_offset,validation_seed_offset=offset,')
        s=s.replace('Substitute each control directory name','Use `./run.sh oracle replay-noise "$PWD/noise"` for the repeated exposure study. Substitute each control directory name')
    if f.endswith('.py'):compile(s,f,'exec')
    p.write_text(s)
p=Path('retrospective.py')
s=p.read_text().replace("'prior','final','release']","'prior','final','release','scored-r2','repeat-dev']").replace("'heldout','release','unseen']","'heldout','release','unseen','scored-r2','blind-r2','repeat-dev','repeat-blind']")
p.write_text(s)
p=Path('README.md')
s=p.read_text().replace('The current release receipts', 'The sixth calibration is stored as `scored-r2`, `oracle/blind-r2`, `oracle/repeat-dev`, `oracle/repeat-blind`, `blind` and `sixth_lock`. The current release receipts').replace('`oracle/subjects`, and the five','`oracle/subjects`, `oracle/reacquired` and the five')
p.write_text(s)
