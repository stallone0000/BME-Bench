from pathlib import Path
p=Path('report.py')
s=p.read_text()
s=s.replace("para('## Scope and reproduction')", """para('## Sensitivity outside the release runs')
para('The table below applies current limits to stored measurements from the calibration history. These are retrospective comparisons. The runs used earlier verifiers and do not count as additional passes on this release. The full JSON is in a-controls/retrospective.json. The two earlier development runs used the same simulator and solution bytes as the final run. Their differences give an indication of CUDA variability.')
md += ['| Earlier oracle run | Original reward | Smallest binding margin (%) | Largest binding margin (%) |','|---|---:|---:|---:|']
for run,d in json.loads((w/'retrospective.json').read_text()).items():
    margins=[min(x) for x in d['retrospective_only'].values()]
    md.append(f'| {run} | {d["original_reward"]} | {min(margins):.2f} | {max(margins):.2f} |')
md.append('')
para('Two pilot margins fall below 15% if the final ceilings are applied retrospectively. The paired reacquisition had 1.1657% half-fan projection error against 1.32%. The replication cohort had 0.7866 mm short-arc tracking error against 0.86 mm. Both are within their limits. This demonstrates why the measured margin band is specific to the scored cohorts. It is not a guarantee for arbitrary future seed draws.')
para('## Scope and reproduction')""")
p.write_text(s)
compile(s,'report.py','exec')
