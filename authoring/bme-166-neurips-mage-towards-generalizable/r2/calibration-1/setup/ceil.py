from pathlib import Path
import re
rows=[
(129,57,49,373,37.6),
(128,56.5,49,369,37.6),
(138,61,52.5,398,40.6),
(142,63,54,410,41.6),
(132,58.5,50.5,380,38.6)]
p=Path('tests/workload.py')
s=p.read_text()
it=iter(sum(rows,()))
s,n=re.subn(r'("(?:voltage|slope|rhythm|local_peak|representation)": )\d+\.\d+',lambda m:m[1]+str(float(next(it))),s)
assert n==25
p.write_text(s)
p=Path('tests/run_verifier.py')
s=p.read_text().replace('        if len(regime_means) == len(REGIMES):','''        # One worst period per metric. Normalizing by the recording
        # ceiling prevents a stronger radio from masking a local failure.
        for k in METRIC_KEYS:
            periods = summary["periods_ppm"]
            if len(periods) != len(REGIMES):
                tracker.add(f"worst_period_{k}", "period_limits", False, "Incomplete recordings")
                continue
            worst = max(
                period[k] / spec.ceilings_ppm[k]
                for spec in REGIMES for period in periods[spec.name]
            )
            tracker.add(
                f"worst_period_{k}", "period_limits", worst <= 1.13,
                f"Maximum period mean relative to recording limit = {worst:.6f}",
                value=worst, ceiling=1.13,
            )

        if len(regime_means) == len(REGIMES):''')
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s.replace('For each metric also take the maximum of its 12 period means across the four recordings. Each period mean uses exactly four consecutive epochs, starting at 0, 4 or 8. A tie contributes the common maximum once.','')
i=s.index('| 36,40,32 | 118')
s=s[:i].replace('errors.  The table','errors. The table')
for title,row in zip(('36,40,32','40,40,44','32,36,40','40,32,36','Pooled'),rows):
    s+='| '+title+' | '+' | '.join(map(str,row))+' |\n'
s+='''
Each of the 12 four-epoch periods also has a ceiling for each metric. Within each recording, average the epoch errors separately over epochs 0–3, 4–7 and 8–11 inclusive. Divide each period mean in millionths by the corresponding recording ceiling in the table. For each metric the maximum of these 12 ratios must be at most **1.13**. Ties give the same maximum.

All 30 comparisons use unrounded values. Meeting every ceiling and all receiver, integrity and resource requirements earns 1.0. Any failure earns 0.0.
'''
p.write_text(s)
