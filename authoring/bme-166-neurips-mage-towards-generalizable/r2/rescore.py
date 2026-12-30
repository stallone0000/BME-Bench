"""Apply final published limits to archived measurements, without changing the draws."""
from verify import *
limits={}
for row in (task/'environment/CONTRACT.md').read_text().splitlines():
    parts=[x.strip() for x in row.strip('|').split('|')]
    if len(parts)==6 and parts[0] in ("Worst recording","Pooled"):
        for n in (names[:4] if parts[0]=="Worst recording" else ["pooled"]):
            limits[n]=dict(zip(metrics,map(float,parts[1:])))
for run in ['oracle-original-pilot','oracle-pilot-1','calibration-1/oracle-dev-1','calibration-1/oracle-fresh-1','calibration-2/oracle-fresh-1','oracle-fresh-1']:
    f=root/run/'results.json'
    if not f.exists():continue
    results=json.loads(f.read_text())
    scores={c['id']:c.get('value') for c in results['cases']}
    out={}
    for n,lim in limits.items():
        out[n]=[100*(1-scores[n+'_'+m]*1e6/lim[m]) for m in metrics]
    out['worst_recording']=[min(col) for col in zip(*[out[n] for n in names[:4]])]
    periods=results['summary'].get('periods_ppm')
    if periods:
        out['periods']=[100*(1-max(p[m]/limits[n][m] for n,group in periods.items() for p in group)/1.13) for m in metrics]
    print(run)
    for name,vals in out.items():print(name,*(round(x,3) for x in vals))
