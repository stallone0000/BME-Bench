from read_runs import read
from pathlib import Path
from statistics import mean
root=Path(__file__).parent
t=root.parents[1]/"tasks"/root.name
metrics=["illumination_loss","broad_tracking","recoil_tracking","reference_localization","contact_loss"]
samples=[read(f)["meta"] for f in sorted((root/"evidence/r2").glob("cal*.log"))]
rows=[]
for index in range(7):
    arrays=[list(s['regime_means'].values())[index] if index<6 else s['pooled_metrics'] for s in samples]
    limits=[]
    for name in metrics:
        vals=[a[name] for a in arrays]
        center=(mean(vals)+(max(vals)+min(vals))/2)/2
        limit=float(f"{center/(.8 if index<6 else .812):.4g}")
        limits.append(limit)
        print(index+1,name,limit, 'margins',*[round(100*(1-v/limit),2) for v in vals])
    rows.append(limits)
print(rows)
