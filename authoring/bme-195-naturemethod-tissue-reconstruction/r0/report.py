from pathlib import Path
import json, re, runpy
a=Path(__file__).resolve().parent
spec=json.loads((a/'seed_spec.json').read_text())
task=a.parents[1]/'tasks'/a.name
limits=runpy.run_path(str(task/'tests/limits.py'))
e=a/'evidence/final'
def log(name):
    base = e if name.startswith(('unseen','holdout','fresh')) else a/'evidence/release'
    return (base/(name+'.txt')).read_text()
def metrics(n):
    rows=log(n).splitlines()[:13]
    return {l.split()[0]:list(map(float,l.split()[1:])) for l in rows}
def reward(n):
    return float(re.search(r'^[01]\.0$',log(n),re.M)[0])
def elapsed(n):
    m,s=re.search(r'real\s+(\d+)m([0-9.]+)s',log(n)).groups()
    return 60*float(m)+float(s)
def peak(n):return int(re.search(r'^\d{7,}$',log(n),re.M)[0])
names=['Molecular','Broad geometry','Localization','Contact loss','Local length']
suites=['dev','unseen','holdout','fresh','blind']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def summary(d):
    return ' | '.join(f'{x:.9f}' for x in d)
scores={s:metrics(s+'1') for s in suites}
for s in suites:
    assert scores[s]==metrics(s+'2') and all(reward(s+i)==1 for i in ('1','2'))
    assert all(v <= cap for v,cap in zip(scores[s]['mean'],limits['POOLED']))
    assert all(max(v) <= cap for v,cap in zip(zip(*scores[s].values()),limits['WORST']))
for c in controls:
    assert reward(c)==0
report=(a/'design.md').read_text()
report+='\n## Measured oracle performance\n\n'
report+='All values are errors. Margin is 100 × (ceiling − error) / ceiling. The worst row for each metric is the largest of its twelve regime means. The separate suites reuse the measurement laws and source tissue, with new draws of cell subsets, deformations, tags, molecular fields and captures.\n\n'
report+='| Lock | Metric | Ceiling | Dev | Margin | Validation 1 | Margin | Validation 2 | Margin | Validation 3 | Margin | Blind | Margin |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for agg in ['POOLED','WORST']:
    for k,label in enumerate(names):
        cap=limits[agg][k]
        report+=f'| {agg} | {label} | {cap} |'
        for s in suites:
            val=scores[s]['mean'][k] if agg=='POOLED' else max(r[k] for r in scores[s].values())
            margin=100*(1-val/cap)
            report+=f' {val:.8f} | {margin:.2f}% |'
            if not 15<=margin<=24: print('Check',agg,label,s,margin)
        report+='\n'
report+='\n| Suite and seed | Rewards | Seconds | Peak cgroup MiB | Minimum 600 s factor | Repeat |\n|---|---|---|---|---:|---|\n'
for s,seed in zip(suites,[826143,39157817,17021951,1693519541,1514986630]):
    t=[elapsed(s+i) for i in ('1','2')]
    p=[peak(s+i)/2**20 for i in ('1','2')]
    assert max(t)<120 and max(p)<3072
    report+=f'| {s} {seed} | 1.0 / 1.0 | {t[0]:.3f} / {t[1]:.3f} | {p[0]:.1f} / {p[1]:.1f} | {600/max(t):.2f}× | identical at 17 digits |\n'
report+='\n## Controls\n\n'
report+='| Control | Reward | Molecular | Broad | Location | Contacts | Length | Regimes failing ≥2 ceilings |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
for c in controls:
    report+=f'| {c} | 0.0 | '
    if c in controls[:2]:
        report+='entry gate | — | — | — | — | n/a |\n'
        continue
    d=metrics(c)
    def failed(row):return [names[i] for i,(v,k) in enumerate(zip(row,limits['WORST'])) if v>k]
    count=sum(len(failed(v))>=2 for k,v in d.items() if k!='mean')
    report+=f'{summary(d["mean"])} | {count} |\n'
assert count>=4
report+='\nThe strongest control violates the following individual regime ceilings. The final column lists only per-regime failures. Pooled constraints are evaluated separately.\n\n'
report+='| Regime | Molecular | Broad | Location | Contacts | Length | Violations |\n|---|---:|---:|---:|---:|---:|---|\n'
for k,v in d.items():
    if k!='mean':
        report+=f'| {k} | {summary(v)} | {", ".join(failed(v)) or "none"} |\n'
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['masked centered coordinate diffusion and reverse conditional sampling','section-wide gene expression conditioning with cell-class and batch effects','sequential spatial proximity count assimilation','pairwise distance and local neighborhood preservation'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
