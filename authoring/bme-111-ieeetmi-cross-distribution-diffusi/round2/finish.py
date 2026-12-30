import json,re,ast
from pathlib import Path
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
def results(x):
 return json.loads(Path(x+'.json').read_text())['cases']
def stats(x):
 return [c for c in results(x) if c['name']!='memory']
def failures(f):
 return [c for c in results(f) if not c['pass']]
for x in ['oracle','strong']:
 assert stats(x+'1')==stats(x+'2')
assert not failures('regression')
plans=ast.literal_eval((t/'tests/scans.py').read_text().split('plans = ')[1].split('def forward')[0].strip())
print('| Regime | N | Views | Bins | Joint TV failed axes |\n|---|---:|---:|---:|---|')
for fam,n,v,b,*_ in plans:
 bad=[c['name'].split('/')[-1] for c in failures('strong1') if c['family']==fam]
 print(f'| {fam} | {n} | {v} | {b} | {", ".join(bad) or "none"} |')
print("""
## Error budgets

Headroom is 100 × (1 − error / ceiling). Worst uses each method's maximum across the twelve acquisitions. The pooled error is the mean of acquisition errors.

| Axis | Scope | Ceiling | Oracle | Joint TV | Headroom |
|---|---|---:|---:|---:|---:|""")
limits=[tuple(map(float,l.split('|')[-3:-1])) for l in (t/'environment/CONTRACT.md').read_text().splitlines() if l.startswith('| ') and ' | 0.0' in l]
for i,row in enumerate(stats('oracle1')[-7:-1]):
 name=row['name']
 for j,scope in enumerate(['pooled','worst']):
    def get(f):
        return max((c for c in results(f) if c['name'].split('/')[-1]==name and (c['family']=='pooled')==(j==0)),key=lambda c:c['value'])
    r=get('oracle1')
    l,v,w=r['limit'],r['value'],get('strong1')['value']
    margin=100*(1-v/l)
    assert 15<=margin<=24 and limits[i][j]==l
    print(f'| {name} | {scope} | {l} | {v:.12g} | {w:.12g} | {margin:.2f}% |')
print("""
## Docker verification

| Run | Reward | Pass | Fail | Seconds | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|""")
times=[]
for x in ['oracle1','oracle2','nop','standalone_bypass','decoupled_or_static','previous_strong','strong1','strong2','regression']:
 log=Path(x+'.log').read_text()
 reward,peak=log.split()[:2]
 secs=float(re.search(r'real\s+0m([.\d]+)s',log)[1])
 if x.startswith('oracle'):times.append(secs)
 assert int(peak)<3*1024**3
 assert float(reward)==int(not failures(x))==int(x.startswith(('oracle','regression')))
 print(f'| {x} | {reward} | {len(results(x))-len(failures(x))} | {len(failures(x))} | {secs} | {peak} |')
print(f"""
The 600 s timeout allows {600/max(times):.2f} times the slower complete oracle container run. Peak includes file-backed memory. Both oracle runs and both TV runs reproduced their respective 78 errors exactly. Each full run has 48 physics bounds and lock checks, 96 operator probes, 72 individual and six pooled errors, completion and memory. Oracle maximum probe error was {max(c.get('error',0) for c in results('oracle1'))} against 1e−7. All discrete checks passed in both runs.

The untouched starter and separate LSQR executable leave the engine incomplete. Both fail the forward probe and stop at the transpose reply. Static uses masked CG with fixed encoder and zero offsets. Previous strong uses joint smooth TV. Strong1 and strong2 run the original independent preconditioned joint TV implementation with bounded quasi-Newton iterations, robust dose weighting, paired regularization and prior feedback. Only quantitative checks failed for that method. Regression uses the original Role B acquisition generator with the new limits and oracle.

Build the task environment with tag bmebench-a-{a.name}:dev. Image ID is {Path('image-id.txt').read_text().strip()}. From round2 run `bash run.sh oracle oracle1` or `bash run.sh strong_competent_baseline strong1` with stderr redirected to the corresponding .log. Other controls use their directory names. Use `bash regression.sh oracle regression` for the historical suite. Each container is removed on exit, offline with two cores and 2800 MiB memory and swap combined. This repair used direct Docker verification. The prior Harbor results apply only to the earlier version.
""")
status=json.loads((a/'A-STATUS.json').read_text())
families=set(c['family'] for c in failures('strong1'))-{'pooled'}
assert len(families)==11 and len([c for c in failures('strong1') if c['family']=='pooled'])==6
status.update(status='ready_for_b',wrong_controls_failed=5,strong_baseline_failed_regimes=len(families),strong_baseline_failed_families=len(families),strong_baseline_failed_pooled_axes=6)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
