import json, statistics, datetime
from pathlib import Path
def read(f):
    lines=Path(f+'.log').read_text().splitlines()
    rows=[json.loads(l) for l in lines if l.startswith('{')]
    assert len(rows)==12
    return rows,lines[-2].split()[1],int(lines[-1].split()[1])/2**20
def mean(r):
    return [statistics.mean(x) for x in zip(*(i['ratios'] for i in r))]
def fmt(vals):
    return ', '.join(f'{v:.6f}' for v in vals)
def stable(rows):
    return [{k:v for k,v in x.items() if k not in ('elapsed','peak_bytes')} for x in rows]
one,two=read('repair1'),read('repair2')
r=one[0]
assert stable(r)==stable(two[0]) and one[1]==two[1]=='1.0'
old=read('regression')[0]
trial=next(Path('repair-harbor/oracle').glob('*/result.json'))
h=json.loads(trial.read_text())
assert h['verifier_result']['rewards']['reward']==1
hr=json.loads((trial.parent/'verifier/results.json').read_text())
assert stable(hr['cases'])==stable(r)
v=h['verifier']
secs=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
assert secs<=120
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','multistart','previous_oracle']
lines=[]
def out(s):lines.append(s)
out(f"""# Role A repair verification

## Findings and execution

The previous oracle underweighted undercoverage and penalized the floor only up to 2. On the unchanged B regression suite the repaired oracle passes 12/12 with mean ratios {fmt(mean(old))}. Case 5 cold fell from 0.288691 to {old[5]['losses'][0]:.6f} against 0.15. See regression.log. These are regression results only.

The release suite uses fresh seeds 837413–837424. Six paired families test rapid breathing, a dense interface, a moving shadow, limited acceleration, workload surges and wide arcs. Each second member adds complete obstruction. Breathing now includes a spatially varying second harmonic. Nonuniform 3–5 mm steps preserve the sector endpoints while changing which ranges can be reached under the trim slew limit. The final two cases reach 216 angles, 192 points, 12 sectors and 40 choices per sector.

The installed extension calls the upstream transition function to evaluate jerk-limited speed pairs for each exposure and gap. A velocity lattice supplies exact midpoint phases to the geometric WET and OAR calculation. Changing one window can change downstream phases and all three scenarios. The compiled deterministic search explores sector combinations, repairs slew-constrained blocks and anneals trims. It uses the full floor throughout. A second search over the best ten geometries minimizes the worst ratio plus 0.04 times the sum of ratios using all four input ceilings. It excludes floor violations at final selection. A separate process replays every edge and requires agreement with upstream fastest within 1 microsecond. These are geometric proxies. No treatment dose is inferred.

## Calibration and verification

The exploration-only pilot supplied feasible physical losses for each new case. repair_limits.py divided those losses by 0.805 and rounded to four decimal places for coverage, two for burden and whole seconds for time. These fixed ceilings are part of the input. No pilot plans enter the reference or verifier. The scoring rules and public files are unchanged. Margins use 1 − observed / limit. Each case has limit 1 after normalization and each pooled axis has limit 0.97.

| Metric | Max ratio | Case margin | Mean ratio | Pooled margin |
|---|---:|---:|---:|---:|""")
for name,col in zip(['Cold','Hot','Crossing','Excess seconds'],zip(*(x['ratios'] for x in r))):
    x,y=max(col),statistics.mean(col)
    out(f'| {name} | {x:.6f} | {1-x:.2%} | {y:.6f} | {1-y/.97:.2%} |')
    assert .15<=1-x<=.24 and .15<=1-y/.97<=.24
out(f"""
Minimum coverage exceeded its hard floor by at least {min(x['minimum']/x['floor']-1 for x in r):.2%} relative to the floor. Every case passed schema, protected source, sector selection, range bounds, slew, descent and reset, speed grid and endpoints, exposure width, switching and minimum time. These are hard checks without percentage relaxation. The schema smoke passed and all 11 malformed or invalid plans were rejected (repair-negative.log).

Two consecutive fresh offline ARM64 Docker runs had identical numerical outputs across 12 cases. Each used two CPUs, a 3 GiB cgroup limit and no GPU. Harbor 0.28.0 independently reproduced all metrics with reward 1.0 in {secs:.3f} verifier seconds ({600/secs:.2f}× timeout margin). Docker seconds below sum the 12 case timings. Peak includes build of the native extension.

| Run | Passed | Failed | Reward | Case seconds | Peak MiB | Cases exceeding ≥2 ceilings |
|---|---:|---:|---:|---:|---:|---|""")
data={}
for key,run in [('oracle 1',one),('oracle 2',two)]+[(k,read('repair500' if k=='multistart' else 'repair-'+k)) for k in controls]:
    rows,reward,peak=run
    passed=sum(x['passed'] for x in rows)
    ids=[x['id'] for x in rows if sum(z>1 for z in x.get('ratios',[]))>=2]
    out(f"| {key} | {passed} | {12-passed} | {reward} | {sum(x['elapsed'] for x in rows):.3f} | {peak:.2f} | {', '.join(map(str,ids)) or '—'} |")
    if key in controls:
        assert reward=='0.0'
        data[key]=(rows,12-passed,len(ids))
out("""
The starter raises at the extension point. The standalone Ruckig planner leaves that entry untouched. Static uses the upstream fastest path with central windows and zero adjustments. The C++ strong control uses eight restarts, exact cached transitions, normalized sector search and trim coordinate descent. Multistart is B's 500-trial planner with 20 restarts, exact phase replay and block and coordinate updates. The previous oracle retains its original fixed weights.

| Control | Mean cold, hot, crossing, excess seconds ratios | Failures by axis in the same order |
|---|---|---|""")
for k in controls[2:]:
    rows,n,m=data[k]
    out(f"| {k} | {fmt(mean(rows))} | {', '.join(str(sum(x>1 for x in col)) for col in zip(*(r['ratios'] for r in rows)))} |")
    if k in ('strong_competent_baseline','multistart'):assert m>=4
out("""
## Case audit

| ID | Family | Reference ratios in score order | 500-trial ratios in score order |
|---:|---|---|---|""")
for x,y in zip(r,data['multistart'][0]):
    out(f"| {x['id']} | {x['family']} | {fmt(x['ratios'])} | {fmt(y['ratios'])} |")
out("""
Rebuild with the specified dev image tag and execute ./run oracle or ./run followed by a control directory name. Raw records are in repair1.log, repair2.log, repair500.log and repair-<control>.log. Harbor records are under repair-harbor/oracle. A fresh blind suite needs its own feasibility and discrimination checks.""")
Path('A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads(Path('A-STATUS.json').read_text())
status.update(status='ready_for_b',wrong_controls_failed=len(controls),strong_baseline_failed_regimes=data['strong_competent_baseline'][1],strong_baseline_multi_axis_failures=data['strong_competent_baseline'][2],multistart_failed_regimes=data['multistart'][1])
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
