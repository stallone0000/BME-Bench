import json
from pathlib import Path
root=Path(__file__).resolve().parent
a=root.parent
def load(run):
    return json.loads((root/run/'results.json').read_text())
def read(run,key):
    return float((root/run/key).read_text())
def times(run):
    return read(run,'ns')/1e9
def peak(run):
    return read(run,'peak')/2**20
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline strong multistart previous_oracle'.split()
runs=['oracle1','oracle2']+controls
data={k:load(k) for k in runs}
def stats(k):
    return [(r['family'],r['minimum'],r['seconds'],r['loss'],r['ratios']) for r in data[k]['cases']]
assert stats('oracle1')==stats('oracle2')
ref=data['oracle1']
axes=['cold','hot','burden','excess']
out=['''# Role A verification after independent review

B's uniform ceilings allowed all three reported planners through. This repair keeps all 12 independent inputs, including seeds 409367 + 113i, ordered windows, machine parameters, motion fields, goals and safety floors. Only the four input budgets vary from the archived generator. The public pooled cap changes from 0.97 to 0.94. Every case ratio must also be at most 1.

## Physical execution

Each candidate must enter through the extension in trajectory.py. The protected upstream velocity graph and offline Ruckig transfers are replayed separately in tests/motion.py and tests/grade.py. A sector change alters switch gaps, minimum-time speeds and midpoint phases downstream. These determine moving WET hits and organ crossings across three uncertainty fields. Energy trims are shared across scenarios and coupled by a slew bound. This is geometric planning on synthetic anatomy, with no dose or patient claims.

The reference builds transition matrices with the upstream operator. It searches 30 generations of sector combinations, computes the speed path, then updates exact scenario losses for slew-feasible trim blocks. Shortlisted geometries get 1,800 annealing proposals and finalists get 18,000. The release solver adds 3,500 proposals per finalist against the supplied normalized budgets. No case IDs, expected outputs or stored plans enter the solver.

## Calibration

The fixed pilot in round3/pilot uses the exploration stage alone with a weighted raw objective independent of limits. Its independently replayed feasible losses divided by 0.79 and rounded to 4, 4, 3 and 1 decimal places yield the frozen thresholds. See round3/calibrate.py and round3/freeze.sha256. This establishes a feasible witness, without asserting global optimality. A different suite requires recalibration and control runs before comparison.

Headroom is one minus the maximum ratio for individual ceilings and one minus the mean ratio divided by 0.94 for pooled ceilings.

| Axis | Maximum | Case margin | Mean | Pooled margin |
|---|---:|---:|---:|---:|''']
for j,n in enumerate(axes):
    ratios=[r['ratios'][j] for r in ref['cases']]
    x=max(ratios); y=ref['means'][j]
    assert all(.15 <= 1-r <= .24 for r in ratios)
    assert .15<=1-x<=.24 and .15<=1-y/.94<=.24,(n,x,y)
    out.append(f'| {n} | {x:.7f} | {1-x:.2%} | {y:.7f} | {1-y/.94:.2%} |')
out.append('''
| Family | Cold | Hot | Burden | Excess | Minimum coverage |
|---|---:|---:|---:|---:|---:|''')
for r in ref['cases']:
    out.append('| '+r['family']+' | '+' | '.join(f'{x:.5f}' for x in [*r['ratios'],r['minimum']])+' |')
out.append('''
All 12 cases in each oracle run meet the hard floor of 1, exact schema and protected prefix, discrete grid and zero endpoints, positive descending ranges, strict sector resets, trim magnitude ≤4 mm and adjacent change ≤1 mm, switch and exposure constraints, and minimum time within 1 microsecond. These are validity checks without a tradeable margin.

## Clean ARM64 Docker results

The image bmebench-a-bme-109-physicsinmed-proton-arc-therapy-pl:dev was built from environment/Dockerfile. Each run used a fresh auto-removed container with networking disabled, two CPUs, 3 GiB memory and no GPU. Time covers test.sh. Peak is the container cgroup high-water mark including compilation. Ratios are in contract order. Multi counts cases exceeding at least two individual ceilings before pooling.

| Run | Reward | Pass | Fail | Multi | Mean ratios | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---|---:|---:|''')
multi={}
for k,d in data.items():
    reward=read(k,'reward.txt')
    assert reward==float(k.startswith('oracle')) and peak(k)<=3072
    multi[k]=sum(sum(v>1 for v in r.get('ratios',[]))>=2 for r in d['cases'])
    means=', '.join(f'{v:.6f}' for v in d['means']) if d['means'] else 'entry failed'
    out.append(f"| {k} | {reward} | {d['counts']['pass']} | {d['counts']['fail']} | {multi[k]} | {means} | {times(k):.3f} | {peak(k):.1f} |")
for k in controls[2:]:
    assert len(stats(k))==12 and data[k]['means'] is not None
assert multi['strong_competent_baseline']>=4
slow=max(times(k) for k in runs[:2])
assert slow<=120
out.append(f'''
Both oracle runs produced exactly equal loss, minimum, time and ratio vectors for all 12 cases. The slower verification leaves {600/slow:.2f}× timeout headroom.

Nop leaves the starter untouched. The standalone bypass installs a separate Ruckig planner without implementing the required entry. Static selects by window length with exact speeds and zero trims. The compiled strong baseline uses cached motion, eight starts, sector replacement with phase-aware warm starts and coordinate polishing against all four ratios. Strong and multistart reproduce B's 100 and 500 trial searches. The archived previous oracle anneals under fixed raw weights. All five integrated controls returned mechanically replayable results. The previous oracle incurred excessive cold loss in every family, even while its mean hot, crossing and time ratios stayed below the pooled limit.

Individual ceiling failures below precede pooled checks. C, H, B and T indicate cold, hot, crossing and excess time. A dash means the individual ceilings held.

| Family | Compiled strong | Strong | Multistart | Previous oracle |
|---|---|---|---|---|''')
for i,r in enumerate(ref['cases']):
    def fails(k):
        return ''.join(n for n,v in zip('CHBT',data[k]['cases'][i]['ratios']) if v>1) or '–'
    out.append('| '+r['family']+' | '+' | '.join(map(fails,controls[3:]))+' |')
out.append('''
## Reproduction

Build the environment with the image tag specified in round3/run. Run round3/run with each table name from this directory. The control sources are in a-controls. Each run directory stores raw results.json, output.log, reward.txt, ns and peak. Run round3/validate for the protected library replay probes, 12 catalogue checks, three isolated aggregation checks and the integrated smoke. All 11 malformed or physically invalid plans were rejected. The aggregation probes reject pooled-only and individual-only violations and accept the valid combination. See round3/validation.log.

The container cap enforces memory during these trials. The verifier's sampled RSS may miss transients. Shared root execution does not provide isolation from deliberate verifier tampering. No frontier agent trial was performed in this repair.
''')
(a/'A-REPORT.md').write_text('\n'.join(out))
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=['phase-resolved water-equivalent ray geometry','organ-weighted proton range coverage','slew-constrained energy sector selection','jerk-limited minimum-time gantry scheduling'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=data['strong_competent_baseline']['counts']['fail'],
            strong_baseline_multi_axis_failures=multi['strong_competent_baseline'])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
