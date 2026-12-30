import json,sys,re
from datetime import datetime
from pathlib import Path
B=Path(__file__).resolve().parent
A=B.parent.parent
jobs=A.parents[1]/'synth/b-verify-jobs'
data={}
times={}
peaks={}
trials={}
def read(p): return json.loads(p.read_text())
for name in ['oracle','nop']:
    job=jobs/(A.name+'-'+name)
    trial=next(job.glob('*/result.json'))
    trials[name]=trial.parent.name
    t=read(trial)
    assert t['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    v=t['verifier']
    times[name]=(datetime.fromisoformat(v['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(v['started_at'].replace('Z','+00:00'))).total_seconds()
    d=trial.parent/'verifier'
    assert float((d/'reward.txt').read_text())==float(name=='oracle')
    data[name]=read(d/'results.json')
for name in ['bypass','static','strong','beam','round1']:
    d=B/(name+'-log')
    data[name]=read(d/'results.json')
    log=(B/(name+'.log')).read_text()
    m=re.search(r'real\s+(\d+)m([\d.]+)s',log)
    times[name]=int(m[1])*60+float(m[2])
    peaks[name]=int(re.search(r'(?m)^([0-9]{7,})$',log)[1])
    assert float((d/'reward.txt').read_text())==0 and peaks[name]<3*2**30
for name,row in data.items():
    assert row['counts']['total']==103 and 'Errno' not in str(row)
    if name in ['beam','strong','round1','static','oracle']:
        assert all(c['pass'] for c in row['cases'] if 'limit' not in c or 'midpoint' in c['name']),name
print('''# Round 2 independent verification

## Scope and freeze

The public handoff hashes matched all 22 visible files. Inspection found no identifying source, account, host, mirror or private path. The image uses bmebench-base-physics-robotics:arm64 with default root and CPU execution. The upstream quadratic 3-D particle/grid transfers, finite arc and strand projections, history update and moment accumulation are on the execution path. No material ambiguity was found in the fixed panel contract.

I retained the fixed calibration recordings, maneuver inputs, schedules and target vectors. These inputs came from the supplied panel. I independently implemented the mechanics, recomputed the two reference trajectories for each record, and wrote the workload builder, observer and scoring code before opening the solution. The builder in b-controls/round2/panel.py drops the unused R and O labels. The reference code in reference/ eliminates nodal velocity, factors the 12-dimensional inertia and resistance system, and enumerates the eight limb and release states in the two-dimensional compliance system. All midpoint components matched the supplied panel exactly. The maximum absolute target difference was 0.00001335. The regenerated values are used throughout. No stochastic draws occur at grading time.

The initial process limit was applied before changing UID and Linux refused exec on this shared host. I discarded those results, moved the limit after the UID change, froze the corrected files in b-controls/round2/frozen.sha256 and repeated affected runs. No workload, scoring or physics changes followed the initial freeze.

## Coverage and isolation

The 103 mandatory checks comprise one integrity/build check, 12 full midpoint comparisons, 12 fit and replay execution checks, 72 individual metrics and six pooled means. The six durations each contribute 16 checks. Each duration uses the worse of its two specimens for each bound. All checks are required, with no partial reward.

A clean build collects three regular files and hashes the rest of the supplied workspace. The verifier installs a double precision balance observer, compiles unprivileged and runs each static executable in a fresh process rooted in a directory containing only that binary. It checks sizes, finiteness, binary schedules, parameter and phase boxes, determinant bounds, tensile complementarity, energy, final twist and nodal impulse residuals including fitting calls. The engine enforces particle position and volume bounds. Bad exits, malformed answers and timeouts fail closed. The contract defines no malformed Program behavior, so malformed Programs are excluded. The 30 s, 768 MiB and 2 MiB per stream invocation limits and the 160 s, 3072 MiB and 256 MiB file compilation limits are enforced. The subprocess deadline is 575 s and the shell timeout is 580 s.

The acquisition audit checked four records per calibration length, three per noise setting, delays from −2 to 2, complementary gap coverage, six markers per region, cyclic missing counts, wrapping, switch lengths, parameter shifts and physical program ranges. The table gives the two specimens per duration in order. Slack counts frames with at least one zero tension. Release counts strict payout increases.

| Frames | Relaxation time | Calibration frames | Slack frames | Release frames | End payout (mm) |
|---|---:|---|---|---|---|''')
audit=[line.split() for line in (B/'audit.log').read_text().splitlines()]
for i,tau in enumerate([.24,.38,.55,.73,.92,1.12]):
    pair=audit[i::6]
    print('|',pair[0][4],'|',tau,'|',' | '.join(' / '.join(p[j] for p in pair) for j in (1,5,6,7)),'|')
print('''
A separate private negative test (negative.py) ran the frozen invocation and validation functions against an abort, a NaN, a short fit, a 1 GiB allocation, an oversized stream and a sleeping process. The results are in negative.log.

## Discrimination and native execution

Harbor 0.28.0 used the shared Docker main container for oracle and nop. Both had zero Harbor exceptions. The other rows are offline two-CPU Docker controls limited to 3 GiB with cgroup peak bytes recorded. Reproduce them with b-controls/round2/run.sh bypass static strong beam round1 after building the prescribed verification tag from environment/. The native oracle cgroup peak observed during verification was 636329984 bytes. The native trials are under synth/b-verify-jobs in the task-specific oracle and nop jobs.
''')
for name,trial in trials.items():print('-',name,trial)
print('''
| Run | Pass | Fail | Failed durations | Failed pooled | Reward | Verify seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for name,r in data.items():
    f=r['families']
    failed=sum(f[k]['fail']>0 for k in f if k.isdigit())
    print('|',name,'|',r['counts']['pass'],'|',r['counts']['fail'],'|',failed,'|',f['pooled']['fail'],'|',float(name=='oracle'),'|',times[name],'|',peaks.get(name,'—'),'|')
print(f"""
The four required wrong controls are nop, bypass, static and strong. Beam and Round1 are additional historical regressions. The 600 s timeout provides {600/times['oracle']:.3f}× the native oracle verification interval. The starter trips the physics observer. The standalone bypass writes a correctly sized unloaded trace outside the simulator and fails the midpoint and fit protocol. Static solves the coupled mechanics with fixed midpoint parameters. Beam is the archived Round 1 winning reaction estimator with a 64-path bandwidth search and 12 robust Gauss–Newton iterations. Round1 is also a separate replay of the archived prior oracle from r2/oldcontrol. Strong extends Beam with nine nonlinear optical updates using within-frame marker differences, nearest-period residuals, annealed Cauchy weights and projection to the feasible signed clamp shifts. All three estimators exercise the full physics.

## Quantitative comparison

Each value is the maximum within a duration or the arithmetic mean across all specimens for pooled. Margin is 100 × (1 − oracle / ceiling). Full precision individual results are in the native verifier and private control results.json files.

| Gate | Axis | Oracle | Strong | Prior winner | Ceiling | Margin |
|---|---|---:|---:|---:|---:|---:|""")
margins=[]
for family in ['pooled','36','44','53','62','71','80']:
    for axis in 'tissue interface linear moment marker deformation'.split():
        def value(name):
            group=[c for c in data[name]['cases'] if c['family']==family and c['name'].endswith('/'+axis)]
            return max(c['value'] for c in group),group[0]['limit']
        oracle,cap=value('oracle')
        margin=100*(1-oracle/cap)
        margins.append(margin)
        print(f"| {family} | {axis} | {oracle:.12g} | {value('strong')[0]:.12g} | {value('beam')[0]:.12g} | {cap} | {margin:.3f}% |")
print(f"\nBinding margins span {min(margins):.3f}% to {max(margins):.3f}%. The largest midpoint tolerance fraction is",max(c['value'] for c in data['oracle']['cases'] if c['name'].endswith('/midpoint')))
assert min(margins)>=15 and times['oracle']<=150 and data['oracle']['counts']['pass']==103
assert sum(data['strong']['families'][k]['fail']>0 for k in data['strong']['families'] if k.isdigit())>=2
(B/'ready.json').write_text(json.dumps(dict(status='ready_for_c',task_id=A.name,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=times['oracle'],total_hidden_cases=103,wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
