from summary import read, scores
from pathlib import Path
import json, re, ast, os

a = Path(__file__).resolve().parent
os.chdir(a)
t = a.parents[1]/'tasks'/a.name
seed = json.loads(Path('seed_spec.json').read_text())
limits = ast.literal_eval((t/'tests/metrics.py').read_text().split('np.array(')[1].split(')')[0])
contract = (t/'environment/CONTRACT.md').read_text().split('| Initial pose (mm)')[1]
assert list(zip(*limits)) == [tuple(map(float, line.split('|')[-4:-1])) for line in contract.splitlines()[:6]]
strong='strong_competent_baseline'
assert Path('a-controls',strong,'classical.py').read_bytes()==Path('b-controls/classical.py').read_bytes()
names=['oracle1','oracle2','nop','standalone_bypass','decoupled_or_static',strong,'dense_depth']
runs={n:read(n) for n in names}
assert runs['oracle1']['cases']==runs['oracle2']['cases']
axes=['Initial mm','Material mm','Visible mm','Silhouette %','Strain %','Scale %']
out=['''# Registration repair and Docker verification

The previous independent solver cleared all 49 checks. The old limits were too loose for the independent generator. The repaired suite uses a fresh seed (704219) after development on 482117. A simulated shaft now obscures a locally displaced site. Distance from the shaft modulates both depth bias and descriptor noise. This couples evidence loss to deformation and makes calibration from visible geometry compete with extrapolation to hidden tissue. The same 12 regimes each contain three acquisitions with distinct mesh resolutions. The clean evaluation retains the entire projected mask and hidden material points. The thresholds were calibrated on the fixed suite using oracle_cal.txt before the control trials. This is an author calibration, not a blind replication or clinical validation.

## Execution path

The adapter lifts positive depths and computes descriptor confidence with the extracted operators. Matching supplies weighted support for the fixed proper rigid fit. Deformation returns calibration, pose and two sets of motion coefficients. The original hierarchy composes bulk and gated local flow. The privileged verifier replays the numeric output using digest-checked operators and renders independent first-hit depth and silhouettes. A separate file cannot replace either estimator. See PROVENANCE.md for the exact source mapping.

The reference uses robust similarity initialization and jointly refines geometry and projected descriptor residuals with local range bias compensation. Structure attention regulates local motion. Spatial pooling now indexes the sampled targets in descriptor order. No checkpoint, hospital dataset, GPU or network access is required.

## Offline ARM64 Docker runs

Each run started from the rebuilt imaging image with two CPUs, a 3 GiB memory and swap limit and automatic removal. Elapsed time includes installation of the control or solution and verification. Peak is the cgroup memory.peak reading.

| Run | Reward | Passed | Failed | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|''']
times=[]
for n,r in runs.items():
    log=Path(n+'.txt').read_text()
    reward,elapsed,peak=[float(re.search('^'+key+'=(.*)$',log,re.M)[1]) for key in ('reward','elapsed_ms','peak_bytes')]
    c=r['counts']
    assert reward==float(n.startswith('oracle')) and c['total']==49 and peak<=3*2**30
    if reward: times.append(elapsed/1000)
    out.append(f"| {n} | {reward} | {c['pass']} | {c['fail']} | {elapsed/1000:.3f} | {int(peak)} |")
assert max(times)<=120
out.append(f"""
Both oracle runs produced exactly equal per-case results. The 600 s timeout gives {600/max(times):.2f}× the slower measured run. The untouched starter and standalone registration module leave the required methods incomplete. The static solver fits similarity with no deformation. The strong solver is byte-identical to the independent classical.py and fits pose, scale and all modes by robust joint least squares after triangle interpolation. The extra dense_depth control uses the previous Role A projective depth solver. All four required controls and this fifth control scored zero.

## Limits and headroom

Each entry uses the pooled mean, worst group mean or worst individual acquisition. Headroom is 100 × (1 − oracle / maximum). Comparisons use unrounded values.

| Scope | Axis | Oracle | Strong | Dense depth | Maximum | Headroom |
|---|---|---:|---:|---:|---:|---:|""")
for scope,limit,o,b,d in zip(['Pooled','Group','Frame'],limits,*[scores(runs[n]) for n in ('oracle1',strong,'dense_depth')]):
    for key,m,x,y,z in zip(axes,limit,o,b,d):
        h=100*(1-x/m)
        assert 15<=h<=24
        out.append(f'| {scope} | {key} | {x:.8f} | {y:.8f} | {z:.8f} | {m} | {h:.2f}% |')
out.append('''
## Strong control group failures

| Group | Exceeded group mean limits |
|---|---|''')
multi=0
for row in runs[strong]['cases'][36:48]:
    fail=[k for k,x,m in zip(axes,row['values'],limits[1]) if x>m]
    multi+=len(fail)>=2
    out.append('| '+row['group']+' | '+', '.join(fail)+' |')
assert multi>=4
out.append(f'''
The strong solver exceeded at least two group limits in {multi} regimes. All 12 group means failed at least one limit. No live frontier agent was tested.

## Discrete checks

| Required gate | Oracle 1 | Oracle 2 |
|---|---:|---:|
| Fixed adapter and operator digests | 3/3 | 3/3 |
| Complete finite output, valid pose support and bounded state | 36/36 | 36/36 |
| Positive depth floor, edge bounds, nondegenerate faces, normal cosine and nonempty rendering | 36/36 | 36/36 |
| Individual metric checks | 36/36 | 36/36 |
| Group checks | 12/12 | 12/12 |
| Pooled check | 1/1 | 1/1 |

Discrete checks require exact compliance. The separate Docker audit verified all 36 truth meshes, clean self-comparisons, camera round trips and three invalid-state rejections. Observed depth covered 44.8% to 87.0% of clean projected pixels. The verifier samples worker memory at 40 ms intervals. Direct trials also enforce the hard container cap.

## Reproduction

From the benchmark root run build.sh and audit.sh in this authoring directory with bash. Run trial.sh with the run names above as arguments, then python3 check.py and python3 report.py using their authoring paths. repair.sha256 freezes the solution and tests relative to the task. PUBLIC-HANDOFF.md covers the public files. The prior B report and freeze manifest describe the superseded suite.
''')
jobs=Path(Path('native-repair.log').read_text().splitlines()[0])
for mode,expected in [('oracle',1),('nop',0)]:
    trial=next((jobs/(a.name+'-'+mode)).glob('*/result.json'))
    result=json.loads(trial.read_text())
    assert result['exception_info'] is None
    assert float((trial.parent/'verifier/reward.txt').read_text())==expected
    assert json.loads((trial.parent/'verifier/results.json').read_text())['cases']==runs['oracle1' if expected else 'nop']['cases']
    out.append(f'Harbor Docker {mode} returned {expected}.0 without exceptions. Trial record in {trial.relative_to(a)}.\n')
Path('A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=['calibrated depth lifting','weighted rigid registration','gated hierarchical liver deformation','coupled tool occlusion and range bias','first-hit rendering and hidden tissue strain'],
            wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
