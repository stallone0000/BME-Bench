from pathlib import Path
import json,re,ast
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
dest=root/'repair/final'
runs='oracle1 oracle2 classical-lk calibrated_lk strong_competent_baseline strong_refined symmetric_demons decoupled_or_static nop standalone_bypass'.split()
def read(p): return json.loads(p.read_text())
results={r:read(dest/r/'results.json') for r in runs}
def pairs(r): return [x for x in results[r]['cases'] if 'metrics' in x]
def multi(r): return len({x['family'] for x in pairs(r) if len(set(x['failed'])-{'fold'})>=2})
def score(r,key,k):
    if k: return max(x['metrics'][key] for x in pairs(r))
    return next(x['value'] for x in results[r]['cases'] if x['name']==key)
for f in ('projection.py','fusion.py'):
    assert (root/'a-controls/classical-lk'/f).read_bytes()==(root/'b-controls/independent/classical-lk'/f).read_bytes()
assert pairs('oracle1')==pairs('oracle2') and len(pairs('oracle1'))==16
limits=ast.literal_eval((task/'tests/grade.py').read_text().split('limits=np.array(')[1].split(')')[0])
rows=[line.split('|') for line in (task/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('| ')][1:]
assert [[float(row[k]) for row in rows] for k in (-3,-2)]==limits
lines=['''# Role A repair verification

The unchanged independent classical LK implementation reproduced the 23/23 pass before repair (repair/reproduce). We retained all 16 motion fields, labels, geometries and scoring definitions. Independent seeded scanner gain, offset and power response now vary between acquisitions. The oracle calibrates paired quantiles per scale and fits a smooth field with a second-difference penalty along each axis. It alternates inverse consistency correction and then solves for an increment under the installed velocity integration and composition rules. The same algorithm and parameters apply to every pair.

## Execution and grounding

The two edited modules feed paired patch descriptors into the vendored CUDA matcher and fuse the displacement modes with robust local gradient systems. The initial global search follows the antisymmetric local vote. The immutable decoder integrates residual stationary velocities by five squarings and composes pull maps at three resolutions. PROVENANCE.md maps these components to the pinned source. This exercises deterministic pairwise refinement on cropped phantoms without population training.

The isolated worker checks 13 native launches per pair and sensitivity to zeroing both modes on the first step of each level. The parent checks three immutable source hashes and scores both directions in float64. All voxels, including exterior and borders, must have positive discrete Jacobian. The test checks contract-compliant submissions in a shared container and does not provide hostile-code isolation.

The ten families are cortical twist, ventricular dilation, MR bias, thick slices, ghosting, liver excursion, renal shear, CT streaks, short crops and focal lesions. The second scan samples inverted smooth material motion with a fixed-point residual below 1e-7 voxel. Per-pair caps prevent compensation by easier acquisitions.

## Calibration

Headroom equals 100 × (limit − error) / limit. Both clean oracle runs agree exactly on every pair score and minimum determinant. The independent LK modules are byte-identical to Role B's submission. Calibrated LK also receives the oracle's intensity correction inside its registration head.

| Axis | Reduction | Oracle | Limit | Headroom | Classical LK | Calibrated LK | Strong competent |
|---|---|---:|---:|---:|---:|---:|---:|''']
for i,key in enumerate(pairs('oracle1')[0]['metrics']):
    for k,label in enumerate(('Mean','Worst')):
        v=score('oracle1',key,k)
        cap=limits[k][i]
        h=100*(1-v/cap)
        assert 15<=h<=24
        vals=' | '.join(f'{score(r,key,k):.9f}' for r in runs[2:5])
        lines.append(f'| {key} | {label} | {v:.9f} | {cap} | {h:.2f}% | {vals} |')
lines.append('''
## Mechanical gate

Run gate_v2.sh for a fresh offline ARM64 build and separate GB10 containers with two CPUs and 3 GiB each. Logs and individual results are under repair/final. Multi-axis counts distinct families with at least one pair over two or more continuous caps. Execution failures yield one failed check. Completed runs have 16 pair checks, five means, integration and memory.

| Run | Passed | Failed | Reward | Multi-axis families | Failed means | Seconds |
|---|---:|---:|---:|---:|---|---:|''')
times=[]
for r,d in results.items():
    reward=float((dest/r/'reward.txt').read_text())
    assert reward==int(r.startswith('oracle'))
    a,b=re.search(r'real\s+(\d+)m([\d.]+)s',(dest/(r+'.log')).read_text()).groups()
    times.append(int(a)*60+float(b))
    bad=', '.join(x['name'] for x in d['cases'] if x['family']=='mean' and not x['passed'])
    count=d['counts']
    if r in runs[2:5]: assert multi(r)>=4 and count['total']==23
    lines.append(f"| {r} | {count['pass']} | {count['fail']} | {reward} | {multi(r)} | {bad or ('none' if pairs(r) else 'no fields')} | {times[-1]:.3f} |")
mem=[results[r]['cases'][1] for r in runs[:2]]
gpu=max(x['gpu'] for x in mem)/2**30
total=max(x['gpu']+x['rss'] for x in mem)/2**30
slow=max(times[:2])
assert slow<=120 and gpu<=2 and total<=3
lines.append(f'''
The untouched starter and independent phase correlation bypass leave the required projection unfinished. Static averaging, symmetric demons, regularized local least squares with global shift search, refined symmetric optical flow and both LK variants exercise the quantitative checks.

Both oracle runs passed all 208 native calls and 48 level audits each. Minimum determinant was {min(x['min_j'] for x in pairs('oracle1')):.8f} against the strict zero floor. These are hard invariants with no percentage slack. Peak PyTorch CUDA reservation was {gpu:.3f} GiB of 2 ({100*(1-gpu/2):.1f}% free). Peak worker RSS plus reservation was {total:.3f} GiB of 3 ({100*(1-total/3):.1f}% free). This estimate excludes device allocations outside PyTorch. The slower run including startup took {slow:.3f} s, giving {600/slow:.1f}× timeout coverage.
''')
(root/'A-REPORT.md').write_text('\n'.join(lines))
s=read(root/'seed_spec.json')
status={k:s[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',commit_sha=s['head_sha'],gpu_required=True,wrong_controls_failed=len(runs)-2,strong_baseline_failed_regimes=multi(runs[4]),classical_lk_failed_regimes=multi(runs[2]),real_system_mechanisms=['CUDA neighborhood matching in 3D','multiscale bidirectional velocity fusion','scaling and squaring with pull-map composition','physical correspondence, volume change and inverse consistency'])
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
