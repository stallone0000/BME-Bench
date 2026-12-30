from pathlib import Path
import json, re
base = Path(__file__).resolve().parent
out = base/'repair'
task = base.parents[1]/'tasks'/base.name
def rows(name):
    return json.loads((out/name/'results.json').read_text())['cases']
def reward(name):
    return (out/name/'reward.txt').read_text().strip()
def scores(name):
    return [row['scores'] for row in rows(name)]
controls = ['nop','standalone_bypass','decoupled_or_static','symmetric_demons','strong_competent_baseline','strong_refined']
runs = controls + ['oracle1','oracle2']
assert scores('oracle1') == scores('oracle2') == scores('calibrate')
assert scores('original-oracle')[:12] == scores('oracle1')[:12]
assert scores('original')[:12] == scores('strong_refined')[:12]
assert reward('original')=='1.0'
for f in ['fusion.py','projection.py']:
    assert (base/'a-controls/strong_refined'/f).read_bytes()==(base/'b-controls/strong-refined'/f).read_bytes()
contract = (task/'environment/CONTRACT.md').read_text()
limits = [[float(x) for x in pair] for pair in re.findall(r'\| (0\.\d+) \| (0\.\d+) \|',contract)]
assert len(limits)==5
for j,key in enumerate(['means','caps']):
    raw = re.search(key+r' = np.array\(\[(.*?)\]',(task/'tests/verify.py').read_text())[1]
    assert list(map(float,raw.split(',')))==[p[j] for p in limits]
report = """# Role A repair verification

The unchanged refined control earned 1.0 on the original 12 pairs and their aggregate in offline Docker. The new suite retains those pairs. All 60 original pair scores match exactly for each of the oracle and refined control. The limits were recalibrated from the unchanged reference on the expanded suite. No solution branches or thresholds depend on subject identity.

## Registration and physical tests

The pinned CUDA kernel computes two heads of 27 local feature products per site with positional bias. LocalField reduces the probabilities to displacements. The two editable modules project patches and fuse the estimates into residual velocities. The oracle combines intensity and normalized contrast votes with robust local gradient systems, inverse consistency and spatial regularization. The installed three-level decoder integrates each velocity by five squarings, composes pull maps in both directions and rescales between lattices. See PROVENANCE.md for the source mapping. This tests pairwise refinement on cropped synthetic anatomy without a trained encoder or patient data.

Six regimes retain two subjects each covering MR bias, respiratory CT, thick slices, streaks, focal contrast and noise. Four additional subjects couple MR drift with rotation, diaphragm excursion with directional blur, compression with magnitude noise, and CT contrast uptake with shear. Each pair has equal weight. A padded material atlas supplies clean tissue labels and inverse iteration checks correspondence to below 1e-9 voxel. Hidden labels and targets stay with the parent process. All original masks, physical units and reductions remain intact.

The isolated worker checks three source digests and the compiled device section, counts native calls and audits first-step sensitivity at every level. The parent scores finite float32 fields in float64, including all exterior voxels for the determinant barrier. This assumes contract-compliant execution inside the shared container. The memory check estimates worker RSS plus peak PyTorch reservation. It does not measure all system allocations.

## Quantitative calibration

Headroom is 100 × (limit − value) / limit. Worst is the maximum pair error for each run separately. The two clean oracle runs agreed exactly on all scores.

| Axis | Reduction | Oracle | Limit | Headroom | Strong competent | Refined |
|---|---|---:|---:|---:|---:|---:|
"""
for k,lim in zip(scores('oracle1')[-1],limits):
    for j,label in enumerate(['mean','worst']):
        def value(name):
            data=scores(name)
            return max(r[k] for r in data[:-1]) if j else data[-1][k]
        x=value('oracle1')
        h=1-x/lim[j]
        assert .15<=h<=.24
        report+=f"| {k} | {label} | {x:.9f} | {lim[j]} | {h:.2%} | {value('strong_competent_baseline'):.9f} | {value('strong_refined'):.9f} |\n"
report+="""
## Mechanical gate

Each run starts a fresh ARM64 container on GB10 with two CPUs, a 3 GiB memory limit, GPU access and networking disabled. Times include container startup. Counts include 16 mandatory pair checks and one mean check. The multi-axis count is the number of distinct regimes with at least one pair exceeding at least two continuous caps.

| Run | Pass | Fail | Reward | Multi-axis regimes | Failed means | Seconds |
|---|---:|---:|---:|---:|---|---:|
"""
multi={}
for name in runs:
    data=rows(name)
    assert len(data)==17
    assert reward(name)==('0.0' if name in controls else '1.0')
    count=sum(r['passed'] for r in data)
    groups={r['family'] for r in data[:-1] if len(set(r.get('failed',[])) & set(scores('oracle1')[0]))>=2}
    multi[name]=len(groups)
    if name.startswith('strong'):
        assert len(groups)>=4
    fail=', '.join(data[-1].get('failed',[])) or ('none' if count==17 else 'no fields')
    log=(out/(name+'.log')).read_text()
    sec=float(re.search(r'real\s+0m([\d.]+)s',log)[1])
    if name.startswith('oracle'):
        assert sec<=120
    report+=f"| {name} | {count} | {17-count} | {reward(name)} | {len(groups)} | {fail} | {sec} |\n"
report+="""
The untouched starter raises at projection. The independent phase-correlation implementation runs on a shifted block but leaves the deployed decoder unfinished. The static control averages local votes. Symmetric demons adds gradient forces and consistency. The strong competent implementation also solves regularized local systems and searches global shifts. The refined implementation is byte-identical in both modules to Role B’s winner. It misses tissue and interface caps on all 16 pairs, including every original pair.

## Hard checks and resources

| Run | Positive minimum J | Native calls required / observed | Level audits passed | Peak reserved / 2 GiB | Combined estimate / 3 GiB | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|---:|
"""
assert all({'tissue','interface'}<=set(r['failed']) for r in rows('strong_refined')[:-1])
for name in runs[-2:]:
    pairs=rows(name)[:-1]
    peak=max(r['reserved'] for r in pairs)
    total=max(r['rss']+r['reserved'] for r in pairs)
    cg=int((out/(name+'.log')).read_text().splitlines()[1])
    assert cg+peak<=3*2**30
    report+=f"| {name} | {min(r['min_det'] for r in pairs):.8f} | 208 / {pairs[-1]['launches']} | 48/48 | {peak} B ({1-peak/2**31:.1%} free) | {total} B ({1-total/(3*2**30):.1%} free) | {cg} |\n"
report+="""
Topology, CUDA use, tensor format, read-only arguments and audit sensitivity are mandatory pass/fail checks. No percentage relaxation applies. The verifier budget is 600 seconds. Reproduce with ./gate.sh followed by python3 repair_report.py and python3 handoff.py. Raw results and timing logs are in repair/. The original B report and pre-repair logs remain historical evidence.
"""
(base/'A-REPORT.md').write_text(report)
status=json.loads((base/'A-STATUS.json').read_text())
status.update(status='ready_for_b',wrong_controls_failed=len(controls),strong_baseline_failed_regimes=multi['strong_competent_baseline'],strong_refined_failed_regimes=multi['strong_refined'])
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
