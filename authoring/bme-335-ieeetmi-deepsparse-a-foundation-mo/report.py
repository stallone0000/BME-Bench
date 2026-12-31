from pathlib import Path
import json,re,ast
seed=json.load(open('seed_spec.json'))
task=Path('../../tasks')/seed['task_id']
limits={}
for line in (task/'tests/verify.py').read_text().splitlines():
 if line.startswith(('POOLED','WORST')):
    k,v=line.split(' = ')
    limits[k.lower()]=ast.literal_eval(v)
names=['Registered views','Attenuation','Boundary detail','Spurious enhancement','Dense feature error']
runs=['dev1','dev2','stress1','stress2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
stats={}
times={}
for tag in runs+controls:
 log=(Path('evidence')/tag).read_text()
 stats[tag]=next((json.loads(s) for s in log.splitlines() if s.startswith('{')),None)
 reward=re.search(r'^[01]\.0$',log,re.M)[0]
 assert float(reward)==int(tag in runs)
 minutes,seconds=re.search(r'real\s+(\d+)m([\d.]+)s',log).groups()
 elapsed=int(minutes)*60+float(seconds)
 peak=int(re.search(r'^\d{7,}$',log,re.M)[0])
 times[tag]=(elapsed,peak)
 assert peak<3*1024**3 and elapsed<=(120 if tag in runs else 600)
assert stats['dev1']==stats['dev2'] and stats['stress1']==stats['stress2']
strong=stats[controls[-1]]
count=sum(i>=2 for i in strong['failed'])
assert count>=4
def vector(xs):
 return ' / '.join(f'{x:.6f}' for x in xs)
doc=['''# Role A engineering report

## Scope

The task extends a real sparse cone-beam reconstruction pipeline to paired contrast subtraction. The unknown is an increase in linear attenuation on a 20³ grid. Each post-contrast exposure contains shifted background plus enhancement, a changing quadratic response, planar drift, photon and read noise and unlabelled defects. The pre-contrast reference only describes the nominal background. Twelve protocols vary arc, magnification, flux, wobble, cluster burden, branch calibre, focal size and background including dense inserts. Each has 16 randomized anatomies and acquisitions. Sparse inputs use 6, 8 or 10 views. The grader independently renders 24 views of the recovered and true volumes.

The public software retains Geometry.project, grid sampling, EncoderV_mv.forward, wrapped vector quantization, cross-scale Model_mv.encode, forward_points and PointDecoder.forward. Fixed calibration replaces learned weights. The two edited modules operate on either side of this trunk. Every candidate supplies sparse projections to the trunk. The reference uses its point response to scale the volumetric sparsity penalty. Both dense reconstructions are independently passed through the same architecture by the grader. This is a deterministic inverse-problem extension of the reconstruction mechanism, with no attempt to reproduce clinical training or claim clinical validity.

The oracle constructs matched sparse projection and displacement matrices. It alternates integer initialization and asymmetric robust subpixel fitting of pose and response with accelerated constrained reconstruction. The field uses a latent positive distribution, finite-width partial-volume response, robust detector residuals and spatial regularization. A final recalibration and feature-dependent reweighting balance loss of thin branches against spill into background. Truth uses a separate direct accumulation implementation. Inputs and outputs cross the scoring process boundary as numerical arrays with pickle disabled. The verifier checks immutable module hashes and uses pristine prefixes in its own interpreter. This separation defends against incidental state changes and ordinary bypasses. Same-user code still shares the container.

## Operator checks

Private probe.py exercises a separate scan, compares sparse and direct projection, checks the shifted operator against its transpose and nulls the intermediate response to test its effect on the final output. It also calls the standalone method outside grading.

```text
'''+Path('evidence/probe').read_text().strip()+'''
```

## Calibration and replication

Development and independent stress results use different random streams for all 192 scans. Only the root seed differs (39271 for dev, 74093138 for stress). In pilots, the high-variance maximum of 12 dense-response means gave 30.24% stress headroom even after increasing replication. Grouping dense response by exposure count ties this lock to the sparse-to-dense transfer objective while retaining all 12 local limits on each direct error. The final evaluation uses 16 scans per protocol. No fixtures or seeds enter the reference. A margin is 100 × (1 − error / ceiling). The second lock takes the maximum over all twelve protocol means on the first four axes. Dense feature error is additionally locked by sparse input view count, with four protocols (64 scans) per count. The per-protocol control failure counts conservatively exclude this fifth axis. Comparison uses unrounded values. Both runs on each suite earned 1.0 and produced identical metric matrices. The margin range applies to the measured suites. Independent draws may differ.

| Lock | Error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''']
for key in ['pooled','worst']:
 for name,cap,a,b in zip(names,limits[key],stats['dev1'][key],stats['stress1'][key]):
    x=100*(1-a/cap)
    y=100*(1-b/cap)
    assert 15<=x<=24 and 15<=y<=24,(name,x,y)
    doc.append(f'| {key} | {name} | {cap:.4f} | {a:.7f} | {x:.2f}% | {b:.7f} | {y:.2f}% |')
doc.append('''
The two discrete locks are complete execution with the protected code intact and valid, finite, bounded output for both stages on 192/192 scans. Both suites passed with zero violations. No slack applies to these gates.

## Controls

Each control ran through the same test.sh. Pooled numbers follow the metric order above. A dash means the candidate never produced both arrays. Complete per-protocol results and process outcomes are in evidence/.

| Submission | Reward | Pooled errors | Protocols failing at least two axes |
|---|---:|---|---:|''')
for tag in controls:
 r=stats[tag]
 v=vector(r['pooled']) if r else '—'
 n=sum(i>=2 for i in r['failed']) if r else '—'
 doc.append(f'| {tag} | 0.0 | {v} | {n} |')
doc.append('''
The untouched starter and the extra standalone solver leave the required calibration method unimplemented. Static subtraction fits gain and bias then combines quantile backprojection and the supplied response. The strong method uses the same cone geometry, matched transpose, robust subpixel nuisance fit and three alternating corrections as the oracle. It uses accelerated nonnegative sparse reconstruction with Huber TV, redescending residuals and a response-weighted final solve. The TV and sparsity strengths were tested at several settings. It reconstructs directly on the voxel lattice. No branch detects the grader. The experiments establish rejection of these controls, without a claim about untested agents.

| Protocol | Strong method errors | Failed local axes |
|---|---|---:|''')
for i,(row,n) in enumerate(zip(strong['regimes'],strong['failed'])):
 doc.append(f'| {i+1} | {vector(row)} | {n} |')
doc.append("""
| Views | Dev dense | Stress dense | Static dense | Strong dense |
|---|---:|---:|---:|---:|""")
for i,m in enumerate((6,8,10)):
 vals=[stats[k]['dense_by_count'][i] for k in ('dev1','stress1',*controls[-2:])]
 doc.append('| '+str(m)+' | '+' | '.join(f'{v:.7f}' for v in vals)+' |')
doc.append('''
## Runtime proof

The supplied ARM64 imaging base runs these tensors and sparse operators efficiently on CPU. No GPU reservation, external weights, extra installs or network are needed. The private docker.sh uses the specified dev tag, --rm, network none, a 3 GiB memory and swap ceiling, two CPUs and all four two-thread variables. The verifier timeout is 600 s. Times include the complete test script. Peak is cgroup memory. GPU use is zero.

| Run | Seconds | Peak MiB | Timeout ratio |
|---|---:|---:|---:|''')
for tag,(secs,peak) in times.items():
 doc.append(f'| {tag} | {secs:.3f} | {peak/2**20:.2f} | {600/secs:.2f}× |')
doc.append('''
Rebuild with ./docker.sh build. Use ./check.sh oracle dev and ./check.sh oracle stress twice each, and ./check.sh NAME dev for each control directory name. The Harbor 0.28.0 task loader and public manifest were checked separately. The run evidence comes from direct container execution, without a hosted agent trial.
''')
Path('A-REPORT.md').write_text('\n'.join(doc))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['perspective cone projection and matched transpose','cross-scale voxel and pixel feature fusion with frozen vector quantization','subpixel registration and radiometric calibration','sparse positive attenuation reconstruction with partial-volume refinement'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
