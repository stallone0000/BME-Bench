from pathlib import Path
import json,ast,re
a=Path(__file__).parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
logs=a/'logs'
blind=(a/'blind.seed').read_text().strip()
def log(k): return (logs/k).read_text().strip().splitlines()
def parse(k,label):
    return list(map(float,next(r for r in log(k) if r.startswith(label+' ')).split()[1:]))
def line(k,label):
    return next(r for r in log(k) if r.startswith(label+' ')).split(' ',1)[1]
def limit(key):
    return ast.literal_eval(re.search(key+'=np.array\\((.+)\\)',(t/'tests/grade.py').read_text())[1])
keys=['Motion','Directional strain','Lost contrast','Spurious contrast','Discrepancy']
ctrl=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def nfail(k):
    return ast.literal_eval(line(k,'failures'))
def head(x,cap):return 100*(1-x/cap)
report=f"""# Role A verification

Task `{a.name}` runs on the authorized ARM64 physics-robotics image with no GPU. See PROVENANCE.md for the paper, commit, equations and implementation differences. This benchmark measures phantom recovery and the changes in a population readout. It does not measure clinical accuracy or reproduce patient results.

## System and integration

Twelve cohorts each have 72 registered ED shells, six views and 160 points on 288 triangles per shell. The nominal geometry is shared within a cohort. Its tapered, asymmetric cross sections and basal tilt vary between cohorts. Broad contraction, torsion and localized wall motion give the ES shape. Six signed line-of-sight measurements per vertex are confounded by view drift, correlated sector slips, individual mismatches and missing sectors. The table in tests/phantom.py varies aperture, speckle scale, shadow loss, slip burden, isolated clutter, anatomy, basal taper, drift and recruitment. The problem is synthetic and model-based. The calibrated mode dictionary spans the truth, while coefficients and the active anatomy are latent.

Seven cleaned checkout files were verified by transformation and byte comparison (vendor.py and logs/source-audit). Octave executes the real graph and regression kernels. process.m calls jointSpace.m, whose editable recovery function must supply the ES field. strainViews.m maps that field through the reference tangent derivatives. The three resulting descriptor matrices feed the upstream eigensystem. divergenceNdesc.m generates 100 balanced draws per subject, decodes with the leave-one-out multiscale regressor and returns local spread. The modified recovery tail is mandatory and the upstream prefix and other fixed modules are hash checked. A separate Octave process reruns that path from the fixed modules for both truth and submitted motion. Grading checks both returned readouts, and independently contracts triangle tangents in NumPy. Changing the workspace alone cannot redefine the target through an edited readout. Like other same-container benchmarks this assumes compliance with the ban on accessing verifier files.

The reference uses the bridge to estimate broad deformation, probe coefficients and sparse paired local components in a joint model. It first discounts between-sector differences, then estimates which sector intercepts are necessary, reweights individual residuals, and searches paired support with conditional evidence and swaps. A simpler alternating offset correction initially gave poor estimates. The final solver marginalizes offsets during the solve. No regime identity, seed or true coefficients enter the estimator.

## Calibration and repeatability

A preliminary RMS contrast formulation passed both suites but its extreme cohort margins varied too much. The final losses use mean one-sided errors on high and low contrast entries. This retains opposite penalties for local smoothing and amplification. Development seed 6485192. After calibration a separate seed {blind} was drawn for the independent check. It redraws all latent motion, noise, slip and dropout realizations with the same 12 regime definitions. Logs in preliminary/ under logs are superseded.

Headroom is 100 × (limit − observed) / limit. The worst column uses the largest observed loss across the twelve cohorts independently on each axis. Geometry and integration are hard validity gates, not optimization margins.

| Lock | Loss | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
margins=[]
for val,key in [('mean','POOLED'),('max','CEILING')]:
    for name,c,d,b in zip(keys,limit(key),parse('dev1',val),parse('blind1',val)):
        margins.extend([head(d,c),head(b,c)])
        report+=f'| {val} | {name} | {c:g} | {d:.8g} | {head(d,c):.2f}% | {b:.8g} | {head(b,c):.2f}% |\n'
print(report.split('| Lock')[1])
report+="""
| Run | Reward | Seconds | Timeout factor | Peak MiB | Min and max signed area ratio | Largest displacement mm |
|---|---:|---:|---:|---:|---:|---:|
"""
for k in ['dev1','dev2','blind1','blind2']:
    sec=float(line(k,'seconds'))
    mib=int(line(k,'peak_bytes'))/2**20
    lo,hi,u=parse(k,'geometry')
    assert sec<=120 and 600/sec>=4 and mib<=3072
    assert log(k)[-1]=='1.0' and not any(nfail(k))
    report+=f'| {k} | 1.0 | {sec} | {600/sec:.1f}× | {mib:.2f} | {lo:.6g} to {hi:.6g} | {u:.6g} |\n'
for key in ['dev','blind']:
    assert log(key+'1')[:-3]==log(key+'2')[:-3]
report+="""
Both pairs matched on every reported per-cohort loss and geometry statistic. Every field passed finite double, shape, replay (absolute error ≤ 1e−8), signed area [0.05, 2.5] and maximum norm 40 mm gates. No GPU allocated. Independent analytic checks of estimated strain for rigid motion and 20% isotropic contraction are recorded in logs/geometry. Both starter and reference pass the sole flat-patch smoke test.

## Controls

| Control | Reward | Pooled losses in contract order | Cohorts over at least two caps |
|---|---:|---|---:|
"""
for k in ctrl:
    assert log(k)[-1]=='0.0'
    if k in ctrl[:2]:
        assert 'unchanged recovery' in (logs/k).read_text()
        report+=f'| {k} | 0.0 | Unchanged entry, stopped before scoring | N/A |\n'
    else:
        vals=', '.join(f'{v:.7g}' for v in parse(k,'mean'))
        count=sum(n>=2 for n in nfail(k))
        report+=f'| {k} | 0.0 | {vals} | {count}/12 |\n'
assert count>=4 and sum(x>c for x,c in zip(parse(ctrl[-1],'mean'),limit('POOLED')))>=2
report+="""
The standalone control places the full robust CLI beside the unchanged upstream code. The static control estimates the global modes by confidence-weighted ridge from all available beams. The strong control fits all broad, local and drift components, using 12 rounds of Huber reweighting, sector-level standardized residual detection, adaptive group regularization and offset correction. Both numerical controls run the real downstream endpoint and pass structural checks. Their raw records are in logs under the control names.

| Cohort (zero based) | Strong baseline losses over ceiling |
|---:|---|
"""
for i in range(12):
    vals=parse(ctrl[-1],f'{i:02d}')
    failed=', '.join(name for name,v,c in zip(keys,vals,limit('CEILING')) if v>c)
    report+=f'| {i} | {failed or "None"} |\n'
report+=f"""
## Reproduction

Build from the environment directory with `docker build -t bmebench-a-{a.name}:dev .`. From the private authoring directory use `./trial oracle`, `./trial oracle {blind}` and `./trial CONTROL_NAME`. The wrapper uses --rm, two CPUs, the four requested thread environment variables, a 3 GiB cgroup limit, no network and read-only test/solution/control mounts. Small-matrix workers use one BLAS thread internally. Development and controls run the actual test.sh. Independent runs call the same grade.run with the fresh seed. Timing is observational. The Harbor timeout is 600 s. Docker tests do not establish how a particular agent will perform.
"""
assert min(margins)>=15 and max(margins)<=24,(min(margins),max(margins))
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['multiview displacement inference with probe drift and tracking slips','surface Green-Lagrange directional strain','joint graph embedding of three descriptors','latent Gaussian sampling and multiscale leave-one-out reconstruction'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
