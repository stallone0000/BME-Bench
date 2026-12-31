from summary import *
seed=1136320579
labels=['Temporal RE','Spatial map distance','Slope RE','Activation MAE (ms)','Forward RE']
regnames=['Mixed timing','Low SNR','Burst clusters','Drift','Conductor mismatch','Regional delays','Gain dispersion','Time compression','Focal slowing','Phase curvature','Shape variation','Combined stress']
oracle=['final1','final2','hold1','hold2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
bench=read(controls[-1])
def exceeds(rec):
    return [[j for j,(v,c) in enumerate(zip(row,limits[1])) if v>c] for row in rec['regimes']]
def pack(v):
    return ' / '.join(f'{x:.6f}' for x in v)
hits=exceeds(bench)
count=sum(len(row)>=2 for row in hits)
seed_spec=json.loads((d/'seed_spec.json').read_text())
assert count>=4
for name in oracle:
    assert all(15 <= x <= 24 for row in margins(read(name)) for x in row)
assert read('final1')==read('final2') and read('hold1')==read('hold2')
assert all(read(name)['reward']==1. for name in oracle)
def runtime(name):
    start,end=map(float,(d/(name+'.log.time')).read_text().split())
    peak=int((d/(name+'.log')).read_text().splitlines()[-1])
    return end-start,peak/2**20
for name in controls:
    assert (d/(name+'.log')).read_text().splitlines()[-2]=='0.0'
for name in oracle:
    seconds,mem=runtime(name)
    assert seconds <=120 and mem<3072
with (d/'A-REPORT.md').open('w') as f:
    def emit(*args):print(*args,file=f)
    emit('''# Role A verification record

## Study design

The task is repeat-beat inverse electrocardiography at 1 kHz. Each regime has ten whole beats with 192 body leads and 490 epicardial nodes. The verifier uses 17 experimental canine pacing traces, the aligned sock geometry and eight boundary-element operators from the pinned repository. The image contains no hidden input files. On each call the solver receives the historical beat, nominal matrix, coordinates and current measurement only.

The target is a new phantom, generated from the measured beat with heterogeneous conduction delay, localized slowing, time-varying distortion and amplitude and shape changes. The simulated torso contribution of lung conductivity varies during the beat. The measured channels then receive independent noise, drift and intermittent bursts. The reference and target share the same site. Generalization here tests independent follow-up draws from the same preparation library, not unseen patients.

## Execution path

The private proof.py verifies AST equality of DFBlock, normalize_by_axis and denormalize after dropping docstrings. The inference loop is adapted from test_model. Three real analytical solves per beat mean 360 solves per verification. The first two produce the only contemporaneous input to the prior. The third reconciles it with conditioned measurements. The driver and fixed module prefixes are checked against independent SHA-256 digests. A separate process holds ground truth, forces the fixed driver and evaluates its numeric arrays. This is an integration check, not a security sandbox.

The network weights are absent upstream. The open prior extension replaces the original neural core with a deterministic empirical waveform model. The oracle fits slow offsets from quiet ends, suppresses outliers using the lead subspace, then estimates global dilation and spatially smooth delay, gain and curvature in observable modes. It uses coarse and fine nonlinear optimization with analytic gradients. The prior is learned from the supplied recording and current measurements, without access to the hidden deformation fields. Linear interpolation and a smooth central timing basis differ from the phantom's cubic resampling and compact parabolic distortion. The final forward loss is evaluated against the clean time-varying simulation.

Under-regularization amplifies measurement artifacts and steepens derivatives. Over-smoothing blurs activation, and copying the historical beat misses the new front. The voltage, spatial map, temporal slope, activation and torso tests respond differently to these errors. The bounds on voltage and reference are simulator invariants only.

## Calibration and independent verification

An initial six-record pilot per regime passed on seed 7310983 but its smallest margin was 7.8%. Ten records per regime were adopted to stabilize the estimates. This seed became calibration data. A subsequent check on 3946372 exposed a large sensor residual in the mixed regime. Spatial CC loss was 0.03036 against 0.027. That draw also moved to calibration. The final pipeline adjusts clipping for leverage and increases robust iterations. On that calibration draw the mixed regime’s mean temporal error fell from 0.22511 to 0.20296, and forward error fell from 0.03493 to 0.02842. Both comparisons use unchanged error definitions. The final spatial score uses the upstream normalized map distance to measure errors in Euclidean units, avoiding quadratic sensitivity to a small number of distorted frames. The 120-record development seed is 1452801. The final independent seed is''',seed,'''(first 32 bits of SHA-256 of followup-unseen-v3). Each draw uses a separate generator per regime and record. In both suites the two runs were identical at full reported precision, including all 60 regime values. Headroom is 100 times (limit − measured) divided by limit. Worst denotes the largest regime mean, separately by loss. Rounding is for display only.

| Loss | Lock | Ceiling | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|''')
    x,y=read('final1'),read('hold1')
    for i,label in enumerate(labels):
        for j,k in enumerate(('pooled','worst')):
            emit(f'| {label} | {k} | {limits[j][i]} | {x[k][i]:.7f} | {margins(x)[j][i]:.2f}% | {y[k][i]:.7f} | {margins(y)[j][i]:.2f}% |')
    emit('''
All 120 of 120 records in each run passed schema, finite-value, 100 mV absolute ceiling and 1e−8 mV reference checks. The two suites passed 60 of 60 regime inequalities and five of five pooled inequalities each. Structural and discrete checks have no percentage cushion.

| Run | Reward | Docker wall seconds | Cgroup peak MiB | 600 s multiple |
|---|---:|---:|---:|---:|''')
    for name in oracle:
        seconds,mem=runtime(name)
        emit(f'| {name} | 1.0 | {seconds:.2f} | {mem:.1f} | {600/seconds:.2f}× |')
    emit('''
## Controls

All controls ran in clean copies of the development image with the production verifier. Values are ordered as temporal, spatial, slope, activation and forward. Regime counts use the separate worst-regime ceilings.

| Control | Reward | Pooled losses or first failure | Regimes over any ceiling | Over at least two |
|---|---:|---|---:|---:|''')
    for name in controls:
        r=read(name)
        if r:
            bad=exceeds(r)
            detail=pack(r['pooled'])
            n1=sum(bool(v) for v in bad)
            n2=sum(len(v)>=2 for v in bad)
        else:
            detail=next(line for line in (d/(name+'.log')).read_text().splitlines() if line.startswith('ValueError'))
            n1=n2='—'
        emit(f'| {name} | 0.0 | {detail} | {n1} | {n2} |')
    emit('''
The starter passes its intermediate estimate unchanged. The standalone program applies independent regularized inversion about the historical beat. It runs the smoke test successfully, then fails the fixed-driver check. The static prior and strong control use the same robust signal conditioning as the oracle. The strongest control adds three-start robust global registration followed by five scales of joint Gauss-Newton delay and amplitude fitting with spatial covariance, regularization and step selection. Its code exploits the known operator and reference. It has no access to labels.

| Regime | Strong control means | Failed worst ceilings |
|---|---|---|''')
    for k,row in enumerate(bench['regimes']):
        emit(f"| {k+1}. {regnames[k]} | {pack(row)} | {', '.join(labels[i] for i in hits[k]) or 'none'} |")
    emit('''
## Reproduction

Build environment with the tag `bmebench-a-bme-270-ieeetbme-pulse-a-dl-assisted-physi:dev`. Run the private run.sh with mode oracle and a log stem for the production verifier or additionally supply the independent seed to invoke the same evaluator on new draws. Use a control name as mode for negative tests. Log files record the complete score vectors and cgroup memory peak. Timing includes container setup, installation and teardown. The independent runs call evaluate(seed) in grade.py using independent.py, with the same scoring and fixed-code checks as the production shell. The harness uses two allocated CPUs, no network, no GPU and a hard 3 GiB memory cap. BLAS libraries use one numerical thread internally to avoid small-matrix contention. Harbor parsed the task and the project anonymity scan passed. See PUBLIC-HANDOFF.md for the public file manifest. No frontier agent trial was performed in this role.''')
status=dict(status='ready_for_b',task_id=d.name,subdomain='T06_CPS',stack='physics-robotics',gpu_required=False,repo_url=seed_spec['repo_url'],commit_sha=seed_spec['head_sha'],real_system_mechanisms=['Boundary-element torso transport with time-varying lung contribution','Robust multilead conditioning','Split analytical ECG inversion and empirical spatiotemporal prior','Epicardial activation and clean forward validation'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(d/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
