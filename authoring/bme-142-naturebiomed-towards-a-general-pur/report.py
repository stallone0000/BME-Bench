import json,sys,tomllib,re,hashlib
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['verifier']=={'timeout_sec':600.} and meta['environment']['gpus']==0
assert not (t/'environment/docker-compose.yaml').exists()
for path in (t/'tests/test.sh',t/'solution/solve.sh'):
    assert path.stat().st_mode & 0o111
def data(name):
    rows=(a/(name+'.log')).read_text().strip().splitlines()
    return {row.split()[0]:row.split()[1:] for row in rows}
def nums(r,tag):
    return [float(v) for v in r[tag][:5]]
def fmt(values):
    return ' | '.join('%.7f'%e for e in values)
def multi(r):
    return sum(int(r['R%02d'%i][-1])>=2 for i in range(12))
dev=[data('cohort-dev-'+str(i)) for i in (1,2)]
held=[data('cohort-held-'+str(i)) for i in (1,2)]
ctrls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','robust_cauchy']
controls=[data('cohort-'+x) for x in ctrls]
for r1,r2 in [dev,held]:
    for tag in ['pooled','worst']+['R%02d'%i for i in range(12)]:
        assert r1[tag]==r2[tag]
    for r in [r1,r2]:
        assert r['reward']==['1.0'] and float(r['seconds'][0])<=120 and int(r['bytes'][0])<3*1024**3
for r in controls:
    assert r['reward']==['0.0']
assert multi(controls[3])>=4
bounds=[[float(x) for x in line.split('|')[2:-1]] for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith(('| Pooled |','| Every regime |'))]
assert len(bounds)==2
report='''# Role A engineering report

## Scope and architecture

The task exercises masked reconstruction of cropped 4D fMRI on the pinned ARM64 CPU stack. No GPU reservation, training, checkpoint, internet, or patient data is required. This is a component benchmark of the paper's pretraining mechanism. It makes no claims about the full learned model, downstream prediction accuracy or clinical suitability. The original seed GPU flag describes the larger stack. The isolated tensor kernels run on CPU well within budget.

The fixed module partitions echo volumes into patches, scores local redundancy from measured tokens, and transmits a sparse subset under regular and shifted 4D windows. In the verifier the gated tokens are built with the original neighborhood, similarity, cross-normalization and cardinality operators from the checked public source. The supplied module restores them before the editable decoder and expands its outputs. The parent uses only the hash-locked prefix when generating inputs. The worker receives numerical packets without labels. Its outputs are evaluated independently against latent signals, forward echoes and regional correlations. Unchanged volume.py fails even when accompanied by a functioning external solver. The contract also prohibits harness replacement. The integrity checks cover the functional path. They do not sandbox a hostile root process.

The numerical reference jointly estimates the anatomical BOLD and echo-independent trajectories plus scanner-fixed drift. It builds two-frame spatial pullbacks from slice times and subvoxel motion, packs sufficient statistics by echo and frame, couples them through mode covariance and shared drift, and iterates robust fits. It distinguishes sparse point failures from unreliable echo readouts. Pure smoothing sacrifices changes and connectivity. Accepting corrupted readouts to improve coverage distorts the component separation. The verification axes include clean echo consistency to penalize incompatible estimates.

### Mechanical checks

The independent array implementation in a-controls/standalone_bypass produces the same estimates as the integrated classical solver in three packet tests. The separate forward synthesis and packed linear operator agreed within 1.5e-14 in noise-standardized units. Patch reassembly and the hidden missingness mask matched exactly. Replacing only the redundancy gate by unit survival increased the transmitted patch counts from 304, 426, 440 to 916, 1217, 1400 respectively. See audit.log and a-controls/audit.py.

Twelve protocols each contain 40 phantoms with seeded activation responses, slow fluctuations, respiratory and motion modulation, spatially overlapping modes, independent receiver coefficients, block censoring and isolated spikes. In index order the acquisition changes include a baseline jump, late through-plane step, respiratory translation, lateral ramp, recurrent jerks, accelerating nod, brief three-axis displacement, decaying displacement, alternating lateral offset, staggered two-axis jump, elliptical motion and through-plane reversal. Protocols also vary echo spacing, repetition time, coverage, dropout clustering and ghosts. No hidden method or exact solution comparison is required.

## Reproducibility

'''
heldseed=' and '.join((a/'cohort-seeds').read_text().split())
report+=f'''The development cohorts use 953134 and 3682977208. The public contract was locked before deriving independent seeds {heldseed} from the first two 32-bit words of SHA-256 of the newline-terminated public digest list. The generator uses independent streams per cohort, regime and clip. It draws new maps, parcellations, response functions, coefficients, motion, noise, censoring and failure locations. The held-out test uses the same distribution with entirely different subjects. See cohort-dev-*.log and cohort-held-*.log.

Calibration used single cohorts of 20 cases per regime. Probes included 81745291, 3117067853 and 3535801164. Although these passed, individual worst-case margins varied. A ten-iteration spike posterior variant reduced the dev temporal margin from 16.08% to 14.45% against the provisional limit. We retained the eight-iteration reference. We set the temporal regime limit at 0.146 and pooled connectivity at 0.074. Subsequent single-cohort testing on 3682977208 yielded only 12.68% worst amplitude and 14.16% worst connectivity margin. To stabilize the high-variance regime means we doubled the subject count and kept every limit unchanged. Both tested cohorts became development data. The independent cohorts above were selected after that change.

All runs below used the image bmebench-a-{a.name}:dev with the network disabled, two CPUs, a 3 GiB cgroup and no GPU. The private trial wrapper applies the candidate in a fresh auto-removed container, runs tests/test.sh and records the reward and cgroup peak. Build from the task environment and run ./trial oracle NAME [SEED1 SEED2] here to reproduce. The development and independent score vectors match exactly between repeats, including all 60 regime cells in each suite.

| Suite | Run | Reward | Seconds inside verifier | Timeout factor | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|
'''
for name,runs in [('Dev',dev),('Independent',held)]:
    for i,r in enumerate(runs):
        sec=float(r['seconds'][0])
        report+=f"| {name} | {i+1} | 1.0 | {sec:.2f} | {600/sec:.2f}× | {r['bytes'][0]} |\n"
report+='''
All finite, shape, integration and map-support checks passed on all 480 clips per run. The two locks enforce five pooled and 60 regime inequalities. Headroom is 100 × (ceiling − error) / ceiling. Worst is the largest regime mean separately per axis. Nonbinding easier regimes do not determine that margin.

| Lock | Axis | Ceiling | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
'''
for tag,limits in zip(['pooled','worst'],bounds):
    for axis,b,x,y in zip(['BOLD','Amplitude','Temporal','Connectivity','Echo'],limits,nums(dev[0],tag),nums(held[0],tag)):
        h1,h2=100*(1-x/b),100*(1-y/b)
        print(tag,axis,h1,h2)
        assert 15<=h1<=24 and 15<=h2<=24
        report+=f'| {tag} | {axis} | {b:.3f} | {x:.8f} | {h1:.2f}% | {y:.8f} | {h2:.2f}% |\n'
report+='''
## Wrong controls

All controls were applied to clean containers. The first two fail the unchanged-module rule. The static solver does normalized 4D smoothing, regression on echo time and projection onto the calibrated maps. The strong Huber and Cauchy controls use the full reference geometry, heteroscedastic echo noise, calibrated temporal covariance, joint drift, and eight robust iterations. Huber uses 1.35 noise units. The redescending Cauchy estimator anneals to 2.3 units. Both operate on individual residuals. They test whether a competent robust joint numerical solver suffices without a separate model of readout reliability.

| Control | Reward | Pooled BOLD | Amplitude | Temporal | Connectivity | Echo | Pooled misses | Regimes missing ≥2 axes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for x,r in zip(ctrls,controls):
    if 'pooled' not in r:
        report+=f'| {x} | 0.0 | — | — | — | — | — | integration | — |\n'
    else:
        report+=f"| {x} | 0.0 | {fmt(nums(r,'pooled'))} | {r['pooled'][-1]} | {multi(r)} |\n"
report+='''
### Per-regime evidence

The cohort logs contain full-precision values. Each cell below counts exceeded ceilings out of five.

| Regime | Dev | Independent | Static | Strong Huber | Robust Cauchy |
|---|---:|---:|---:|---:|---:|
'''
for i in range(12):
    tag='R%02d'%i
    report+=f'| {tag} | '+' | '.join(r[tag][-1] for r in [dev[0],held[0],*controls[2:]])+' |\n'
report+='''
### Contract audit

Checked frame origin, slice timing, echo reference units, shift sign, patch order, missingness, pose direction, face clamp, terminal hold, receiver clock, map span, unrounded inclusive acceptance and ROI tie convention. One public smoke clip tests only the interface. PUBLIC-HANDOFF.md records the anonymity audit and hashes. No blind agent trial is claimed.
'''
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['4D shifted-window redundancy dropout','masked multi-echo fMRI reconstruction','motion and slice-time sampling','echo-independent and receiver drift separation','functional connectivity preservation'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=multi(controls[3]))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
