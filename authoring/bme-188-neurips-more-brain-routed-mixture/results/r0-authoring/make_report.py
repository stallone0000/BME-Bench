from pathlib import Path
import json, re
a=Path(__file__).resolve().parent
s=json.loads((a/'seed_spec.json').read_text())
runs=['dev1','dev2','fresh1','fresh2','devfinal']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
logs={k:(a/'results'/(k+'.log')).read_text() for k in runs+controls}
names=['Tuning','Field','Edges','BOLD','Condition']
caps=[[.0265,.232,.369,.0653,.150],[.0355,.268,.441,.0759,.175]]
def vector(x):
    return list(map(float,x.split()))
def summary(k):
    m=re.search(r'pooled \[([^\]]+)\] worst \[([^\]]+)\]',logs[k])
    return tuple(map(vector,m.groups()))
def elapsed(k):
    m=re.search(r'real\s+(\d+)m([\d.]+)s',logs[k])
    return int(m[1])*60+float(m[2])
def peak(k):
    return int(re.search(r'peak_bytes (\d+)',logs[k])[1])/1048576
def digest(k):
    return re.search(r'output digest (\w+)',logs[k])[1]
def regimes(k):
    return {label:vector(x) for label,x in re.findall(r'^([a-z_]+) \[([^\]]+)\] over ',logs[k],re.M)}
def misses(v, cap):
    return [n for n,x,y in zip(names,v,cap,strict=True) if x>y]
def fmt(v):
    return ' | '.join(f'{j:.8f}' for j in v)
for k,log in logs.items():
    assert ('reward 1.0' if k in runs else 'reward 0.0') in log, k
    assert peak(k)<3072
for k in runs:
    assert elapsed(k)<120
    assert len(regimes(k))==12
for p in ('dev','fresh'):
    assert digest(p+'1')==digest(p+'2')
    assert regimes(p+'1')==regimes(p+'2')
assert digest('devfinal') == digest('dev1')
base=controls[-1]
bads={k:misses(v,caps[1]) for k,v in regimes(base).items()}
n=sum(len(v)>=2 for v in bads.values())
assert n>=4 and len(misses(summary(base)[0],caps[0]))>=2
out=['''# Role A engineering report

## Scope and fit

The offline endpoint is cross-subject recovery of visual fields and hierarchical conditioning. The test uses the image branch up to the conditioning interface. It uses no hospital data, retrieval service, trained foundation weights or generative inference. The probe has fixed synthetic projections. Its error measures propagation of neural estimation errors through the actual routing code. It cannot establish semantic image fidelity, clinical safety or the accuracy of the large trained system. The public workspace contains one miniature interface check. No B or C report existed at intake.

Each of 24 simulated subjects per suite has 384 visual voxels, a 72-event localizer and three independently ordered presentations of 48 test stimuli. Each event has two signed contrast fields with 64 display sites each. Three vascular groups have different sampled hemodynamic kernels. Temporal nuisance, volume censoring, colored spatial physiology, motion-corrupted slabs and tracker origin changes are superposed on evoked activation. The 12 profiles in tests/phantom.py vary presentation rate, response width, tissue noise, temporal correlation, rejection rate, receptive field size, physiological load and cortical magnification. Each combines multiple perturbations.

## Execution path

The worker invokes BrainMoEMulti.forward in the modified upstream module. The three required bodies install calibration, physical response maps inside ExpertRouter, and shared-field recovery. The remaining source is checked by syntax tree. The parent retains ground truth and uses a separate frozen copy to regenerate maps and conditions from the returned W and X. Only fixed-size array bytes are accepted on the result pipe. The shared Harbor container assumes a cooperative solver with root access.

The image retains the Gaussian field kernel, linear projection, residual feature mixers, four binary expert levels and the soft timestep and latent-query branches. See PROVENANCE.md for source lines and modifications. On a separate subject (profile index 4, seed 4807459), forward hooks counted 15 ExpertRouter, 4 DiffuseTimeRouterAttn, 16 DiffuseSpaceRouterCrossAttn and 4 DiffuseRouter calls. Permuting fields changed conditioning by 75.71% in relative norm, zeroing queries by 84.55% and flattening time preferences by 72.39%. Independent Cartesian receptive fields agreed within 1.59e-15, a literal BOLD event sum within 3.78e-15, and the relative bilinear symmetry error of the augmented normal operator was 2.81e-15. See a-controls/mechanisms.py and results/mechanisms.log.

## Reference and calibration

The solution fits tuning after temporal whitening and nuisance removal across censor gaps. It accounts for shared physiological modes through a low rank precision correction. A block residual detector identifies unreliable readouts. An initial event inversion and spatial covariance filters estimate fixation bias by matching repeats to the tracked run. A matrix-free conjugate gradient solve estimates one field per identity jointly across repetitions and groups. It includes separate corrupted sample coordinates in the original scanner frame, with temporal cross terms and block preconditioning. The prior competes with edge retention. Tight clean-signal fit penalizes retained motion and excessive smoothing. The nonlinear probe responds to how estimation errors redistribute expert activity.

Development seeds were 172919 and 34051. In an intermediate calibration check (87421013 and 7067329) the peak condition error 0.14747341 left 13.25% under 0.170. The final cap is 0.175. The independent final stress seeds were 35073169 and 90415247, newly generated realizations of every profile with new subjects, stimuli, acquisition order, drift and noise. The final thresholds were fixed before these trials and identical in both suites.

## Numerical gates

Headroom is the remaining fraction of an upper error budget, 100 × (limit − measured error) / limit. Each worst value is the largest of 12 two-subject means. All limits apply before rounding.

| Lock | Error | Limit | Dev | Spare | Fresh | Spare |
|---|---|---:|---:|---:|---:|---:|''']
for i,level in enumerate(['Pooled','Worst']):
    for j,name in enumerate(names):
        cap=caps[i][j]
        dev,fresh=(summary(k)[i][j] for k in ['dev1','fresh1'])
        d,f=[100*(1-x/cap) for x in (dev,fresh)]
        assert 15<=d<=24 and 15<=f<=24,(name,d,f)
        out.append(f'| {level} | {name} | {cap} | {dev:.8f} | {d:.2f}% | {fresh:.8f} | {f:.2f}% |')
out.append('''
Exact gates carry no percentage slack. In each passing run all 144 offset entries matched (96 unanchored), all 24 subjects met dtype, shape, finiteness, tuning and field bounds, and every map and probe was consistent within the specified absolute tolerances. The verifier rejects altered frozen syntax.

## Verification

Harbor 0.28.0 loaded the task with verification enabled. Validation used the actual Docker test entry point for development and the same grader with independent input seeds for stress. CPU-only ARM64 execution used the requested base image, two CPUs, the two-thread environment, no network and a 3 GiB memory and swap ceiling. The private verify script records the exact invocation. Runtime includes interpreter startup and grading. Memory is the cgroup peak for the entire run. See results/*.log.

| Run | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|''')
for k in runs+controls:
    out.append(f'| {k} | {int(k in runs)}.0 | {elapsed(k):.3f} | {600/elapsed(k):.1f}× | {peak(k):.1f} |')
out.append(f'''
After restoring the third-party mixer license in trailing comments, the final rebuild (devfinal) reproduced the development digest. The two consecutive runs per suite matched byte for byte across all five output arrays for all subjects, with identical scores. The concatenated output SHA-256 digests were `{digest("dev1")}` for development and `{digest("fresh1")}` for stress.

## Four controls

The untouched starter and the external program leave the required methods unimplemented. The latter runs a working reconstruction on the smoke input through a separate entry point. Neither reaches numerical scoring. The decoupled control shares the reference calibration and registration, then fits temporally regularized per-run betas, estimates their resolution and leakage variances and combines repetitions by an independent covariance-weighted spatial inversion per identity.

The strong control shares robust calibration, spatial precision, slab detection, gaze alignment, the full joint multirun field model, prior and preconditioned iterative solve. It fills damaged samples by time interpolation before inversion. Rapid overlapping responses and correlated physiology propagate those fills to other estimates. It passed the exact checks and failed {len(misses(summary(base)[0],caps[0]))} pooled limits. It failed at least two regime ceilings together in {n} profiles and at least one in {sum(bool(v) for v in bads.values())}. No live frontier-agent trial was run.

| Pooled control | Tuning | Field | Edges | BOLD | Condition | Failed |
|---|---:|---:|---:|---:|---:|---|''')
for k in controls[2:]:
    v=summary(k)[0]
    out.append(f'| {k} | {fmt(v)} | {", ".join(misses(v,caps[0]))} |')
out.append('''
| Strong control by regime | Tuning | Field | Edges | BOLD | Condition | Failed ceilings |
|---|---:|---:|---:|---:|---:|---|''')
for k,v in regimes(base).items():
    out.append(f'| {k} | {fmt(v)} | {", ".join(bads[k]) or "None"} |')
out.append('''
## Reproduction

From the benchmark root run `bash authoring/<task-id>/rebuild`, then `bash authoring/<task-id>/verify fresh1 fresh2 dev1 dev2 devfinal nop standalone_bypass decoupled_or_static strong_competent_baseline`. Remove the development image when done. Only the files in PUBLIC-HANDOFF.md are public. The manifest and private report can be regenerated with audit.py and make_report.py after the logs are complete.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['voxel receptive field calibration','multi-run BOLD deconvolution','gaze registration under slice corruption','hierarchical voxel routing','time and latent cross-attention conditioning'],wrong_controls_failed=4,strong_baseline_failed_regimes=n)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
