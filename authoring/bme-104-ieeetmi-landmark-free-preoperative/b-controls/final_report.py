from pathlib import Path
import datetime,json
c=Path(__file__).resolve().parent
a=c.parent
task=a.name
def read(p): return json.loads(p.read_text())
data={}
times={}
report=['''# Independent registration verification

**Ready for Role C.** The native oracle passed all 57 checks. All four required negative controls and the additional archived winner earned zero.

## Public boundary and independence

The ten public SHA-256 digests matched PUBLIC-HANDOFF.md. Inspection found no title, author, publication, repository, machine, user, internal path or mirror disclosure. The ARM64 imaging image inherits root. The contract explicitly requires CPU execution with two cores and no network, and task.toml reserves zero GPUs. The imaging stack name alone does not require GPU execution.

I set aside the pre-existing verifier unread and wrote the complete generator, worker, scoring code and launcher before accessing the solution. The pilot passed but left too little initial-pose and silhouette margin. I uniformly multiplied the nominal motion range by 0.79 and the range noise and drift by 0.80, keeping the explicit local-load extremes, seeds, all groups, thresholds and scoring unchanged. The final manifest is b-controls/freeze.sha256. I reran the controls and native jobs after freezing these files.

The upstream checkout contains the lifted camera geometry, confidence, weighted Procrustes, Euler rotation and hierarchical warping code identified in the grounding record. The synthetic boundary supplies descriptors and reduced response fields. The real adapter and tensor operators remain in the path. These phantom tests do not establish clinical safety.

## Hidden acquisitions and scoring

A seeded generator (387210 plus frame number) builds 36 distinct asymmetric closed meshes with 1000, 1319 or 1600 vertices. Each of the following groups has three equally weighted acquisitions.

| Group | Main stress |
|---|---|
| short-scale | 0.70 mm per relative unit |
| long-scale | 1.40 mm per relative unit and near-inverted roll |
| oblique | 47 degree nominal tilt |
| lateral-cut | 38 mm lateral displacement and clipping |
| tool | 38-pixel-wide diagonal obstruction |
| dropout | 42% independent dropout probability |
| spikes | Up to 20% corrupted ranges with errors up to 18 mm |
| decoys | 434 substituted descriptors out of 800 |
| local-load | Opposing local coefficients at both bounds |
| high-roll | 91 degree nominal roll |
| low-snr | Maximum descriptor noise and increased range noise |
| combined | Tilt, tool, lateral displacement, 24% dropout and 16% spikes |

The generator checks first-hit clean sample observability, residual dilation, range bounds and local geometry. The final audit found at least 327 jointly reliable samples, 10.7316 mm anchor distance and 0.0219067 normalized minimum singular value. It checked exact-truth scoring, edge counts, ray backprojection, 3D barycentric reconstruction and masks. Separate replay probes rejected NaN, invalid indices, insufficient support, excess scale and truncated output. See b-controls/audit_frames.log.

The launcher initializes a zero reward and fallback JSON before staging fresh regular Python sources. It verifies the three immutable files by digest. A UID 65534 worker gets read-only staged sources, temporary storage and only raw acquisitions. It runs engine.estimate with fresh instances, checks method calls and compares frame contents before and after calls. The parent regenerates truth and independently replays 1630 doubles per frame through the fixed operators. Candidate files in the workspace cannot substitute for these predictions. A timeout, invalid state, missing output or crash fails closed.

The CPU renderer clips triangle boxes to the sensor and resolves two-sided intersections by reciprocal-depth interpolation and nearest positive Z. Scoring uses the full clean image, including occluded areas, and the entire ordered mesh. Each frame must satisfy all six errors, edge ratios, depth, face normal and nonempty mask checks. Each group must meet all six mean limits. Six separate pooled checks and three operational checks bring the total to 57. Early failures count only checks reached. All checks are mandatory. Comparisons use unrounded float64 values.

## Native Harbor 0.28.0

The jobs under synth/b-verify-jobs use the task ID with -oracle and -nop suffixes. The verifier runs in the main container. Times come from the Harbor trial records.

| Agent | Reward | Exceptions | Verifier seconds | Worker seconds | Sampled worker-phase cgroup bytes |
|---|---:|---:|---:|---:|---:|''']
for key,expected in [('oracle',1.),('nop',0.)]:
    root=Path('synth/b-verify-jobs')/(task+'-'+key)
    trial=next(root.glob('*/result.json'))
    d=read(trial)
    assert not d['exception_info'] and read(root/'result.json')['stats']['n_errored_trials']==0
    v=d['verifier']
    seconds=times[key]=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    logs=trial.parent/'verifier'
    assert float((logs/'reward.txt').read_text())==expected
    info=data[key]=read(logs/'results.json')
    report.append(f"| {key} | {expected} | 0 | {seconds:.6f} | {info['worker_sec']:.3f} | {info['peak_bytes']} |")
assert data['oracle']['cases']==read(c/'oracle.json')['cases']
assert times['oracle']*4<600
report.append(f"""
The 600 s verifier allowance is {600/times['oracle']:.2f} times the oracle verifier duration. The worker deadline is 480 s. Cgroup anonymous, shared and kernel memory are sampled every 40 ms during execution against 3 GiB, with a further check after replay. Brief spikes can escape sampling. The local oracle repeat matched every native case exactly. One submitted batch cannot prove determinism or independence against arbitrary malicious Python code.

## Discrimination

| Run | Pass | Fail | Total | Reward |
|---|---:|---:|---:|---:|""")
for key in ['standalone-bypass','static','strong-competent-baseline','archived']:
    assert '0.0' in (c/(key+'.log')).read_text().splitlines()[:2]
    data[key]=read(c/(key+'.json'))
for key,d in data.items():
    n=d['counts']
    assert (n['fail']==0)==(key=='oracle')
    report.append(f"| {key} | {n['pass']} | {n['fail']} | {n['total']} | {float(key=='oracle')} |")
report.append("""
The starter raises during matching. The standalone NumPy estimator replaced the fixed adapter and failed integrity validation. The static estimator uses robust similarity alignment and zero deformation. The strong solver uses randomized quartet alignment, robust reweighting, candidate triangles incident on the three best descriptor vertices, nonnegative blend estimation and a bounded 29-variable joint fit with graduated Cauchy losses. It failed 11 of 12 acquisition families and four pooled metrics. The archived solver is byte-identical to prior.Yti9/b-controls/classical.py. It failed all 12 families. The private scripts are native.sh and trial.sh under b-controls, with individual JSON results for Docker controls.

## Quantitative margins

Headroom is 100 × (limit − oracle) / limit. Group and frame values are independent maxima for each solver. Errors are in mm for initial, material and visible, and percent for the remaining metrics.

| Scope | Error | Limit | Oracle | Headroom | Strong | Archived |
|---|---|---:|---:|---:|---:|---:|""")
for scope,caps in zip(['pooled','group','frame'],[[2.85,.083,.05,.0034,.074,.022],[3.85,.13,.11,.009,.097,.054],[5.3,.22,.176,.0165,.167,.087]]):
    for metric,cap in zip(['initial','material','visible','silhouette','strain','scale'],caps):
        def metric_value(key):
            cases=data[key]['cases']
            if scope=='pooled':return next(x['value'] for x in cases if x['name']=='pooled/'+metric)
            return max(x['metrics'][metric] for x in cases if 'metrics' in x and x['name'].endswith('/mean')==(scope=='group'))
        o,b,h=map(metric_value,['oracle','strong-competent-baseline','archived'])
        margin=100*(1-o/cap)
        assert margin>=15
        report.append(f'| {scope} | {metric} | {cap} | {o:.9g} | {margin:.2f}% | {b:.9g} | {h:.9g} |')
(a/'B-REPORT.md').write_text('\n'.join(report)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=task,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=times['oracle'],total_hidden_cases=57,wrong_controls_failed=4,archived_reward=0.,independent_oracle_verified=True),indent=2)+'\n')
