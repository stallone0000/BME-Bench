from pathlib import Path
import datetime,json
a=Path(__file__).resolve().parents[1]
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p): return json.loads(p.read_text())
def native(kind):
    job=jobs/(task+'-'+kind)
    trial=next(job.glob('*/result.json'))
    run=read(trial)
    assert run['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    times=run['verifier']
    start,end=[datetime.datetime.fromisoformat(times[k].replace('Z','+00:00')) for k in ['started_at','finished_at']]
    v=trial.parent/'verifier'
    return (end-start).total_seconds(),float((v/'reward.txt').read_text()),read(v/'results.json')
o,ro,oracle=native('oracle')
n,rn,nop=native('nop')
controls={k:read(a/'b-controls/final'/k/'results.json') for k in ['nop','standalone-bypass','static','strong','tuned','crash','nan','malformed']}
def axes(data):
    runs=data['cases'][:-1]
    pool=data['cases'][-1]['rms']
    return [*pool.values(),*(max(c['rms'][k] for c in runs) for k in pool),min(c['min_gap'] for c in runs),max(c['max_tip'] for c in runs)]
limits=[.155,.372,.195,.0282,.119,.207,.565,.232,.0325,.167,5.1,1.10]
keys=[s+' '+k for s in ['Pooled','Worst run'] for k in ['backbone','tracking','speed','acceleration','exposure']]+['Minimum gap','Maximum tip error']
rows=[]
margins=[]
for k,x,y,z,l in zip(keys,axes(oracle),axes(controls['strong']),axes(controls['tuned']),limits):
    margin=(x/l-1 if k=='Minimum gap' else 1-x/l)*100
    margins.append(margin)
    rows.append(f'|{k}|{l}|{x:.9f}|{margin:.2f}%|{y:.9f}|{z:.9f}|')
print(*rows,sep='\n')
matrix=[]
for k,d in [('Harbor oracle',oracle),('Harbor nop',nop),*controls.items()]:
    count=d['counts']
    failures=', '.join(sorted(set(t for c in d['cases'] for t in c['failures'])))
    matrix.append(f"|{k}|{count['pass']}|{count['fail']}|{count['total']}|{int(not count['fail'])}.0|{failures or 'None'}|")
print(*matrix,sep='\n')
runs=oracle['cases'][:-1]
for k in ['trim','rate','command']:
    x,y,z=[max(c['max_fractions'][k] for c in d['cases'][:-1]) for d in [oracle,controls['strong'],controls['tuned']]]
    margins.append(100*(1-x))
    rows.append(f'|Maximum {k} fraction|1|{x:.9f}|{100*(1-x):.2f}%|{y:.9f}|{z:.9f}|')
print('Minimum margin',min(margins))
assert ro==1 and rn==0 and o<=150 and min(margins)>=15
assert all(d['counts']['fail'] for d in controls.values())
for name in ['strong','tuned']:
    assert len({c['family'] for c in controls[name]['cases'][:-1] if not c['pass']})>=2
def physical(d):
    return ', '.join(str(c['run']) for c in d['cases'][:-1] if not c['pass'])
report=f"""# Independent commissioning verification

## Scope and independence

All 18 public hashes matched PUBLIC-HANDOFF.md. I checked the public text, C++ comments and coefficient labels for attribution and local identifiers. I found no leaks. The authorized arm64 physics-robotics base has the default root user. The task uses loaded rod integration and learned firmware with stateful transmission dynamics. The public contract specifies the update order, sampling, tolerances and pooling. I found no scoring ambiguity.

I set aside the prior tests unread and wrote the worker, simulator, generator and score calculation before opening the solution. The initial hashes are in b-controls/frozen.sha256. That workload exceeded the peak limit on reversal run 6 (1.24363 mm against 1.10) and left only 5.8% pooled exposure margin. After the blind design I calibrated the motion, force and sphere profiles against measured margins. A higher-frequency force trial also exceeded the estimation budget. The final profiles slow the reversal and depth sweep, increase axial motion, and vary radial separation and bearing faster than the initial profiles. I added logging of peak actuator fractions. No scoring rule or acceptance threshold changed. B-freeze.sha256 records the final files used for all results below.

## Test design

The private process advances the authoritative full-resolution cold-start C++ rod. It computes the nominal prior, recomputes the embedded drive, checks the 1e-10 mm drive tolerance and applies trim, command, response lag, play and gain in order. Both spheres are checked against all 30 closed segments after every update. First scored acceleration uses the last approach increment. Trial RMS values use scored ticks only. The pooled case concatenates all {sum(c['ticks'] for c in runs)} scored ticks. There are 216 additional approach updates.

Each family has two orientations with distinct fixed noise, calibration and transmission draws. Run indices start at zero.

|Runs|Regime|Challenge|
|---|---|---|
|0, 6|Reversal|Cable play and gain at opposite endpoints|
|1, 7|Lag|Interleaved response fractions 0.4 and 0.8|
|2, 8|Occlusion|Seven-tick marker gaps with overlap|
|3, 9|Load step|Discontinuous transverse loads over continuous drift|
|4, 10|Sweep|Both closest shaft locations move over ten intervals each|
|5, 11|Payload|Maximum 0.21 N axial weight|

A single unprivileged worker receives the declared frames through a binary pipe. Inputs use read-only buffers. The parent loads hash-checked files and copies only eligible Python sources into a temporary runtime. The worker checks the firmware call, advance arguments, output shape, numeric type and finiteness. No candidate result file is read. The worker has two-CPU affinity, single-thread BLAS and a 3 GiB address-space ceiling. Docker controls also have a 3 GiB container limit. Harbor uses the supplied 4 GiB container setting. The worker limit applies per process. Python instrumentation checks ordinary integration errors and is not a sandbox against malicious native code.

## Discrimination

|Submission|Pass|Fail|Total|Reward|Failed checks|
|---|---:|---:|---:|---:|---|
{chr(10).join(matrix)}

A failed integration prerequisite ends grading with one recorded failure. Completed workloads have 12 mandatory run cases plus one pooled case. Each run requires every applicable check. Pooling weights runs by scored duration.

The archived winner uses joint bounded calibration, a marker-weighted force estimate with exponential smoothing, play propagation, loaded finite differences and two bounded least-squares updates over a two-step horizon. It failed runs {physical(controls['strong'])}. The separate tuned control uses the full trim allowance, a 6.7 mm clearance target and a higher acceleration penalty. It failed runs {physical(controls['tuned'])}. The static control cancels the drive and estimates from encoders. The standalone program compiles but leaves the hooks untouched.

## Native Harbor 0.28.0

The oracle earned {ro} in {o:.6f} s of verification. Nop earned {rn} in {n:.6f} s. Both jobs completed with zero exceptions. The 600 s timeout gives {600/o:.2f} times the oracle duration. The internal guard is 560 s. Times use the trial verifier timestamps. The job directories under synth/b-verify-jobs end in -oracle and -nop.

Margins divide distance to the limit by that limit. Gap is a floor. Trim, rate and command are maximum componentwise fractions over all updates. Millimetres apply to physical errors, exposure and gap.

|Axis|Limit|Oracle|Margin|Archived|Tuned|
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

A second offline Docker oracle run under a 3 GiB cgroup limit produced byte-identical results.json and a recorded cgroup peak of 78,270,464 bytes.

Full precision results are in the Harbor verifier logs and b-controls/final. Reproduce with b-controls/native.sh from the benchmark root and SET=final bash b-controls/exercise.sh nop standalone-bypass static strong tuned crash nan malformed from the authoring directory after building the public image as b118-local.
"""
(a/'B-REPORT.md').write_text(report)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=task,harbor_oracle_reward=ro,harbor_nop_reward=rn,oracle_verify_sec=o,total_hidden_cases=13,wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
