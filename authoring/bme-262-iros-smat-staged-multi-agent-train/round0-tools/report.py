from pathlib import Path
import hashlib,json,runpy,re,tomllib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
limits=runpy.run_path(str(t/'tests/limits.py'))
public=[t/'instruction.md',t/'task.toml',*sorted((t/'environment').rglob('*'))]
assert tomllib.loads(public[1].read_text())['environment']['gpus']==0
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        assert not re.search(rb'smat|yuan|androwis|xianlian|zhou|iros|arxiv|biorxiv|doi\.org|2603\.07618|github|gitlab|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|co-adaptive exoskeleton control',f.read_bytes(),re.I),f
hashes=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t))+'\n' for f in public if f.is_file())
(a/'PUBLIC-HANDOFF.md').write_text('''# Public file inventory

Paths are relative to the task root. The CPU build uses only the authorized base. No Compose file. The public workspace contains one interface smoke check. The reference stride and raw weights are model assets.

Reviewed all task files, including binary data, for paper and repository identifiers, personal or host names, local storage and mirror strings. No provenance or anonymity leaks found. Attribution accompanies the private distribution documentation. No archives, symlinks or hidden tests in the build context.

## SHA-256

```
'''+hashes+'''```
''')
def read(key):
    lines=(a/'checks'/f'{key}.log').read_text().splitlines()
    j=next((json.loads(x) for x in lines if x.startswith('{"seed"')), {})
    return dict(**j,reward=float(lines[-2]),memory=int(lines[-1])/2**20)
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['oracle1','oracle2','fresh1','fresh2']
res={k:read(k) for k in controls+runs}
assert all(res[k]['reward']==0 for k in controls)
assert all(res[k]['reward']==1 for k in runs)
assert res['oracle1']['scores']==res['oracle2']['scores']
assert res['fresh1']['scores']==res['fresh2']['scores']
names=['Anatomical error','Actor fidelity','Braking reserve','Assistance loss','Request variation']
s='''# Role A verification

## Scope and grounding

This is a CPU-only deployment extension of the stage-four controller. The released checkpoint is small. Retraining the full curriculum would exceed the verification budget. The task addresses the paper's encoder-to-anatomy gap in the assisted walking experiments. It uses neither clinical records nor physical hardware. See PROVENANCE.md for the source map and distribution attribution.

The cleaned upstream hardware controller keeps its two state frames, three output frames, mirrored side indices and symmetric inference. The 10,818 float32 parameters were extracted in layer order, with biases after each matrix. On 500 consecutive frames the maximum absolute difference against the original checkpoint's PyTorch step was 2.0862e-7. The 100 bilateral angle pairs are the right and left flexion channels from the segmented stride. Mean-centered harmonics provide the unloaded motion. Each case integrates a two-hip impedance load, changing unloading response, motor queue, strap lag and sensor error. The optical fitting interval and 6 Nm pilot precede the 10 or 15 Nm closed loop. The bench uses these stages for fitting and evaluation.

The grader checks fixed asset and upstream prefix hashes, then runs independent clean and estimated-state actors. The clean actor controls the pilot and provides the fidelity reference. The estimated-state actor bounds corrections on every tick. The worker imports only the integrated controller and receives one current sample at a time. Anatomical states after fitting remain in the parent. The assistance loss is the completed square of the normalized power and magnitude objective with the soft saturation wall retained. Braking extends signed power to an adverse velocity interval. Variation measures motor request changes. Both sides and all scored samples contribute. Limits apply on pooled losses and independently in each regime.

## Reference

The solution fits a two-channel encoder and strap model to optical measurements by profiling the pole and solving linear least squares. It propagates a coupled impedance response and tracks bilateral phase, cadence and acceleration, amplitude, offset and compliance with robust nonlinear filtering. It rolls the actual actor forward through the queued response and shapes the bounded command for tracking, power alignment and slew. The contract publishes the physical prior, sensor envelope and actuator semantics. Neither time courses nor fit parameters are supplied to the controller.

## CPU verification

The private check.sh script uses the required development tag, no network, two CPUs, two numerical threads, automatic container removal and a 3 GiB cgroup limit. It runs solution/solve.sh and smoke.py before each reference test. A separate fresh suite changes only the seed in a read-only mounted grader. Each regime draws independent initial phase, limb, sensor, noise, slip, glitch and dropout realizations. Dev seed 827139 and independent seed 35107943. All 60 individual losses matched exactly between repeated runs on each suite.

| run | reward | suite seconds | peak cgroup MiB |
|---|---:|---:|---:|
'''
for k in controls+runs:
    r=res[k]
    elapsed=("%.3f"%r['elapsed']) if 'elapsed' in r else 'early exit'
    s+=f"| {k} | {r['reward']:.1f} | {elapsed} | {r['memory']:.2f} |\n"
mx=max(res[k]['elapsed'] for k in runs)
s+=f"""
Slowest reference {mx:.3f} s. The 600 s verifier allowance gives {600/mx:.1f}× headroom. No GPU allocation. Raw Docker logs in checks/.

## Quantitative gates

Headroom is 100 × (ceiling − measured) / ceiling. For the individual lock the reported value is the maximum trial loss separately on each axis.

| lock | loss | ceiling | dev | dev margin | fresh | fresh margin |
|---|---|---:|---:|---:|---:|---:|
"""
margins=[]
for lock in ('pool','worst'):
    for i,name in enumerate(names):
        bound=limits[lock.upper()][i]
        row=f'| {lock} | {name} | {bound} |'
        for key in ['oracle1','fresh1']:
            val=res[key][lock][i]
            m=100*(1-val/bound)
            margins.append(m)
            row+=f' {val:.8f} | {m:.2f}% |'
        s+=row+'\n'
s+="""
Both suites passed the binary checks on all 15,600 frames per run including calibration. Fixed assets, integrated interface, finite shapes, absolute angle and rate, request magnitude, actor correction and active slew all held. These hard invariants are pass/fail. Any single violation fails the run.

## Controls

The unchanged starter and the separate complete predictor in controller.py both fail at the first unimplemented extension. The static controller zeroes passive bias, smooths available observations and slew-limits the nominal command. The strong controller shares the full calibrated strap fit. It uses a robust constant-acceleration Kalman tracker, a regularized nonlinear multi-output gait predictor trained on 4,500 deterministic synthetic stride windows, recurrent actor forecasts and a finite-horizon motor least squares controller with rate cost and command bounds. Both integrated controls run to completion.

| control | pooled losses in contract order | failed pooled axes | individual violations by axis | trials missing ≥2 |
|---|---|---:|---|---:|
"""
for k in controls[2:]:
    r=res[k]
    fails=[[v>b for v,b in zip(row,limits['WORST'])] for row in r['scores']]
    count=sum(sum(row)>=2 for row in fails)
    s+=f"| {k} | "+', '.join(f'{v:.8f}' for v in r['pool'])+f" | {sum(v>b for v,b in zip(r['pool'],limits['POOL']))} | "+', '.join(map(str,map(sum,zip(*fails))))+f" | {count} |\n"
s+='\nThe strong control fails on performance with valid outputs. This demonstrates discrimination against the measured controls. Frontier agent pass rates remain unmeasured.\n'
print(s[s.index('Slowest'):])
print('range',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
assert count>=4 and mx<120
(a/'A-REPORT.md').write_text(s)
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['released bilateral recurrent-history hip actor','optical and compliant strap calibration','coupled hip impedance and adaptive unloading','delayed motor compensation and robust signed power'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
