from pathlib import Path
import re, json
a=Path(__file__).resolve().parent
s=json.loads((a/'seed_spec.json').read_text())
e=a/'evidence'
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
axis=['Displacement','Complex','Repolarization','Gaps','Measurement drift']
pooled=[.0096,.0205,.0163,.014,.0535]
worst=[.0123,.025,.0197,.018,.076]
def get(name):
    raw=(e/(name+'.log')).read_text()
    assert 'reward='+('0.0' if name in controls else '1.0') in raw
    if name in controls[:2]:
        assert 'NotImplementedError' in raw
        return
    result={}
    for key in ['pooled','worst']+[str(k) for k in range(12)]:
        result[key]=json.loads(re.search('^'+key+' (.*)$',raw,re.M)[1])
    result['hard']=list(map(float,re.search('max slew and residual (.*)',raw)[1].split()))
    result['seconds']=float(re.search('elapsed (.*)',raw)[1])
    result['mb']=int(raw.strip().splitlines()[-1])/2**20
    return result
def fmt(row):
    return ' | '.join(f'{v:.7f}' for v in row)
runs={x:get(x) for x in ['dev-1','dev-2','fresh-1','fresh-2']+controls}
dev=runs['dev-1']
fresh=runs['fresh-1']
for suite in ('dev','fresh'):
    x,y=[runs[suite+'-'+str(i)] for i in [1,2]]
    assert all(x[k]==y[k] for k in x if k not in ('seconds','mb'))
assert 'Interface OK' in (e/'smoke.log').read_text()
assert '13 public files' in (e/'scan.log').read_text()
out=['''# Role A engineering report

## Scope and grounding

The selected execution path is the paper’s supervised ECG backbone and its frozen-feature evaluation protocol. PROVENANCE.md identifies the source, citation, equations and implementation boundaries. We extend this path to paired acquisition-shift inference on 100 Hz vectorcardiographic phantoms. The source benchmark includes standardized regression of ECG features and identifies distribution shift as a limitation. This is a new recovery task evaluated through that real system, with synthetic targets. It makes no diagnostic claims and does not reproduce the eight-model leaderboard.

Each record contains a subject-specific lead field, calibrated limb identities, six chest projections, a beat trigger stream and 10 s of noisy incomplete ECG. Independent atrial, QRS, ST and repolarization vectors interact with respiratory modulation, variable cycle lengths, different morphologies, baseline motion, spatially coherent and independent noise, sparse electrode disturbances and overlapping erasures. The clean signal, offset and beat subtypes are withheld. Every regime has 96 records. Regime numbers below are zero-based.

The reference modifies VectorTransform.estimate in the vendored transform stack and TimeSeriesDataset.reconstruct in the dataset. It estimates a robust spatial source from partial observations and uses a common morphology basis, correlated beat innovations and a low-frequency displacement model. A banded Gaussian solve marginalizes beat variability before estimating displacement. The dataset then revisits observed electrode residuals with phase-dependent confidence for the final dipole. The lead projection enforces exact montage geometry even during complete gaps. Alternatives that simply smooth or align cycles risk suppressing irregular complexes and biasing downstream intervals.

## Trusted execution

The scorer checks immutable hashes, restores pristine method tails in its own copy and runs the submission in a different Python interpreter with only the installed task modules on the task import path. Numeric pipes pass one observation at a time. Original latent arrays stay in the parent. The grader recomputes the restored ECG and infers predictions on both members of each pair. Neither labels nor scores are accepted from the submission. This separation protects scoring from accidental module changes. It is not a hostile-code security sandbox.

The upstream Compose and Transform call the solver. FixedCrop, four residual S4 blocks, the projected query head and TimeSeriesDataset.aggregate_predictions run on both clean and restored signals. The measurement loss is mandatory. See evidence/kernel.log for a traced two-record batch, the 8,808 frozen parameters and numerical agreement of the CPU conjugate sum with a separately evaluated paired rational form (maximum absolute difference 1.59e-14 in complex128). The model uses state size eight, width 24 and no dropout at inference. The source crop endpoint assertion was repaired for the final half-open interval. CPU einsum and explicit conjugate pairs replace optional accelerator and training dependencies.

Private train.py performed a fixed one-time fit on 1,856 independent clean phantoms with 192 validation records, seed 1702 for waveforms and 151 for Torch. Targets are standardized nominal cycle length, depolarization width, QT and two frontal angles. The final checkpoint was fixed at update 900. Validation MAEs in train.log are about 0.128, 0.117, 0.105, 0.034 and 0.032 standardized units. No fitting occurs in the image or verifier. No external weights or patient data were used.

## Calibration and replay

Headroom equals 100 × (limit − error) / limit. All loss columns use mV except dimensionless prediction drift. Worst means the maximum of the twelve regime means for each individual loss. The two extra rows are maxima over records. The component range check is a validity condition. Projection, finite shape, fixed-code checks and all record-level invariants passed on both suites, with zero violations. Binary checks have no continuous margin.

The reference and pooled thresholds were frozen before drawing the independent seed. Dev uses 7021351 and fresh uses 98520606753915, with exactly the same generator and a separate RNG stream per regime. After the first held-out check, only the worst displacement and repolarization ceilings and the displacement slew cap were tightened (0.0126 to 0.0123, 0.0200 to 0.0197 and 0.036 to 0.0345). No reference or waveform changes followed. The held-out seed therefore tests algorithm generalization and informed the final cap audit. The final verifier differs from fresh.py by the seed alone.

| Gate | Limit | Dev | Margin | Fresh | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |''']
for group,limits,labels in [('pooled',pooled,axis),('worst',worst,axis),('hard',[.0345,.063],['Slew','Median residual'])]:
    for i,(label,limit) in enumerate(zip(labels,limits)):
        left,right=dev[group][i],fresh[group][i]
        l,r=[100*(1-v/limit) for v in (left,right)]
        assert min(l,r)>=15 and max(l,r)<=24,(label,l,r)
        out.append(f'| {group} {label} | {limit:.5f} | {left:.8f} | {l:.2f}% | {right:.8f} | {r:.2f}% |')
out.append('''
## Final Docker evidence

Built environment/ as `bmebench-a-bme-290-iclr-benchmarking-ecg-fms-a-realit:dev` on the authorized ARM64 base. CPU-only execution, network disabled, two cores, four thread variables set to 2 and a 2800 MiB cgroup ceiling with no additional swap. Peak is memory.peak for the entire container. Zero GPU allocation. The standard 600 s timeout was retained. All twelve vectors, both summary vectors and the safety maxima match exactly across each pair of consecutive runs. Evidence files include unrounded metrics. Harbor 0.28.0 parsed the task configuration. The manual tests ran in Docker. No frontier-model trial was run.

| Replay | Reward | Grader seconds | Peak MiB | Timeout factor |
| --- | ---: | ---: | ---: | ---: |''')
for name in list(runs)[:4]:
    v=runs[name]
    assert v['seconds']<120 and v['mb']<3072
    out.append(f"| {name} | 1.0 | {v['seconds']:.2f} | {v['mb']:.1f} | {600/v['seconds']:.1f}× |")
out.append('''
## Negative controls

| Control | Reward | Failure |
| --- | ---: | --- |
| nop | 0.0 | Untouched VectorTransform raises NotImplementedError |
| standalone_bypass | 0.0 | Independent interpolation, pseudoinverse and filtering module installed outside both hooks. Original transform still raises NotImplementedError |
| decoupled_or_static | 0.0 | Masked ridge reconstruction, fixed zero-phase drift and low-pass filters. All five pooled limits fail |
| strong_competent_baseline | 0.0 | All five pooled limits fail despite passing both record-level constraints |

The strong control combines six spatial reweighting passes using lead-specific scales, robust TP and PR regression on a damped cosine basis, phase-dependent filtering, impulse suppression and noise-adaptive empirical beat shrinkage. Its observed measurement drift and gap errors reflect the tradeoff between smoothing and waveform preservation. It uses the full input and both hooks with the same scoring code.

| Control and reduction | Displacement | Complex | Repolarization | Gap | Measurement |
| --- | ---: | ---: | ---: | ---: | ---: |''')
for name in controls[2:]:
    for key in ['pooled','worst']:
        out.append(f'| {name} {key} | '+fmt(runs[name][key])+' |')
profiles=['Mixed noise','Fast rhythm','Slow rhythm','Broad complexes','Frequent atypical beats','Raised ST','T alternation','Large wander','High noise floor','Electrode pops','Overlapping gaps','Combined faults']
out.append('''
| Regime | Strong displacement | Complex | Repolarization | Gap | Measurement | Worst caps exceeded |
| --- | ---: | ---: | ---: | ---: | ---: | --- |''')
count=0
for i,label in enumerate(profiles):
    row=runs[controls[-1]][str(i)]
    fail=[key for key,value,limit in zip(axis,row,worst) if value>limit]
    count+=len(fail)>=2
    out.append(f'| {i} {label} | '+fmt(row)+' | '+(', '.join(fail) or 'None')+' |')
assert count>=4
out.append(f'''
The strong control exceeds at least two simultaneous regime limits in {count} regimes. The status field counts these regimes only. Public smoke passed after installing the reference. The BME release checks found zero anonymity or archive leaks across the full task. The underlying NetBench scanner flagged its own author schema twice, which the BME audit explicitly excludes while requiring the anonymous BME-Bench author. All public file digests are in PUBLIC-HANDOFF.md.

To replay from the repository root, use the private run.sh with argument build, then oracle dev or oracle fresh, or the name of any control. The runner launches an ephemeral container per invocation. The final dev image is disposable.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=a.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['Calibrated multilead ECG inverse reconstruction','Joint baseline and beat morphology inference under dropout','Frozen state-space ECG inference with query pooling and four-crop regression'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(status)
